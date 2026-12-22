"""Run log capture for container output: redraw collapse, head + rolling tail on disk, heartbeat.

Layout of one log (e.g. <run dir>/run.log):
  run.log                 the head: the first head_bytes of the (collapsed) output, flushed as
                          it arrives
  run.log.tail-000001 ... the tail: once the head is full, output goes to numbered chunk files
                          of tail_bytes / 2 each, flushed as it arrives; when a chunk is full the
                          next one starts and the one before it is deleted, so the last
                          tail_bytes / 2 .. tail_bytes of output are always on disk (the metric
                          lines printed at the end survive a kill)
  run.log.heartbeat       JSON {started_at, last_output_at, bytes_in, dropped_bytes,
                          redraw_bytes, closed}: last_output_at is the wall time of the newest
                          container output (carriage-return redraws included), rewritten
                          atomically at most every HEARTBEAT_EVERY_S and on close

close() folds the tail chunks into run.log behind an omission marker (temp file + os.replace,
then heartbeat closed=true, then the chunks are deleted), so a finished log is one file, as
before. read_log() reads head + tail chunks in order, so a log left behind by a killed process
reads the same way.

Redraw collapse (collapse=True): a line updated in place with "\r" (a progress bar) keeps only
its final state; "\r\n" counts as a line end. A partial line longer than MAX_PENDING without a
line end is written as it is.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import IO, Any

MIB = 1024 * 1024
DEFAULT_HEAD_BYTES = 10 * MIB
DEFAULT_TAIL_BYTES = 10 * MIB
HEAD_ENV = "REPRODUCER_LOG_HEAD_MB"
TAIL_ENV = "REPRODUCER_LOG_TAIL_MB"
HEARTBEAT_EVERY_S = 10.0
MAX_PENDING = 64 * 1024
TAIL_SUFFIX = ".tail-"
HEARTBEAT_SUFFIX = ".heartbeat"
_TAIL_RE = re.compile(r"\.tail-(\d{6})$")


def _env_mb(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        mb = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number of MiB, got {raw!r}") from None
    if not mb > 0:
        raise ValueError(f"{name} must be > 0, got {raw!r}")
    return max(1, int(mb * MIB))


def log_caps_from_env(env: Mapping[str, str] | None = None) -> tuple[int, int]:
    """(head_bytes, tail_bytes): REPRODUCER_LOG_HEAD_MB / REPRODUCER_LOG_TAIL_MB (default 10)."""
    env = os.environ if env is None else env
    return (_env_mb(env, HEAD_ENV, DEFAULT_HEAD_BYTES), _env_mb(env, TAIL_ENV, DEFAULT_TAIL_BYTES))


def heartbeat_path(log_path: Path) -> Path:
    p = Path(log_path)
    return p.with_name(p.name + HEARTBEAT_SUFFIX)


def tail_chunk_path(log_path: Path, index: int) -> Path:
    p = Path(log_path)
    return p.with_name(f"{p.name}{TAIL_SUFFIX}{index:06d}")


def tail_chunks(log_path: Path) -> list[tuple[int, Path]]:
    """The tail chunk files of a log that are on disk, (index, path) in order."""
    p = Path(log_path)
    out = []
    for q in p.parent.glob(p.name + TAIL_SUFFIX + "*"):
        m = _TAIL_RE.search(q.name)
        if m and q.name == f"{p.name}{TAIL_SUFFIX}{m[1]}":
            out.append((int(m[1]), q))
    return sorted(out)


def read_heartbeat(log_path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(heartbeat_path(log_path).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def omitted_marker(dropped: int | None) -> bytes:
    what = f"{dropped} bytes" if dropped else "earlier output"
    return f"\n[... {what} omitted ...]\n".encode()


def read_log_bytes(log_path: Path) -> bytes:
    """Head + tail chunks in order (an omission marker where chunks were rotated away). A
    closed log is one file. Raises OSError if the head file cannot be read."""
    head = Path(log_path).read_bytes()
    hb = read_heartbeat(log_path) or {}
    if hb.get("closed") is True:
        return head
    chunks = tail_chunks(log_path)
    if not chunks:
        return head
    parts = [head]
    if chunks[0][0] > 1:
        dropped = hb.get("dropped_bytes")
        parts.append(omitted_marker(dropped if isinstance(dropped, int) else None))
    for _, q in chunks:
        try:
            parts.append(q.read_bytes())
        except OSError:
            continue
    return b"".join(parts)


def read_log(log_path: Path) -> str:
    """read_log_bytes decoded (UTF-8, errors replaced)."""
    return read_log_bytes(log_path).decode("utf-8", errors="replace")


def last_output_time(log_path: Path) -> tuple[float | None, str]:
    """(wall time of the log's last output, how it is known): the heartbeat's last_output_at,
    else the newest mtime of the head / tail files (older logs without a heartbeat), else
    (None, "none")."""
    hb = read_heartbeat(log_path) or {}
    t = hb.get("last_output_at")
    if isinstance(t, (int, float)) and not isinstance(t, bool):
        return float(t), "heartbeat"
    mtimes = []
    for q in (Path(log_path), *(c for _, c in tail_chunks(log_path))):
        try:
            mtimes.append(q.stat().st_mtime)
        except OSError:
            continue
    return (max(mtimes), "log_mtime") if mtimes else (None, "none")


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


class CrCollapse:
    """Keeps only the final state of lines redrawn with "\r" (stateful across chunks)."""

    def __init__(self, max_pending: int = MAX_PENDING) -> None:
        self._pending = b""
        self._max = max_pending
        self.collapsed = 0  # bytes of redrawn states dropped

    def _final(self, line: bytes) -> bytes:
        line = line.rstrip(b"\r")
        i = line.rfind(b"\r")
        if i < 0:
            return line
        self.collapsed += i + 1
        return line[i + 1 :]

    def __call__(self, chunk: bytes) -> bytes:
        data = self._pending + chunk
        cut = data.rfind(b"\n") + 1
        complete, rest = data[:cut], data[cut:]
        out = b"".join(self._final(line) + b"\n" for line in complete.split(b"\n")[:-1])
        # drop redrawn states of the partial line now; a trailing "\r" may still be "\r\n"
        i = rest.rfind(b"\r", 0, max(0, len(rest) - 1))
        if i >= 0:
            self.collapsed += i + 1
            rest = rest[i + 1 :]
        if len(rest) > self._max:
            out, rest = out + rest, b""
        self._pending = rest
        return out

    def flush(self) -> bytes:
        rest, self._pending = self._pending, b""
        return self._final(rest) if rest else b""


class RunLog:
    """Writer of one run log (module docstring). Thread-safe; use as a context manager."""

    def __init__(
        self,
        path: Path,
        head_bytes: int = DEFAULT_HEAD_BYTES,
        tail_bytes: int = DEFAULT_TAIL_BYTES,
        *,
        collapse: bool = False,
        clock: Callable[[], float] = time.time,
        mono: Callable[[], float] = time.monotonic,
        heartbeat_every_s: float = HEARTBEAT_EVERY_S,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _, q in tail_chunks(self.path):  # a fresh log never inherits old chunks
            q.unlink(missing_ok=True)
        self._f: IO[bytes] = open(self.path, "wb")  # noqa: SIM115 - closed in close()
        self._head_left = max(0, head_bytes)
        self._chunk_cap = max(1, tail_bytes // 2)
        self._chunk: IO[bytes] | None = None
        self._chunk_index = 0
        self._chunk_size = 0
        self._collapse = CrCollapse() if collapse else None
        self._clock, self._mono = clock, mono
        self._hb_every = heartbeat_every_s
        self._lock = threading.Lock()
        self.started_at = clock()
        self.last_output_at: float | None = None
        self.last_output_mono = mono()  # the watchdog's idle clock starts at the start
        self.bytes_in = 0
        self.dropped_bytes = 0
        self._hb_mono: float | None = None
        self._closed = False
        self._write_heartbeat(closed=False)

    @property
    def redraw_bytes(self) -> int:
        return self._collapse.collapsed if self._collapse is not None else 0

    def _write_heartbeat(self, *, closed: bool) -> None:
        data = {
            "started_at": self.started_at, "last_output_at": self.last_output_at,
            "bytes_in": self.bytes_in, "dropped_bytes": self.dropped_bytes,
            "redraw_bytes": self.redraw_bytes, "closed": closed,
        }  # fmt: skip
        try:
            _atomic_write_text(heartbeat_path(self.path), json.dumps(data, sort_keys=True))
        except OSError:
            pass  # the heartbeat is advisory; never fail the run over it
        self._hb_mono = self._mono()

    def _rotate(self) -> None:
        if self._chunk is not None:
            self._chunk.close()
        self._chunk_index += 1
        self._chunk = open(tail_chunk_path(self.path, self._chunk_index), "wb")  # noqa: SIM115
        self._chunk_size = 0
        old = tail_chunk_path(self.path, self._chunk_index - 2)
        try:
            self.dropped_bytes += old.stat().st_size
            old.unlink()
        except FileNotFoundError:
            pass

    def _emit(self, data: bytes) -> None:
        if not data:
            return
        if self._head_left > 0:
            head, data = data[: self._head_left], data[self._head_left :]
            self._f.write(head)
            self._f.flush()
            self._head_left -= len(head)
        if not data:
            return
        if self._chunk is None or self._chunk_size >= self._chunk_cap:
            self._rotate()
        assert self._chunk is not None
        self._chunk.write(data)
        self._chunk.flush()
        self._chunk_size += len(data)

    def write(self, data: bytes) -> None:
        if not data:
            return
        with self._lock:
            if self._closed:
                return
            self.bytes_in += len(data)
            self.last_output_at = self._clock()
            self.last_output_mono = self._mono()
            self._emit(self._collapse(data) if self._collapse is not None else data)
            first = self.bytes_in == len(data)  # the first output is recorded at once
            if first or self._hb_mono is None or self._mono() - self._hb_mono >= self._hb_every:
                self._write_heartbeat(closed=False)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._collapse is not None:
                self._emit(self._collapse.flush())
            self._f.close()
            if self._chunk is not None:
                self._chunk.close()
            chunks = tail_chunks(self.path)
            if chunks:
                tmp = self.path.with_name(self.path.name + ".fold.tmp")
                with open(tmp, "wb") as out:
                    out.write(self.path.read_bytes())
                    if chunks[0][0] > 1:
                        out.write(omitted_marker(self.dropped_bytes))
                    for _, q in chunks:
                        out.write(q.read_bytes())
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(tmp, self.path)
            self._write_heartbeat(closed=True)
            for _, q in chunks:
                q.unlink(missing_ok=True)

    def __enter__(self) -> RunLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
