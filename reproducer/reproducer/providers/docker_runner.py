"""Docker runner provider: build environment images and run UNTRUSTED repo code in containers.

Safety (every container started here):
  - docker runs via argument lists only (no shell); arguments are built by the pure functions
    build_args / run_args so the flags can be tested without Docker;
  - no network (--network none), all capabilities dropped, no-new-privileges, read-only root
    filesystem with a size-capped /tmp tmpfs, memory / CPU / pids limits, host uid:gid (never
    root), HOME=/work/home (CONTAINER_HOME: a dir created by the host user inside the per-run
    copy, so it is writable under the read-only root and '~/x' dataset roots resolve to a
    planned mount; without it the image user's HOME is /home/repro on the read-only root,
    and a uid with no passwd entry gets HOME=/);
  - only three kinds of mounts: the per-run working copy at /work (rw), the output dir at /out
    (rw) and data dirs (ro), which may be nested under /work (e.g. /work/data,
    /work/home/data) but never at /work, /work/home, /out, /tmp, / or under /out;
  - images are built with NO build context (`docker build -` with the Dockerfile on stdin), so
    nothing from the host or the repo is copied into an image;
  - the repo clone is never mounted or modified: prepare_workdir makes a fresh copy (no .git)
    per run and applies patches there;
  - on timeout the container is killed; it is always removed at the end (docker rm -f);
  - a build timeout kills the docker CLI, which cancels the BuildKit build (see build_image).
Logs are streamed to a file and capped (head + tail kept). Container runs (run_container) use
providers/run_log.RunLog: head + a rolling tail kept ON DISK while the run goes (metric lines
at the end survive a kill), an optional carriage-return redraw collapse, and a heartbeat file
with the time of the last output. Build / download logs keep CappedLog.
Stall watchdog (run_container stall_s): no container output for stall_s seconds AND the GPU
near idle over that window (nvidia-smi utilization <= stall_gpu_max %, sampled every
gpu_sample_s; a failed query means output only) -> the container is killed and RunResult
stalled=True (the caller treats it as an interrupted, resumable segment).
Pseudo-TTY (tty=True, the known fix no_tty decided in rules/known_fixes.py): `-t` plus
TERM / COLUMNS / LINES (TTY_ENV), for repo code that asks the terminal its size (`stty size`,
os.get_terminal_size). The pty turns "\n" into "\r\n": the log gets "\n" back (a lone "\r",
e.g. a progress bar redraw, is kept).
"""

from __future__ import annotations

import hashlib
import os
import posixpath
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from reproducer.domain.data_plan import CONTAINER_HOME
from reproducer.domain.env_rules import EnvPlan, render_dockerfile
from reproducer.providers.run_log import RunLog, log_caps_from_env
from reproducer.rules.frozen import patch_paths

DEFAULT_LOG_CAP_BYTES = 20 * 1024 * 1024
WORK_MOUNT = "/work"
OUT_MOUNT = "/out"
TMPFS_SIZE = "2g"
SHM_SIZE = "2g"  # PyTorch DataLoader workers share tensors via /dev/shm (64 MB default)
DOCKER_CMD_TIMEOUT_S = 60.0
TTY_ENV = (("TERM", "xterm"), ("COLUMNS", "80"), ("LINES", "24"))  # with -t (known fix no_tty)
# Hugging Face inside every untrusted container: offline (the host downloaded the pinned
# assets; the cache's hub/ is mounted read-only at HF_HOME/hub), HF_HOME in the writable HOME
# (datasets' processed cache). Never a token (HF_TOKEN stays on the host).
HF_HOME_CONTAINER = CONTAINER_HOME + "/.cache/huggingface"
HF_ENV = (("HF_HOME", HF_HOME_CONTAINER), ("HF_HUB_OFFLINE", "1"), ("HF_DATASETS_OFFLINE", "1"),
          ("TRANSFORMERS_OFFLINE", "1"))  # fmt: skip
STALL_GPU_MAX_PCT = 5.0  # "near zero" GPU utilization for the stall watchdog
STALL_POLL_S = 5.0  # how often a watched run is checked
GPU_SAMPLE_S = 30.0  # how often nvidia-smi is queried during a watched run
NVIDIA_SMI_TIMEOUT_S = 10.0

_PAPER_RE = re.compile(r"^[a-z0-9]+(?:[._-][a-z0-9]+)*$")
_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")


class DockerError(RuntimeError):
    """A docker CLI call (inspect/kill/rm) failed unexpectedly."""


class PatchError(RuntimeError):
    """A patch did not apply to the working copy."""


@dataclass(frozen=True)
class BuildResult:
    ok: bool
    tag: str
    cached: bool
    duration_s: float
    log_path: Path | None
    timed_out: bool = False


@dataclass(frozen=True)
class RunResult:
    exit_code: int | None  # None if the container never reported one
    timed_out: bool
    oom_killed: bool
    duration_s: float
    log_path: Path
    name: str
    stalled: bool = False  # killed by the stall watchdog (no output + GPU idle)
    stall: Mapping[str, Any] | None = None  # {idle_s, gpu_checked, gpu_max_util}
    last_output_at: float | None = None  # wall time of the last container output
    log_dropped_bytes: int = 0  # tail output rotated away (not on disk)
    log_redraw_bytes: int = 0  # carriage-return redraw states collapsed
    # D73: GPU utilisation sampled during a GPU run {samples, failed, max_util, idle,
    # threshold_pct, idle_released_at_s}; None: not sampled (CPU run or no sampler)
    gpu_usage: Mapping[str, Any] | None = None


# --- pure helpers ----------------------------------------------------------------------------


def image_tag(plan: EnvPlan, paper: str) -> str:
    """reproducer/<paper>:<sha256(rendered Dockerfile)[:12]>. Same plan -> same tag."""
    if not _PAPER_RE.match(paper):
        raise ValueError(f"paper name must be a lowercase docker repo component, got {paper!r}")
    digest = hashlib.sha256(render_dockerfile(plan).encode("utf-8")).hexdigest()[:12]
    return f"reproducer/{paper}:{digest}"


def build_args(tag: str) -> list[str]:
    """`docker build` with the Dockerfile on stdin and no build context."""
    return ["docker", "build", "--progress=plain", "-t", tag, "-"]


DataMounts = Mapping[str, str] | Sequence[tuple[str, str]]
# never a writable mount target (rw_mounts): system dirs and ours
WRITE_DENIED_ROOTS = ("/bin", "/boot", "/dev", "/etc", "/lib", "/lib32", "/lib64", "/opt",
                      "/proc", "/root", "/run", "/sbin", "/srv", "/sys", "/usr", "/var", "/tmp",
                      "/work", "/out", "/hf")  # fmt: skip


def mount_pairs(data_mounts: DataMounts) -> list[tuple[str, str]]:
    """(host, container) pairs: a host -> container mapping, or pairs (one host dir may then
    be mounted at several targets)."""
    if isinstance(data_mounts, Mapping):
        return [(str(h), str(c)) for h, c in data_mounts.items()]
    return [(str(h), str(c)) for h, c in data_mounts]


def _check_mount_path(path: str, what: str) -> None:
    if not os.path.isabs(path):
        raise ValueError(f"{what} must be an absolute path, got {path!r}")
    if ":" in path or "," in path:
        raise ValueError(f"{what} may not contain ':' or ',', got {path!r}")


def run_args(
    image: str,
    cmd: Sequence[str],
    *,
    name: str,
    workdir: str,
    out_dir: str,
    data_mounts: DataMounts = {},  # noqa: B006 - read-only mapping
    gpu: bool,
    uid: int,
    gid: int,
    mem: str = "12g",
    cpus: float = 4.0,
    pids: int = 512,
    tty: bool = False,
    rw_mounts: DataMounts = (),
) -> list[str]:
    """The full `docker run` argument list (see module docstring for the policy). tty: a
    pseudo-TTY with TTY_ENV (known fix no_tty). rw_mounts (known fix colab_path_mount): a
    writable (host, container) bind for a dir a notebook writes to outside /work; the host
    dir must lie inside the workdir (a fresh dir of this run's copy), the target never a
    reserved or system path (WRITE_DENIED_ROOTS)."""
    if not _NAME_RE.match(name):
        raise ValueError(f"invalid container name {name!r}")
    if not cmd:
        raise ValueError("cmd must not be empty")
    _check_mount_path(workdir, "workdir")
    _check_mount_path(out_dir, "out_dir")
    reserved = {WORK_MOUNT, CONTAINER_HOME, OUT_MOUNT, "/tmp", "/"}
    pairs = mount_pairs(data_mounts)
    targets = [c for _, c in pairs]
    if len(set(targets)) != len(targets):
        raise ValueError(f"duplicate data mount targets: {targets}")
    for host, container in pairs:
        _check_mount_path(host, "data mount source")
        _check_mount_path(container, "data mount target")
        if posixpath.normpath(container) != container or container.startswith("//"):
            raise ValueError(f"data mount target {container!r} is not a normalized path")
        # read-only data may sit INSIDE the rw working copy (e.g. /work/data, where the repo
        # expects it); never at /work, HOME or /out themselves, nor anywhere under /out
        if container in reserved or container.startswith(OUT_MOUNT + "/"):
            raise ValueError(f"data mount target {container!r} collides with a reserved path")
    args = [
        "docker",
        "run",
        "--rm=false",
        "--name",
        name,
        "--network",
        "none",
        "--user",
        f"{uid}:{gid}",
        "-e",
        f"HOME={CONTAINER_HOME}",
        "-e",
        "PYTHONUNBUFFERED=1",  # progress printed to stdout reaches the log before a timeout
        *(a for k, v in HF_ENV for a in ("-e", f"{k}={v}")),
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--read-only",
        "--tmpfs",
        f"/tmp:rw,size={TMPFS_SIZE}",
        "--shm-size",
        SHM_SIZE,
        "--memory",
        mem,
        "--memory-swap",
        mem,  # no swap beyond the memory limit
        "--cpus",
        f"{cpus:g}",
        "--pids-limit",
        str(pids),
    ]
    if gpu:
        args += ["--gpus", "all"]
    if tty:
        args.append("-t")
        for k, v in TTY_ENV:
            args += ["-e", f"{k}={v}"]
    rw = mount_pairs(rw_mounts)
    for host, container in rw:
        _check_mount_path(host, "rw mount source")
        _check_mount_path(container, "rw mount target")
        if posixpath.normpath(container) != container or container.startswith("//"):
            raise ValueError(f"rw mount target {container!r} is not a normalized path")
        if not posixpath.normpath(host).startswith(posixpath.normpath(workdir) + "/"):
            raise ValueError(f"rw mount source {host!r} is not inside the workdir")
        if container == "/" or any(container == r or container.startswith(r + "/")
                                   for r in WRITE_DENIED_ROOTS):  # fmt: skip
            raise ValueError(f"rw mount target {container!r} is a reserved or system path")
        if container in targets:
            raise ValueError(f"rw mount target {container!r} collides with a data mount")
    args += ["-v", f"{workdir}:{WORK_MOUNT}:rw", "-v", f"{out_dir}:{OUT_MOUNT}:rw"]
    for host, container in sorted(pairs, key=lambda hc: (hc[1], hc[0])):
        args += ["-v", f"{host}:{container}:ro"]
    for host, container in sorted(rw, key=lambda hc: (hc[1], hc[0])):
        args += ["-v", f"{host}:{container}:rw"]
    args += ["-w", WORK_MOUNT, image, *cmd]
    return args


class CappedLog:
    """Write-through log capped at max_bytes: the first half is written as it arrives, the
    last half is kept in memory and appended on close() behind an omission marker."""

    def __init__(self, path: Path, max_bytes: int = DEFAULT_LOG_CAP_BYTES) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f: IO[bytes] = open(self.path, "wb")  # noqa: SIM115 - closed in close()
        self._head_left = max_bytes // 2
        self._tail_cap = max_bytes - self._head_left
        self._tail: deque[bytes] = deque()
        self._tail_len = 0
        self._omitted = 0
        self._lock = threading.Lock()

    def write(self, data: bytes) -> None:
        with self._lock:
            if self._head_left > 0:
                head, data = data[: self._head_left], data[self._head_left :]
                self._f.write(head)
                self._f.flush()
                self._head_left -= len(head)
            if not data:
                return
            self._tail.append(data)
            self._tail_len += len(data)
            while self._tail_len > self._tail_cap:
                first = self._tail[0]
                drop = min(len(first), self._tail_len - self._tail_cap)
                self._omitted += drop
                self._tail_len -= drop
                if drop == len(first):
                    self._tail.popleft()
                else:
                    self._tail[0] = first[drop:]

    def close(self) -> None:
        with self._lock:
            if self._f.closed:
                return
            if self._omitted:
                self._f.write(f"\n[... {self._omitted} bytes omitted ...]\n".encode())
            self._f.write(b"".join(self._tail))
            self._f.close()

    def __enter__(self) -> CappedLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# --- IO --------------------------------------------------------------------------------------


def new_run_dir(parent: Path, prefix: str) -> Path:
    """Create and return a fresh per-run dir <parent>/<prefix>-<YYYYmmdd-HHMMSS>-<random>.
    Atomic (tempfile.mkdtemp): unique even for concurrent runs in the same second, created
    exactly once, by us. Its name is also a valid container-name suffix."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return Path(tempfile.mkdtemp(prefix=f"{prefix}-{stamp}-", dir=parent))


def _docker(
    args: Sequence[str], timeout_s: float = DOCKER_CMD_TIMEOUT_S
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(args), capture_output=True, text=True, timeout=timeout_s, check=False
    )


def image_exists(tag: str) -> bool:
    return _docker(["docker", "image", "inspect", tag]).returncode == 0


def image_size_bytes(tag: str) -> int | None:
    r = _docker(["docker", "image", "inspect", "-f", "{{.Size}}", tag])
    return int(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip().isdigit() else None


class CrlfToLf:
    """Turns "\r\n" into "\n" across chunk boundaries (a pty's output); a lone "\r" stays."""

    def __init__(self) -> None:
        self._cr = False  # the previous chunk ended with "\r"

    def __call__(self, chunk: bytes) -> bytes:
        if self._cr:
            chunk = b"\r" + chunk
        self._cr = chunk.endswith(b"\r")
        if self._cr:
            chunk = chunk[:-1]
        return chunk.replace(b"\r\n", b"\n")

    def flush(self) -> bytes:
        out, self._cr = (b"\r" if self._cr else b""), False
        return out


def _start(
    args: Sequence[str],
    log: CappedLog | RunLog,
    stdin_data: bytes | None = None,
    crlf: bool = False,
) -> tuple[subprocess.Popen[bytes], threading.Thread]:
    """Start args and a reader thread streaming stdout+stderr into log. crlf: the output comes
    from a pty ("\r\n" is written as "\n")."""
    proc = subprocess.Popen(
        list(args),
        stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    fix = CrlfToLf() if crlf else None

    def pump() -> None:
        assert proc.stdout is not None
        for chunk in iter(lambda: proc.stdout.read1(65536), b""):  # type: ignore[union-attr]
            log.write(fix(chunk) if fix is not None else chunk)
        if fix is not None:
            log.write(fix.flush())

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    if stdin_data is not None:
        assert proc.stdin is not None
        try:
            proc.stdin.write(stdin_data)
        finally:
            proc.stdin.close()
    return proc, reader


def _wait(
    proc: subprocess.Popen[bytes],
    timeout_s: float,
    watch: Callable[[], bool] | None = None,
    poll_s: float = STALL_POLL_S,
    mono: Callable[[], float] = time.monotonic,
) -> tuple[int | None, bool, bool]:
    """(returncode, timed_out, stalled). Without watch: one wait. With watch: wait in poll_s
    steps; watch() True -> stalled. On timeout / stall the process is still running."""
    if watch is None:
        try:
            return proc.wait(timeout=timeout_s), False, False
        except subprocess.TimeoutExpired:
            return None, True, False
    deadline = mono() + timeout_s
    while True:
        left = deadline - mono()
        if left <= 0:
            return None, True, False
        try:
            return proc.wait(timeout=min(poll_s, left)), False, False
        except subprocess.TimeoutExpired:
            pass
        if watch():
            return None, False, True


def _stream(
    args: Sequence[str],
    log: CappedLog | RunLog,
    timeout_s: float,
    stdin_data: bytes | None = None,
    crlf: bool = False,
) -> tuple[int | None, bool, subprocess.Popen[bytes], threading.Thread]:
    """Run args, stream stdout+stderr into log. Returns (returncode, timed_out, proc, reader);
    on timeout the process is still running: the caller stops it, then joins reader.
    crlf: the output comes from a pty ("\r\n" is written as "\n")."""
    proc, reader = _start(args, log, stdin_data, crlf)
    rc, timed_out, _ = _wait(proc, timeout_s)
    if not timed_out:
        reader.join()
    return rc, timed_out, proc, reader


# --- stall watchdog --------------------------------------------------------------------------


def query_gpu_utilization(timeout_s: float = NVIDIA_SMI_TIMEOUT_S) -> float | None:
    """Highest GPU utilization (%) over the host's GPUs (nvidia-smi); None if it cannot be
    read (no nvidia-smi, no GPU, a timeout, unparsable output)."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout_s, check=False,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    try:
        vals = [float(x) for x in r.stdout.split() if x.strip()]
    except ValueError:
        return None
    return max(vals) if vals else None


GPU_IDLE_RELEASE_S = 900.0  # D73: idle this long from the start -> release the reservation


class GpuUsage:
    """D73: GPU utilisation over a whole run, sampled every sample_s (gpu_util(); None = the
    query failed). idle: at least one sample read and none above gpu_max (a failed sample
    never counts as idle). on_idle(info) is called once when the run stayed idle for
    idle_release_s from its start (the caller releases the GPU reservation early)."""

    def __init__(
        self,
        gpu_util: Callable[[], float | None],
        *,
        gpu_max: float = STALL_GPU_MAX_PCT,
        sample_s: float = GPU_SAMPLE_S,
        idle_release_s: float = GPU_IDLE_RELEASE_S,
        on_idle: Callable[[Mapping[str, Any]], None] | None = None,
        mono: Callable[[], float] = time.monotonic,
    ) -> None:
        self._gpu, self.gpu_max, self.sample_s = gpu_util, gpu_max, sample_s
        self.idle_release_s, self._on_idle, self._mono = idle_release_s, on_idle, mono
        self._start = mono()
        self._next = self._start
        self.samples = self.failed = 0
        self.max_util: float | None = None
        self.released_at_s: float | None = None

    @property
    def idle(self) -> bool:
        return self.samples > 0 and self.max_util is not None and self.max_util <= self.gpu_max

    def __call__(self) -> bool:
        now = self._mono()
        if now >= self._next:
            self._next = now + self.sample_s
            u = self._gpu()
            if u is None:
                self.failed += 1
            else:
                self.samples += 1
                self.max_util = u if self.max_util is None else max(self.max_util, u)
        if (self._on_idle is not None and self.released_at_s is None and self.failed == 0
                and self.idle and now - self._start >= self.idle_release_s):  # fmt: skip
            self.released_at_s = round(now - self._start, 1)
            self._on_idle(self.info())
        return False  # never stops the run

    def info(self) -> dict[str, Any]:
        return {"samples": self.samples, "failed": self.failed, "max_util": self.max_util,
                "idle": self.idle, "threshold_pct": self.gpu_max,
                "idle_released_at_s": self.released_at_s}  # fmt: skip


class StallWatch:
    """Decides a stall: no output for stall_s AND the GPU near idle over that window. GPU
    samples (gpu_util(); None = query failed) are taken every sample_s; any failed sample in
    the window, or no sampler (CPU run), means output only."""

    def __init__(
        self,
        stall_s: float,
        last_output_mono: Callable[[], float],
        gpu_util: Callable[[], float | None] | None,
        *,
        gpu_max: float = STALL_GPU_MAX_PCT,
        sample_s: float = GPU_SAMPLE_S,
        mono: Callable[[], float] = time.monotonic,
    ) -> None:
        self.stall_s, self.gpu_max, self.sample_s = stall_s, gpu_max, sample_s
        self._last_output = last_output_mono
        self._gpu = gpu_util
        self._mono = mono
        self._samples: deque[tuple[float, float | None]] = deque()
        self._next_sample = mono()
        self.info: dict[str, Any] = {}

    def _sample(self, now: float) -> None:
        if self._gpu is None or now < self._next_sample:
            return
        self._samples.append((now, self._gpu()))
        self._next_sample = now + self.sample_s
        while self._samples and self._samples[0][0] < now - self.stall_s - self.sample_s:
            self._samples.popleft()

    def __call__(self) -> bool:
        now = self._mono()
        self._sample(now)
        idle = now - self._last_output()
        if idle < self.stall_s:
            return False
        window = [u for t, u in self._samples if t >= now - self.stall_s]
        checked = self._gpu is not None and bool(window) and all(u is not None for u in window)
        gpu_max = max(u for u in window if u is not None) if checked else None
        if checked and gpu_max is not None and gpu_max > self.gpu_max:
            return False  # silent but computing (e.g. a long evaluation without output)
        self.info = {"idle_s": round(idle, 1), "gpu_checked": checked, "gpu_max_util": gpu_max}
        return True


def build_image(dockerfile_text: str, tag: str, *, timeout_s: float, log_path: Path) -> BuildResult:
    """Build tag from the Dockerfile text (stdin, no context). Skipped if the tag exists.

    Timeout: the `docker build` client is killed (SIGKILL). With BuildKit this cancels the
    build: the daemon ends the build when the client session closes, so the RUN step's
    processes stop and no image is tagged. Verified on Docker 29.4.3 / BuildKit v0.29.0
    (test_docker_build_timeout_cancels_buildkit), so no explicit cancel call is made."""
    start = time.monotonic()
    if image_exists(tag):
        return BuildResult(ok=True, tag=tag, cached=True, duration_s=0.0, log_path=None)
    with CappedLog(log_path) as log:
        rc, timed_out, proc, reader = _stream(
            build_args(tag), log, timeout_s, stdin_data=dockerfile_text.encode("utf-8")
        )
        if timed_out:
            proc.kill()
            proc.wait()
            reader.join(timeout=5)
            log.write(f"\n[reproducer] build timed out after {timeout_s:.0f}s\n".encode())
    return BuildResult(
        ok=rc == 0 and not timed_out,
        tag=tag,
        cached=False,
        duration_s=time.monotonic() - start,
        log_path=Path(log_path),
        timed_out=timed_out,
    )


def prepare_workdir(
    clone_dir: Path,
    patches: Sequence[str],
    dest: Path,
    prep_dirs: Sequence[str] = (),
    frozen: Collection[str] = (),
    approved: Collection[str] = (),
) -> Path:
    """Fresh copy of clone_dir (without .git) at dest, then apply each patch in order with
    `git apply` inside dest, then create prep_dirs (known fixes) inside dest. dest must not
    exist. The clone is never modified. Symlinks are copied as links (never followed). Raises
    PatchError naming the failing patch. frozen: the manifest's frozen eval files; a patch
    touching one is applied only when it is one of `approved` (the diffs of patch_approved
    records), else PatchError before anything is copied."""
    clone_dir, dest = Path(clone_dir), Path(dest)
    allowed = set(approved)
    for i, patch in enumerate(patches, start=1):
        hit = sorted(set(patch_paths(patch)) & set(frozen))
        if hit and patch not in allowed:
            raise PatchError(f"patch {i}/{len(patches)} touches frozen eval file(s) {hit} "
                             "without a patch_approved record")  # fmt: skip
    if not clone_dir.is_dir():
        raise FileNotFoundError(f"clone dir {clone_dir} does not exist")
    if dest.exists():
        raise FileExistsError(f"workdir {dest} already exists; use a fresh path per run")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(clone_dir, dest, symlinks=True, ignore=shutil.ignore_patterns(".git"))
    env = dict(os.environ)
    # dest may sit inside another git repo (e.g. this project): stop git from discovering it,
    # otherwise paths would be resolved against that repo's root.
    env["GIT_CEILING_DIRECTORIES"] = str(dest.parent.resolve())
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    for i, patch in enumerate(patches, start=1):
        with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False) as f:
            f.write(patch if patch.endswith("\n") else patch + "\n")
            patch_file = f.name
        try:
            r = subprocess.run(
                ["git", "apply", "--whitespace=nowarn", patch_file],
                cwd=dest,
                env=env,
                capture_output=True,
                text=True,
                timeout=DOCKER_CMD_TIMEOUT_S,
                check=False,
            )
        finally:
            os.unlink(patch_file)
        if r.returncode != 0:
            raise PatchError(f"patch {i}/{len(patches)} did not apply: {r.stderr.strip()[:2000]}")
    for d in prep_dirs:
        make_prep_dir(dest, d)
    return dest


def make_prep_dir(dest: Path, rel: str) -> Path:
    """Create repo-relative dir `rel` inside the per-run copy dest (known fix prep_dir).
    Refuses absolute paths, '..', non-normalized paths and symlinks on the way."""
    if (
        not rel
        or rel.startswith("/")
        or posixpath.normpath(rel) != rel
        or rel == "."
        or rel.split("/")[0] == ".."
    ):
        raise ValueError(f"prep dir must be a normalized repo-relative path, got {rel!r}")
    p = Path(dest)
    for part in rel.split("/"):
        p = p / part
        if p.is_symlink():
            raise ValueError(f"prep dir {rel!r}: {p} is a symlink")
        if p.exists() and not p.is_dir():
            raise ValueError(f"prep dir {rel!r}: {p} is not a directory")
        p.mkdir(exist_ok=True)
    return p


def _container_state(name: str) -> tuple[int | None, bool]:
    r = _docker(["docker", "inspect", "-f", "{{.State.ExitCode}} {{.State.OOMKilled}}", name])
    if r.returncode != 0:
        return None, False
    code, oom = r.stdout.split()
    return int(code), oom == "true"


def _make_mountpoints(workdir: Path, targets: Iterable[str]) -> None:
    """Create HOME and the mountpoints of data mounts nested under /work in the working copy,
    as the host user (otherwise dockerd creates them root-owned). Refuses symlinks on the way
    (a repo symlink must not redirect a mount) and non-directories at the target."""
    for target in targets:
        if not target.startswith(WORK_MOUNT + "/"):
            continue
        p = workdir
        for part in target[len(WORK_MOUNT) + 1 :].split("/"):
            p = p / part
            if p.is_symlink():
                raise ValueError(f"data mount target {target!r}: {p} is a symlink")
            if p.exists() and not p.is_dir():
                raise ValueError(f"data mount target {target!r}: {p} is not a directory")
            p.mkdir(exist_ok=True)


def run_container(
    image: str,
    cmd: list[str],
    *,
    workdir: Path,
    out_dir: Path,
    data_mounts: DataMounts = {},  # noqa: B006 - read-only mapping
    gpu: bool,
    timeout_s: float,
    mem: str = "12g",
    cpus: float | None = None,
    pids: int = 512,
    log_path: Path,
    name: str,
    tty: bool = False,
    collapse_cr: bool = False,
    stall_s: float | None = None,
    stall_gpu_max: float = STALL_GPU_MAX_PCT,
    gpu_util: Callable[[], float | None] | None = None,
    stall_poll_s: float = STALL_POLL_S,
    gpu_sample_s: float = GPU_SAMPLE_S,
    log_head_bytes: int | None = None,
    log_tail_bytes: int | None = None,
    rw_mounts: DataMounts = (),
    on_gpu_idle: Callable[[Mapping[str, Any]], None] | None = None,
) -> RunResult:
    """Run cmd in a locked-down container (run_args). On timeout: docker kill. OOM state is
    read with docker inspect before the container is removed; it is always removed.
    tty: a pseudo-TTY (known fix no_tty; the log gets "\n" line ends back).
    Log: RunLog (head + rolling tail on disk, heartbeat); collapse_cr: keep only the final
    state of "\r"-redrawn lines; sizes default to REPRODUCER_LOG_HEAD_MB / _TAIL_MB.
    stall_s (None / <= 0: off): the stall watchdog (module docstring); gpu_util defaults to
    nvidia-smi for a GPU run, none (output only) for a CPU run.
    D73: a GPU run's utilisation is sampled all along (RunResult.gpu_usage); on_gpu_idle is
    called once when it stayed idle GPU_IDLE_RELEASE_S from the start."""
    workdir, out_dir = Path(workdir).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if cpus is None:
        cpus = float(max(1, min(8, (os.cpu_count() or 2) - 1)))
    head_cap, tail_cap = log_caps_from_env()
    head_cap = head_cap if log_head_bytes is None else log_head_bytes
    tail_cap = tail_cap if log_tail_bytes is None else log_tail_bytes
    args = run_args(
        image,
        cmd,
        name=name,
        workdir=str(workdir),
        out_dir=str(out_dir),
        data_mounts=[(str(Path(h).resolve()), c) for h, c in mount_pairs(data_mounts)],
        gpu=gpu,
        uid=os.getuid(),
        gid=os.getgid(),
        mem=mem,
        cpus=cpus,
        pids=pids,
        tty=tty,
        rw_mounts=[(str(Path(h).resolve()), c) for h, c in mount_pairs(rw_mounts)],
    )
    for h, _ in mount_pairs(rw_mounts):  # the fresh host dirs of the writable mounts
        Path(h).mkdir(parents=True, exist_ok=True)
    # HOME first (created by us, writable), then the data mountpoints (may sit below HOME)
    _make_mountpoints(workdir, [CONTAINER_HOME, *(c for _, c in mount_pairs(data_mounts))])
    start = time.monotonic()
    timed_out = stalled = False
    stall_info: dict[str, Any] | None = None
    try:
        with RunLog(log_path, head_cap, tail_cap, collapse=collapse_cr) as log:
            watch: StallWatch | None = None
            if stall_s is not None and stall_s > 0:
                sampler = gpu_util if gpu_util is not None else (
                    query_gpu_utilization if gpu else None)  # fmt: skip
                watch = StallWatch(stall_s, lambda: log.last_output_mono, sampler,
                                   gpu_max=stall_gpu_max, sample_s=gpu_sample_s)  # fmt: skip
            usage_src = gpu_util if gpu_util is not None else (
                query_gpu_utilization if gpu else None)  # fmt: skip
            usage = GpuUsage(usage_src, gpu_max=stall_gpu_max, sample_s=gpu_sample_s,
                             on_idle=on_gpu_idle) if usage_src is not None else None  # fmt: skip

            def tick() -> bool:
                if usage is not None:
                    usage()
                return watch() if watch is not None else False

            proc, reader = _start(args, log, crlf=tty)
            ticker = tick if (watch is not None or usage is not None) else None
            _, timed_out, stalled = _wait(proc, timeout_s, ticker, stall_poll_s)
            if timed_out or stalled:
                _docker(["docker", "kill", name])
                try:
                    proc.wait(timeout=DOCKER_CMD_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                reader.join(timeout=5)
                if stalled:
                    assert watch is not None
                    stall_info = dict(watch.info)
                    gpu_txt = (
                        f"GPU max {stall_info['gpu_max_util']:g}%"
                        if stall_info.get("gpu_checked")
                        else "GPU not checked"
                    )
                    log.write(f"\n[reproducer] stalled: no output for "
                              f"{stall_info['idle_s'] / 60:.1f} min ({gpu_txt}); "
                              "container killed\n".encode())  # fmt: skip
                else:
                    log.write(f"\n[reproducer] killed after {timeout_s:.0f}s timeout\n".encode())
            else:
                reader.join()
        duration = time.monotonic() - start
        exit_code, oom = _container_state(name)
    finally:
        _docker(["docker", "rm", "-f", name])
    return RunResult(
        exit_code=exit_code,
        timed_out=timed_out,
        oom_killed=oom,
        duration_s=duration,
        log_path=Path(log_path),
        name=name,
        stalled=stalled,
        stall=stall_info,
        last_output_at=log.last_output_at,
        log_dropped_bytes=log.dropped_bytes,
        log_redraw_bytes=log.redraw_bytes,
        gpu_usage=usage.info() if usage is not None else None,
    )


def reap_container(name: str) -> dict[str, Any]:
    """Stop and remove a leftover container of a lost run (the CLI died, the container may
    still run): docker kill if running, then docker rm -f. Returns {name, state: running |
    exited | absent | unknown, finished_at, exit_code} as found before the kill. Never
    raises (no docker -> state unknown)."""
    info: dict[str, Any] = {"name": name, "state": "unknown", "finished_at": None,
                            "exit_code": None}  # fmt: skip
    if not _NAME_RE.match(name):
        return info
    try:
        r = _docker(
            [
                "docker",
                "inspect",
                "-f",
                "{{.State.Running}} {{.State.ExitCode}} {{.State.FinishedAt}}",
                name,
            ]
        )
    except (OSError, subprocess.SubprocessError):
        return info
    if r.returncode != 0:
        return {**info, "state": "absent"}
    parts = r.stdout.split()
    running = bool(parts) and parts[0] == "true"
    info["state"] = "running" if running else "exited"
    if len(parts) >= 3 and not running:
        info["exit_code"] = int(parts[1]) if parts[1].lstrip("-").isdigit() else None
        info["finished_at"] = parts[2]
    try:
        if running:
            _docker(["docker", "kill", name])
        _docker(["docker", "rm", "-f", name])
    except (OSError, subprocess.SubprocessError):
        pass
    return info


_PACKAGES_SCRIPT = (
    "import json\nfrom importlib import metadata\n"
    "out = {}\n"
    "for d in metadata.distributions():\n"
    "    n = d.metadata.get('Name')\n"
    "    if n:\n"
    "        out.setdefault(n, d.version)\n"
    "print('REPRODUCER_PACKAGES ' + json.dumps(out, sort_keys=True))\n"
)


def installed_packages(image: str, timeout_s: float = 120.0) -> dict[str, str]:
    """name -> version of every distribution in the image (our script, network none, no repo
    code). {} when the image cannot be inspected."""
    import json
    import subprocess

    try:
        r = subprocess.run(["docker", "run", "--rm", "--pull", "never", "--network", "none",
                            "--entrypoint", "python", image, "-I", "-c", _PACKAGES_SCRIPT],
                           capture_output=True, text=True, timeout=timeout_s)  # fmt: skip
    except (subprocess.TimeoutExpired, OSError):
        return {}
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("REPRODUCER_PACKAGES ")), "")
    return dict(json.loads(line.split(" ", 1)[1])) if line else {}


def pip_check(image: str, timeout_s: float = 180.0, pull: bool = False) -> tuple[bool, str]:
    """(ok, output) of `python -m pip check` in the image (network none, no repo code). pull:
    fetch a missing image first (the public base image: a BuildKit build does not keep it in
    the local image store); our own images are never pulled."""
    import subprocess

    try:
        r = subprocess.run(["docker", "run", "--rm", "--pull", "missing" if pull else "never",
                            "--network", "none",
                            "--entrypoint", "python", image, "-I", "-m", "pip", "check",
                            "--disable-pip-version-check"],
                           capture_output=True, text=True,
                           timeout=timeout_s + (600 if pull else 0))  # fmt: skip
    except (subprocess.TimeoutExpired, OSError) as e:
        return False, f"pip check could not run: {type(e).__name__}"
    out = (r.stdout + r.stderr).strip()[-4000:]
    if r.returncode not in (0, 1):  # docker itself failed (e.g. 125: no such image), not pip
        return True, f"pip check could not run (exit {r.returncode}): {out[-500:]}"
    return r.returncode == 0, out
