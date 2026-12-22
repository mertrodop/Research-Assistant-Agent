"""Tests for reproducer.providers.run_log: redraw collapse, head + rolling tail on disk,
heartbeat. A local subprocess stands in for the container (no Docker)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from reproducer.domain.run_plan import parse_metric_line
from reproducer.graph.nodes.execute import MetricSpec, read_metric
from reproducer.providers.docker_runner import _start
from reproducer.providers.run_log import (
    CrCollapse,
    RunLog,
    heartbeat_path,
    last_output_time,
    log_caps_from_env,
    read_heartbeat,
    read_log,
    tail_chunks,
)

KIB = 1024
PATTERN = parse_metric_line("tqdm.write('test_acc: %.3f' % (test_acc))").pattern
MS = MetricSpec(claim_metric="test_error", pattern=PATTERN, which="last",
                conversion="accuracy_fraction_to_error_percent", raw_name="test_acc")  # fmt: skip

# ~30 MiB of output: per epoch 50 progress-bar redraws ("\r", ~100 bytes each), then the final
# bar state, an epoch header and a metric line; the very last metric is 0.777
FAKE_CONTAINER = r"""
import sys
w = sys.stdout.buffer.write
bar = b"#" * 88
total, epoch = 0, 0
while total < 30 * 1024 * 1024:
    for i in range(50):
        chunk = b"\r %2d/50 [" % i + bar + b"]"
        w(chunk)
        total += len(chunk)
    line = b"\r 50/50 [" + bar + b"]\nEpoch: %d\ntest_acc: 0.5%02d\n" % (epoch, epoch % 100)
    w(line)
    total += len(line)
    epoch += 1
w(b"Epoch: %d\ntest_acc: 0.777\n" % epoch)
sys.stdout.flush()
"""


# --- CrCollapse ------------------------------------------------------------------------------


def test_collapse_keeps_the_final_state_of_redrawn_lines() -> None:
    c = CrCollapse()
    out = c(b"\r 1/3\r 2/3\r 3/3\nEpoch 1\n") + c(b"loss 0.5\r\n")
    assert out == b" 3/3\nEpoch 1\nloss 0.5\n"  # "\r\n" is a line end
    assert c.collapsed == len(b"\r 1/3\r 2/3\r")


def test_collapse_across_chunk_boundaries_and_flush() -> None:
    c = CrCollapse()
    out = c(b"\r 1/3") + c(b"\r") + c(b" 2/3\r") + c(b"\n") + c(b"\r 9/9")
    assert out == b" 2/3\n"
    assert c.flush() == b" 9/9"  # the partial line's final state at close
    assert c.flush() == b""


def test_collapse_writes_a_long_partial_line_as_is() -> None:
    c = CrCollapse(max_pending=10)
    assert c(b"x" * 25) == b"x" * 25  # no line end, no "\r": not held back forever
    assert c(b"\n") == b"\n"


# --- RunLog ----------------------------------------------------------------------------------


def test_small_output_is_one_file_with_a_closed_heartbeat(tmp_path: Path) -> None:
    path = tmp_path / "run.log"
    with RunLog(path, 1000, 1000, clock=lambda: 42.0) as log:
        log.write(b"hello\n")
    assert path.read_text() == "hello\n" and read_log(path) == "hello\n"
    hb = read_heartbeat(path)
    assert hb is not None and hb["closed"] is True and hb["last_output_at"] == 42.0
    assert not tail_chunks(path)


def test_30mib_redraw_output_keeps_head_and_tail_and_the_final_metric(tmp_path: Path) -> None:
    path = tmp_path / "run.log"
    head, tail = 128 * KIB, 128 * KIB
    log = RunLog(path, head, tail, collapse=True)
    proc, reader = _start([sys.executable, "-c", FAKE_CONTAINER], log)
    assert proc.wait(timeout=120) == 0
    reader.join(timeout=30)

    # a kill now (no close): the head and the rolling tail are on disk
    assert path.stat().st_size == head
    chunks = tail_chunks(path)
    assert 1 <= len(chunks) <= 2 and chunks[0][0] > 1  # older chunks rotated away
    assert sum(q.stat().st_size for _, q in chunks) <= tail + 4 * KIB
    live = read_log(path)
    assert live.rstrip().endswith("test_acc: 0.777")
    assert "omitted ...]" in live  # the marker where chunks were rotated away
    reading = read_metric(live, MS, exit_code=0, timed_out=False)
    assert reading.raw == pytest.approx(0.777) and reading.value == pytest.approx(22.3)
    assert log.redraw_bytes > 25 * 1024 * 1024  # 30 MiB in, mostly redraws
    assert log.dropped_bytes > 0
    assert last_output_time(path)[1] == "heartbeat"

    log.close()  # folded into one file: head + marker + tail
    assert not tail_chunks(path)
    text = path.read_text()
    assert text.startswith(" 50/50 [") and text.rstrip().endswith("test_acc: 0.777")
    assert f"[... {log.dropped_bytes} bytes omitted ...]" in text
    assert "\r" not in text
    assert read_log(path) == text
    assert read_metric(text, MS, exit_code=0, timed_out=False).value == pytest.approx(22.3)
    hb = json.loads(heartbeat_path(path).read_text())
    assert hb["closed"] is True and hb["dropped_bytes"] == log.dropped_bytes
    assert hb["bytes_in"] > 30 * 1024 * 1024


def test_heartbeat_records_redraw_output_without_file_growth(tmp_path: Path) -> None:
    path = tmp_path / "run.log"
    t = [100.0]
    log = RunLog(path, 1000, 1000, collapse=True, clock=lambda: t[0], heartbeat_every_s=0)
    log.write(b"Epoch 1\n")
    size = path.stat().st_size
    t[0] = 160.0
    log.write(b"\r 1/9")  # a redraw: nothing reaches the file yet, the heartbeat moves
    assert path.stat().st_size == size
    assert log.last_output_at == 160.0 and read_heartbeat(path)["last_output_at"] == 160.0
    assert last_output_time(path) == (160.0, "heartbeat")
    log.close()


def test_a_fresh_log_drops_stale_tail_chunks(tmp_path: Path) -> None:
    path = tmp_path / "run.log"
    with RunLog(path, 4, 8) as log:
        log.write(b"0123456789abcdef\n")
    stale = path.with_name("run.log.tail-000007")
    stale.write_text("old")
    with RunLog(path, 100, 100) as log:
        log.write(b"new\n")
    assert read_log(path) == "new\n" and not stale.exists()


def test_last_output_time_falls_back_to_the_log_mtime(tmp_path: Path) -> None:
    path = tmp_path / "run.log"
    path.write_text("Epoch 1\n")  # an older log: no heartbeat
    t, how = last_output_time(path)
    assert how == "log_mtime" and t == pytest.approx(path.stat().st_mtime)
    assert last_output_time(tmp_path / "missing.log") == (None, "none")


def test_log_caps_from_env() -> None:
    assert log_caps_from_env({}) == (10 * 1024 * 1024, 10 * 1024 * 1024)
    assert log_caps_from_env({"REPRODUCER_LOG_HEAD_MB": "2", "REPRODUCER_LOG_TAIL_MB": "0.5"}) == (
        2 * 1024 * 1024, 512 * 1024)  # fmt: skip
    with pytest.raises(ValueError, match="REPRODUCER_LOG_TAIL_MB"):
        log_caps_from_env({"REPRODUCER_LOG_TAIL_MB": "0"})
