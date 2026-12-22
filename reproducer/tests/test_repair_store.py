"""`reproducer repair-store`: a torn (newline-less) final store line is reported by --check,
moved aside to <file>.torn-<timestamp> (never deleted) by a repair that writes store_repaired,
and appends work again afterwards."""

from __future__ import annotations

from pathlib import Path

import pytest

from reproducer import cli
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.providers.store import RunStore, run_lock, torn_tail

TORN = b'{"evidence_id": "abc", "kind": "run_res'


def _ev(i: int) -> Evidence:
    return make_evidence(kind="human_input", source="test", locator=f"x{i}",
                         content={"value": i}, confidence="observed",
                         authority="human")  # fmt: skip


def _torn_store(tmp_path: Path) -> tuple[Path, bytes]:
    out = tmp_path / "out"
    store = RunStore(out)
    store.append_evidence(_ev(1))
    good = store.evidence_path.read_bytes()
    with open(store.evidence_path, "ab") as f:  # a write cut off mid-line
        f.write(TORN)
    return out, good


def test_torn_tail_blocks_appends_and_reads(tmp_path: Path) -> None:
    out, _ = _torn_store(tmp_path)
    with pytest.raises(ValueError):
        RunStore(out)  # the torn line does not parse


def test_check_reports_the_torn_tail_and_changes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, good = _torn_store(tmp_path)
    before = (out / "evidence.jsonl").read_bytes()
    assert cli.main(["repair-store", "--out", str(out), "--check"]) == 1
    text = capsys.readouterr().out
    assert f"torn:           evidence.jsonl: {len(TORN)} bytes after the last newline" in text
    assert f"(offset {len(good)})" in text
    assert (out / "evidence.jsonl").read_bytes() == before
    assert not list(out.glob("*.torn-*"))


def test_repair_moves_the_tail_writes_store_repaired_and_appends_work(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, good = _torn_store(tmp_path)
    assert cli.main(["repair-store", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    [moved] = list(out.glob("evidence.jsonl.torn-*"))
    assert moved.read_bytes() == TORN  # kept, not deleted
    assert f"evidence.jsonl torn tail -> {moved.name}" in text
    store = RunStore(out)
    [rep] = [ev for ev in store.load_evidence().values() if ev.kind == "store_repaired"]
    c = rep.content
    assert (c["file"], c["torn_path"], c["torn_bytes"], c["offset"]) == (
        "evidence.jsonl", moved.name, len(TORN), len(good))  # fmt: skip
    assert (out / "evidence.jsonl").read_bytes().startswith(good)
    assert store.append_evidence(_ev(2)) is True  # appends work again
    assert len(RunStore(out).load_evidence()) == 3
    assert torn_tail(out / "evidence.jsonl") is None
    assert cli.main(["repair-store", "--out", str(out), "--check"]) == 0
    assert "ok:" in capsys.readouterr().out


def test_repair_also_covers_the_events_and_call_files(tmp_path: Path) -> None:
    out = tmp_path / "out"
    RunStore(out).append_evidence(_ev(1))
    with open(out / "unknown_events.jsonl", "ab") as f:
        f.write(b'{"kind": "Opened"')
    assert cli.main(["repair-store", "--out", str(out)]) == 0
    assert [p.name.split(".torn-")[0] for p in out.glob("*.torn-*")] == ["unknown_events.jsonl"]
    assert (out / "unknown_events.jsonl").read_bytes() == b""
    [rep] = [ev for ev in RunStore(out).load_evidence().values() if ev.kind == "store_repaired"]
    assert rep.content["file"] == "unknown_events.jsonl"


def test_repair_is_refused_while_a_run_holds_the_store(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, _ = _torn_store(tmp_path)
    with run_lock(out):
        assert cli.main(["repair-store", "--out", str(out)]) == 3
    assert "another `run` is in progress" in capsys.readouterr().err
    assert not list(out.glob("*.torn-*"))


def test_not_a_store(tmp_path: Path) -> None:
    assert cli.main(["repair-store", "--out", str(tmp_path / "none"), "--check"]) == 2


CORRUPT = b'{"evidence_id": "abc", "kind": run_result}\n'  # complete line, not JSON


def test_corrupt_complete_last_line_is_reported_and_moved_aside(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    store = RunStore(out)
    store.append_evidence(_ev(1))
    good = store.evidence_path.read_bytes()
    with open(store.evidence_path, "ab") as f:
        f.write(CORRUPT)
    assert torn_tail(out / "evidence.jsonl") is None  # newline-terminated: not torn
    assert cli.main(["repair-store", "--out", str(out), "--check"]) == 1
    text = capsys.readouterr().out
    assert "corrupt_json:   evidence.jsonl: " in text and "not JSON" in text
    assert (out / "evidence.jsonl").read_bytes() == good + CORRUPT  # --check changes nothing

    assert cli.main(["repair-store", "--out", str(out)]) == 0
    [moved] = list(out.glob("evidence.jsonl.torn-*"))
    assert moved.read_bytes() == CORRUPT
    store = RunStore(out)
    [rep] = [ev for ev in store.load_evidence().values() if ev.kind == "store_repaired"]
    assert (rep.content["reason"], rep.content["offset"]) == ("corrupt_json", len(good))
    assert store.append_evidence(_ev(2)) is True
    assert len(RunStore(out).load_evidence()) == 3
    assert cli.main(["repair-store", "--out", str(out), "--check"]) == 0


def test_valid_store_with_trailing_blank_line_is_ok(tmp_path: Path) -> None:
    out = tmp_path / "out"
    RunStore(out).append_evidence(_ev(1))
    with open(out / "evidence.jsonl", "ab") as f:
        f.write(b"\n")
    assert cli.main(["repair-store", "--out", str(out), "--check"]) == 0
