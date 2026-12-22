"""`answer --retract <evidence_id> --note`: appends answer_retracted (the store only grows);
fold_unknowns ignores the retracted answer, so the Unknown reopens; a run planned from it is
no longer spec-faithful in the ledger."""

from __future__ import annotations

from pathlib import Path

import pytest

from reproducer import cli
from reproducer.domain.contracts import ExperimentResult, ReproSpec
from reproducer.domain.evidence import make_evidence
from reproducer.domain.ledger import Tolerance, ToleranceConfig, compute_ledger, make_run_evidence
from reproducer.domain.unknowns import fold_unknowns, spec_to_evidence
from reproducer.providers.store import RunStore

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "repro_spec_example.json"
UID = "unk:weight_decay"


def _store(tmp_path: Path) -> tuple[Path, ReproSpec]:
    spec = ReproSpec.model_validate_json(FIXTURE.read_text())
    records, opened = spec_to_evidence(spec, "paper:x")
    store = RunStore(tmp_path / "out")
    for ev in records:
        store.append_evidence(ev)
    for e in opened:
        store.append_event(e)
    return tmp_path / "out", spec


def _human_id(out: Path) -> str:
    [ev] = [e for e in RunStore(out).load_evidence().values() if e.kind == "human_input"]
    return ev.evidence_id


def _state(out: Path):  # type: ignore[no-untyped-def]
    store = RunStore(out)
    return fold_unknowns(store.load_events(), store.load_evidence())[UID]


def test_retract_reopens_the_unknown_and_only_appends(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, _ = _store(tmp_path)
    assert cli.main(["answer", "--out", str(out), "weight_decay", "5e-4",
                     "--note", "author email"]) == 0  # fmt: skip
    assert (_state(out).status, _state(out).value) == ("resolved", "5e-4")
    hid = _human_id(out)
    before = {p: (out / p).read_bytes() for p in ("evidence.jsonl", "unknown_events.jsonl")}

    capsys.readouterr()
    assert cli.main(["answer", "--out", str(out), "--retract", hid[:10],
                     "--note", "the author corrected it"]) == 0  # fmt: skip
    text = capsys.readouterr().out
    assert f"retracted:      human_input {hid[:12]}" in text and "open again" in text
    st = _state(out)
    assert (st.status, st.value, st.resolved_by) == ("open", None, None)
    # the store only grew: earlier bytes untouched, one record appended, no event rewritten
    after = {p: (out / p).read_bytes() for p in before}
    assert after["evidence.jsonl"].startswith(before["evidence.jsonl"])
    assert after["evidence.jsonl"] != before["evidence.jsonl"]
    assert after["unknown_events.jsonl"] == before["unknown_events.jsonl"]
    [r] = [e for e in RunStore(out).load_evidence().values() if e.kind == "answer_retracted"]
    assert r.content["retracts"] == hid and r.authority == "human" and r.links == (hid,)
    assert r.content["unknown_id"] == UID and r.content["value"] == "5e-4"

    # a second retraction is refused; a new answer (another note) resolves it again
    assert cli.main(["answer", "--out", str(out), "--retract", hid,
                     "--note", "again"]) == 1  # fmt: skip
    assert cli.main(["answer", "--out", str(out), "weight_decay", "5e-4",
                     "--note", "author email"]) == 1  # the retracted answer itself  # fmt: skip
    assert cli.main(["answer", "--out", str(out), "weight_decay", "1e-4",
                     "--note", "corrected by the author"]) == 0  # fmt: skip
    assert (_state(out).status, _state(out).value) == ("resolved", "1e-4")


def test_retract_rejects_what_is_not_a_human_answer(tmp_path: Path) -> None:
    out, _ = _store(tmp_path)
    claim_id = next(e.evidence_id for e in RunStore(out).load_evidence().values()
                    if e.kind == "paper_claim")  # fmt: skip
    assert cli.main(["answer", "--out", str(out), "--retract", claim_id, "--note", "x"]) == 1
    assert cli.main(["answer", "--out", str(out), "--retract", "abc", "--note", "x"]) == 1
    assert cli.main(["answer", "--out", str(out), "weight_decay", "--retract", claim_id,
                     "--note", "x"]) == 1  # fmt: skip


def test_ledger_ignores_the_retracted_answer(tmp_path: Path) -> None:
    out, spec = _store(tmp_path)
    assert cli.main(["answer", "--out", str(out), "weight_decay", "5e-4",
                     "--note", "author email"]) == 0  # fmt: skip
    hid = _human_id(out)
    store = RunStore(out)
    plan = make_evidence(kind="run_plan", source="repo:x", locator="run_plan:c1",
                         content={"claim_id": "c1", "plan": {"args": [
                             {"flag": "--wd", "value": "5e-4", "source": "human",
                              "evidence_id": hid}]}},
                         confidence="derived", authority="rule", links=(hid,))  # fmt: skip
    store.append_evidence(plan)
    r = ExperimentResult(
        claim_id="c1",
        run_id="r1",
        exit_code=0,
        metrics={"top1_accuracy": 95.3},
        log_ref="l",
        config_digest="d",
        duration=1.0,
        gpu_hours=0.1,
    )
    run = make_run_evidence(
        r,
        spec_faithful=True,
        assumption_evidence_ids=(),
        source="repo:x",
        links=(plan.evidence_id,),
    )
    store.append_evidence(run)
    tol = ToleranceConfig(default=Tolerance(abs=0.5))

    def entry():  # type: ignore[no-untyped-def]
        s = RunStore(out)
        ev = s.load_evidence()
        return compute_ledger(spec.claims, ev, fold_unknowns(s.load_events(), ev), tol)["c1"]

    assert (entry().status, entry().fidelity) == ("verified", "spec_faithful")
    assert UID not in entry().open_unknowns
    assert cli.main(["answer", "--out", str(out), "--retract", hid, "--note", "wrong"]) == 0
    e = entry()
    assert (e.status, e.fidelity) == ("verified", "inferred")  # no longer backed by the answer
    assert UID in e.open_unknowns
