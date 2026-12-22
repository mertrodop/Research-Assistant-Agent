"""Episodic memory in the graph: lessons_used per run plan (orchestrator), cross-claim /
cross-paper hints for reflect (labelled, frozen in hints_used, never support), lesson_effect
in the ledger, on a read-only copy of a real store."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from test_orchestrator import C10, C100, _fake, _make_store, _mapping
from test_reflect import SPEC, _add_run, _diagnose, _setup

from reproducer.cli import main
from reproducer.domain.contracts import ExperimentResult
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.ledger import make_run_evidence
from reproducer.domain.lesson_effect import lesson_effect
from reproducer.domain.lesson_memory import HINT_LABEL, HintQuery, rank_hints
from reproducer.graph.nodes.apply_lesson import apply_change, metric_protocol_support
from reproducer.graph.nodes.orchestrator import run_orchestrator
from reproducer.graph.nodes.reflect import hints_for, reflect_claim, stored_hints
from reproducer.providers.lesson_index import (
    LESSONS_ROOT_ENV,
    lessons_root,
    load_lesson_docs,
)
from reproducer.providers.llm import FakeLLM
from reproducer.providers.store import RunStore

ROOT = Path(__file__).resolve().parents[2]
SIG = "out_of_tolerance:worse"


def _kinds(store: RunStore, kind: str) -> list[Evidence]:
    return [ev for ev in store.load_evidence().values() if ev.kind == kind]


# --- 1. lessons_used ---------------------------------------------------------------------------


def test_lessons_used_trial_1_empty_trial_2_holds_the_claims_lesson(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    out = run_orchestrator(store, _fake(_mapping()))
    assert out.ok, out.errors
    first = {ev.content["claim_id"]: ev for ev in _kinds(store, "lessons_used")}
    assert {c: (e.content["trial"], e.content["lesson_ids"]) for c, e in first.items()} == {
        C10: (1, []),
        C100: (1, []),
    }
    plan10 = next(p for p in out.plans if p.claim.claim_id == C10)
    assert first[C10].content["run_plan_evidence_id"] == plan10.evidence.evidence_id

    # trial 1 ran; a lesson of C10 was applied (an assumption it resolved)
    res = ExperimentResult(claim_id=C10, run_id="r1", exit_code=0, metrics={"test_error": 9.0},
                           log_ref="runs/r1/run.log", config_digest="d" * 64, duration=1.0,
                           gpu_hours=0.0)  # fmt: skip
    run = make_run_evidence(res, spec_faithful=False, assumption_evidence_ids=(), source="s",
                            links=(plan10.evidence.evidence_id,))  # fmt: skip
    les = make_evidence(
        kind="lesson",
        source="s",
        locator=f"lesson:{C10}:trial1",
        content={
            "claim_id": C10,
            "trial": 1,
            "run_evidence_id": run.evidence_id,
            "lesson": {"step": "config_vs_paper", "text": "t"},
        },
        confidence="derived",
        authority="llm",
        links=(run.evidence_id,),
    )
    app = make_evidence(
        kind="lesson_applied",
        source="s",
        locator=f"lesson_applied:{C10}:1",
        content={
            "claim_id": C10,
            "trial": 1,
            "lesson_id": les.evidence_id,
            "kind": "assumption",
            "outcome": "resolved",
        },
        confidence="derived",
        authority="rule",
        links=(les.evidence_id,),
    )
    for ev in (run, les, app):
        store.append_evidence(ev)
    run_orchestrator(store, _fake(_mapping()))
    used = [ev.content for ev in _kinds(store, "lessons_used") if ev.content["claim_id"] == C10]
    assert used[-1]["trial"] == 2 and used[-1]["lesson_ids"] == [les.evidence_id]
    # another claim's lesson never enters C100's plan
    assert all(not ev.content["lesson_ids"] for ev in _kinds(store, "lessons_used")
               if ev.content["claim_id"] == C100)  # fmt: skip


# --- 3. hints ----------------------------------------------------------------------------------


def _other_store(root: Path, name: str, cid: str, sig: str, text: str, step: str,
                 paper: str) -> str:  # fmt: skip
    store = RunStore(root / name)
    claim = make_evidence(kind="paper_claim", source=paper, locator="T1",
                          content={"claim_id": cid, "metric": "test_error", "value": 1.0},
                          confidence="observed", authority="paper")  # fmt: skip
    les = make_evidence(
        kind="lesson",
        source="s",
        locator=f"lesson:{cid}:trial1",
        content={
            "claim_id": cid,
            "trial": 1,
            "run_evidence_id": "r" * 64,
            "failure_signature": sig,
            "lesson": {"step": step, "text": text},
        },
        confidence="derived",
        authority="llm",
        links=("r" * 64,),
    )
    store.append_evidence(claim)
    store.append_evidence(les)
    return les.evidence_id


@pytest.fixture
def world(tmp_path: Path) -> dict[str, Any]:
    """runs/cur (the reflecting store, out_of_tolerance), runs/other_paper (a matching lesson),
    runs/unrelated (another failure, other words), runs/_archive_old (a matching lesson)."""
    root = tmp_path / "runs"
    out = root / "cur"
    store = RunStore(out)
    plan_id = _setup(store)
    _add_run(out, store, plan_id, 1, 0.95)
    match = _other_store(
        root,
        "other_paper",
        "c100_x",
        SIG,
        "Final error above the paper after the curve plateaued; the paper "
        "may report the best epoch.",
        "eval_protocol",
        "arxiv:2222.0001",
    )
    unrel = _other_store(root, "unrelated", "u1", "not_completed",
                         "pip could not install torchvision; pin the package version.",
                         "env_versions", "arxiv:3333.0001")  # fmt: skip
    archived = _other_store(root, "_archive_old", "a1", SIG,
                            "Final error above the paper after the curve plateaued.",
                            "eval_protocol", "arxiv:4444.0001")  # fmt: skip
    return {
        "root": root,
        "out": out,
        "store": store,
        "match": match,
        "unrel": unrel,
        "archived": archived,
    }


def test_matching_cross_paper_lesson_is_a_labelled_hint_and_recorded(world: dict[str, Any]) -> None:
    store, out, root = world["store"], world["out"], world["root"]
    d, breaker = _diagnose(out, store)
    llm = FakeLLM(
        [
            json.dumps(
                {
                    "claim_id": "c10",
                    "trial": 1,
                    "step": "eval_protocol",
                    "evidence_ids": ["RUN", "X1"],
                    "text": "Final error 1 point above the paper.",
                    "proposed_change": None,
                }
            )
        ]
    )
    r = reflect_claim(store, d, breaker, llm=llm, argparse_spec=SPEC, lessons_root=root)
    assert r.status == "lesson" and r.stored
    (rec,) = _kinds(store, "hints_used")
    assert (rec.content["claim_id"], rec.content["trial"], rec.content["signature"]) == (
        "c10",
        1,
        SIG,
    )
    ids = [h["lesson_id"] for h in rec.content["hints"]]
    assert ids == [world["match"]]  # the unrelated and the archived lesson are not hints
    h = rec.content["hints"][0]
    assert h["paper"] == "arxiv:2222.0001" and h["claim_id"] == "c100_x" and h["score"] > 0
    _, prompt = llm.prompts[0]
    assert f"[X1] {HINT_LABEL}: paper arxiv:2222.0001, claim c100_x, trial 1" in prompt
    assert "Never cite [X*] as support" in prompt
    assert rec.evidence_id in r.evidence.links  # type: ignore[union-attr]  # cited as context
    assert r.evidence.content["failure_signature"] == SIG  # type: ignore[union-attr]
    # frozen: the same trial gets the same record (reused lesson, nothing new written)
    before = (out / "evidence.jsonl").read_text()
    again = reflect_claim(store, d, breaker, llm=FakeLLM([]), argparse_spec=SPEC,
                          lessons_root=root)  # fmt: skip
    assert again.reused and (out / "evidence.jsonl").read_text() == before


def test_no_lessons_root_no_hints_and_old_trials_keep_none(world: dict[str, Any]) -> None:
    store, out, root = world["store"], world["out"], world["root"]
    d, _ = _diagnose(out, store)
    ev = store.load_evidence()
    assert hints_for(store, d, ev, None) is None
    les = make_evidence(kind="lesson", source="s", locator="lesson:c10:trial1",
                        content={"claim_id": "c10", "trial": 1, "lesson": {"step": "training"}},
                        confidence="derived", authority="llm", links=("r" * 64,))  # fmt: skip
    store.append_evidence(les)  # reflected on before hints existed
    assert hints_for(store, d, store.load_evidence(), root) is None
    assert stored_hints(store.load_evidence(), "c10", 1) is None


def test_same_stores_give_the_same_top_2_and_archives_are_skipped(world: dict[str, Any]) -> None:
    root = world["root"]
    for i in range(3):  # more matching lessons than k
        _other_store(root, f"p{i}", f"c{i}", SIG, f"curve plateaued final error epoch {i}",
                     "eval_protocol", f"arxiv:{i}")  # fmt: skip
    q = HintQuery("cur", "c10", SIG, "test_error CIFAR-10 plateau final error")
    first = rank_hints(load_lesson_docs(root), q)
    second = rank_hints(load_lesson_docs(root), q)
    assert len(first) == 2 and first == second
    assert all(not h.doc.store.startswith("_archive_") for h in rank_hints(
        load_lesson_docs(root), q, k=50))  # fmt: skip
    assert lessons_root(world["out"], {}) == root.resolve()
    assert lessons_root(world["out"], {LESSONS_ROOT_ENV: "/x"}) == Path("/x")
    assert lessons_root(Path("/tmp/elsewhere/s"), {}) is None


def test_hint_cited_as_support_is_rejected_by_the_gate(world: dict[str, Any]) -> None:
    store, out, root = world["store"], world["out"], world["root"]
    d, breaker = _diagnose(out, store)
    bad = json.dumps(
        {
            "claim_id": "c10",
            "trial": 1,
            "step": "eval_protocol",
            "evidence_ids": ["RUN"],
            "text": "Report the best epoch like the other paper.",
            "proposed_change": {
                "kind": "eval_protocol",
                "target": "metric_source.which",
                "new_value": "best",
                "rationale": "the hint says best epoch",
                "support": {"evidence_id": "X1", "quote": "the paper may report the best epoch"},
            },
        }
    )
    r = reflect_claim(store, d, breaker, llm=FakeLLM([bad] * 3), argparse_spec=SPEC,
                      lessons_root=root)  # fmt: skip
    assert r.status == "failed" and not _kinds(store, "lesson")
    assert r.errors and all("proposed_change.support" in e and "'X1'" in e for e in r.errors)


def test_hint_as_metric_protocol_support_goes_to_the_human_only_gate(
    world: dict[str, Any],
) -> None:
    store, out, root = world["store"], world["out"], world["root"]
    d, _ = _diagnose(out, store)
    hints = hints_for(store, d, store.load_evidence(), root)
    assert hints is not None
    store.append_evidence(hints)
    ch = {
        "kind": "eval_protocol",
        "target": "metric_source.which",
        "new_value": "best",
        "rationale": "r",
        "support": {
            "evidence_id": hints.evidence_id,
            "quote": "the paper may report the best epoch",
        },
    }
    les = make_evidence(kind="lesson", source="s", locator="lesson:c10:trial1",
                        content={"claim_id": "c10", "trial": 1, "input_digest": "i" * 64,
                                 "run_evidence_id": d.runs[-1].run.evidence_id,
                                 "lesson": {"claim_id": "c10", "trial": 1,
                                            "step": "eval_protocol", "text": "t",
                                            "evidence_ids": [d.runs[-1].run.evidence_id],
                                            "proposed_change": ch}},
                        confidence="derived", authority="llm",
                        links=(d.runs[-1].run.evidence_id, hints.evidence_id))  # fmt: skip
    store.append_evidence(les)
    sup, why = metric_protocol_support(ch, store.load_evidence())
    assert sup is None and HINT_LABEL in why
    res = apply_change(out, store, les, input_digest="i" * 64)  # no approver: fail-closed
    rec = res.record
    assert res.action == "stop" and rec is not None and rec.content["outcome"] == "rejected"
    mp = rec.content["metric_protocol"]
    assert mp["authorized_by"] == "rejected" and mp["quote_verified"] is False
    assert HINT_LABEL in rec.content["detail"]


# --- 2. lesson_effect on a real store (read-only copy) ---------------------------------------


def test_toy_reflexion2_copy_reports_toyA_lesson_passed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = ROOT / "runs" / "toy_reflexion2"
    if not (src / "evidence.jsonl").is_file():
        pytest.skip("runs/toy_reflexion2 is not present")
    dst = tmp_path / "toy_reflexion2"
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("repo", "data", "env", "runs",
                                                            "smoke", "vault_out"))  # fmt: skip
    e = lesson_effect(RunStore(dst, create=False).load_evidence())
    a = e.claims["toyA_err"]
    assert (a.lessons, a.tried, a.passed, a.inferred) == (1, 1, 1, True)
    assert main(["ledger", "--out", str(dst)]) == 0
    text = capsys.readouterr().out
    assert (
        "lessons:      1 lesson(s); next attempt passed 1/1; link inferred from "
        "lesson_applied / plan order (store predates lessons_used)"
    ) in text
