"""Episodic memory (domain/lesson_memory.py, domain/lesson_effect.py): BM25 ranking with
signature / step boosts, deterministic top-2, and lesson -> next attempt effect."""

from __future__ import annotations

from typing import Any

from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.lesson_effect import lesson_effect
from reproducer.domain.lesson_memory import (
    HintQuery,
    LessonDoc,
    bm25_scores,
    lesson_docs,
    rank_hints,
    run_signature,
    tokens,
)

SIG = "out_of_tolerance:worse"


def _doc(store: str, cid: str, sig: str, text: str, step: str = "eval_protocol",
         trial: int = 1) -> LessonDoc:  # fmt: skip
    return LessonDoc(store, f"paper:{store}", cid, trial, step, sig, text, f"{store}-{cid}-{trial}")


def test_tokens_and_bm25_prefer_rarer_matching_terms() -> None:
    assert tokens("out_of_tolerance:Worse, plateau!") == ["out", "of", "tolerance", "worse",
                                                          "plateau"]  # fmt: skip
    docs = [tokens("plateau at the final epoch"), tokens("missing package install"),
            tokens("final epoch final")]  # fmt: skip
    s = bm25_scores(tokens("plateau final"), docs)
    assert s[0] > s[2] > s[1] == 0.0


def test_rank_signature_boost_threshold_own_claim_and_ties() -> None:
    docs = [
        _doc("a", "x", SIG, "the curve plateaued; the paper reports the best epoch"),
        _doc("b", "y", "not_completed", "pip install torchvision missing package"),
        _doc("cur", "me", SIG, "my own lesson about the plateau"),  # own: never a hint
        _doc("c", "z", SIG, "the curve plateaued; the paper reports the best epoch"),  # tie
        _doc("d", "w", "verified", "plateau curve best epoch paper reports"),  # text only
    ]
    q = HintQuery("cur", "me", SIG, "test_error CIFAR-10 plateau best epoch")
    hits = rank_hints(docs, q)
    assert [h.doc.store for h in hits] == ["a", "c"]  # equal scores: by store name
    assert hits[0].boost == 2.0 and hits[0].score == round(hits[0].bm25 + 2.0, 4)
    all_hits = rank_hints(docs, q, k=10)
    assert "b" not in {h.doc.store for h in all_hits}  # unrelated: no signature, no text match
    assert "cur" not in {h.doc.store for h in all_hits}
    assert "d" in {h.doc.store for h in all_hits}  # a strong text match without the signature
    # the claim's previous step boosts
    stepped = rank_hints([*docs, _doc("e", "v", SIG, "unrelated words entirely", "training")],
                         HintQuery("cur", "me", SIG, "zzz", previous_step="training"))  # fmt: skip
    assert stepped[0].doc.store == "e" and stepped[0].boost == 3.0
    assert rank_hints(docs, q) == hits  # deterministic


def _ev(kind: str, content: dict[str, Any], *, links: tuple[str, ...] = ("z" * 64,),
        loc: str = "x", source: str = "s") -> Evidence:  # fmt: skip
    auth = "llm" if kind == "lesson" else "rule"
    return make_evidence(kind=kind, source=source, locator=loc, content=content,
                         confidence="derived", authority=auth, links=links)  # fmt: skip


def _store(
    *, after: list[float] | None, lesson: bool = True, used: bool = True
) -> dict[str, Evidence]:
    """paper 2.0 ± 0.2 test_error; run 1 at 5.0, a lesson (applied), then runs at `after`."""
    claim = make_evidence(kind="paper_claim", source="arxiv:1", locator="T1",
                          content={"claim_id": "c", "metric": "test_error", "value": 2.0},
                          confidence="observed", authority="paper")  # fmt: skip
    recs: list[Evidence] = [
        claim,
        _ev(
            "tolerance",
            {"claim_id": "c", "metric": "test_error", "value": 2.0, "abs": 0.2},
            links=(claim.evidence_id,),
        ),
    ]
    plan1 = _ev("run_plan", {"claim_id": "c", "command": "a"}, loc="p1")
    run1 = _ev(
        "run_result",
        {"claim_id": "c", "run_id": "r1", "exit_code": 0, "metrics": {"test_error": 5.0}},
        links=(plan1.evidence_id,),
    )
    recs += [plan1, run1]
    if lesson:
        les = _ev(
            "lesson",
            {
                "claim_id": "c",
                "trial": 1,
                "run_evidence_id": run1.evidence_id,
                "lesson": {
                    "step": "config_vs_paper",
                    "text": "noise differs",
                    "proposed_change": {"kind": "arg"},
                },
            },
            loc="l1",
        )
        app = _ev(
            "lesson_applied",
            {"claim_id": "c", "trial": 1, "lesson_id": les.evidence_id, "outcome": "applied"},
            loc="a1",
            links=(les.evidence_id,),
        )
        recs += [les, app]
        for i, v in enumerate(after or (), start=2):
            plan = _ev("run_plan", {"claim_id": "c", "command": f"b{i}"}, loc=f"p{i}")
            recs.append(plan)
            if used:
                recs.append(_ev("lessons_used", {"claim_id": "c", "trial": i,
                                                 "lesson_ids": [les.evidence_id],
                                                 "run_plan_evidence_id": plan.evidence_id},
                                loc=f"u{i}"))  # fmt: skip
            recs.append(_ev("run_result", {"claim_id": "c", "run_id": f"r{i}", "exit_code": 0,
                                           "metrics": {"test_error": v}},
                            links=(plan.evidence_id,)))  # fmt: skip
    return {ev.evidence_id: ev for ev in recs}


def test_lesson_effect_fail_lesson_pass_fail_and_none() -> None:
    ok = lesson_effect(_store(after=[2.1])).claims["c"]
    assert (ok.lessons, ok.passed, ok.tried, ok.inferred) == (1, 1, 1, False)
    assert ok.line() == "1 lesson(s); next attempt passed 1/1"
    bad = lesson_effect(_store(after=[4.0, 2.0])).claims["c"]  # only the NEXT attempt counts
    assert (bad.passed, bad.tried) == (0, 1)
    none = lesson_effect(_store(after=None, lesson=False))
    assert none.claims["c"].lessons == 0 and none.lessons == 0
    assert none.claims["c"].line() == "0 lessons"
    pending = lesson_effect(_store(after=[])).claims["c"]
    assert (pending.lessons, pending.tried, pending.pending) == (1, 0, 1)


def test_lesson_effect_infers_the_link_for_old_stores() -> None:
    e = lesson_effect(_store(after=[2.1], used=False))
    c = e.claims["c"]
    assert (c.passed, c.tried, c.inferred) == (1, 1, True)
    assert "link inferred from lesson_applied / plan order" in c.line()
    assert e.totals_line() == "1 lesson(s); next attempt passed 1/1; inferred link for c"


def test_lesson_docs_compute_the_signature_from_the_run() -> None:
    (doc,) = lesson_docs("st", _store(after=None))
    assert (doc.store, doc.paper, doc.claim_id, doc.trial, doc.step, doc.signature) == (
        "st",
        "arxiv:1",
        "c",
        1,
        "config_vs_paper",
        SIG,
    )
    assert run_signature({"exit_code": 0, "metrics": {"test_error": 2.1}}, "test_error", 2.0,
                         0.2, None) == "verified"  # fmt: skip
    assert run_signature({"exit_code": 1}, "test_error", 2.0, 0.2, None) == "not_completed"
