"""Lesson effect (pure): per claim, the Reflexion lessons written and, for each, whether the
NEXT attempt passed the evaluator (a completed run within the pre-registered tolerance).

  lessons       the current lesson (newest stored) per trial of the claim
  next attempt  the first run_result of the claim, after the lesson, that used it:
                - lessons_used evidence (orchestrator, per run plan) lists the lesson for the
                  run's plan, or the run links the lesson (a re-evaluation);
                - a store without lessons_used for the claim (stored before it existed): the
                  link is INFERRED, the first run stored after the lesson's plan-changing
                  lesson_applied whose plan was stored after it too (or that links the lesson)
                A lesson that changed nothing (stopped_no_change / rejected) or whose attempt
                has not run yet has no next attempt (pending).
  totals        lessons, with a next attempt, next attempt passed
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from reproducer.domain.evidence import Evidence, without_system

PLAN_CHANGING = frozenset({"applied", "resolved", "reeval"})


@dataclass(frozen=True)
class LessonEffectRow:
    lesson_id: str
    trial: int
    step: str
    change_kind: str
    applied: str | None  # lesson_applied outcome, None if not applied
    next_run_id: str | None  # run_result evidence id of the next attempt
    passed: bool | None  # None: no next attempt


@dataclass(frozen=True)
class ClaimLessonEffect:
    claim_id: str
    rows: tuple[LessonEffectRow, ...]
    inferred: bool  # the lesson -> attempt link was inferred (no lessons_used for the claim)

    @property
    def lessons(self) -> int:
        return len(self.rows)

    @property
    def tried(self) -> int:
        return sum(1 for r in self.rows if r.passed is not None)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.rows if r.passed)

    @property
    def pending(self) -> int:
        return self.lessons - self.tried

    def line(self) -> str:
        if not self.rows:
            return "0 lessons"
        s = (f"{self.lessons} lesson(s); next attempt passed {self.passed}/{self.tried}"
             + (f" ({self.pending} without a next attempt)" if self.pending else ""))  # fmt: skip
        if self.inferred and self.tried:
            s += "; link inferred from lesson_applied / plan order (store predates lessons_used)"
        return s


@dataclass(frozen=True)
class LessonEffect:
    claims: dict[str, ClaimLessonEffect] = field(default_factory=dict)

    @property
    def lessons(self) -> int:
        return sum(c.lessons for c in self.claims.values())

    @property
    def tried(self) -> int:
        return sum(c.tried for c in self.claims.values())

    @property
    def passed(self) -> int:
        return sum(c.passed for c in self.claims.values())

    def totals_line(self) -> str:
        inferred = sorted(c for c, e in self.claims.items() if e.inferred and e.tried)
        return (f"{self.lessons} lesson(s); next attempt passed {self.passed}/{self.tried}"
                + (f"; inferred link for {', '.join(inferred)}" if inferred else ""))  # fmt: skip


def _finite(v: object) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v) if math.isfinite(v) else None


def _passed(run: Evidence, metric: str, paper: float, tol: Mapping[str, object]) -> bool:
    c = run.content
    metrics = c.get("metrics")
    value = _finite(metrics.get(metric)) if isinstance(metrics, Mapping) else None
    if c.get("exit_code") != 0 or value is None:
        return False
    bound = max(_finite(tol.get("abs")) or 0.0, (_finite(tol.get("rel")) or 0.0) * abs(paper))
    return abs(value - paper) <= bound + 1e-12


def lesson_effect(
    evidence: Mapping[str, Evidence], claim_ids: Sequence[str] | None = None
) -> LessonEffect:
    """Per claim (claim_ids, default: the paper_claim evidence in store order)."""
    records = list(evidence.values())
    pos = {ev.evidence_id: i for i, ev in enumerate(records)}
    claims: dict[str, Mapping[str, object]] = {}
    tols: dict[str, Mapping[str, object]] = {}
    for ev in records:
        if ev.kind == "paper_claim":
            claims.setdefault(str(ev.content.get("claim_id")), without_system(ev.content))
        elif ev.kind == "tolerance":
            tols.setdefault(str(ev.content.get("claim_id")), ev.content)
    ids = list(claim_ids) if claim_ids is not None else list(claims)
    out: dict[str, ClaimLessonEffect] = {}
    for cid in ids:
        claim = claims.get(cid, {})
        metric, paper = str(claim.get("metric")), _finite(claim.get("value"))
        newest: dict[int, Evidence] = {}
        for ev in records:
            if (ev.kind == "lesson" and ev.content.get("claim_id") == cid
                    and isinstance(ev.content.get("trial"), int)):  # fmt: skip
                newest[int(ev.content["trial"])] = ev
        applied: dict[str, Evidence] = {}
        for ev in records:
            if ev.kind == "lesson_applied" and ev.content.get("claim_id") == cid:
                applied.setdefault(str(ev.content.get("lesson_id")), ev)
        used: dict[str, set[str]] = {}  # run_plan id -> lesson ids
        for ev in records:
            if ev.kind == "lessons_used" and ev.content.get("claim_id") == cid:
                plan = str(ev.content.get("run_plan_evidence_id"))
                lids = (str(i) for i in ev.content.get("lesson_ids", ()))
                used.setdefault(plan, set()).update(lids)
        inferred = not used
        runs = [ev for ev in records if ev.kind == "run_result"
                and ev.content.get("claim_id") == cid]  # fmt: skip

        def plan_of(run: Evidence) -> str | None:
            return next((i for i in run.links if i in evidence
                         and evidence[i].kind == "run_plan"), None)  # fmt: skip

        rows: list[LessonEffectRow] = []
        for trial in sorted(newest):
            les_ev = newest[trial]
            lid = les_ev.evidence_id
            les = les_ev.content.get("lesson") or {}
            ch = les.get("proposed_change") or {}
            app = applied.get(lid)
            outcome = str(app.content.get("outcome")) if app is not None else None
            nxt: Evidence | None = None
            for run in runs:
                if pos[run.evidence_id] < pos[lid]:
                    continue
                plan = plan_of(run)
                if lid in run.links:
                    nxt = run
                elif inferred:
                    if (app is not None and outcome in PLAN_CHANGING
                            and pos[run.evidence_id] > pos[app.evidence_id]
                            and plan is not None and pos[plan] > pos[app.evidence_id]):  # fmt: skip
                        nxt = run
                elif plan is not None and lid in used.get(plan, set()):
                    nxt = run
                if nxt is not None:
                    break
            passed = None
            if nxt is not None and paper is not None:
                passed = _passed(nxt, metric, paper, tols.get(cid, {}))
            rows.append(LessonEffectRow(lid, trial, str(les.get("step", "")),
                                        str(ch.get("kind", "none")), outcome,
                                        nxt.evidence_id if nxt is not None else None,
                                        passed))  # fmt: skip
        out[cid] = ClaimLessonEffect(cid, tuple(rows), inferred)
    return LessonEffect(out)
