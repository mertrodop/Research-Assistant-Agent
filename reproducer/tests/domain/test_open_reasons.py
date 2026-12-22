"""Open reasons for open claims with runs, computed by code (domain/evaluate.py open_reason):
insufficient_evidence > evidence_against > inconclusive > budget_exhausted. Also: a plain
pre-flight cap skip is not_planned: budget_exhausted (ledger)."""

from __future__ import annotations

import pytest
from conftest import C100
from test_evaluate import _env_plan, _run, _run_plan, _states, _store, _with_tolerances

from reproducer.domain.contracts import ResultClaim
from reproducer.domain.evaluate import ClaimEvaluation, evaluate_claims, open_reason
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.ledger import Tolerance

TOL = Tolerance(abs=0.5)


def _reason(values: list[tuple[float, bool]], *, unknowns: tuple[str, ...] = (),
            budget: bool = False, required: int = 1) -> str | None:  # fmt: skip
    r = open_reason(paper=10.0, tol=TOL, values=values, has_runs=True,
                    runs_required=required, blocking_unknowns=unknowns,
                    budget_stopped=budget, gpu_hours=1.0)  # fmt: skip
    return None if r is None else r.kind


# --- the rules and their precedence (pure) ---------------------------------------------------


def test_each_rule_alone() -> None:
    assert _reason([(12.0, False)], unknowns=("unk:seed",)) == "insufficient_evidence"
    assert _reason([(12.0, True), (11.0, True)]) == "evidence_against"
    assert _reason([(12.0, False), (8.0, False)]) == "inconclusive"  # both sides
    assert _reason([(11.0, False), (13.0, False)]) is None  # spread 2 == gap 2: not larger
    assert _reason([(11.0, False)], budget=True) == "budget_exhausted"
    assert _reason([(11.0, False)]) is None  # one inferred run off: no rule applies
    assert open_reason(paper=10.0, tol=TOL, values=[], has_runs=False, runs_required=1,
                       blocking_unknowns=("unk:x",), budget_stopped=True,
                       gpu_hours=0.0) is None  # fmt: skip


def test_spread_larger_than_the_gap_is_inconclusive() -> None:
    # mean 11.0, gap 1.0; spread 0.4 -> not inconclusive; spread 3.0 -> inconclusive
    assert _reason([(10.8, False), (11.2, False)]) is None
    assert _reason([(10.6, False), (13.6, False)]) == "inconclusive"


def test_precedence() -> None:
    both_sides = [(12.0, False), (8.0, False)]
    assert _reason(both_sides, unknowns=("unk:seed",), budget=True) == "insufficient_evidence"
    # a faithful run excludes insufficient_evidence; faithful all above -> evidence_against
    against = [(12.0, True), (12.5, True), (8.0, False)]
    assert _reason(against, unknowns=("unk:seed",), budget=True) == "evidence_against"
    assert _reason(both_sides, budget=True) == "inconclusive"


def test_detail_fields() -> None:
    r = open_reason(paper=10.0, tol=TOL, values=[(12.0, True), (11.0, True)], has_runs=True,
                    runs_required=3, blocking_unknowns=(), budget_stopped=False,
                    gpu_hours=2.5)  # fmt: skip
    assert r is not None
    assert (r.runs_done, r.runs_required, r.best, r.mean) == (2, 3, 11.0, 11.5)
    assert r.gap == pytest.approx(1.5) and r.gpu_hours == 2.5
    assert "fewer runs than the paper (2 of 3" in r.text and "above the tolerance band" in r.text


# --- wired into evaluate_claims ----------------------------------------------------------------


@pytest.fixture
def base(cutout_evidence: dict[str, Evidence],
         cutout_claims: dict[str, ResultClaim]) -> dict[str, Evidence]:  # fmt: skip
    return _with_tolerances(cutout_evidence, cutout_claims)


def _eval(cutout_claims: dict[str, ResultClaim], store: dict[str, Evidence], open_: bool,
          plan_id: str) -> ClaimEvaluation:  # fmt: skip
    claim = cutout_claims[C100]
    return evaluate_claims((claim,), store, _states(plan_id, open_=open_))[C100]


def _skip_cap(reason: str) -> Evidence:
    return make_evidence(kind="preflight", source="repo:x", locator=f"preflight:{C100}",
                         content={"claim_id": C100, "run_digest": "E" * 64,
                                  "decision": "skip_cap", "reason": reason},
                         confidence="observed", authority="execution")  # fmt: skip


def test_insufficient_evidence_lists_the_blocking_unknowns(
    base: dict[str, Evidence], cutout_claims: dict[str, ResultClaim]
) -> None:
    plan = _run_plan(C100)
    off = cutout_claims[C100].value + 3.0
    e = _eval(cutout_claims, _store(_env_plan(), plan, _run(C100, off, links=(plan.evidence_id,)),
                                    base=base), True, plan.evidence_id)  # fmt: skip
    assert e.status == "open" and e.open_reason is not None
    assert e.open_reason.kind == "insufficient_evidence"
    assert "unk:seed" in e.open_reason.blocking_unknowns


def test_evidence_against_with_faithful_runs(
    base: dict[str, Evidence], cutout_claims: dict[str, ResultClaim]
) -> None:
    plan = _run_plan(C100)
    off = cutout_claims[C100].value + 3.0
    run = _run(C100, off, faithful=True, links=(plan.evidence_id,))
    e = _eval(cutout_claims, _store(_env_plan(), plan, run, base=base), False, plan.evidence_id)
    assert (e.status, e.open_reason and e.open_reason.kind) == ("open", "evidence_against")
    assert e.open_reason is not None and e.open_reason.gap == pytest.approx(3.0)


def test_inconclusive_runs_on_both_sides(
    base: dict[str, Evidence], cutout_claims: dict[str, ResultClaim]
) -> None:
    plan = _run_plan(C100)
    v = cutout_claims[C100].value
    runs = [_run(C100, v + 3.0, run_id="r1", links=(plan.evidence_id,)),
            _run(C100, v - 3.0, run_id="r2", links=(plan.evidence_id,))]  # fmt: skip
    e = _eval(cutout_claims, _store(_env_plan(), plan, *runs, base=base), False,
              plan.evidence_id)  # fmt: skip
    assert e.open_reason is not None and e.open_reason.kind == "inconclusive"
    assert e.open_reason.runs_done == 2 and e.open_reason.gpu_hours == 2.0


@pytest.mark.parametrize("reason", [
    "estimate 5.00 h > per-run cap 1 h",
    "estimate 2.00 h > paper budget left 0.50 h (10 h cap - 9.50 h spent)",
    "0.90 h spent + estimate 0.17 h > per-run cap 1 h",
])  # fmt: skip
def test_preflight_cap_skip_is_budget_exhausted(
    base: dict[str, Evidence], cutout_claims: dict[str, ResultClaim], reason: str
) -> None:
    plan = _run_plan(C100)
    run = _run(C100, cutout_claims[C100].value + 3.0, links=(plan.evidence_id,))
    store = _store(_env_plan(), plan, run, _skip_cap(reason), base=base)
    e = _eval(cutout_claims, store, False, plan.evidence_id)
    assert (e.status, e.status_reason) == ("open", "not_planned: budget_exhausted")
    assert e.open_reason is not None and e.open_reason.kind == "budget_exhausted"


def test_skip_without_an_estimate_is_not_a_budget_stop(
    base: dict[str, Evidence], cutout_claims: dict[str, ResultClaim]
) -> None:
    plan = _run_plan(C100)
    run = _run(C100, cutout_claims[C100].value + 3.0, links=(plan.evidence_id,))
    skip = _skip_cap("no GPU-hour estimate (no epoch argument or no smoke timing)")
    e = _eval(cutout_claims, _store(_env_plan(), plan, run, skip, base=base), False,
              plan.evidence_id)  # fmt: skip
    assert e.status_reason != "not_planned: budget_exhausted" and e.open_reason is None


def test_verified_claim_has_no_open_reason(
    base: dict[str, Evidence], cutout_claims: dict[str, ResultClaim]
) -> None:
    plan = _run_plan(C100)
    run = _run(C100, cutout_claims[C100].value, links=(plan.evidence_id,))
    e = _eval(cutout_claims, _store(_env_plan(), plan, run, base=base), True, plan.evidence_id)
    assert e.status == "verified" and e.open_reason is None


def test_vault_claim_note_shows_the_open_reason_and_inferred_reasons(
    base: dict[str, Evidence], cutout_claims: dict[str, ResultClaim]
) -> None:
    from reproducer.domain.vault_render import render_vault

    plan = _run_plan(C100)
    off = cutout_claims[C100].value + 3.0
    store = _store(_env_plan(), plan, _run(C100, off, links=(plan.evidence_id,)), base=base)
    e = _eval(cutout_claims, store, True, plan.evidence_id)
    notes = render_vault(store, (), _states(plan.evidence_id, open_=True), {C100: e})
    (path,) = [p for p in notes if p.startswith("Claims/") and C100 in p]
    note = notes[path]
    assert "- Open reason: insufficient_evidence: " in note and "unk:seed" in note
    assert "## Inferred because" in note
    assert any(line.startswith("- [") for line in
               note.split("## Inferred because", 1)[1].splitlines())  # fmt: skip


def test_more_runs_than_the_paper_reads_n_runs_paper_reports_m() -> None:
    more = open_reason(paper=10.0, tol=TOL, values=[(12.0, False), (13.0, False)],
                       has_runs=True, runs_required=1, blocking_unknowns=("unk:seed",),
                       budget_stopped=False, gpu_hours=0.0)  # fmt: skip
    assert more is not None and "2 run(s) (paper reports 1)" in more.text
    assert "of 1 run(s) the paper reports" not in more.text
    fewer = open_reason(paper=10.0, tol=TOL, values=[(12.0, False)], has_runs=True,
                        runs_required=3, blocking_unknowns=("unk:seed",),
                        budget_stopped=False, gpu_hours=0.0)  # fmt: skip
    assert fewer is not None and "1 of 3 run(s) the paper reports" in fewer.text
