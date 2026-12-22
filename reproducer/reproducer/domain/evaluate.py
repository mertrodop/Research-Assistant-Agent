"""Evaluator: per claim, the paper value against our best completed run, with the
pre-registered tolerance, the ledger status / fidelity, and every reason the result is
inferred rather than spec-faithful, all built by code from stored evidence.

Pure domain: no file, network or subprocess IO. Status and fidelity are exactly
compute_ledger's; this module only adds the comparison numbers and the reasons.

Fidelity reasons (inferred_reasons) are what makes a result inferred, including the protocol
(fewer completed runs than the paper's num_runs) and tolerance_default (the pre-registered
tolerance is the default bound, sigma None, because the paper states no std). A run resumed
from a checkpoint (a later segment, run_result resumed_from) gets the protocol reason
"resumed from checkpoint (epoch k, kind last|best)", plus "resumed from best epoch, not last"
for a best-only checkpoint: such a run is at most inferred. A plan whose metric protocol a
lesson changed (run_plan deviation notes metric_protocol:<target>) gets metric_protocol_changed,
and test_set_selection when the lesson set which=best that the repo does not itself report.


Unknowns resolved AFTER a run (e.g. a human answer) are compared with the value the run
assumed: a different value is a deviation ("ran with X=a, human answered X=b"); the same
value confirms the assumption (no reason). A run whose only cause of infidelity was such
confirmed assumptions counts as spec-faithful (confirmed_run_ids -> compute_ledger).

Info notes (info) never affect fidelity: e.g. packages left unpinned because the repo states
no version, or paper_best_epoch: the run read the best test epoch (metric_source.which=best)
because the PAPER states that protocol (spec eval_checkpoint = best, or a metric-protocol
lesson applied on a verified paper quote): the original protocol itself selects on the test
set, so it is noted, not counted against our fidelity.

Which evidence explains a run (the run_result's own links first, else by file order):
  run_plan    a linked run_plan, else the plan of the newest preflight before the run with the
              same run digest (preflight.run_digest == run_result.config_digest)
  env plan    a linked env plan (env_spec, locator env_plan), else the newest env plan of the
              run's source stored before the run
  known fixes / critic patches: those of the run's source stored before the run (critic
              patches minus the reverted ones = the patch stack the run used)
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from reproducer.domain.contracts import ResultClaim
from reproducer.domain.evidence import Evidence
from reproducer.domain.gpu_budget import current_budget_stop
from reproducer.domain.ledger import (
    ClaimStatus,
    Fidelity,
    Tolerance,
    ToleranceConfig,
    compute_ledger,
    integrity_failed_runs,
    is_default_tolerance,
    is_interrupted_segment,
    paper_num_runs,
    protocol_faithful,
    runs_using_retracted,
    stored_tolerance,
    stored_tolerance_evidence,
    within_tolerance,
)
from reproducer.domain.metric_format import RAW_PREFIX
from reproducer.domain.run_plan import metric_candidates, metric_label
from reproducer.domain.unknowns import UnknownState

ReasonKind = Literal[
    "env_deviation",
    "plan_deviation",
    "known_fix_deviation",
    "critic_patch",  # an LLM critic patch
    "known_fix_patch",  # a known-fix rule patch (critic_patch record with origin rule)
    "open_unknown",
    "env_assumption",
    "protocol",
    "unexplained",
    "unpinned_packages",  # info only
    "paper_best_epoch",  # info only: the paper's own protocol evaluates the best test epoch
    "tolerance_default",  # the pre-registered tolerance is the default (paper states no std)
    "shared_file_patch",  # the run's patch stack edited a shared train/eval file (frozen.py)
    "eval_code_patched",  # ... or ran a human-approved patch to evaluation code (frozen.py)
    "metric_protocol_changed",  # a lesson changed how the metric is read (plan deviation)
    "test_set_selection",  # ... to which=best that the repo does not itself report
    "resume_trim_unavailable",  # a resumed run whose earlier log has no "Epoch N" headers
    "value_from_figure",  # D59: the paper value was read off a figure (no quote)
    "env_version_deviation",  # the image changed a repo package pin after an observed failure
]
METRIC_PROTOCOL_FIELD = "metric_protocol:"  # run_plan deviation notes of such a change
Verdict = Literal["within_tolerance", "outside_tolerance", "no_completed_run"]
UNPINNED_PREFIX = "unpinned:"
PAPER_BEST_EPOCH_TEXT = (
    "paper protocol evaluates the best test epoch (test-set selection in the original protocol)"
)
ENV_PLAN_LOCATOR = "env_plan"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class InferredReason(_Frozen):
    kind: ReasonKind
    text: str
    evidence_ids: tuple[str, ...] = ()


OpenReasonKind = Literal["insufficient_evidence", "evidence_against", "inconclusive",
                         "budget_exhausted"]  # fmt: skip
# precedence when several apply (open_reason): the first wins
OPEN_REASON_ORDER: tuple[OpenReasonKind, ...] = (
    "insufficient_evidence", "evidence_against", "inconclusive", "budget_exhausted")  # fmt: skip


class OpenReason(_Frozen):
    """Why an open claim WITH runs is open, computed by code (open_reason)."""

    kind: OpenReasonKind
    text: str
    runs_done: int  # completed runs
    runs_required: int  # the paper's num_runs, else 1
    best: float | None
    mean: float | None
    gap: float | None  # mean - paper (signed)
    blocking_unknowns: tuple[str, ...]
    gpu_hours: float


class ClaimEvaluation(_Frozen):
    claim_id: str
    metric: str
    unit: str | None
    paper_value: float
    tolerance: Tolerance
    tolerance_evidence_id: str
    tolerance_reason: str
    best_run_evidence_id: str | None
    our_value: float | None  # converted to the claim metric
    our_raw: dict[str, float | None]  # raw:<name> values the metric was converted from
    abs_diff: float | None
    within_tolerance: bool | None  # None: no completed run
    verdict: Verdict
    status: ClaimStatus
    fidelity: Fidelity | None  # compute_ledger's: set only when verified
    run_fidelity: Fidelity | None  # the best run's (incl. protocol); None: no completed run
    attempts: int  # runs that used a trial (ledger.attempt_keys)
    completed_runs: int
    aborted_runs: int
    gpu_hours: float  # all run_results of the claim
    inferred_reasons: tuple[InferredReason, ...]
    info: tuple[InferredReason, ...] = ()  # informational; never affects fidelity
    status_reason: str = ""  # compute_ledger's: why open (tolerance_default, plan_failed, ...)
    interrupted_runs: int = 0  # aborted from outside (signal / stalled / lost): not attempts
    open_reason: OpenReason | None = None  # an open claim with runs: why (code, not LLM)


# --- helpers ---------------------------------------------------------------------------------


def _finite(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v) if math.isfinite(v) else None


def run_value(content: Mapping[str, Any], metric: str) -> float | None:
    """The claim metric of a COMPLETED run (exit 0, metric present and finite), else None."""
    if content.get("exit_code") != 0:
        return None
    metrics = content.get("metrics")
    return _finite(metrics.get(metric)) if isinstance(metrics, Mapping) else None


def is_aborted(content: Mapping[str, Any]) -> bool:
    return content.get("status") == "aborted"


def _before(records: Sequence[Evidence], run: Evidence) -> list[Evidence]:
    """Evidence stored before `run` (file order)."""
    for i, ev in enumerate(records):
        if ev.evidence_id == run.evidence_id:
            return list(records[:i])
    return list(records)


def _is_env_plan(ev: Evidence) -> bool:
    return ev.kind == "env_spec" and ev.locator == ENV_PLAN_LOCATOR


def run_plan_for(
    run: Evidence, evidence: Mapping[str, Evidence], before: Sequence[Evidence]
) -> Evidence | None:
    for eid in run.links:
        ev = evidence.get(eid)
        if ev is not None and ev.kind == "run_plan":
            return ev
    digest = run.content.get("config_digest")
    for ev in reversed(before):
        if ev.kind == "preflight" and ev.content.get("run_digest") == digest:
            plan = evidence.get(str(ev.content.get("plan_evidence_id")))
            if plan is not None and plan.kind == "run_plan":
                return plan
    return None


def plan_raw_label(run: Evidence, evidence: Mapping[str, Evidence]) -> str | None:
    """The raw metric label of the run's plan: the name of the placeholder its metric_source
    pattern captures (run_plan.metric_label); None when the plan or its metric line is
    missing or does not build that pattern."""
    plan = run_plan_for(run, evidence, _before(list(evidence.values()), run))
    body = plan.content.get("plan") if plan is not None else None
    ms = body.get("metric_source") if isinstance(body, Mapping) else None
    if not isinstance(ms, Mapping) or not isinstance(ms.get("pattern"), str):
        return None
    line_ev = evidence.get(str(ms.get("metric_line_evidence_id")))
    results = [
        r for r in (line_ev.content.get("result", []) if line_ev is not None else [])
        if isinstance(r, Mapping) and isinstance(r.get("line"), str)
    ]  # fmt: skip
    return metric_label([key for key, _, _ in metric_candidates(results)], ms["pattern"])


def display_metrics(run: Evidence, evidence: Mapping[str, Evidence]) -> dict[str, Any]:
    """The run's stored metrics for rendering: a single raw key is shown under its plan's
    label (plan_raw_label) when that differs (older runs stored e.g. raw:Loss for the Acc of
    'Loss: %.3f | Acc: %.3f%%'). The stored evidence is never rewritten."""
    metrics = run.content.get("metrics")
    if not isinstance(metrics, Mapping):
        return {}
    raw = [k for k in metrics if k.startswith(RAW_PREFIX)]
    label = plan_raw_label(run, evidence) if len(raw) == 1 else None
    if label is None or raw[0] == RAW_PREFIX + label:
        return dict(metrics)
    return {(RAW_PREFIX + label if k == raw[0] else k): v for k, v in metrics.items()}


def env_plan_for(
    run: Evidence, evidence: Mapping[str, Evidence], before: Sequence[Evidence]
) -> Evidence | None:
    for eid in run.links:
        ev = evidence.get(eid)
        if ev is not None and _is_env_plan(ev):
            return ev
    return next((ev for ev in reversed(before) if _is_env_plan(ev) and ev.source == run.source),
                None)  # fmt: skip


def applied_critic_patches(before: Iterable[Evidence], source: str) -> list[Evidence]:
    """critic_patch evidence (ok) of `source` that no later critic_revert dropped."""
    stack: list[Evidence] = []
    for ev in before:
        if ev.source != source:
            continue
        if ev.kind == "critic_patch" and ev.content.get("ok") and ev.content.get("patch_id"):
            stack.append(ev)
        elif ev.kind == "critic_revert":
            pid = ev.content.get("patch_id")
            stack = [p for p in stack if p.content.get("patch_id") != pid]
    return stack


def open_reason(
    *,
    paper: float,
    tol: Tolerance,
    values: Sequence[tuple[float, bool]],
    has_runs: bool,
    runs_required: int,
    blocking_unknowns: Sequence[str],
    budget_stopped: bool,
    gpu_hours: float,
) -> OpenReason | None:
    """Why an open claim with runs is open (None without runs or when no rule applies).
    values: (claim-metric value, spec-faithful) of each completed run. Rules, first wins:
      insufficient_evidence  Unknowns remain and no completed run is spec-faithful
      evidence_against       every spec-faithful run is out of tolerance on the same side
      inconclusive           runs on both sides of the tolerance band, or a spread of run
                             values larger than the gap between their mean and the paper
      budget_exhausted       the claim's newest attempt was stopped by a GPU cap
    """
    if not has_runs:
        return None
    nums = [v for v, _ in values]
    best = min(nums, key=lambda v: (abs(v - paper), v)) if nums else None
    mean = sum(nums) / len(nums) if nums else None
    gap = mean - paper if mean is not None else None
    done = len(nums)
    bound = max(tol.abs or 0.0, (tol.rel or 0.0) * abs(paper))

    def side(v: float) -> int:  # +1 above the band, -1 below, 0 within
        return 0 if within_tolerance(v, paper, tol) else (1 if v > paper else -1)

    faithful = [v for v, f in values if f]
    sides = {side(v) for v in nums}
    spread = max(nums) - min(nums) if nums else 0.0
    runs_txt = (f"{done} run(s) (paper reports {runs_required})" if done > runs_required
                else f"{done} of {runs_required} run(s) the paper reports")  # fmt: skip
    fmt = lambda v: "-" if v is None else f"{v:g}"  # noqa: E731
    found: list[tuple[OpenReasonKind, str]] = []
    if blocking_unknowns and not faithful:
        found.append(("insufficient_evidence", (
            f"{len(blocking_unknowns)} Unknown(s) still open ({', '.join(blocking_unknowns)}) "
            f"and every completed run used inferred values")))  # fmt: skip
    fsides = {side(v) for v in faithful}
    if faithful and len(fsides) == 1 and 0 not in fsides:
        where = "above" if fsides == {1} else "below"
        fewer = f"; fewer runs than the paper ({runs_txt})" if done < runs_required else ""
        found.append(("evidence_against", (
            f"all {len(faithful)} spec-faithful run(s) are {where} the tolerance band "
            f"(paper {paper:g} ± {bound:g}){fewer}")))  # fmt: skip
    if {1, -1} <= sides:
        found.append(("inconclusive", "runs fall on both sides of the tolerance band"))
    elif len(nums) > 1 and gap is not None and spread > abs(gap):
        found.append(("inconclusive",
                      f"run spread {spread:g} is larger than the gap {abs(gap):g} to the "
                      "paper"))  # fmt: skip
    if budget_stopped:
        found.append(("budget_exhausted",
                      "the newest attempt was stopped by a GPU-hour cap"))  # fmt: skip
    if not found:
        return None
    kind, text = min(found, key=lambda f: OPEN_REASON_ORDER.index(f[0]))
    return OpenReason(kind=kind, text=f"{text} (best {fmt(best)}, mean {fmt(mean)}, "
                      f"{runs_txt}, {gpu_hours:.3f} GPU h)", runs_done=done,
                      runs_required=runs_required, best=best, mean=mean, gap=gap,
                      blocking_unknowns=tuple(blocking_unknowns),
                      gpu_hours=round(gpu_hours, 4))  # fmt: skip


def _run_faithful(content: Mapping[str, Any]) -> bool:
    """The run evidence's own spec-faithful flag (protocol not included)."""
    return content.get("spec_faithful") is True and not content.get("assumptions_used")


def info_notes(run: Evidence, evidence: Mapping[str, Evidence]) -> tuple[InferredReason, ...]:
    """Informational notes for the run (never affect fidelity): unpinned packages, and the
    paper's own best-test-epoch protocol (paper_best_epoch_note)."""
    out: list[InferredReason] = []
    before = _before(list(evidence.values()), run)
    env = env_plan_for(run, evidence, before)
    plan = env.content.get("plan", {}) if env is not None else {}
    assumptions = plan.get("assumptions", ()) if isinstance(plan, Mapping) else ()
    names = [
        str(a["name"])[len(UNPINNED_PREFIX) :]
        for a in assumptions
        if isinstance(a, Mapping) and str(a.get("name", "")).startswith(UNPINNED_PREFIX)
    ]
    if env is not None and names:
        text = f"{', '.join(names)} unpinned (no version stated; pip resolves at build time)"
        out.append(InferredReason(kind="unpinned_packages", text=text,
                                  evidence_ids=(env.evidence_id,)))  # fmt: skip
    best = paper_best_epoch_note(run, evidence, before)
    if best is not None:
        out.append(best)
    return tuple(out)


def paper_best_epoch_note(
    run: Evidence, evidence: Mapping[str, Evidence], before: Sequence[Evidence]
) -> InferredReason | None:
    """The info note when the run's plan reads the best test epoch (metric_source.which=best)
    because the paper states it: the paper's eval_checkpoint setup field is "best", or a
    metric-protocol lesson set which=best on a verified paper quote (lesson_applied
    metric_protocol {authorized_by support, support_kind paper, quote_verified true})."""
    plan = run_plan_for(run, evidence, before)
    body = plan.content.get("plan") if plan is not None else None
    ms = body.get("metric_source") if isinstance(body, Mapping) else None
    if plan is None or not isinstance(ms, Mapping) or ms.get("which") != "best":
        return None
    ids = [ev.evidence_id for ev in evidence.values()
           if ev.kind == "paper_setup" and ev.authority == "paper"
           and ev.content.get("name") == "eval_checkpoint"
           and str(ev.content.get("value") or "").strip().lower() == "best"]  # fmt: skip
    # the newest which change applied to this claim before the plan was built
    last_which: Evidence | None = None
    for ev in evidence.values():
        if ev.evidence_id == plan.evidence_id:
            break
        c = ev.content
        if (ev.kind == "lesson_applied" and c.get("claim_id") == run.content.get("claim_id")
                and c.get("target") == "metric_source.which"
                and c.get("outcome") in ("applied", "reeval")):  # fmt: skip
            last_which = ev
    mp = last_which.content.get("metric_protocol") if last_which is not None else None
    paper_quote = (
        isinstance(mp, Mapping)
        and mp.get("authorized_by") == "support"
        and mp.get("support_kind") == "paper"
        and mp.get("quote_verified") is True
    )
    if last_which is not None and last_which.content.get("new_value") == "best" and paper_quote:
        ids.append(last_which.evidence_id)
    if not ids:
        return None
    return InferredReason(kind="paper_best_epoch", text=PAPER_BEST_EPOCH_TEXT,
                          evidence_ids=(*ids, plan.evidence_id))  # fmt: skip


def _same_value(a: str, b: str) -> bool:
    a, b = a.strip(), b.strip()
    if a == b:
        return True
    try:
        return float(a) == float(b)
    except ValueError:
        return False


def _resolution_text(
    name: str, assumed: str | None, st: UnknownState, evidence: Mapping[str, Evidence]
) -> str:
    ev = evidence.get(st.resolved_by or "")
    who = "human answered" if ev is not None and ev.kind == "human_input" else "resolved to"
    ran = f"{name}={assumed}" if assumed is not None else f"{name} assumed (value not recorded)"
    return f"ran with {ran}, {who} {name}={st.value}"


def _deviation_text(d: Any) -> str:
    if isinstance(d, Mapping) and {"field", "stated", "chosen"} <= set(d):
        why = f" ({d['reason']})" if d.get("reason") else ""
        return f"{d['field']} {d['stated']} -> {d['chosen']}{why}"
    return str(d)


# --- reasons ---------------------------------------------------------------------------------


def inferred_reasons(
    claim: ResultClaim,
    run: Evidence,
    evidence: Mapping[str, Evidence],
    unknowns: Mapping[str, UnknownState],
    completed_runs: int,
) -> tuple[InferredReason, ...]:
    """Every recorded reason this run is not spec-faithful, plus the protocol gap (fewer runs
    than the paper averaged). A run marked not spec-faithful with no recorded cause gets an
    `unexplained` reason, so an inferred result never shows an empty list (a run confirmed
    by later answers is spec-faithful: no reason)."""
    recorded, confirmed = _recorded_reasons(run, evidence, unknowns)
    out = list(recorded)
    is_confirmed = bool(run.content.get("assumptions_used")) and confirmed > 0 and not recorded

    nr = paper_num_runs(evidence)
    if nr is not None and completed_runs < nr[0]:
        ours = "single run" if completed_runs == 1 else f"{completed_runs} runs"
        out.append(InferredReason(kind="protocol", text=f"{ours} vs paper mean of {nr[0]}",
                                  evidence_ids=(nr[1],)))  # fmt: skip

    out += resumed_reasons(run)

    if claim.from_figure:  # D59
        fig = [ev.evidence_id for ev in evidence.values() if ev.kind == "paper_claim"
               and ev.content.get("claim_id") == claim.claim_id]  # fmt: skip
        out.append(InferredReason(kind="value_from_figure",
                                  text=f"paper value {claim.value:g} read off {claim.location} "
                                       "(no quote): derived, not observed",
                                  evidence_ids=tuple(fig[-1:])))  # fmt: skip

    tol = stored_tolerance_evidence(evidence, claim)
    if tol is not None and is_default_tolerance(tol):
        out.append(InferredReason(kind="tolerance_default",
                                  text=f"paper states no std: default tolerance abs "
                                       f"{tol.content.get('abs')} (not 2 x paper std)",
                                  evidence_ids=(tol.evidence_id,)))  # fmt: skip

    if not _run_faithful(run.content) and not is_confirmed and not recorded:
        out.append(InferredReason(kind="unexplained",
                                  text="run marked not spec-faithful; no recorded cause found",
                                  evidence_ids=(run.evidence_id,)))  # fmt: skip
    return tuple(out)


def resumed_reasons(run: Evidence) -> list[InferredReason]:
    """protocol reasons of a run continued from a checkpoint (run_result resumed_from)."""
    if not run.content.get("resumed_from"):
        return []
    r = run.content.get("resume")
    r = r if isinstance(r, Mapping) else {}
    epoch = r.get("epoch")
    kind = r.get("kind") or "unknown"
    ids = tuple(str(i) for i in (r.get("run_resumed_id"), run.content["resumed_from"]) if i)
    where = f"epoch {epoch}" if epoch is not None else "epoch unknown"
    out = [InferredReason(kind="protocol",
                          text=f"resumed from checkpoint ({where}, kind {kind})",
                          evidence_ids=ids)]  # fmt: skip
    if kind == "best":
        out.append(InferredReason(kind="protocol", text="resumed from best epoch, not last",
                                  evidence_ids=ids))  # fmt: skip
    if run.content.get("resume_trim_unavailable"):
        out.append(InferredReason(
            kind="resume_trim_unavailable",
            text=f"resume_trim_unavailable: the earlier segment's log has no 'Epoch N' headers, "
                 f"so the lines of epochs after the checkpoint ({where}) could not be dropped",
            evidence_ids=ids))  # fmt: skip
    return out


def run_confirmed(
    run: Evidence, evidence: Mapping[str, Evidence], unknowns: Mapping[str, UnknownState]
) -> bool:
    """The run is marked not spec-faithful only because it used assumed values, and every
    one of them was later resolved to the same value (no other recorded cause)."""
    if _run_faithful(run.content) or not run.content.get("assumptions_used"):
        return False
    out, confirmed = _recorded_reasons(run, evidence, unknowns)
    return confirmed > 0 and not out


def confirmed_run_ids(
    evidence: Mapping[str, Evidence], unknowns: Mapping[str, UnknownState]
) -> frozenset[str]:
    """run_result ids that count as spec-faithful by confirmation (run_confirmed)."""
    return frozenset(
        ev.evidence_id
        for ev in evidence.values()
        if ev.kind == "run_result" and run_confirmed(ev, evidence, unknowns)
    )


def _recorded_reasons(
    run: Evidence, evidence: Mapping[str, Evidence], unknowns: Mapping[str, UnknownState]
) -> tuple[list[InferredReason], int]:
    """(recorded reasons except protocol / unexplained, number of assumptions confirmed by a
    later resolution to the same value)."""
    records = list(evidence.values())
    before = _before(records, run)
    out: list[InferredReason] = []

    env = env_plan_for(run, evidence, before)
    env_plan = env.content.get("plan", {}) if env is not None else {}
    for d in env_plan.get("deviations", ()) if isinstance(env_plan, Mapping) else ():
        ids = (env.evidence_id,) if env else ()
        if isinstance(d, Mapping) and str(d.get("field", "")).startswith("package:"):
            # a repo pin changed after an observed failure (env_deviation, data stage)
            ids += tuple(str(r)[len("evidence:"):] for r in d.get("rule_source", ())
                         if str(r).startswith("evidence:"))  # fmt: skip
            out.append(InferredReason(kind="env_version_deviation", text=_deviation_text(d),
                                      evidence_ids=ids))  # fmt: skip
            continue
        out.append(InferredReason(kind="env_deviation", text=_deviation_text(d),
                                  evidence_ids=ids))  # fmt: skip

    plan = run_plan_for(run, evidence, before)
    pc = plan.content if plan is not None else {}
    pid = (plan.evidence_id,) if plan is not None else ()
    for d in pc.get("deviations", ()):
        out.append(InferredReason(kind="plan_deviation", text=_deviation_text(d), evidence_ids=pid))
    notes = [n for n in pc.get("notes", ()) if isinstance(n, Mapping)]
    for n in notes:
        field = str(n.get("field"))
        if n.get("status") == "deviation" and field.startswith(METRIC_PROTOCOL_FIELD):
            kind: ReasonKind = ("test_set_selection" if field.endswith(":test_set_selection")
                                else "metric_protocol_changed")  # fmt: skip
            out.append(InferredReason(kind=kind, text=f"{field}: {n.get('detail')}",
                                      evidence_ids=pid))  # fmt: skip
        elif n.get("status") == "deviation":
            out.append(InferredReason(kind="plan_deviation",
                                      text=f"{n.get('field')}: {n.get('detail')}",
                                      evidence_ids=pid))  # fmt: skip

    for ev in before:
        if ev.kind != "known_fix" or ev.source != run.source:
            continue
        action = ev.content.get("action")
        if isinstance(action, Mapping) and action.get("deviation"):
            out.append(InferredReason(
                kind="known_fix_deviation",
                text=f"{action.get('kind')} {action.get('params')}: {action['deviation']}",
                evidence_ids=(ev.evidence_id,),
            ))  # fmt: skip

    for ev in applied_critic_patches(before, run.source):
        c = ev.content
        out.append(InferredReason(
            kind="known_fix_patch" if c.get("origin") == "rule" else "critic_patch",
            text=f"patch {str(c['patch_id'])[:12]} on {c.get('file')}: {c.get('rationale')}",
            evidence_ids=(ev.evidence_id,),
        ))  # fmt: skip

    shared = run.content.get("shared_files_patched") or ()
    if shared:
        out.append(InferredReason(
            kind="shared_file_patch",
            text=f"patched shared train/eval file(s) {', '.join(shared)}: at most inferred",
            evidence_ids=(run.evidence_id,),
        ))  # fmt: skip
    eval_code = run.content.get("eval_code_patched") or ()
    if eval_code:
        out.append(InferredReason(
            kind="eval_code_patched",
            text=f"human-approved patch to evaluation code ({', '.join(eval_code)}): at most "
                 "inferred, never verified",
            evidence_ids=(run.evidence_id,),
        ))  # fmt: skip

    # open unknowns the plan depends on, with the value the plan assumed
    plan_body = pc.get("plan", {})
    deps = plan_body.get("depends_on_unknowns", ()) if isinstance(plan_body, Mapping) else ()
    plan_assumed = {
        str(a.get("unknown_id")): str(a.get("value"))
        for a in pc.get("assumptions", ())
        if isinstance(a, Mapping)
    }
    note_detail = {str(n.get("field")): str(n.get("detail")) for n in notes}
    confirmed = 0
    for uid in sorted(deps):
        st = unknowns.get(uid)
        if st is None:
            continue
        value = next((a.value for a in st.assumptions if plan and a.evidence_id == pid[0]),
                     plan_assumed.get(uid))  # fmt: skip
        if st.status == "resolved" and st.value is not None:
            if value is not None and _same_value(value, st.value):
                confirmed += 1  # the assumption was right: no reason
            else:
                out.append(InferredReason(kind="plan_deviation",
                                          text=_resolution_text(st.name, value, st, evidence),
                                          evidence_ids=(*pid, st.resolved_by)
                                          if st.resolved_by else pid))  # fmt: skip
            continue
        if st.status != "open":
            continue
        detail = note_detail.get(st.name)
        text = f"{st.name} not stated by the paper; assumed {value if value is not None else '?'}"
        out.append(InferredReason(kind="open_unknown",
                                  text=text + (f" ({detail})" if detail else ""),
                                  evidence_ids=pid))  # fmt: skip

    # env assumptions for unknowns that are still open (python, cuda, ...); resolved later:
    # a different value is a deviation, the same value confirms the assumption
    if env is not None and isinstance(env_plan, Mapping):
        for a in env_plan.get("assumptions", ()):
            if not isinstance(a, Mapping) or a.get("value") is None:
                continue
            st = unknowns.get(f"unk:{a.get('name')}")
            if st is None:
                continue
            if st.status == "resolved" and st.value is not None:
                if _same_value(str(a.get("value")), st.value):
                    confirmed += 1
                else:
                    out.append(InferredReason(
                        kind="env_deviation",
                        text=_resolution_text(str(a.get("name")), str(a.get("value")), st,
                                              evidence),
                        evidence_ids=(env.evidence_id,),
                    ))  # fmt: skip
                continue
            if st.status != "open":
                continue
            out.append(InferredReason(
                kind="env_assumption",
                text=f"{a.get('name')} = {a.get('value')} ({a.get('reason')})",
                evidence_ids=(env.evidence_id,),
            ))  # fmt: skip

    return out, confirmed


# --- evaluate --------------------------------------------------------------------------------


def evaluate_claims(
    claims: Sequence[ResultClaim],
    evidence: Mapping[str, Evidence],
    unknowns: Mapping[str, UnknownState],
    *,
    max_tries: int = 3,
    plan_failures: Mapping[str, str] | None = None,
) -> dict[str, ClaimEvaluation]:
    """Per claim (in order). Raises ValueError if a claim has no pre-registered tolerance
    evidence: the evaluator never falls back to a tolerance chosen after the runs.
    plan_failures (claim_id -> why it has no current plan) -> compute_ledger."""
    tols: dict[str, tuple[Tolerance, str]] = {}
    missing: list[str] = []
    for c in claims:
        st = stored_tolerance(evidence, c)
        if st is None:
            missing.append(c.claim_id)
        else:
            tols[c.claim_id] = st
    if missing:
        raise ValueError(f"no pre-registered tolerance evidence for {missing}: run `plan` first")
    config = ToleranceConfig(
        default=Tolerance(abs=0.0), per_claim={cid: t for cid, (t, _) in tols.items()}
    )
    confirmed = confirmed_run_ids(evidence, unknowns)
    ledger = compute_ledger(
        tuple(claims),
        evidence,
        unknowns,
        config,
        max_tries=max_tries,
        confirmed_runs=confirmed,
        plan_failures=plan_failures,
    )

    out: dict[str, ClaimEvaluation] = {}
    invalid = integrity_failed_runs(list(evidence.values()))  # never scored
    retracted = runs_using_retracted(evidence)
    records = list(evidence.values())
    num_runs = paper_num_runs(evidence)
    for claim in claims:
        cid = claim.claim_id
        entry = ledger[cid]
        tol, tol_id = tols[cid]
        runs = [ev for ev in evidence.values() if ev.kind == "run_result"
                and ev.content.get("claim_id") == cid
                and str(ev.content.get("run_id")) not in invalid]  # fmt: skip
        completed = [ev for ev in runs if run_value(ev.content, claim.metric) is not None]
        gpu = sum(_finite(ev.content.get("gpu_hours")) or 0.0 for ev in runs)
        best = evidence.get(entry.best_run_evidence_id) if entry.best_run_evidence_id else None

        ours = run_value(best.content, claim.metric) if best is not None else None
        raw: dict[str, float | None] = {}
        reasons: tuple[InferredReason, ...] = ()
        info: tuple[InferredReason, ...] = ()
        run_fidelity: Fidelity | None = None
        if best is not None:
            m = display_metrics(best, evidence)
            raw = {k: _finite(v) for k, v in m.items() if k.startswith(RAW_PREFIX)}
            reasons = inferred_reasons(claim, best, evidence, unknowns, len(completed))
            info = info_notes(best, evidence)
            faithful = (
                _run_faithful(best.content) or best.evidence_id in confirmed
            ) and protocol_faithful(len(completed), paper_num_runs(evidence))
            faithful = faithful and not is_default_tolerance(evidence[tol_id])
            faithful = faithful and not claim.from_figure  # D59
            faithful = faithful and not (
                best.content.get("shared_files_patched")
                or best.content.get("eval_code_patched")
                or best.content.get("resumed_from")
            )
            run_fidelity = "spec_faithful" if faithful else "inferred"
        within = within_tolerance(ours, claim.value, tol) if ours is not None else None
        why_open = None
        if entry.status == "open":

            def counts(ev: Evidence, from_figure: bool = claim.from_figure) -> bool:
                # spec-faithful, as the ledger counts runs
                c = ev.content
                return ((_run_faithful(c) or ev.evidence_id in confirmed)
                        and not (c.get("shared_files_patched") or c.get("eval_code_patched")
                                 or c.get("resumed_from"))
                        and ev.evidence_id not in retracted
                        and not from_figure)  # D59  # fmt: skip

            vals = [(v, counts(ev)) for ev in completed
                    if (v := run_value(ev.content, claim.metric)) is not None]  # fmt: skip
            why_open = open_reason(
                paper=claim.value, tol=tol, values=vals,
                has_runs=any(not is_interrupted_segment(ev.content) for ev in runs),
                runs_required=num_runs[0] if num_runs else 1,
                blocking_unknowns=entry.open_unknowns,
                budget_stopped=current_budget_stop(records, cid) is not None,
                gpu_hours=gpu,
            )  # fmt: skip
        verdict: Verdict = (
            "no_completed_run" if within is None
            else "within_tolerance" if within else "outside_tolerance"
        )  # fmt: skip
        out[cid] = ClaimEvaluation(
            claim_id=cid,
            metric=claim.metric,
            unit=claim.unit,
            paper_value=claim.value,
            tolerance=tol,
            tolerance_evidence_id=tol_id,
            tolerance_reason=str(evidence[tol_id].content.get("reason", "")),
            best_run_evidence_id=best.evidence_id if best is not None else None,
            our_value=ours,
            our_raw=raw,
            abs_diff=entry.best_abs_error,
            within_tolerance=within,
            verdict=verdict,
            status=entry.status,
            fidelity=entry.fidelity,
            run_fidelity=run_fidelity,
            attempts=entry.attempts,
            completed_runs=len(completed),
            aborted_runs=sum(1 for ev in runs if is_aborted(ev.content)),
            interrupted_runs=sum(1 for ev in runs if is_interrupted_segment(ev.content)),
            gpu_hours=round(gpu, 4),
            inferred_reasons=reasons,
            info=info,
            status_reason=entry.status_reason,
            open_reason=why_open,
        )
    return out
