"""Ledger: per-claim status computed by code from evidence + unknowns.

Tolerance lives here and is never written by an LLM. The ledger only reads claims, evidence,
unknowns and tolerance; it never alters them.
Pure domain: no file, network or subprocess IO.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator
from typing_extensions import Self

from reproducer.domain.contracts import ExperimentResult, ResultClaim
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.gpu_budget import current_budget_stop
from reproducer.domain.triage import status_reason as triage_status_reason
from reproducer.domain.triage import stored_claim_triage
from reproducer.domain.unknowns import UnknownState

ClaimStatus = Literal["verified", "open", "contradicted", "blocked"]
Fidelity = Literal["spec_faithful", "inferred"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --- Tolerance -----------------------------------------------------------------------------


class Tolerance(_Frozen):
    abs: float | None = None
    rel: float | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.abs is None and self.rel is None:
            raise ValueError("Tolerance needs at least one of abs/rel")
        for name, v in (("abs", self.abs), ("rel", self.rel)):
            if v is not None and (not math.isfinite(v) or v < 0):
                raise ValueError(f"Tolerance.{name} must be finite and >= 0, got {v!r}")
        return self


class ToleranceConfig(_Frozen):
    default: Tolerance
    per_metric: dict[str, Tolerance] = {}
    per_claim: dict[str, Tolerance] = {}

    def tolerance_for(self, claim: ResultClaim) -> Tolerance:
        """Lookup order: per_claim > per_metric > default."""
        if claim.claim_id in self.per_claim:
            return self.per_claim[claim.claim_id]
        if claim.metric in self.per_metric:
            return self.per_metric[claim.metric]
        return self.default


def within_tolerance(ours: float, paper: float, tol: Tolerance) -> bool:
    """|ours - paper| <= max(abs or 0, rel*|paper| or 0). Non-finite `ours` never passes."""
    if not math.isfinite(ours):
        return False
    bound = max(tol.abs or 0.0, (tol.rel or 0.0) * abs(paper))
    return abs(ours - paper) <= bound


# --- Pre-registered tolerance (written before any run) -------------------------------------

SIGMA_K = 2.0  # tolerance = SIGMA_K * the paper's reported std
DEFAULT_TOLERANCE_ENV = "REPRODUCER_DEFAULT_TOL_PP"
DEFAULT_TOLERANCE_ABS = 0.5  # REPRODUCER_DEFAULT_TOL_PP when unset (in the claim's unit)
_NUM = r"\d+(?:\.\d+)?"
_PM_RE = re.compile(rf"(?<![\d.])({_NUM})\s*(?:±|\+/-|\+-|\\pm)\s*({_NUM})(?![\d.])")


def sigma_from_quote(claim: ResultClaim) -> float | None:
    """The "± x" right after the claim value in the claim quote; None if the value never
    carries one, or if several occurrences of the value carry different sigmas."""
    sigmas = {float(m[2]) for m in _PM_RE.finditer(claim.quote or "") if float(m[1]) == claim.value}
    return sigmas.pop() if len(sigmas) == 1 else None


def default_tolerance_from_env(env: Mapping[str, str]) -> float:
    """REPRODUCER_DEFAULT_TOL_PP (default 0.5): the absolute tolerance, in the claim's unit,
    for a claim whose quote states no std. Raises ValueError unless finite and > 0."""
    raw = env.get(DEFAULT_TOLERANCE_ENV, "").strip()
    if not raw:
        return DEFAULT_TOLERANCE_ABS
    try:
        v = float(raw)
    except ValueError:
        raise ValueError(f"{DEFAULT_TOLERANCE_ENV}={raw!r} is not a number") from None
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"{DEFAULT_TOLERANCE_ENV}={raw!r} must be finite and > 0")
    return v


FRACTION_UNITS = (None, "", "fraction", "ratio")  # a value in [0, 1] in these is a fraction
TOLERANCE_UNKNOWN = "tolerance_{claim_id}"  # D70: Unknown for a claim of no known unit


def default_tolerance_abs(claim: ResultClaim, default_abs: float = DEFAULT_TOLERANCE_ABS
                          ) -> float | None:  # fmt: skip
    """D70 unit-consistent default (no paper std): default_abs (0.5) for a "%" claim,
    default_abs / 100 (0.005) for a fraction (unit None / fraction and a value in [0, 1]);
    None for any other unit (an Unknown: a bound in an unknown unit is never guessed)."""
    if claim.unit == "%":
        return default_abs
    if claim.unit in FRACTION_UNITS and 0.0 <= claim.value <= 1.0:
        return default_abs / 100.0
    return None


def pre_registered_tolerance(
    claim: ResultClaim, default_abs: float = DEFAULT_TOLERANCE_ABS
) -> tuple[Tolerance | None, float | None, str]:
    """(tolerance, sigma, reason): abs = SIGMA_K * sigma from the quote (in the claim's
    unit), else the D70 unit-consistent default (default_tolerance_abs; sigma None marks a
    default tolerance); None (no bound: Unknown tolerance_<claim_id>) for a claim of no
    known unit without a paper std."""
    sigma = sigma_from_quote(claim)
    if sigma is None:
        abs_ = default_tolerance_abs(claim, default_abs)
        if abs_ is None:
            return None, None, (f"no '± sigma' in the quote and unit {claim.unit!r} is not % "
                                f"or a fraction in [0, 1] (value {claim.value}): no default "
                                "bound (Unknown)")  # fmt: skip
        if claim.unit == "%":  # unchanged text: the same record (id) as before D70
            reason = (f"no '± sigma' after {claim.value} in the claim quote: default abs "
                      f"{default_abs}")  # fmt: skip
        else:
            reason = (f"no '± sigma' after {claim.value} in the claim quote: default abs "
                      f"{abs_:g} for a fraction (D70: {default_abs:g} pp / 100)")  # fmt: skip
        return Tolerance(abs=abs_), None, reason
    reason = f"{SIGMA_K:g} x paper std (± {sigma:g} after {claim.value} in the claim quote)"
    return Tolerance(abs=SIGMA_K * sigma), sigma, reason


def tolerance_evidence(
    claim: ResultClaim,
    *,
    claim_evidence_id: str,
    source: str,
    default_abs: float = DEFAULT_TOLERANCE_ABS,
) -> Evidence:
    """tolerance evidence for a claim (authority rule, derived), linked to its paper_claim
    evidence. Written before any run; never changed afterwards. With the default
    default_abs the content (and id) is what it was before REPRODUCER_DEFAULT_TOL_PP. D70: a
    claim of no known unit (no paper std) gets a record with no bound, unknown: true (its
    Unknown tolerance_<claim_id> is opened by tolerance_unknowns)."""
    tol, sigma, reason = pre_registered_tolerance(claim, default_abs)
    return make_evidence(
        kind="tolerance",
        source=source,
        locator=f"tolerance:{claim.claim_id}",
        content={
            "claim_id": claim.claim_id,
            "metric": claim.metric,
            "value": claim.value,
            "unit": claim.unit,
            "abs": tol.abs if tol is not None else None,
            "rel": tol.rel if tol is not None else None,
            "sigma": sigma,
            "k": SIGMA_K if sigma is not None else None,
            "reason": reason,
            **({"unknown": True} if tol is None else {}),
        },
        confidence="derived",
        authority="rule",
        links=(claim_evidence_id,),
    )


# --- Run / smoke evidence ------------------------------------------------------------------


def make_run_evidence(
    result: ExperimentResult,
    *,
    spec_faithful: bool,
    assumption_evidence_ids: tuple[str, ...],
    source: str,
    links: tuple[str, ...] = (),
    artifacts: Sequence[str] | None = None,
    reeval_of: str | None = None,
    artifacts_not_copied: Sequence[Mapping[str, Any]] = (),
    shared_files_patched: Sequence[str] = (),
    eval_code_patched: Sequence[str] = (),
    timed_out: bool = False,
    resume_keys: Mapping[str, Any] | None = None,
    log_capture: Mapping[str, Any] | None = None,
) -> Evidence:
    """run_result evidence. Non-finite metrics become None and mark the run diverged
    (informational only; the ledger decides completion from the claimed metric). Evidence
    links = the assumption evidence ids, then `links` (e.g. run_plan + preflight), deduped.
    `artifacts` (store-relative refs of the kept output files) adds an "artifacts" content key;
    None leaves it out (older records have none). `reeval_of` (a run_result evidence id) marks
    a re-evaluation of that run's log under a changed metric source (nothing executed, 0 GPU
    hours); the key is left out otherwise. `artifacts_not_copied` (output files too large to
    keep: {path, bytes}) adds that key only when non-empty. `shared_files_patched` (shared
    train/eval files the run's patch stack edits, rules/frozen.py) adds that key only when
    non-empty: such a run is never spec-faithful in the ledger. `eval_code_patched` (frozen
    eval files / eval-region files a human-approved patch on the stack edits) likewise.
    `timed_out` adds "timed_out": true (a resumable run) only when set. `resume_keys` (a
    segment of a resumed run, resume_segment_keys) adds resumed_from / resume / segments /
    run_total. `log_capture` (log_capture_content: bytes rotated away / redraws collapsed)
    adds that key only when given.

    Raises ValueError if spec_faithful=True while assumptions were used.
    """
    if spec_faithful and assumption_evidence_ids:
        raise ValueError("spec_faithful=True is incompatible with assumption_evidence_ids")
    metrics: dict[str, float | None] = {}
    diverged = False
    for name, value in result.metrics.items():
        if math.isfinite(value):
            metrics[name] = value
        else:
            metrics[name] = None
            diverged = True
    content = result.model_dump(mode="python")
    content["metrics"] = metrics
    content["spec_faithful"] = spec_faithful
    content["assumptions_used"] = bool(assumption_evidence_ids)
    content["diverged"] = diverged
    if artifacts is not None:
        content["artifacts"] = sorted(artifacts)
    if reeval_of is not None:
        content["reeval_of"] = reeval_of
    if artifacts_not_copied:
        content["artifacts_not_copied"] = sorted(
            ({"path": str(a["path"]), "bytes": int(a["bytes"])} for a in artifacts_not_copied),
            key=lambda a: a["path"],
        )
    if shared_files_patched:
        content["shared_files_patched"] = sorted(shared_files_patched)
    if eval_code_patched:
        content["eval_code_patched"] = sorted(eval_code_patched)
    if timed_out:
        content["timed_out"] = True
    if log_capture:
        content["log_capture"] = dict(log_capture)
    content.update(_resume_content(resume_keys))
    return make_evidence(
        kind="run_result",
        source=source,
        locator=result.run_id,
        content=content,
        confidence="observed",
        authority="execution",
        links=tuple(dict.fromkeys((*assumption_evidence_ids, *links))),
    )


RUN_ABORTED = "aborted"
RESUME_KEYS = (
    "resumed_from",
    "resume",
    "segments",
    "run_total",
    "discarded_epochs",
    "resume_trim_unavailable",
)
Interruption = Literal["signal", "stalled", "lost"]
INTERRUPTIONS: tuple[Interruption, ...] = ("signal", "stalled", "lost")
# abort_reason prefixes of interrupted segments recorded before the "interruption" key existed
_LEGACY_INTERRUPT_REASONS = ("KeyboardInterrupt", "Terminated", "killed: no run_result")


def log_capture_content(dropped_bytes: int, redraw_bytes: int) -> dict[str, int] | None:
    """The run_result "log_capture" value: bytes of tail output rotated away (not on disk)
    and bytes of carriage-return redraws collapsed; None when both are 0."""
    if dropped_bytes <= 0 and redraw_bytes <= 0:
        return None
    return {"dropped_bytes": int(dropped_bytes), "redraw_bytes": int(redraw_bytes)}


def _resume_content(keys: Mapping[str, Any] | None) -> dict[str, Any]:
    if not keys:
        return {}
    extra = sorted(set(keys) - set(RESUME_KEYS))
    if extra or not keys.get("resumed_from"):
        raise ValueError(
            f"resume keys need resumed_from and only {RESUME_KEYS}, got {sorted(keys)}"
        )
    return {k: keys[k] for k in RESUME_KEYS if k in keys}


def is_resumed_segment(content: Mapping[str, Any]) -> bool:
    """A run_result of a later segment of a resumed run (resumed_from = the previous segment's
    run_result): part of the same attempt, never a new one (breaker, ledger attempts)."""
    return bool(content.get("resumed_from"))


def is_interrupted_segment(content: Mapping[str, Any]) -> bool:
    """An aborted run_result of a segment stopped from outside the run: Ctrl-C / SIGTERM
    (signal), the stall watchdog (stalled) or a CLI that died with it (lost). Older records
    without the "interruption" key are recognised by their abort_reason."""
    if content.get("status") != RUN_ABORTED:
        return False
    if content.get("interruption") in INTERRUPTIONS:
        return True
    return str(content.get("abort_reason") or "").startswith(_LEGACY_INTERRUPT_REASONS)


def attempt_keys(records: Iterable[Evidence]) -> set[str]:
    """The runs that used a trial (breaker, ledger attempts, eval report): the run_id (else the
    evidence id) of every run_result that is not an interrupted segment. A run counts once
    however many segments it has (a resumed segment continues the same attempt); a run whose
    every segment was interrupted (signal / stalled / lost) uses no trial until one of its
    segments, or the run that restarts it, ends on its own. Its GPU hours always count."""
    return {str(ev.content.get("run_id") or ev.evidence_id) for ev in records
            if ev.kind == "run_result" and not is_interrupted_segment(ev.content)}  # fmt: skip


def make_aborted_run_evidence(
    *,
    claim_id: str,
    run_id: str,
    log_ref: str,
    config_digest: str,
    duration_s: float,
    reason: str,
    spec_faithful: bool,
    assumption_evidence_ids: tuple[str, ...],
    source: str,
    links: tuple[str, ...] = (),
    resume_keys: Mapping[str, Any] | None = None,
    interruption: Interruption | None = None,
    log_capture: Mapping[str, Any] | None = None,
) -> Evidence:
    """run_result evidence for a full run that was interrupted (Ctrl-C, an exception) before
    it produced a result: status "aborted", exit_code None, no metrics; never completed. The
    GPU time used so far is recorded so it counts toward the paper GPU-hour cap.
    resume_keys: as make_run_evidence (an aborted segment of a resumed run). interruption
    (signal | stalled | lost; key left out when None): stopped from outside the run, so it
    uses no trial by itself (attempt_keys). log_capture: as make_run_evidence."""
    if spec_faithful and assumption_evidence_ids:
        raise ValueError("spec_faithful=True is incompatible with assumption_evidence_ids")
    duration = max(0.0, duration_s)
    return make_evidence(
        kind="run_result",
        source=source,
        locator=run_id,
        content={
            "claim_id": claim_id,
            "run_id": run_id,
            "exit_code": None,
            "status": RUN_ABORTED,
            "abort_reason": reason,
            "metrics": {},
            "log_ref": log_ref,
            "config_digest": config_digest,
            "duration": round(duration, 1),
            "gpu_hours": round(duration / 3600.0, 4),
            "spec_faithful": spec_faithful,
            "assumptions_used": bool(assumption_evidence_ids),
            "diverged": False,
            **({"interruption": interruption} if interruption is not None else {}),
            **({"log_capture": dict(log_capture)} if log_capture else {}),
            **_resume_content(resume_keys),
        },
        confidence="observed",
        authority="execution",
        links=tuple(dict.fromkeys((*assumption_evidence_ids, *links))),
    )


def make_smoke_evidence(
    *,
    passed: bool,
    attempts: int,
    capped: bool,
    source: str,
    locator: str,
    details: Mapping[str, Any] | None = None,
    links: tuple[str, ...] = (),
) -> Evidence:
    """smoke_result evidence. passed/attempts/capped are what the ledger reads; `details`
    (signal, command, overrides, timing, parsed traceback, log_ref, attempt, ...) is added to
    the content as is and may not redefine those three keys. Without details the content (and
    id) is exactly {passed, attempts, capped}."""
    base: dict[str, Any] = {"passed": passed, "attempts": attempts, "capped": capped}
    extra = dict(details or {})
    clash = sorted(set(extra) & set(base))
    if clash:
        raise ValueError(f"smoke details may not redefine {clash}")
    return make_evidence(
        kind="smoke_result",
        source=source,
        locator=locator,
        content={**base, **extra},
        confidence="observed",
        authority="execution",
        links=links,
    )


# --- Ledger --------------------------------------------------------------------------------

NUM_RUNS_SETUP = "num_runs"


def paper_num_runs(evidence: Mapping[str, Evidence]) -> tuple[int, str] | None:
    """(num_runs, evidence_id) from the paper setup, if it states an integer > 0."""
    for ev in evidence.values():
        if ev.kind == "paper_setup" and ev.content.get("name") == NUM_RUNS_SETUP:
            try:
                n = int(str(ev.content.get("value")).strip())
            except ValueError:
                return None
            return (n, ev.evidence_id) if n > 0 else None
    return None


def protocol_faithful(completed_runs: int, num_runs: tuple[int, str] | None) -> bool:
    """Part of the spec-faithful rule, computed at read time: at least as many completed runs
    as the paper averaged over (no stated num_runs -> nothing to match)."""
    return num_runs is None or completed_runs >= num_runs[0]


class LedgerEntry(_Frozen):
    claim_id: str
    status: ClaimStatus
    fidelity: Fidelity | None = None  # only set when verified
    attempts: int
    best_run_evidence_id: str | None = None
    best_abs_error: float | None = None
    open_unknowns: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()  # claim evidence + its runs
    tolerance: Tolerance | None = None  # the tolerance used for this claim
    tolerance_evidence_id: str | None = None  # None: the ToleranceConfig fallback was used
    status_reason: str = ""  # why open: default-tolerance miss, plan_failed, awaiting_approval

    @model_validator(mode="after")
    def _fidelity_only_when_verified(self) -> Self:
        if (self.status == "verified") != (self.fidelity is not None):
            raise ValueError("fidelity must be set iff status is verified")
        return self


class _RunView(BaseModel):
    """Read-only view of run_result content (other ExperimentResult fields ignored)."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    claim_id: str
    run_id: str | None = None
    exit_code: int | None  # None: aborted run (never completed)
    metrics: dict[str, float | None]
    spec_faithful: bool
    assumptions_used: bool
    diverged: bool
    shared_files_patched: tuple[str, ...] = ()  # rules/frozen.py: caps the claim at inferred
    eval_code_patched: tuple[str, ...] = ()  # an approved eval-code patch: the same cap
    resumed_from: str | None = None  # a later segment of a resumed run: at most inferred
    status: str | None = None  # "aborted" for an aborted run
    interruption: str | None = None  # signal | stalled | lost (aborted from outside)
    abort_reason: str | None = None


class _Run(_Frozen):
    evidence_id: str
    view: _RunView

    @property
    def faithful(self) -> bool:
        return self.view.spec_faithful and not self.view.assumptions_used

    @property
    def shared_patched(self) -> bool:
        return bool(self.view.shared_files_patched or self.view.eval_code_patched)

    @property
    def resumed(self) -> bool:
        return self.view.resumed_from is not None

    @property
    def interrupted(self) -> bool:
        return is_interrupted_segment(self.view.model_dump())


def integrity_failed_runs(records: Sequence[Evidence]) -> frozenset[str]:
    """run ids an eval_integrity_fail marks invalid: a frozen eval file / region had changed,
    so such a run is never scored (whatever run_result says)."""
    return frozenset(str(ev.content["run_id"]) for ev in records
                     if ev.kind == "eval_integrity_fail" and ev.content.get("run_id"))  # fmt: skip


def _parse_run(ev: Evidence) -> _Run:
    try:
        view = _RunView.model_validate(ev.content)
    except ValidationError as e:
        raise ValueError(f"malformed run_result evidence {ev.evidence_id}: {e}") from e
    return _Run(evidence_id=ev.evidence_id, view=view)


def _metric_value(run: _Run, metric: str) -> float | None:
    """The claim metric if the run completed: exit 0 and the claimed metric present and finite.

    `diverged` (any non-finite metric) is informational and does not affect completion.
    """
    v = run.view
    if v.exit_code != 0:
        return None
    value = v.metrics.get(metric)
    if value is None or not math.isfinite(value):
        return None
    return value


def _is_failed_capped_smoke(ev: Evidence) -> bool:
    return ev.content.get("capped") is True and ev.content.get("passed") is False


# failure patterns (rules/classify.py; data stage: data_stage_failed) that mean a missing
# external resource (data, weights, licences): the only stage stops that block a claim. Today
# only data has one.
EXTERNAL_RESOURCE_PATTERNS = frozenset({"missing_data_path", "gated_model_access"})
STAGE_KINDS = ("smoke_result", "data_stage_failed")


def stage_stop(records: Sequence[Evidence]) -> Evidence | None:
    """The newest stage outcome (smoke_result or data_stage_failed, file order) when it
    stopped the repo before planning: a data_stage_failed, or a smoke_result that failed at its
    cap. An older stop that a later smoke superseded (e.g. after a critic patch) stops nothing."""
    last = next((ev for ev in reversed(records) if ev.kind in STAGE_KINDS), None)
    if last is None:
        return None
    return last if last.kind == "data_stage_failed" or _is_failed_capped_smoke(last) else None


def _norm(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def blocked_reason(stop: Evidence, claims: Sequence[ResultClaim], claim: ResultClaim) -> str | None:
    """Why `claim` is blocked by this stage stop, or None (the stop leaves it open). Only a
    missing external resource blocks (failure_pattern in EXTERNAL_RESOURCE_PATTERNS). A data
    stage failure blocks the claims on its datasets (all claims when none of them names one:
    the data stage stops the whole repo); a smoke stop blocks every claim (reason "")."""
    c = stop.content
    if c.get("failure_pattern") not in EXTERNAL_RESOURCE_PATTERNS:
        return None
    if stop.kind != "data_stage_failed":
        return ""
    if c.get("failure_pattern") == "gated_model_access":  # a gated HF model: every claim
        models = ", ".join(str(m) for m in c.get("models") or []) or "?"
        return f"gated_model_access: {models} (no HF_TOKEN, or licence not accepted)"
    names = [str(n) for n in c.get("datasets") or []]
    wanted = {_norm(n) for n in names}
    if wanted and any(_norm(x.dataset) in wanted for x in claims):
        if _norm(claim.dataset) not in wanted:
            return None
    return (f"missing_external_resource: dataset {', '.join(names) or '?'} "
            f"({c.get('check')}: {str(c.get('detail', ''))[:160]})")  # fmt: skip


AWAITING_APPROVAL = "awaiting_approval"
PLAN_FAILED = "plan_failed"
NOT_PLANNED = "not_planned"
BUDGET_EXHAUSTED = "budget_exhausted"
RUN_FAILED = "run_failed"
INTERNAL_ERROR = "internal_error"


def retracted_answer_ids(evidence: Iterable[Evidence]) -> frozenset[str]:
    """human_input ids a human retracted (answer_retracted)."""
    return frozenset(str(ev.content.get("retracts")) for ev in evidence
                     if ev.kind == "answer_retracted")  # fmt: skip


def runs_using_retracted(evidence: Mapping[str, Evidence]) -> frozenset[str]:
    """run_result ids whose run plan took a value from a retracted human answer (an arg or
    resolved unknown citing it): such a run is no longer spec-faithful."""
    gone = retracted_answer_ids(evidence.values())
    if not gone:
        return frozenset()
    out = set()
    for ev in evidence.values():
        if ev.kind != "run_result":
            continue
        for eid in ev.links:
            plan = evidence.get(eid)
            if (
                plan is not None
                and plan.kind == "run_plan"
                and any(g in json.dumps(plan.content, sort_keys=True) for g in gone)
            ):
                out.add(ev.evidence_id)
    return frozenset(out)


def current_crash(records: Sequence[Evidence], claim_id: str) -> Evidence | None:
    """The claim's newest claim_crashed when no run_result, preflight or gpu_reserved of it
    follows (store order): its newest worker died of an unexpected exception."""
    hit: Evidence | None = None
    for ev in records:
        if ev.content.get("claim_id") != claim_id:
            continue
        if ev.kind == "claim_crashed":
            hit = ev
        elif ev.kind in ("run_result", "preflight", "gpu_reserved"):
            hit = None
    return hit


def crash_reason(crash: Evidence) -> str:
    """run_failed: internal_error when the worker died during its run (phase run), else
    not_planned: internal_error."""
    head = RUN_FAILED if crash.content.get("phase") == "run" else NOT_PLANNED
    return f"{head}: {INTERNAL_ERROR}"


def plan_failure_reason(why: str) -> str:
    """How a plan failure is shown: "plan_failed: <why>", except a reason that already says
    not_planned (the rules-only baseline's, e.g. "not_planned: baseline_no_command"), kept."""
    return why if why.startswith(f"{NOT_PLANNED}: ") else f"{PLAN_FAILED}: {why}"


def no_entrypoint_record(records: Sequence[Evidence]) -> Evidence | None:
    """The newest no_entrypoint record when it is newer than the newest subtask B output of
    the same source (a later configure that found candidates supersedes it)."""
    last = None
    for ev in records:
        if ev.kind == "no_entrypoint":
            last = ev
        elif last is not None and ev.kind == "entrypoints" and ev.source == last.source:
            last = None
    return last


def not_planned_reason(records: Sequence[Evidence]) -> str:
    """Why the claims of a store that never planned (no tolerance evidence) have no plan:
    "not_planned: <stop>" from the newest stage outcome (file order): a data stage failure ->
    data_failed (<check>); a failed, capped smoke -> its stop_reason (needs_human_unattended,
    budget_exhausted for a token-budget stop, or smoke_cap (<stop_reason>)); a pending
    critic-patch request -> awaiting_approval; a passed smoke -> plan not run."""
    last = next((ev for ev in reversed(records) if ev.kind in STAGE_KINDS), None)
    if last is None:
        if (ne := no_entrypoint_record(records)) is not None:
            return f"{NOT_PLANNED}: {str(ne.content.get('reason', 'no_entrypoint'))[:200]}"
        return f"{NOT_PLANNED}: no smoke run"
    if last.kind == "data_stage_failed":
        c = last.content
        return f"{NOT_PLANNED}: data_failed ({c.get('check')}: {str(c.get('detail', ''))[:160]})"
    if _is_failed_capped_smoke(last):
        stop = last.content.get("stop_reason")
        if stop == "needs_human_unattended":
            return f"{NOT_PLANNED}: needs_human_unattended"
        if stop == "budget":
            return f"{NOT_PLANNED}: {BUDGET_EXHAUSTED}"
        return f"{NOT_PLANNED}: smoke_cap" + (f" ({stop})" if stop else "")
    if last.content.get("passed"):
        return f"{NOT_PLANNED}: smoke passed, plan not run"
    decided = {str(ev.content.get("request_id")) for ev in records
               if ev.kind == "approval_decision" and ev.authority == "human"}  # fmt: skip
    if any(ev.kind == "approval_request" and ev.evidence_id not in decided for ev in records):
        return f"{NOT_PLANNED}: {AWAITING_APPROVAL}"
    return f"{NOT_PLANNED}: smoke not finished"


def unplanned_ledger(
    claims: Sequence[ResultClaim],
    records: Sequence[Evidence],
    unknowns: Mapping[str, UnknownState],
) -> dict[str, LedgerEntry]:
    """The ledger of a store whose claims were never planned (no pre-registered tolerance):
    every claim open, status_reason not_planned_reason (no run can exist without a plan);
    blocked instead when the data stage or the smoke stopped on a missing external resource
    (blocked_reason), or on a stored triage finding (D59: "triage: <primary> (also: ...)")."""
    why = not_planned_reason(records)
    stop = stage_stop(records)
    no_entry = no_entrypoint_record(records) if why.startswith(f"{NOT_PLANNED}: no_entry") else None
    out: dict[str, LedgerEntry] = {}
    for c in claims:
        blocked = None if stop is None else blocked_reason(stop, claims, c)
        reasons, triage_ids = stored_claim_triage(records, c.claim_id)
        if reasons:  # D59: a code triage finding blocks the claim (primary reason first)
            blocked = triage_status_reason(reasons)
        status: ClaimStatus = "open" if blocked is None else "blocked"
        opened = tuple(sorted(uid for uid, st in unknowns.items() if st.status == "open"
                              and (not st.claim_ids or c.claim_id in st.claim_ids)))  # fmt: skip
        ids = tuple(ev.evidence_id for ev in records if ev.kind == "paper_claim"
                    and ev.content.get("claim_id") == c.claim_id) + triage_ids  # fmt: skip
        if blocked is None and no_entry is not None:  # open(no_entrypoint): the inventory
            ids += (no_entry.evidence_id, *no_entry.links)
        out[c.claim_id] = LedgerEntry(claim_id=c.claim_id, status=status, attempts=0,
                                      open_unknowns=opened, evidence_ids=ids,
                                      status_reason=blocked or why)  # fmt: skip
    return out


def pending_full_run(records: Sequence[Evidence], claim_id: str) -> str | None:
    """The id of the claim's full_run approval_request that no human decided yet and no
    run_result of the claim followed (file order); None otherwise. Only a human decision
    decides it: an automated answer (approval_automated) leaves it pending."""
    decided = {str(ev.content.get("request_id")) for ev in records
               if ev.kind == "approval_decision" and ev.authority == "human"}  # fmt: skip
    pending: str | None = None
    for ev in records:
        c = ev.content
        if (ev.kind == "approval_request" and c.get("action") == "full_run"
                and c.get("subject") == claim_id):  # fmt: skip
            pending = None if ev.evidence_id in decided else ev.evidence_id
        elif ev.kind == "run_result" and c.get("claim_id") == claim_id:
            pending = None
    return pending


# D70: a tolerance counts only when written before any output that can carry a claim's
# value exists in the store: a run_result, a whole-notebook run, or a notebook smoke (an
# eval-only notebook's smoke can execute every cell and is reused as the claims' run). A
# script smoke is a budgeted partial run (1 epoch / time box), not an output.
OUTPUT_KINDS = frozenset({"notebook_run", "run_result"})


def is_output(ev: Evidence) -> bool:
    return ev.kind in OUTPUT_KINDS or (
        ev.kind == "smoke_result" and isinstance(ev.content.get("notebook"), Mapping)
    )


def outputs_exist(evidence: Mapping[str, Evidence]) -> bool:
    """An output that can carry a claim's value is stored (is_output): a tolerance written
    now would be chosen after outputs could be seen (D70: rejected)."""
    return any(is_output(ev) for ev in evidence.values())


def first_output_position(evidence: Mapping[str, Evidence]) -> int | None:
    return next((i for i, ev in enumerate(evidence.values()) if is_output(ev)), None)


TOLERANCE_RULE_VERSION = "D70"  # D74: the tolerance rule a re-registration was derived by


def _is_claim_tolerance(ev: Evidence, claim: ResultClaim) -> bool:
    c = ev.content
    return (ev.kind == "tolerance" and c.get("claim_id") == claim.claim_id
            and c.get("metric") == claim.metric and c.get("value") == claim.value)  # fmt: skip


def _bound(ev: Evidence) -> float | None:
    """The record's abs bound (None: no bound, or a relative one)."""
    a = ev.content.get("abs")
    if is_unknown_tolerance(ev) or ev.content.get("rel") is not None:
        return None
    return float(a) if isinstance(a, (int, float)) and math.isfinite(a) else None


def tighter_rule_tolerance(ev: Evidence, claim: ResultClaim, current: Evidence) -> str | None:
    """D74: why a tolerance record written after outputs exist does NOT tighten `current`
    (None: it does). Accepted only if rule-derived by the current rule (authority rule,
    rule_version == TOLERANCE_RULE_VERSION, and its bound is what pre_registered_tolerance
    gives for the claim with the default_abs it states) AND strictly smaller than current's
    bound. Never looser; a hand-written or other-version record never counts."""
    c = ev.content
    if ev.authority != "rule" or c.get("rule_version") != TOLERANCE_RULE_VERSION:
        return f"not derived by the current tolerance rule ({TOLERANCE_RULE_VERSION})"
    d = c.get("default_abs")
    if not isinstance(d, (int, float)) or isinstance(d, bool):
        return "no default_abs stated: cannot re-derive the bound"
    tol, _, _ = pre_registered_tolerance(claim, float(d))
    new = _bound(ev)
    if tol is None or new is None or tol.rel is not None or not math.isclose(tol.abs, new):
        return f"bound {c.get('abs')} is not what the rule gives ({tol})"
    old = _bound(current)
    if old is None:
        return "the registered tolerance has no abs bound to tighten"
    if not new < old:
        return f"bound {new:g} is not strictly smaller than the registered {old:g}"
    return None


def stored_tolerance_evidence(
    evidence: Mapping[str, Evidence], claim: ResultClaim
) -> Evidence | None:
    """The claim's tolerance evidence in force (same claim_id, metric and value); None if
    there is none. D70: the pre-registered one is the first record appended before the
    store's first output (is_output); with no such record there is none. D74: a record
    written after outputs exist counts only when it tightens the one in force
    (tighter_rule_tolerance); the newest valid one wins, the old records stay."""
    current: Evidence | None = None
    late = False
    for ev in evidence.values():
        if is_output(ev):
            late = True
            if current is None:
                return None
            continue
        if not _is_claim_tolerance(ev, claim):
            continue
        if current is None:
            current = ev
        elif late and tighter_rule_tolerance(ev, claim, current) is None:
            current = ev
    return current


TOLERANCE_DEFAULT_MISS = "tolerance_default: miss against a default tolerance, not the paper's"


def is_default_tolerance(tolerance: Evidence) -> bool:
    """A pre-registered tolerance with no paper std (sigma None): the default bound."""
    return (tolerance.kind == "tolerance" and tolerance.content.get("sigma") is None
            and not is_unknown_tolerance(tolerance))  # fmt: skip


def is_unknown_tolerance(tolerance: Evidence) -> bool:
    """D70: no bound was registered (no paper std, unit not % or a fraction)."""
    return tolerance.kind == "tolerance" and tolerance.content.get("unknown") is True


TOLERANCE_UNKNOWN_REASON = "tolerance_unknown: no pre-registered bound (unit unknown)"


def tolerance_unknowns(records: Sequence[Evidence]) -> list[Any]:
    """UnknownOpened tolerance_<claim_id> for each unknown-tolerance record (caller dedups)."""
    from reproducer.domain.unknowns import UnknownOpened, unknown_id_for

    out = []
    for ev in records:
        if is_unknown_tolerance(ev):
            name = TOLERANCE_UNKNOWN.format(claim_id=ev.content["claim_id"])
            out.append(UnknownOpened(unknown_id=unknown_id_for(name), name=name,
                                     claim_ids=(str(ev.content["claim_id"]),),
                                     evidence_id=ev.evidence_id))  # fmt: skip
    return out


def human_tolerance(
    evidence: Mapping[str, Evidence], unknowns: Mapping[str, UnknownState], claim: ResultClaim
) -> float | None:
    """A human answer resolving tolerance_<claim_id> with an abs bound (a number >= 0),
    counted only when its evidence was stored before the first run output (D70)."""
    from reproducer.domain.unknowns import unknown_id_for

    st = unknowns.get(unknown_id_for(TOLERANCE_UNKNOWN.format(claim_id=claim.claim_id)))
    if st is None or st.status != "resolved" or st.evidence_id not in evidence:
        return None
    try:
        v = float(str(st.value))
    except (TypeError, ValueError):
        return None
    pos = list(evidence).index(st.evidence_id)
    first = first_output_position(evidence)
    ok = math.isfinite(v) and v >= 0 and (first is None or pos < first)
    return v if ok else None


def stored_tolerance(
    evidence: Mapping[str, Evidence], claim: ResultClaim
) -> tuple[Tolerance, str] | None:
    """stored_tolerance_evidence as (tolerance, evidence_id); None if there is none."""
    ev = stored_tolerance_evidence(evidence, claim)
    if ev is None:
        return None
    if is_unknown_tolerance(ev):  # no bound: compute_ledger never lets a run pass on it
        return Tolerance(abs=0.0), ev.evidence_id
    return Tolerance(abs=ev.content.get("abs"), rel=ev.content.get("rel")), ev.evidence_id


def compute_ledger(
    claims: tuple[ResultClaim, ...],
    evidence: Mapping[str, Evidence],
    unknowns: Mapping[str, UnknownState],
    tolerance: ToleranceConfig,
    max_tries: int = 3,
    confirmed_runs: AbstractSet[str] = frozenset(),
    plan_failures: Mapping[str, str] | None = None,
) -> dict[str, LedgerEntry]:
    """Per-claim status. Precedence: verified > contradicted > open (not planned / awaiting
    approval) > blocked > open.

    plan_failures (claim_id -> why it has no current plan): such a claim is open with
    status_reason "plan_failed: <why>", never blocked. A claim whose full run waits for a
    human decision (pending full_run approval_request, no run after it) is open with
    status_reason "awaiting_approval: ...". No run and the newest stage outcome stopped the
    repo (stage_stop: a data stage failure, or a smoke failed at its cap): blocked if it
    stopped on a missing external resource (blocked_reason: data, weights, licences), else
    open with status_reason not_planned_reason (e.g. "not_planned: smoke_cap (max_critic)").

    A run counts as spec-faithful only if its evidence says so (spec_faithful, no assumptions)
    AND the claim has at least the paper's num_runs completed runs (protocol_faithful). This
    holds for the verified fidelity and for the all-faithful condition of contradicted.
    confirmed_runs: run_result ids whose only cause of infidelity was assumed values that were
    later resolved to exactly those values (evaluate.confirmed_run_ids); they count as
    spec-faithful. A run whose patch stack edited a shared train/eval file
    (shared_files_patched) or ran a human-approved eval-code patch (eval_code_patched) never
    does: its claim is verified at most as inferred.

    Frozen eval code: a run_result whose run_id an eval_integrity_fail names is ignored (not
    scored, not an attempt).

    Resumed runs (is_resumed_segment): a later segment's run_result is scored but is not a
    new attempt; a claim verified by one is at most inferred (the run restarted from a
    checkpoint, evaluate: protocol reasons). An interrupted segment (is_interrupted_segment:
    Ctrl-C / SIGTERM, the stall watchdog, a lost CLI) uses no trial by itself: a run counts
    once, when one of its segments ends on its own (attempt_keys).

    Tolerance: the claim's pre-registered tolerance evidence; `tolerance` (the config) is only
    the fallback for a claim without one. The entry records which was used. A pre-registered
    DEFAULT tolerance (sigma None: the paper states no std) is a guessed bound, so a claim
    verified with it is inferred (evaluate: reason tolerance_default), and a claim missing it
    is never contradicted: it stays open (status_reason TOLERANCE_DEFAULT_MISS); works on old
    stores.

    D59: a claim whose value was read off a figure (quote None) has no spec-faithful run: it
    is verified at most as inferred and never contradicted.

    Smoke blocking is per paper/repo; scope by repo@commit when multiple code_links are
    supported.
    """
    records = list(evidence.values())
    invalid = integrity_failed_runs(records)
    runs_all = [_parse_run(ev) for ev in records if ev.kind == "run_result"
                and str(ev.content.get("run_id")) not in invalid]  # fmt: skip
    stop = stage_stop(records)
    unplanned = plan_failures or {}
    num_runs = paper_num_runs(evidence)
    retracted = runs_using_retracted(evidence)  # a retracted answer no longer backs a run

    ledger: dict[str, LedgerEntry] = {}
    for claim in claims:
        cid = claim.claim_id
        stored = stored_tolerance(evidence, claim)
        tol = stored[0] if stored else tolerance.tolerance_for(claim)
        tol_default = stored is not None and is_default_tolerance(evidence[stored[1]])
        tol_unknown = stored is not None and is_unknown_tolerance(evidence[stored[1]])
        if tol_unknown and (h := human_tolerance(evidence, unknowns, claim)) is not None:
            tol, tol_unknown = Tolerance(abs=h), False  # answered before any output
        claim_ev_ids = [
            ev.evidence_id
            for ev in records
            if ev.kind == "paper_claim" and ev.content.get("claim_id") == cid
        ]
        runs = [r for r in runs_all if r.view.claim_id == cid]
        open_unknowns = tuple(
            sorted(
                uid
                for uid, st in unknowns.items()
                if st.status == "open" and (not st.claim_ids or cid in st.claim_ids)
            )
        )

        # (run, abs_error, within) for completed runs only
        completed: list[tuple[_Run, float, bool]] = []
        for r in runs:
            ours = _metric_value(r, claim.metric)
            if ours is not None:  # an unknown tolerance never passes (no bound)
                within = not tol_unknown and within_tolerance(ours, claim.value, tol)
                completed.append((r, abs(ours - claim.value), within))

        from_figure = claim.from_figure  # D59: a figure value is at most inferred

        def faithful(r: _Run, from_figure: bool = from_figure) -> bool:
            # a shared-file / eval-code patch: at most inferred
            return ((r.faithful or r.evidence_id in confirmed_runs) and not r.shared_patched
                    and not r.resumed and r.evidence_id not in retracted
                    and not from_figure)  # fmt: skip

        attempts = {r.view.run_id or r.evidence_id for r in runs if not r.interrupted}

        best = min(completed, key=lambda c: (c[1], c[0].evidence_id), default=None)
        passing = [c for c in completed if c[2]]
        protocol_ok = protocol_faithful(len(completed), num_runs)

        status: ClaimStatus
        fidelity: Fidelity | None = None
        status_reason = ""
        if passing:
            chosen = min(passing, key=lambda c: (not faithful(c[0]), c[1], c[0].evidence_id))
            status = "verified"
            spec = faithful(chosen[0]) and protocol_ok and not tol_default
            fidelity = "spec_faithful" if spec else "inferred"
        elif (
            len(attempts) >= max_tries
            and completed
            and all(faithful(c[0]) for c in completed)
            and protocol_ok
            and any(not c[2] for c in completed)
            and not open_unknowns
        ):
            if tol_default:  # a guessed bound cannot contradict the paper
                status, status_reason = "open", TOLERANCE_DEFAULT_MISS
            else:
                status = "contradicted"
        elif tol_unknown and completed:  # D70: no bound -> neither verified nor contradicted
            status, status_reason = "open", TOLERANCE_UNKNOWN_REASON
        elif not runs and (tri := stored_claim_triage(records, cid))[0]:  # D59: code triage
            status, status_reason = "blocked", triage_status_reason(tri[0])
            claim_ev_ids += list(tri[1])
        elif cid in unplanned:  # a reason that already says not_planned (the rules-only
            # baseline's, e.g. "not_planned: baseline_no_command") is kept as it is
            status, status_reason = "open", plan_failure_reason(unplanned[cid])
        elif (crash := current_crash(records, cid)) is not None:
            status, status_reason = "open", crash_reason(crash)
        elif current_budget_stop(records, cid) is not None:
            status, status_reason = "open", f"{NOT_PLANNED}: {BUDGET_EXHAUSTED}"
        elif (req := pending_full_run(records, cid)) is not None:
            status = "open"
            status_reason = f"{AWAITING_APPROVAL}: full run request {req[:12]} (see `queue`)"
        elif not runs and stop is not None:
            blocked = blocked_reason(stop, claims, claim)
            status = "open" if blocked is None else "blocked"
            status_reason = not_planned_reason(records) if blocked is None else blocked
        else:
            status = "open"

        ledger[cid] = LedgerEntry(
            claim_id=cid,
            status=status,
            fidelity=fidelity,
            attempts=len(attempts),
            best_run_evidence_id=best[0].evidence_id if best else None,
            best_abs_error=best[1] if best else None,
            open_unknowns=open_unknowns,
            evidence_ids=(*claim_ev_ids, *(r.evidence_id for r in runs)),
            tolerance=tol,
            tolerance_evidence_id=stored[1] if stored else None,
            status_reason=status_reason,
        )
    return ledger
