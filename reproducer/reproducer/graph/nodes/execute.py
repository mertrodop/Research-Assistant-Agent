"""Execute node (M3-S3): pre-flight + full runs of the current RunPlans. No LLM but the critic.

Per current plan (orchestrator.load_current_plans; mapping order):
  0. run digest = smoke_input_digest(image tag, fix state, critic patch stack, full command):
     everything that determines the run's inputs. A plan whose run digest already has a
     COMPLETED run_result (exit 0 and the claim metric present and finite) is skipped; an
     incomplete one is resumed or re-run (0b).
  0b. resume (graph/nodes/resume.py, domain/resume_scan.py): resume_support evidence (the
     entrypoint's resume flag, checkpoint path pattern and kind last | best; links the
     run_plan). When the claim's latest run with this run digest was killed / aborted / timed
     out and the entrypoint supports resume and the checkpoint exists in that run's kept
     working copy, the run continues in the SAME run dir and working copy with the repo's
     resume flag added (override source repo, reason resume; never a code patch): the
     integrity check of the kept copy runs first (a mismatch: the existing fail path, never
     resumed), then run_resumed {run_id, from_checkpoint, epoch, checkpoint kind} is recorded.
     Else a fresh run with run_restarted {reason: no_resume_flag | no_checkpoint_found |
     eval_integrity_fail}. Accounting: every segment writes its own run_result (its own
     duration / gpu_hours, so the paper sums count every segment once); a later segment
     carries resumed_from (the previous segment's run_result), segments and run_total (the
     summed duration / GPU hours of the run) and is not a new attempt (breaker, ledger). The
     pre-flight estimate of a resumed segment covers the remaining epochs only; the per-run
     cap applies to the earlier segments + the estimate. The metric is read from the
     segments' logs in order.
  1. pre-flight: the smoke loop (graph/nodes/smoke.py) on the PLAN's rendered command with the
     budget overrides (the int epoch-count argument -> 1, smoke_plan.epoch_args; none ->
     a time-boxed smoke); failures go through the usual classify -> known fix /
     critic routing, bounded by the caps counted from stored evidence. A stored PASSED smoke
     with the same smoke input digest (same image, fix state, patches and command) is reused.
     Estimate: gpu_hours = (sec_per_epoch * planned_epochs + eval_overhead) / 3600 with
     planned_epochs = the effective epoch argument (plan arg, else the argparse default) and
     eval_overhead = planned_epochs * (smoke wall time - sec_per_epoch) when the timing came
     from a tqdm bar (the repo evaluates after every epoch; start-up is counted too, so the
     estimate errs high), else 0 (wall timing already includes it).
     Caps: REPRODUCER_RUN_GPU_HOURS (default 4) per run; REPRODUCER_PAPER_GPU_HOURS (default
     10) per paper minus the gpu_hours of the stored run_result evidence. Decision: run |
     skip_cap | skip_smoke_failed, stored as `preflight` evidence (authority execution,
     observed; links: run_plan + smoke_result).
  2. execute (decision run): fresh per-run copy (clone + patch stack + prep dirs), the full
     command (+ known-fix overrides, e.g. a halved batch) in the locked-down container
     (docker_runner: network none, data read-only, GPU), timeout = min(run cap, 1.5 x estimate
     + 10 min). Progress (epoch k/N) goes to stderr. After exit the repo's output dirs (the fix
     state's prep dirs, e.g. logs/, checkpoints/, plus the output dirs the entrypoint declares
     through argparse, e.g. -c/--checkpoint 'checkpoint': domain/run_outputs.py, the command's
     value else the default) are copied to <run dir>/artifacts (without checkpoint files with
     no_checkpoints) BEFORE the working copy is deleted. Files over MAX_ARTIFACT_BYTES (50 MB)
     are not copied, only listed (run_result "artifacts_not_copied": [{path, bytes}]).
  3. metric: extract_metric(log, plan.metric_source) -> raw, convert -> value; ExperimentResult
     metrics {claim.metric: value, "raw:<name>": raw}; a nonzero exit, a timeout or a missing /
     unconvertible metric leaves the claim metric out (not completed).
  4. run_result evidence (ledger.make_run_evidence). spec_faithful = plan.is_spec_faithful
     AND no env deviation AND no plan deviation AND no known-fix deviation AND no critic patch
     AND no assumption evidence (the plan's open-unknown assumptions + env assumptions).
     config_digest = the run digest; links = assumption evidence + run_plan + preflight.
     The ledger is never written here (S4).
  2b. human approval (decision run only; domain/approval.py, env REPRODUCER_APPROVAL): when
     the policy gates the run (default: estimate_h >= REPRODUCER_APPROVE_GPU_HOURS), an
     approval_request (input digest over claim + run digest; links the preflight) is filed
     once and the claim is awaiting_approval (nothing executed). A rejected request leaves
     the claim open (rejected_by_human: <note>); an approved one runs. A pre-flight whose
     critic patch awaits approval is awaiting_approval too.
  4b. run_curve: for a run that exited 0, its curve summary (per-epoch CSV artifact, else the
     metric lines of the log) as run_curve evidence (graph/nodes/diagnose.py); for a crashed
     or diverged run with points, a partial one (content partial: true).
  4c. log + stall watchdog (docker_runner.run_container, providers/run_log.py): the full
     run's log keeps only the final state of "\r"-redrawn lines and a rolling tail on disk
     (head + tail; bytes rotated away / collapsed -> run_result log_capture); a heartbeat
     records the last output. No output for REPRODUCER_STALL_MINUTES (default 10; 0 = off)
     while the GPU stays at or below REPRODUCER_STALL_GPU_UTIL % (default 5; nvidia-smi, a
     failed query means output only) -> the container is stopped, an aborted run_result
     (interruption "stalled") and run_stalled {run_id, last epoch seen, idle_minutes} are
     written, the working copy is kept and the next invocation resumes it. Interrupted
     segments (signal / stalled / lost) use no trial by themselves (ledger.attempt_keys).
  5. abort: if the full run is interrupted (Ctrl-C, SIGTERM to the CLI, an exception) before
     its run_result is written, then in a finally block, and the interruption is re-raised
     afterwards (Ctrl-C / SIGTERM also record run_interrupted {run_id, last epoch seen}; the
     working copy of a started run that was interrupted or timed out is kept for a resume,
     every other one is deleted):
     - after the container was started (the runner was called): a run_result with status
       "aborted" (exit_code None, never completed) and the duration / gpu_hours so far. It
       is a run attempt and counts toward the paper cap.
     - before that (workdir copy, patches, integrity check, image check): a `setup_failed`
       note naming the stage. Not a run_result: no attempt, 0 GPU hours.
  6. frozen eval code (rules/frozen.py, graph/nodes/frozen.py): the working copy never gets
     a patch to a frozen file without a patch_approved record (prepare_workdir); after the
     patches are applied, the frozen files and eval regions are re-hashed against the
     expected state: the manifest + ONLY the human-approved eval diffs. A mismatch writes
     eval_integrity_fail and the run never starts (nothing to score). A patch stack touching
     a shared train/eval file marks the run_result (shared_files_patched), as does an
     approved eval-code patch (eval_code_patched): the ledger caps its claim at inferred.
"""

from __future__ import annotations

import datetime
import math
import os
import re
import shlex
import shutil
import signal
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from reproducer.domain.approval import (
    ApprovalPolicy,
    GateResult,
    approval_request_evidence,
    file_request,
    gate,
    policy_from_env,
    request_digest,
    unattended_rejection_evidence,
)
from reproducer.domain.contracts import (
    ArgOption,
    ExperimentResult,
    ResultClaim,
    find_option,
)
from reproducer.domain.device import corrections, run_device
from reproducer.domain.env_rules import env_plan_to_evidence
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.gpu_budget import (
    REFUSED_KIND,
    RELEASED_KIND,
    RESERVED_KIND,
    check_reservation,
    open_reservations,
    reserved_hours,
    stale_reservations,
    used_hours,
)
from reproducer.domain.hf_assets import pinned_revisions
from reproducer.domain.ledger import (
    log_capture_content,
    make_aborted_run_evidence,
    make_run_evidence,
)
from reproducer.domain.metric_format import metric_decimals
from reproducer.domain.resume_scan import has_epoch_headers, last_epoch_seen, trim_after_epoch
from reproducer.domain.run_outputs import declared_output_dirs
from reproducer.domain.run_plan import (
    convert,
    extract_metric,
    metric_direction,
    raw_metric_name,
)
from reproducer.domain.smoke_plan import epoch_args, plan_smoke
from reproducer.domain.triage import (
    stored_claim_triage,
)
from reproducer.domain.unknowns import Assumption, UnknownState, fold_unknowns
from reproducer.graph.nodes.diagnose import CurveSpec, record_run_curve, wants_curve
from reproducer.graph.nodes.fixes import make_rule_fn
from reproducer.graph.nodes.frozen import (
    ClaimMetric,
    approved_eval_diffs,
    ensure_claim_manifest,
    eval_integrity_fail_evidence,
    stored_manifest,
    workdir_mismatches,
)
from reproducer.graph.nodes.orchestrator import (
    PlannedClaim,
    load_current_plans,
)
from reproducer.graph.nodes.resume import (
    Restart,
    Resume,
    cleanup_abandoned_workdirs,
    decide_resume,
    latest_incomplete_run,
    record_lost_segment,
    record_resume_support,
    remaining_epochs,
    run_interrupted_evidence,
    run_restarted_evidence,
    run_resumed_evidence,
    run_stalled_evidence,
    write_meta,
)
from reproducer.graph.nodes.smoke import (
    Iteration,
    SmokeSetup,
    make_build,
    prepare_smoke,
    record_iteration,
    smoke_loop,
)
from reproducer.graph.routing import MAX_KNOWN_FIXES
from reproducer.providers.docker_runner import (
    STALL_GPU_MAX_PCT,
    RunResult,
    new_run_dir,
    prepare_workdir,
    reap_container,
)
from reproducer.providers.run_log import read_log
from reproducer.providers.store import RunStore, budget_lock, make_ref
from reproducer.rules.frozen import FrozenManifest, shared_touched
from reproducer.rules.known_fixes import FixState, smoke_input_digest

RUN_CAP_ENV = "REPRODUCER_RUN_GPU_HOURS"
PAPER_CAP_ENV = "REPRODUCER_PAPER_GPU_HOURS"
DEFAULT_RUN_CAP_H = 4.0
DEFAULT_PAPER_CAP_H = 10.0
TIMEOUT_FACTOR = 1.5
TIMEOUT_SLACK_S = 600.0
PROGRESS_EVERY_S = 30.0
STALL_MINUTES_ENV = "REPRODUCER_STALL_MINUTES"
STALL_GPU_ENV = "REPRODUCER_STALL_GPU_UTIL"
DEFAULT_STALL_MINUTES = 10.0
CHECKPOINT_PATTERNS = ("*.pt", "*.pth", "*.pth.tar", "*.ckpt")
MAX_ARTIFACT_BYTES = 50 * 1024 * 1024  # larger files are listed, not copied

Decision = Literal["run", "skip_cap", "skip_smoke_failed"]
SetupStage = Literal["prepare_workdir", "integrity_check", "image_check"]


class RunSetupError(RuntimeError):
    """The full run could not be started (e.g. its image is missing)."""


class EvalIntegrityError(RunSetupError):
    """A frozen eval file / region differs from the manifest: the run is invalid."""


Runner = Callable[..., RunResult]


def stall_from_env(env: Mapping[str, str]) -> tuple[float | None, float]:
    """(stall_s or None when off, GPU utilization % at or below which the GPU counts as idle):
    REPRODUCER_STALL_MINUTES (default 10; 0 = off), REPRODUCER_STALL_GPU_UTIL (default 5)."""

    def num(name: str, default: float) -> float:
        raw = env.get(name, "").strip()
        if not raw:
            return default
        try:
            v = float(raw)
        except ValueError:
            raise ValueError(f"{name} must be a number, got {raw!r}") from None
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"{name} must be >= 0, got {raw!r}")
        return v

    minutes = num(STALL_MINUTES_ENV, DEFAULT_STALL_MINUTES)
    return (minutes * 60.0 if minutes > 0 else None), num(STALL_GPU_ENV, STALL_GPU_MAX_PCT)


# --- estimate + caps (pure) ------------------------------------------------------------------


def planned_epochs(args: Iterable[tuple[str, str | None]], spec: Sequence[ArgOption]) -> int | None:
    """The effective epoch budget: the plan's epoch argument, else its argparse default; None
    if the script has no epoch argument or its value is not an int."""
    spec = tuple(spec)
    opt = next((a for a in epoch_args(spec) if a.takes_value), None)
    if opt is None:
        return None
    value: Any = opt.default
    for flag, v in args:
        o = find_option(spec, flag)
        if o is not None and o.dest == opt.dest:
            value = v
    try:
        n = int(str(value))
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def eval_overhead_s(
    *, sec_per_epoch: float, smoke_duration_s: float, timing_method: str, epochs: int
) -> float:
    """Per-epoch time the tqdm bar does not show (evaluation + start-up), times epochs. A wall
    timing already contains it -> 0."""
    if timing_method != "tqdm":
        return 0.0
    return max(0.0, smoke_duration_s - sec_per_epoch) * epochs


def estimate_gpu_hours(sec_per_epoch: float, epochs: int, overhead_s: float) -> float:
    return (sec_per_epoch * epochs + overhead_s) / 3600.0


@dataclass(frozen=True)
class Caps:
    run_h: float
    paper_h: float
    spent_h: float

    @property
    def paper_left_h(self) -> float:
        return max(0.0, self.paper_h - self.spent_h)

    def as_content(self) -> dict[str, float]:
        return {
            "run_h": self.run_h,
            "paper_h": self.paper_h,
            "spent_h": round(self.spent_h, 4),
            "paper_left_h": round(self.paper_left_h, 4),
        }


def _hours(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        v = float(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not a number of GPU hours") from None
    if not math.isfinite(v) or v < 0:
        raise ValueError(f"{name}={raw!r} must be finite and >= 0")
    return v


def caps_from_env(env: Mapping[str, str], spent_h: float) -> Caps:
    return Caps(
        run_h=_hours(env, RUN_CAP_ENV, DEFAULT_RUN_CAP_H),
        paper_h=_hours(env, PAPER_CAP_ENV, DEFAULT_PAPER_CAP_H),
        spent_h=spent_h,
    )


def spent_gpu_hours(evidence: Iterable[Evidence]) -> float:
    """GPU hours of every stored run_result (completed or not: the GPU was used). A shared run
    (D65: one execution, a run_result per claim, shared_run true) counts once per run_id, and
    so does a whole-notebook run before plan (notebook_run) its claims' results reuse."""
    evs = list(evidence)
    fixes = corrections(evs)  # D73: a run re-labelled as CPU time uses no GPU hours
    total = 0.0
    shared: set[str] = set()
    for ev in evs:
        if ev.kind in ("run_result", "notebook_run"):
            if ev.content.get("shared_run") or ev.kind == "notebook_run":
                rid = str(ev.content.get("run_id"))
                if rid in shared:
                    continue
                shared.add(rid)
            v = run_device(ev, fixes)[1]
            if math.isfinite(v):
                total += v
    return total


def decide(
    smoke_passed: bool, estimate_h: float | None, caps: Caps, prior_h: float = 0.0
) -> tuple[Decision, str]:
    """prior_h: GPU hours the earlier segments of a resumed run used (the per-run cap applies
    to the run's total; they are already in caps.spent_h for the paper cap)."""
    if not smoke_passed:
        return "skip_smoke_failed", "pre-flight smoke did not pass"
    if estimate_h is None:
        return "skip_cap", "no GPU-hour estimate (no epoch argument or no smoke timing)"
    if prior_h + estimate_h > caps.run_h:
        what = f"{prior_h:.2f} h spent + estimate {estimate_h:.2f} h" if prior_h else (
            f"estimate {estimate_h:.2f} h")  # fmt: skip
        return "skip_cap", f"{what} > per-run cap {caps.run_h:g} h"
    if estimate_h > caps.paper_left_h:
        return "skip_cap", (
            f"estimate {estimate_h:.2f} h > paper budget left {caps.paper_left_h:.2f} h "
            f"({caps.paper_h:g} h cap - {caps.spent_h:.2f} h spent)"
        )
    return "run", f"estimate {estimate_h:.2f} h within caps"


# --- GPU reservations (domain/gpu_budget.py) --------------------------------------------------

_LIVE_RESERVATIONS: set[str] = set()  # gpu_reserved ids of runs this process is running
_LIVE_LOCK = threading.Lock()


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="microseconds")


def released_evidence(
    evidence: Mapping[str, Evidence], reservation: Evidence, reason: str
) -> Evidence:
    """gpu_released for the reservation: the hours its run's run_results used, the unused
    part handed back (released_h) and any overrun (over_h)."""
    reserved = float(reservation.content.get("reserved_h") or 0.0)
    used, ids = used_hours(evidence, reservation)
    return make_evidence(
        kind=RELEASED_KIND, source=reservation.source, locator=reservation.locator,
        content={"reservation_id": reservation.evidence_id,
                 "claim_id": reservation.content.get("claim_id"),
                 "reserved_h": round(reserved, 4), "used_h": round(used, 4),
                 "released_h": round(max(0.0, reserved - used), 4),
                 "over_h": round(max(0.0, used - reserved), 4), "reason": reason,
                 "run_result_ids": list(ids)},
        confidence="derived", authority="rule", links=(reservation.evidence_id, *ids),
    )  # fmt: skip


def reserve_gpu(
    store: RunStore,
    *,
    claim_id: str,
    digest: str,
    estimate_h: float,
    prior_h: float,
    env: Mapping[str, str],
    source: str,
    links: Sequence[str],
    resume: Mapping[str, Any] | None = None,
) -> Evidence:
    """Reserve the run's estimated GPU hours (a resumed segment: its remaining estimate)
    against the per-run and per-paper caps, atomically (budget_lock): reservations a dead
    process left open are released first (stale), then the caps are checked against the
    hours used (run_results) plus every open reservation. Returns the gpu_reserved record
    (now live: release it with release_gpu) or a budget_refused one (nothing reserved)."""
    with budget_lock(store.root):
        evidence = store.load_evidence()
        with _LIVE_LOCK:
            live = set(_LIVE_RESERVATIONS)
        for stale in stale_reservations(evidence, live):
            store.append_evidence(released_evidence(evidence, stale, "stale"))
        evidence = store.load_evidence()
        caps = caps_from_env(env, spent_gpu_hours(evidence.values()))
        held = open_reservations(evidence)
        chk = check_reservation(estimate_h, prior_h, run_cap_h=caps.run_h,
                                paper_cap_h=caps.paper_h, spent_h=caps.spent_h,
                                reserved_h=reserved_hours(held))  # fmt: skip
        caps_c = {"run_h": caps.run_h, "paper_h": caps.paper_h, **chk.as_content()}
        base = {"claim_id": claim_id, "run_digest": digest, "prior_h": round(prior_h, 4),
                "resumed": resume is not None, "caps": caps_c, "at": _now()}  # fmt: skip
        if resume is not None:
            base["resume"] = dict(resume)
        if chk.ok:
            ev = make_evidence(kind=RESERVED_KIND, source=source, locator=f"gpu:{claim_id}",
                               content={**base, "reserved_h": round(estimate_h, 4)},
                               confidence="derived", authority="rule",
                               links=tuple(links))  # fmt: skip
            with _LIVE_LOCK:
                _LIVE_RESERVATIONS.add(ev.evidence_id)
        else:
            ev = make_evidence(kind=REFUSED_KIND, source=source, locator=f"gpu:{claim_id}",
                               content={**base, "estimate_h": round(estimate_h, 4),
                                        "cap": chk.cap, "reason": chk.reason,
                                        "open_reservations": [r.evidence_id for r in held]},
                               confidence="derived", authority="rule",
                               links=tuple(links))  # fmt: skip
        store.append_evidence(ev)
        return ev


def release_gpu(store: RunStore, reservation: Evidence, reason: str = "run_ended") -> Evidence:
    """Hand the reservation back when its run ended: gpu_released with the hours actually
    used (its run_results) and the unused part."""
    with budget_lock(store.root):
        rel = released_evidence(store.load_evidence(), reservation, reason)
        store.append_evidence(rel)
        with _LIVE_LOCK:
            _LIVE_RESERVATIONS.discard(reservation.evidence_id)
        return rel


class IdleRelease:
    """D73: hands the GPU reservation back as soon as the runner reports the GPU idle (the
    on_gpu_idle callback), once; done() releases at the run's end unless that happened."""

    def __init__(self, store: RunStore, reservation: Evidence) -> None:
        self.store, self.reservation, self.released = store, reservation, False

    def __call__(self, info: Mapping[str, Any]) -> None:
        if not self.released:
            self.released = True
            release_gpu(self.store, self.reservation, "gpu_idle")

    def done(self, reason: str = "run_ended") -> None:
        if not self.released:
            self.released = True
            release_gpu(self.store, self.reservation, reason)


def run_timeout_s(estimate_h: float, run_cap_h: float) -> float:
    return min(run_cap_h * 3600.0, TIMEOUT_FACTOR * estimate_h * 3600.0 + TIMEOUT_SLACK_S)


# --- run digest, completion, fidelity (pure) ------------------------------------------------


def full_argv(command: str, state: FixState) -> tuple[str, ...]:
    """The plan's command with the known-fix overrides (no budget overrides)."""
    return plan_smoke(command, (), state.overrides).argv


def run_digest(
    *,
    image: str,
    state: FixState,
    patches: Sequence[str],
    argv: Sequence[str],
    hf_revisions: Mapping[str, str] | None = None,
) -> str:
    """sha256 over the run's inputs (same scheme as the smoke input digest), with the pinned
    revisions of the mounted Hugging Face assets: a changed revision is a new config."""
    return smoke_input_digest(
        image=image, state=state, patches=tuple(patches), command=shlex.join(argv),
        hf_revisions=hf_revisions,
    )  # fmt: skip


def is_completed(content: Mapping[str, Any], metric: str) -> bool:
    if content.get("exit_code") != 0:
        return False
    metrics = content.get("metrics")
    v = metrics.get(metric) if isinstance(metrics, Mapping) else None
    return isinstance(v, (int, float)) and math.isfinite(v)


def completed_run(evidence: Iterable[Evidence], digest: str, metric: str) -> Evidence | None:
    """The newest COMPLETED run_result for this run digest, if any."""
    hit = None
    for ev in evidence:
        if (
            ev.kind == "run_result"
            and ev.content.get("config_digest") == digest
            and is_completed(ev.content, metric)
        ):
            hit = ev
    return hit


def is_spec_faithful(
    *,
    plan_faithful: bool,
    env_deviations: int,
    plan_deviations: int,
    known_fix_deviations: int,
    critic_patches: int,
    assumption_evidence_ids: Sequence[str],
) -> bool:
    return (
        plan_faithful
        and env_deviations == 0
        and plan_deviations == 0
        and known_fix_deviations == 0
        and critic_patches == 0
        and not assumption_evidence_ids
    )


def plan_deviation_count(p: PlannedClaim) -> int:
    return len(p.deviations) + sum(1 for n in p.notes if n.status == "deviation")


def known_fix_deviation_count(evidence: Iterable[Evidence], source: str) -> int:
    return sum(
        1
        for ev in evidence
        if ev.kind == "known_fix"
        and ev.source == source
        and isinstance(ev.content.get("action"), Mapping)
        and ev.content["action"].get("deviation")
    )


def assumption_ids(
    p: PlannedClaim,
    events: Iterable[Any],
    states: Mapping[str, UnknownState],
    env_plan_id: str | None,
) -> tuple[str, ...]:
    """Evidence ids of the Assumption events this run depends on, for unknowns still open:
    the plan's (evidence = its run_plan) and the env plan's. A plan assumption without a
    stored event falls back to the evidence its value came from."""
    open_ids = {u for u, st in states.items() if st.status == "open"}
    deps = set(p.plan.depends_on_unknowns) & open_ids
    plan_id = p.evidence.evidence_id
    out: list[str] = []
    covered: set[str] = set()
    for e in events:
        if not isinstance(e, Assumption) or e.unknown_id not in open_ids:
            continue
        if e.evidence_id == plan_id and e.unknown_id in deps:
            out.append(e.evidence_id)
            covered.add(e.unknown_id)
        elif env_plan_id is not None and e.evidence_id == env_plan_id:
            out.append(e.evidence_id)
    out += [a.evidence_id for a in p.assumptions if a.unknown_id in deps - covered]
    return tuple(sorted(set(out)))


# --- metric -> ExperimentResult (pure) -------------------------------------------------------


def source_direction(conversion: str, claim_metric: str) -> Literal["max", "min"]:
    """Direction of the PRINTED metric (for which="best")."""
    if conversion.startswith("accuracy_"):
        return "max"
    try:
        return metric_direction(claim_metric)
    except ValueError:
        return "max"


@dataclass(frozen=True)
class MetricSpec:
    claim_metric: str
    pattern: str
    which: Literal["last", "best"]
    conversion: str
    raw_name: str


@dataclass(frozen=True)
class MetricReading:
    raw: float | None
    value: float | None  # converted, only for a completed run
    note: str


def read_metric(log_text: str, ms: MetricSpec, *, exit_code: int, timed_out: bool) -> MetricReading:
    raw = extract_metric(
        log_text, ms.pattern, ms.which, source_direction(ms.conversion, ms.claim_metric)
    )
    if raw is None:
        return MetricReading(None, None, "no metric line in the log")
    if exit_code != 0 or timed_out:
        return MetricReading(raw, None, "run did not finish (exit != 0 or timeout)")
    try:
        value = convert(raw, ms.conversion)  # type: ignore[arg-type]
    except ValueError as e:
        return MetricReading(raw, None, f"conversion failed: {e}")
    return MetricReading(raw, value, "ok")


def experiment_result(
    *,
    claim_id: str,
    run_id: str,
    exit_code: int | None,
    timed_out: bool,
    log_text: str,
    ms: MetricSpec,
    log_ref: str,
    config_digest: str,
    duration_s: float,
) -> tuple[ExperimentResult, MetricReading]:
    code = -1 if exit_code is None else exit_code
    if timed_out and code == 0:
        code = -1
    reading = read_metric(log_text, ms, exit_code=code, timed_out=timed_out)
    metrics: dict[str, float] = {}
    if reading.raw is not None:
        metrics[f"raw:{ms.raw_name}"] = reading.raw
    if reading.value is not None:
        metrics[ms.claim_metric] = reading.value
    duration = max(0.0, duration_s)
    return (
        ExperimentResult(
            claim_id=claim_id,
            run_id=run_id,
            exit_code=code,
            metrics=metrics,
            log_ref=log_ref,
            config_digest=config_digest,
            duration=round(duration, 1),
            gpu_hours=round(duration / 3600.0, 4),
        ),
        reading,
    )


# --- execute (IO) ----------------------------------------------------------------------------


def parsed_arguments(
    evidence: Mapping[str, Evidence], source: str, entrypoint: str
) -> list[Mapping[str, Any]]:
    """The entrypoint's stored argparse arguments ('#parsed' evidence), [] if none."""
    for ev in evidence.values():
        if ev.source == source and ev.locator == f"{entrypoint}#parsed":
            result = ev.content.get("result")
            if isinstance(result, Mapping) and isinstance(result.get("arguments"), list):
                return [a for a in result["arguments"] if isinstance(a, Mapping)]
    return []


def parsed_evidence_id(
    evidence: Mapping[str, Evidence], source: str, entrypoint: str
) -> str | None:
    """The id of the entrypoint's '#parsed' argparse evidence, if stored."""
    loc = f"{entrypoint}#parsed"
    return next((ev.evidence_id for ev in evidence.values()
                 if ev.source == source and ev.locator == loc), None)  # fmt: skip


def copy_artifacts(
    workdir: Path,
    dest: Path,
    dirs: Iterable[str],
    *,
    no_checkpoints: bool,
    max_bytes: int = MAX_ARTIFACT_BYTES,
    not_copied: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Copy the repo's output dirs from the per-run copy to dest (symlinks copied as links,
    never followed). Returns the copied files, relative to dest. A regular file larger than
    max_bytes is not copied; it is appended to `not_copied` as {path (relative to dest),
    bytes}. A dir that is a symlink or lies outside the work copy is skipped."""
    patterns = shutil.ignore_patterns(*CHECKPOINT_PATTERNS) if no_checkpoints else None
    root = workdir.resolve()

    def ignore(folder: str, names: list[str]) -> set[str]:
        skip = set(patterns(folder, names)) if patterns is not None else set()
        for n in names:
            p = Path(folder) / n
            if n in skip or p.is_symlink() or not p.is_file():
                continue
            size = p.stat().st_size
            if size > max_bytes:
                skip.add(n)
                if not_copied is not None:
                    not_copied.append({"path": str(p.resolve().relative_to(root)), "bytes": size})
        return skip

    copied: list[str] = []
    for d in dict.fromkeys(dirs):
        src = workdir / d
        if src.is_symlink() or not src.is_dir():
            continue
        try:
            src.resolve().relative_to(root)
        except ValueError:
            continue  # a parent symlink leads outside the copy
        shutil.copytree(src, dest / d, symlinks=True, ignore=ignore, dirs_exist_ok=True)
    if dest.is_dir():
        copied = sorted(
            str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file() or p.is_symlink()
        )
    return copied


_EPOCH_RE = re.compile(r"[Ee]poch\s*[:#]?\s*(\d+)")
_BAR_RE = re.compile(r"(\d+)/(\d+)\s*\[")


def progress_line(
    log_tail: str, pattern: str, epochs: int | None, done_before: int = 0
) -> str | None:
    """'epoch k/N' from the number of metric lines printed (one per epoch) and the last tqdm
    bar; None when nothing is visible yet. done_before: epochs a resumed run had done before
    this segment (its checkpoint's epoch label), so k is the run's total progress."""
    done = done_before + len(re.findall(pattern, log_tail))
    chunks = log_tail.replace("\r", "\n").split("\n")
    epoch = next((m[1] for c in reversed(chunks) if (m := _EPOCH_RE.search(c))), None)
    bar = next((f"{m[1]}/{m[2]}" for c in reversed(chunks) if (m := _BAR_RE.search(c))), None)
    if done == 0 and epoch is None and bar is None:
        return None
    total = f"/{epochs}" if epochs else ""
    parts = [f"epoch {done}{total} done"]
    if epoch is not None:
        parts.append(f"current 'Epoch {epoch}'")
    if bar is not None:
        parts.append(f"bar {bar}")
    return ", ".join(parts)


class _Progress:
    """Polls the run log and prints progress lines to `emit` when they change."""

    def __init__(
        self, log_path: Path, pattern: str, epochs: int | None, emit: Callable[[str], None],
        every_s: float, done_before: int = 0,
    ) -> None:  # fmt: skip
        self.log_path, self.pattern, self.epochs = log_path, pattern, epochs
        self.done_before = done_before
        self.emit, self.every_s = emit, every_s
        self._stop = threading.Event()
        self._last: str | None = None
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _poll(self) -> None:
        try:
            text = read_log(self.log_path)  # head + the rolling tail on disk
        except OSError:
            return
        line = progress_line(text, self.pattern, self.epochs, self.done_before)
        if line is not None and line != self._last:
            self._last = line
            self.emit(line)

    def _loop(self) -> None:
        while not self._stop.wait(self.every_s):
            self._poll()

    def __enter__(self) -> _Progress:
        if self.every_s > 0:
            self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)


@dataclass(frozen=True)
class RunJob:
    """Everything one full run needs (built from the plan + the pre-flight state)."""

    claim_id: str
    source: str
    image: str
    clone_dir: Path
    argv: tuple[str, ...]
    patches: tuple[str, ...]
    prep_dirs: tuple[str, ...]
    data_mounts: tuple[tuple[str, str], ...]
    metric: MetricSpec
    run_digest: str
    timeout_s: float
    planned_epochs: int | None
    spec_faithful: bool
    assumption_evidence_ids: tuple[str, ...]
    gpu: bool = True
    mem: str = "12g"
    tty: bool = False  # known fix no_tty: the container gets a pseudo-TTY
    links: tuple[str, ...] = ()  # run_result links besides the assumptions (plan, preflight)
    # output dirs the entrypoint declares (argparse; domain/run_outputs.py), copied with the
    # prep dirs after the run
    output_dirs: tuple[str, ...] = ()
    manifest: FrozenManifest | None = None  # frozen eval code, re-hashed before the run
    manifest_evidence_id: str | None = None
    shared_files_patched: tuple[str, ...] = ()  # shared train/eval files the patches edit
    # the patches a human approved that edit eval code (patch_approved): the only eval-code
    # changes prepare_workdir and the integrity check accept; they mark the run (inferred)
    approved_eval_diffs: tuple[str, ...] = ()
    eval_code_patched: tuple[str, ...] = ()  # the eval files those approved patches edit
    resume: Resume | None = None  # continue this interrupted run (argv has the resume flag)
    stall_s: float | None = None  # stall watchdog: no output this long + GPU idle (None: off)
    stall_gpu_max: float = STALL_GPU_MAX_PCT


@dataclass(frozen=True)
class RunReport:
    result: ExperimentResult
    reading: MetricReading
    evidence: Evidence
    run_dir: Path
    artifacts: tuple[str, ...]
    timed_out: bool
    oom_killed: bool

    @property
    def completed(self) -> bool:
        return is_completed(self.evidence.content, self.result_metric)

    @property
    def result_metric(self) -> str:
        return next((k for k in self.result.metrics if not k.startswith("raw:")), "")


class Terminated(KeyboardInterrupt):
    """SIGTERM to the CLI during a full run: handled like Ctrl-C."""


@contextmanager
def _sigterm_as_interrupt() -> Iterator[None]:
    """SIGTERM raises Terminated while the container runs (main thread only: elsewhere a
    handler cannot be installed)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def handler(signum: int, frame: object) -> None:
        raise Terminated("SIGTERM")

    prev = signal.signal(signal.SIGTERM, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, prev if prev is not None else signal.SIG_DFL)


def resume_keys(job: RunJob, resumed_id: str | None, duration_s: float) -> dict[str, Any] | None:
    """The run_result keys of a later segment (ledger.RESUME_KEYS); None for a first one."""
    rs = job.resume
    if rs is None:
        return None
    gpu = duration_s / 3600.0
    return {
        "discarded_epochs": list(prior_segments_text(rs)[1]),
        **({"resume_trim_unavailable": True} if trim_unavailable(rs) else {}),
        "resumed_from": rs.prior_ids[-1] if rs.prior_ids else resumed_id,
        "resume": {
            "checkpoint": rs.checkpoint,
            "kind": rs.kind,
            "epoch": rs.epoch,
            "epoch_source": rs.epoch_source,
            "flag": rs.flag,
            "segment": rs.segment,
            "run_resumed_id": resumed_id,
        },  # fmt: skip
        "segments": list(rs.prior_ids),
        "run_total": {
            "duration": round(rs.prior_duration_s + max(0.0, duration_s), 1),
            "gpu_hours": round(rs.prior_gpu_h + max(0.0, gpu), 4),
            "segments": len(rs.prior_ids) + 1,
        },  # fmt: skip
    }


def execute_job(
    job: RunJob,
    out: Path,
    store: RunStore,
    *,
    runner: Runner,
    no_checkpoints: bool = False,
    progress: Callable[[str], None] = lambda s: None,
    progress_every_s: float = PROGRESS_EVERY_S,
    image_exists: Callable[[str], bool] | None = None,
) -> RunReport:
    """Run the job in the sandbox, keep artifacts, write run_result evidence. If anything
    (Ctrl-C / SIGTERM included) interrupts it before that evidence is written: once the
    container was started an aborted run_result (+ run_interrupted for Ctrl-C / SIGTERM),
    before that a setup_failed note; then it is re-raised. The working copy of a started run
    that was interrupted or timed out is kept (a later invocation may resume it); otherwise
    it is deleted. job.resume: continue that run in its run dir and kept working copy (no
    fresh copy; the integrity check runs on it, then run_resumed is recorded).
    image_exists (optional): checked before the container starts (RunSetupError if not)."""
    rs = job.resume
    if rs is None:
        run_dir = new_run_dir(out / "runs", f"run-{job.claim_id}")
        log_path, segment, name = run_dir / "run.log", 1, f"reproducer-{run_dir.name}"
    else:
        run_dir, segment = rs.run_dir, rs.segment
        log_path, name = run_dir / rs.log_name, f"reproducer-{run_dir.name}-r{segment - 1}"
    work = run_dir / "work"
    artifacts: list[str] = []
    not_copied: list[dict[str, Any]] = []
    res: RunResult | None = None
    written = False
    started = False  # the runner (container) was called
    keep_work = False
    resumed_id: str | None = None
    stage: SetupStage = "prepare_workdir"
    error: BaseException | None = None
    start = 0.0  # set when the container starts
    try:
        try:
            if rs is None:
                prepare_workdir(job.clone_dir, job.patches, work, job.prep_dirs,
                                job.manifest.frozen_paths() if job.manifest else (),
                                job.approved_eval_diffs)  # fmt: skip
            elif not work.is_dir():
                raise RunSetupError(f"working copy of {run_dir.name} is gone; cannot resume")
            stage = "integrity_check"
            if job.manifest is not None:
                _check_integrity(job, store, work, run_dir.name, progress)
            stage = "image_check"
            if image_exists is not None and not image_exists(job.image):
                raise RunSetupError(f"image {job.image} not found")
            if rs is not None:
                ev_r = run_resumed_evidence(rs, claim_id=job.claim_id, digest=job.run_digest,
                                            argv=job.argv, source=job.source,
                                            links=job.links)  # fmt: skip
                store.append_evidence(ev_r)
                resumed_id = ev_r.evidence_id
                at = f"epoch {rs.epoch}" if rs.epoch is not None else "epoch unknown"
                progress(f"[{job.claim_id}] resuming {run_dir.name} from {rs.checkpoint} "
                         f"({at}, kind {rs.kind}); run_resumed {resumed_id[:12]}")  # fmt: skip
            write_meta(run_dir, claim_id=job.claim_id, run_digest=job.run_digest,
                       log_name=log_path.name, segment=segment, argv=job.argv)  # fmt: skip
            done_before = rs.epoch if rs is not None and rs.epoch is not None else 0
            with _Progress(log_path, job.metric.pattern, job.planned_epochs,
                           lambda s: progress(f"[{job.claim_id}] {s}"),
                           progress_every_s, done_before), _sigterm_as_interrupt():  # fmt: skip
                start = time.monotonic()
                started = True
                res = runner(
                    job.image,
                    list(job.argv),
                    workdir=work,
                    out_dir=run_dir / "out",
                    data_mounts=list(job.data_mounts),
                    gpu=job.gpu,
                    timeout_s=job.timeout_s,
                    mem=job.mem,
                    log_path=log_path,
                    name=name,
                    collapse_cr=True,
                    stall_s=job.stall_s,
                    stall_gpu_max=job.stall_gpu_max,
                    **({"tty": True} if job.tty else {}),
                )
            keep_work = res.timed_out or res.stalled  # resumable
            artifacts = copy_artifacts(
                work, run_dir / "artifacts", (*job.prep_dirs, *job.output_dirs),
                no_checkpoints=no_checkpoints, not_copied=not_copied,
            )  # fmt: skip
        except BaseException:
            keep_work = started  # interrupted / aborted after the start: resumable
            raise
        finally:
            if not keep_work:
                shutil.rmtree(work, ignore_errors=True)
        text = _segments_text(rs, log_path)
        result, reading = experiment_result(
            claim_id=job.claim_id,
            run_id=run_dir.name,
            exit_code=res.exit_code,
            timed_out=res.timed_out,
            log_text=text,
            ms=job.metric,
            log_ref=make_ref(out, log_path),
            config_digest=job.run_digest,
            duration_s=res.duration_s,
        )
        capture = log_capture_content(res.log_dropped_bytes, res.log_redraw_bytes)
        if res.stalled:
            ev = _record_stalled(job, out, store, run_dir, log_path, segment, res, text,
                                 resume_keys(job, resumed_id, res.duration_s), capture,
                                 progress)  # fmt: skip
            written = True
        else:
            ev = make_run_evidence(
                result,
                spec_faithful=job.spec_faithful,
                assumption_evidence_ids=job.assumption_evidence_ids,
                source=job.source,
                links=(*((resumed_id,) if resumed_id else ()), *job.links),
                artifacts=[make_ref(out, run_dir / "artifacts" / a) for a in artifacts],
                artifacts_not_copied=not_copied,
                shared_files_patched=job.shared_files_patched,
                eval_code_patched=job.eval_code_patched,
                timed_out=res.timed_out,
                resume_keys=resume_keys(job, resumed_id, res.duration_s),
                log_capture=capture,
            )
            store.append_evidence(ev)
            written = True
            _record_curve(job, out, store, ev, progress)
    except BaseException as e:
        error = e
        raise
    finally:
        if not written and started:
            elapsed = res.duration_s if res is not None else time.monotonic() - start
            _record_aborted(job, out, store, run_dir, log_path, elapsed, error, progress,
                            resume_keys(job, resumed_id, elapsed))  # fmt: skip
            if isinstance(error, KeyboardInterrupt):
                _record_interrupted(job, out, store, run_dir, log_path, segment, error,
                                    progress)  # fmt: skip
        elif not written:
            _record_setup_failed(job, store, run_dir, stage, error, progress)
    return RunReport(
        result=result, reading=reading, evidence=ev, run_dir=run_dir,
        artifacts=tuple(artifacts), timed_out=res.timed_out, oom_killed=res.oom_killed,
    )  # fmt: skip


def _segments_text(rs: Resume | None, log_path: Path) -> str:
    """The run's log: the earlier segments' logs (a resumed run), then this one; each as head
    + rolling tail (run_log.read_log), so a killed segment's last lines are read too. The
    earlier segments are cut back to the checkpoint epoch the resume restarts from
    (prior_segments_text), for every metric source (which=best and last)."""
    parts = [prior_segments_text(rs)[0]] if rs is not None else []
    try:
        parts.append(read_log(log_path))
    except OSError:
        pass
    return "".join(parts)


def trim_unavailable(rs: Resume) -> bool:
    """A resume from a known epoch whose earlier segments' logs print no "Epoch N" header:
    the lines of epochs after the checkpoint cannot be found, so nothing could be trimmed."""
    if rs.epoch is None:
        return False
    parts: list[str] = []
    for p in rs.prior_logs:
        try:
            parts.append(read_log(p))
        except OSError:
            continue
    return bool(parts) and not has_epoch_headers("".join(parts))


def prior_segments_text(rs: Resume) -> tuple[str, tuple[int, ...]]:
    """(the earlier segments' logs without the lines of epochs after the checkpoint's epoch,
    the epochs dropped): a best checkpoint from epoch k restarts training at k, so what
    segment 1 printed for epochs k+1.. never happened to the model that finishes the run."""
    parts: list[str] = []
    for p in rs.prior_logs:
        try:
            parts.append(read_log(p))
        except OSError:
            continue
    return trim_after_epoch("".join(parts), rs.epoch)


def _record_stalled(
    job: RunJob, out: Path, store: RunStore, run_dir: Path, log_path: Path, segment: int,
    res: RunResult, text: str, keys: Mapping[str, Any] | None,
    capture: Mapping[str, Any] | None, progress: Callable[[str], None],
) -> Evidence:  # fmt: skip
    """The stall watchdog stopped the segment: an aborted run_result (interruption "stalled",
    not an attempt; its GPU time counts), then run_stalled linking it."""
    info = dict(res.stall or {})
    idle = float(info.get("idle_s") or 0.0)
    epoch = last_epoch_seen(text)
    gpu = (f"GPU max {info['gpu_max_util']:g}%" if info.get("gpu_checked")
           else "GPU not checked: output only")  # fmt: skip
    ev = make_aborted_run_evidence(
        claim_id=job.claim_id, run_id=run_dir.name, log_ref=make_ref(out, log_path),
        config_digest=job.run_digest, duration_s=res.duration_s,
        reason=f"stalled: no output for {idle / 60:.1f} min ({gpu})",
        spec_faithful=job.spec_faithful, assumption_evidence_ids=job.assumption_evidence_ids,
        source=job.source, links=job.links, resume_keys=keys, interruption="stalled",
        log_capture=capture,
    )  # fmt: skip
    store.append_evidence(ev)
    st = run_stalled_evidence(
        claim_id=job.claim_id, run_id=run_dir.name, segment=segment, last_epoch=epoch,
        idle_s=idle, gpu_checked=bool(info.get("gpu_checked")),
        gpu_max_util=info.get("gpu_max_util"), last_output_at=res.last_output_at,
        workdir_kept=(run_dir / "work").is_dir(), log_ref=make_ref(out, log_path),
        digest=job.run_digest, source=job.source, links=(ev.evidence_id, *job.links),
    )  # fmt: skip
    store.append_evidence(st)
    progress(f"[{job.claim_id}] stalled: no output for {idle / 60:.1f} min ({gpu}) at epoch "
             f"{epoch if epoch is not None else '?'}; container stopped, working copy kept in "
             f"{run_dir}; recorded run_stalled {st.evidence_id[:12]} (resumed next "
             "invocation, not an attempt)")  # fmt: skip
    return ev


def _record_interrupted(
    job: RunJob, out: Path, store: RunStore, run_dir: Path, log_path: Path, segment: int,
    error: BaseException, progress: Callable[[str], None],
) -> None:  # fmt: skip
    """run_interrupted for Ctrl-C / SIGTERM; a failure here is reported, never raised."""
    sig = "SIGTERM" if isinstance(error, Terminated) else "SIGINT"
    try:
        epoch = last_epoch_seen(_segments_text(None, log_path))
        ev = run_interrupted_evidence(
            claim_id=job.claim_id, run_id=run_dir.name, segment=segment, signal=sig,
            last_epoch=epoch, workdir_kept=(run_dir / "work").is_dir(),
            log_ref=make_ref(out, log_path), digest=job.run_digest, source=job.source,
            links=job.links,
        )  # fmt: skip
        store.append_evidence(ev)
        progress(f"[{job.claim_id}] interrupted ({sig}) at epoch "
                 f"{epoch if epoch is not None else '?'}; working copy kept in {run_dir}; "
                 f"recorded run_interrupted {ev.evidence_id[:12]}")  # fmt: skip
    except Exception as e:  # noqa: BLE001 - must not mask the interruption
        progress(f"[{job.claim_id}] interrupted ({sig}); could not record it: {e}")


def _check_integrity(
    job: RunJob, store: RunStore, work: Path, run_id: str, progress: Callable[[str], None]
) -> None:
    """Re-hash the frozen files / regions of the working copy against the expected state (the
    manifest + only the approved eval diffs, applied to the clone); a mismatch ->
    eval_integrity_fail evidence and EvalIntegrityError (the run never starts)."""
    assert job.manifest is not None
    mism = workdir_mismatches(job.manifest, work, approved=job.approved_eval_diffs,
                              clone_dir=job.clone_dir)  # fmt: skip
    if not mism:
        return
    ev = eval_integrity_fail_evidence(
        source=job.source, claim_id=job.claim_id, run_id=run_id, run_digest=job.run_digest,
        mismatches=mism,
        links=(*((job.manifest_evidence_id,) if job.manifest_evidence_id else ()), *job.links),
    )  # fmt: skip
    store.append_evidence(ev)
    where = ", ".join(f"{m.path} ({m.kind})" for m in mism)
    progress(
        f"[{job.claim_id}] eval integrity check failed: {where}; recorded "
        f"eval_integrity_fail {ev.evidence_id[:12]}: the run is invalid, not started"
    )
    raise EvalIntegrityError(f"frozen eval code changed: {where}")


def _record_curve(
    job: RunJob, out: Path, store: RunStore, run: Evidence, progress: Callable[[str], None]
) -> None:
    """run_curve evidence for a run that exited 0, or a partial one for a crashed / diverged
    run (diagnose.py wants_curve); a failure is reported, never raised (the run_result is
    already stored; `diagnose` backfills it)."""
    if not wants_curve(run):
        return
    ms = job.metric
    spec = CurveSpec(claim_metric=ms.claim_metric, pattern=ms.pattern,
                     conversion=ms.conversion, raw_name=ms.raw_name)  # fmt: skip
    try:
        ev = record_run_curve(out, store, run, spec, {})
    except (ValueError, OSError) as e:
        progress(f"[{job.claim_id}] no run_curve: {e}")
        return
    if ev is not None:
        src = ev.content["summary"]["source"] + (", partial" if ev.content.get("partial") else "")
        progress(f"[{job.claim_id}] recorded run_curve {ev.evidence_id[:12]} (from {src})")


def _reason(error: BaseException | None) -> str:
    return "interrupted" if error is None else f"{type(error).__name__}: {error}".rstrip(": ")


def setup_failed_evidence(job: RunJob, run_id: str, stage: SetupStage, reason: str) -> Evidence:
    """setup_failed note: the full run never started (not a run_result, no attempt, 0 GPU h)."""
    return make_evidence(
        kind="setup_failed",
        source=job.source,
        locator=run_id,
        content={
            "claim_id": job.claim_id,
            "run_id": run_id,
            "stage": stage,
            "reason": reason,
            "config_digest": job.run_digest,
            "image": job.image,
        },
        confidence="observed",
        authority="execution",
        links=job.links,
    )


def _record_setup_failed(
    job: RunJob,
    store: RunStore,
    run_dir: Path,
    stage: SetupStage,
    error: BaseException | None,
    progress: Callable[[str], None],
) -> None:
    """Write the setup_failed note; a failure here is reported, never raised."""
    reason = _reason(error)
    try:
        ev = setup_failed_evidence(job, run_dir.name, stage, reason)
        store.append_evidence(ev)
        progress(f"[{job.claim_id}] full run not started ({stage}: {reason}); recorded "
                 f"setup_failed {ev.evidence_id[:12]} (no attempt, 0 GPU h)")  # fmt: skip
    except Exception as e:  # noqa: BLE001 - must not mask the original error
        progress(f"[{job.claim_id}] full run not started ({stage}: {reason}); "
                 f"could not record it: {e}")  # fmt: skip


def _record_aborted(
    job: RunJob,
    out: Path,
    store: RunStore,
    run_dir: Path,
    log_path: Path,
    duration_s: float,
    error: BaseException | None,
    progress: Callable[[str], None],
    keys: Mapping[str, Any] | None = None,
) -> None:
    """Write the aborted run_result; a failure here is reported, never raised (the original
    interruption is what propagates). keys: resume_keys of a later segment."""
    reason = _reason(error)
    try:
        ev = make_aborted_run_evidence(
            claim_id=job.claim_id,
            run_id=run_dir.name,
            log_ref=make_ref(out, log_path),
            config_digest=job.run_digest,
            duration_s=duration_s,
            reason=reason,
            spec_faithful=job.spec_faithful,
            assumption_evidence_ids=job.assumption_evidence_ids,
            source=job.source,
            links=job.links,
            resume_keys=keys,
            interruption="signal" if isinstance(error, KeyboardInterrupt) else None,
        )
        store.append_evidence(ev)
        progress(f"[{job.claim_id}] aborted ({reason}); recorded run_result "
                 f"{ev.evidence_id[:12]} with {duration_s / 3600:.3f} GPU h")  # fmt: skip
    except Exception as e:  # noqa: BLE001 - must not mask the interruption
        progress(f"[{job.claim_id}] aborted ({reason}); could not record it: {e}")


# --- pre-flight + run per claim (IO) ---------------------------------------------------------


@dataclass(frozen=True)
class Preflight:
    smoke_passed: bool
    smoke_reused: bool
    smoke_evidence_id: str | None
    smoke_stop: str
    sec_per_epoch: float | None
    timing_method: str
    epochs: int | None
    overhead_s: float
    estimate_h: float | None
    caps: Caps
    decision: Decision
    reason: str
    timeout_s: float | None
    evidence: Evidence


@dataclass(frozen=True)
class ClaimRun:
    claim_id: str
    command: str  # the full command (with known-fix overrides)
    image: str
    run_digest: str
    status: Literal[
        "already_completed", "preflight_only", "skipped", "ran",
        "awaiting_approval",  # an approval_request waits for a human (nothing executed)
        "rejected",  # a human rejected the full run: the claim stays open
        "triaged",  # D59: a code triage finding blocks the claim (nothing executed)
    ]  # fmt: skip
    preflight: Preflight | None = None
    report: RunReport | None = None
    existing: Evidence | None = None  # completed run_result (already_completed)
    spec_faithful: bool | None = None
    decimals: int = 2  # display precision of the claim metric (the paper's), printouts only
    approval: GateResult | None = None  # the full_run / critic gate, when one applied
    refusal: Evidence | None = None  # budget_refused (status skipped): the caps cannot fit it
    triage: Evidence | None = None  # status triaged: the (first) triage finding


def _stored_smoke(evidence: Mapping[str, Evidence], source: str, digest: str) -> Evidence | None:
    hit = None
    for ev in evidence.values():
        c = ev.content
        if (
            ev.kind == "smoke_result" and ev.source == source and c.get("input_digest") == digest
            and c.get("passed") is True and isinstance(c.get("sec_per_epoch"), (int, float))
        ):  # fmt: skip
            hit = ev
    return hit


def preflight_evidence(
    *,
    p: PlannedClaim,
    source: str,
    plan_digest: str,
    digest: str,
    argv: Sequence[str],
    image: str,
    pf: dict[str, Any],
    smoke_evidence_id: str | None,
) -> Evidence:
    links = [p.evidence.evidence_id] + ([smoke_evidence_id] if smoke_evidence_id else [])
    return make_evidence(
        kind="preflight",
        source=source,
        locator=f"preflight:{p.claim.claim_id}",
        content={
            "claim_id": p.claim.claim_id,
            "plan_evidence_id": p.evidence.evidence_id,
            "plan_input_digest": plan_digest,
            "run_digest": digest,
            "command": shlex.join(argv),
            "image": image,
            **pf,
        },
        confidence="observed",
        authority="execution",
        links=links,
    )


def full_run_request(
    p: PlannedClaim, *, source: str, digest: str, command: str, image: str, estimate_h: float,
    preflight_id: str, reason: str = "",
) -> Evidence:  # fmt: skip
    """The approval_request a gated full run files (input digest: claim + run digest)."""
    cid = p.claim.claim_id
    return approval_request_evidence(
        action="full_run",
        subject=cid,
        cost={"gpu_h": round(estimate_h, 3)},
        detail={"command": command, "image": image, "run_digest": digest},
        input_digest=request_digest("full_run", {"claim_id": cid, "run_digest": digest}),
        source=source,
        links=(preflight_id,),
        reason=reason,
    )


def full_run_gate(
    store: RunStore, request: Evidence, policy: ApprovalPolicy, estimate_h: float
) -> GateResult:
    """gate() + file the request when it is new (same digest -> the stored request; a
    registered handler answers at once; a stored request no human decided is asked again).
    Unattended: rejected, approval_auto_rejected logged."""
    g = gate(store.load_evidence(), request, policy, estimate_h)
    if g.unattended:
        store.append_evidence(unattended_rejection_evidence(g))
        return g
    if g.status == "pending" and g.request is not None:
        g = file_request(store.append_evidence, g, replace_reason(request, g.reason), policy)
    return g


def replace_reason(request: Evidence, reason: str) -> Evidence:
    c = request.content
    return approval_request_evidence(
        action=c["action"], subject=c["subject"], cost=c["cost"], detail=c["detail"],
        input_digest=c["input_digest"], source=request.source, links=request.links,
        reason=reason,
    )  # fmt: skip


def triage_before_execute(store: RunStore, claim: ResultClaim) -> Evidence | None:
    """D59, before any pre-flight: the claim's first triage finding of the current spec
    (api_model_required, repo_mismatch, compute_out_of_reach: written by the triage node);
    None: go on."""
    evidence = store.load_evidence()
    reasons, ids = stored_claim_triage(evidence.values(), claim.claim_id)
    return evidence[ids[0]] if reasons else None


def run_claims(
    out: Path,
    store: RunStore,
    deps: Mapping[str, Any],
    *,
    claim_id: str | None = None,
    preflight_only: bool = False,
    no_checkpoints: bool = False,
    partial_plans: bool = False,
    log: Callable[[str], None] = lambda s: None,
    progress: Callable[[str], None] = lambda s: None,
) -> list[ClaimRun]:
    """Pre-flight (+ run) every current plan, or only claim_id. deps: runner, plan_env,
    image_exists, build_image, unload, make_critic(SmokeSetup) -> CriticFn | None, env
    (caps), smoke_timeout_s, build_timeout_s. Raises ValueError when there is nothing to
    plan from or the claim is unknown. partial_plans: claims that do not plan are left out
    instead of failing every claim (load_current_plans(partial=True))."""
    from reproducer.graph.nodes.shared_execute import is_selector_plan, run_selector_plans

    current = load_current_plans(store, repo_dir=out / "repo", partial=partial_plans)
    # every claim's metric lines seed the frozen eval regions (all plans, not only claim_id;
    # D65 selector plans read run outputs, not a metric line)
    ensure_claim_manifest(out, store, [
        ClaimMetric(claim_id=p.claim.claim_id, entrypoint=p.plan.entrypoint,
                    metric_line_evidence_id=p.plan.metric_source.metric_line_evidence_id,
                    pattern=p.plan.metric_source.pattern)
        for p in current.plans if not is_selector_plan(p)
    ], progress)  # fmt: skip
    plans = [p for p in current.plans if claim_id is None or p.claim.claim_id == claim_id]
    if not plans:
        known = [p.claim.claim_id for p in current.plans]
        raise ValueError(f"no current plan for claim {claim_id!r}; plans: {known}")
    shared = [p for p in plans if is_selector_plan(p)]  # D65: one execution per notebook
    plans = [p for p in plans if not is_selector_plan(p)]
    spec = current.target.argparse_spec
    env: Mapping[str, str] = deps.get("env", os.environ)
    caps_from_env(env, 0.0)  # fail on a bad cap before any run
    stall_s, stall_gpu = stall_from_env(env)  # and on a bad stall setting
    policy = policy_from_env(env)  # and on a bad approval policy
    deps["unload"]()
    out_runs: list[ClaimRun] = []
    if shared:
        out_runs += run_selector_plans(out, store, deps, shared, plan_digest=current.input_digest,
                                       preflight_only=preflight_only, log=log)  # fmt: skip
    for p in plans:
        cid = p.claim.claim_id
        tri = triage_before_execute(store, p.claim)
        if tri is not None:  # D59: blocked by code (repo_mismatch / compute_out_of_reach ...)
            out_runs.append(ClaimRun(cid, p.command, "", "", "triaged", triage=tri,
                                     decimals=metric_decimals(p.claim)))  # fmt: skip
            continue
        setup0 = prepare_smoke(out, store, p.plan.entrypoint)
        setup: SmokeSetup = replace(setup0, example=p.command)
        build = make_build(
            setup, out, store, plan_env=deps["plan_env"], image_exists=deps["image_exists"],
            builder=deps["build_image"], timeout_s=float(deps.get("smoke_timeout_s", 1200)),
            build_timeout=float(deps.get("build_timeout_s", 3600)), log=log,
        )  # fmt: skip
        state, cstate = setup.fix_state0, setup.critic_state0
        patches = tuple(a.diff for a in cstate.stack)
        inp = build(state)
        argv = full_argv(p.command, state)
        hf_revs = pinned_revisions(store.load_evidence().values())
        digest = run_digest(image=inp.image, state=state, patches=patches, argv=argv,
                            hf_revisions=hf_revs)  # fmt: skip
        evidence = store.load_evidence()
        dec = metric_decimals(p.claim)
        done = completed_run(evidence.values(), digest, p.claim.metric)
        if done is not None:
            out_runs.append(ClaimRun(cid, shlex.join(argv), inp.image, digest,
                                     "already_completed", existing=done,
                                     decimals=dec))  # fmt: skip
            continue

        # 1. pre-flight smoke on the plan's command (budget overrides)
        smoke_cmd = plan_smoke(p.command, inp.arguments, state.overrides).command
        smoke_digest = smoke_input_digest(
            image=inp.image, state=state, patches=patches, command=smoke_cmd
        )
        reused = _stored_smoke(evidence, setup.source, smoke_digest)
        smoke_id: str | None
        if reused is not None:
            c = reused.content
            passed, stop = True, "passed"
            sec, method = float(c["sec_per_epoch"]), str(c["timing"]["method"])
            wall = float(c.get("duration_s") or 0.0)
            smoke_id = reused.evidence_id
            image = inp.image
        else:
            recs: list[str] = []

            def record(it: Iteration, setup: SmokeSetup = setup, recs: list[str] = recs) -> None:
                rec = record_iteration(store, out, setup, it)
                recs.append(rec.smoke.evidence_id)
                r = it.result
                log(f"  smoke:        {r.signal} passed={r.passed} "
                    f"duration={r.duration_s:.1f}s evidence={rec.smoke.evidence_id[:12]}"
                    + (f" fix={it.action.kind} {it.action.params}" if it.action else "")
                    + (f" critic={it.critic.status}" if it.critic else ""))  # fmt: skip

            outcome = smoke_loop(
                build,
                setup.ctx,
                state=state,
                auto_fix=True,
                max_fixes=max(0, MAX_KNOWN_FIXES - setup.known_fixes0),
                record=record,
                runner=deps["runner"],
                critic=deps["make_critic"](setup),
                critic_state=cstate,
                rule=make_rule_fn(store, setup, policy),
            )
            last = outcome.iterations[-1]
            passed, stop = last.result.passed, outcome.stop
            sec = last.result.timing.sec_per_epoch
            method = last.result.timing.method
            wall = last.result.duration_s
            smoke_id = recs[-1] if recs else None
            state, cstate, image = outcome.state, outcome.critic_state, last.image
            patches = tuple(a.diff for a in cstate.stack)
            argv = full_argv(p.command, state)
            digest = run_digest(image=image, state=state, patches=patches, argv=argv,
                                hf_revisions=hf_revs)  # fmt: skip

        # 0b. resume support + the claim's latest interrupted run (final digest)
        evidence = store.load_evidence()
        support, support_ev = record_resume_support(
            store, repo_dir=setup.repo_dir, entrypoint=p.plan.entrypoint, spec=spec,
            argv=argv, source=setup.source, plan_evidence_id=p.evidence.evidence_id,
            parsed_evidence_id=parsed_evidence_id(evidence, setup.source, p.plan.entrypoint),
        )  # fmt: skip
        resume: Resume | None = None
        restart: Restart | None = None
        run_argv = argv
        latest = latest_incomplete_run(out, evidence, cid, digest)
        if latest is not None:
            if latest.orphan:  # lost with the CLI: stop its container, record its GPU time
                latest = record_lost_segment(
                    out,
                    store,
                    latest,
                    claim_id=cid,
                    digest=digest,
                    source=setup.source,
                    links=(p.evidence.evidence_id,),
                    reap=deps.get("reap_container", reap_container),
                )
                lost = latest.records[-1]
                log(f"  lost run:     {latest.run_id} had no run_result (the CLI died with it); "
                    f"recorded run_lost + aborted run_result {lost.evidence_id[:12]} "
                    f"({lost.content.get('duration')} s, not an attempt)")  # fmt: skip
            evidence = store.load_evidence()
            got, run_argv = decide_resume(latest, evidence, support, support_ev, argv)
            resume, restart = (got, None) if isinstance(got, Resume) else (None, got)

        # 2. estimate + caps
        evidence = store.load_evidence()
        epochs = planned_epochs([(a.flag, a.value) for a in p.plan.args], spec)
        est_epochs = remaining_epochs(epochs, resume)  # a resumed segment: the rest only
        prior_h = resume.prior_gpu_h if resume is not None else 0.0
        overhead = 0.0
        estimate: float | None = None
        if passed and sec is not None and est_epochs is not None:
            overhead = eval_overhead_s(
                sec_per_epoch=sec, smoke_duration_s=wall, timing_method=method,
                epochs=est_epochs,
            )  # fmt: skip
            estimate = estimate_gpu_hours(sec, est_epochs, overhead)
        caps = caps_from_env(env, spent_gpu_hours(evidence.values()))
        decision, reason = decide(passed, estimate, caps, prior_h)
        if not passed:
            reason += f" ({stop})"
        timeout = (run_timeout_s(estimate, max(0.0, caps.run_h - prior_h))
                   if estimate is not None else None)  # fmt: skip
        pf_content = {
            "sec_per_epoch": sec,
            "timing_method": method,
            "smoke_wall_s": round(wall, 1),
            "planned_epochs": epochs,
            "eval_overhead_s": round(overhead, 1),
            "estimate_h": None if estimate is None else round(estimate, 3),
            "caps": caps.as_content(),
            "timeout_s": None if timeout is None else round(timeout),
            "decision": decision,
            "reason": reason,
            "smoke_reused": reused is not None,
        }
        if resume is not None:
            pf_content["resume"] = {
                "run_id": resume.run_id, "checkpoint": resume.checkpoint, "kind": resume.kind,
                "epoch": resume.epoch, "remaining_epochs": est_epochs,
                "prior_gpu_h": round(prior_h, 4), "resume_support_id": support_ev.evidence_id,
            }  # fmt: skip
        elif restart is not None:
            pf_content["restart"] = {"run_id": restart.run_id, "reason": restart.reason}
        pf_ev = preflight_evidence(
            p=p, source=setup.source, plan_digest=current.input_digest, digest=digest,
            argv=run_argv, image=image, pf=pf_content, smoke_evidence_id=smoke_id,
        )  # fmt: skip
        store.append_evidence(pf_ev)
        pf = Preflight(
            smoke_passed=passed, smoke_reused=reused is not None, smoke_evidence_id=smoke_id,
            smoke_stop=stop, sec_per_epoch=sec, timing_method=method, epochs=epochs,
            overhead_s=overhead, estimate_h=estimate, caps=caps, decision=decision,
            reason=reason, timeout_s=timeout, evidence=pf_ev,
        )  # fmt: skip

        # fidelity inputs
        events = store.load_events()
        states = fold_unknowns(events, evidence)
        pe = deps["plan_env"](out, False)
        env_ev = env_plan_to_evidence(
            pe.plan, pe.spec_evidence.source, links=(pe.spec_evidence.evidence_id,), gpu=pe.gpu
        )
        a_ids = assumption_ids(p, events, states, env_ev.evidence_id)
        faithful = is_spec_faithful(
            plan_faithful=p.plan.is_spec_faithful(states),
            env_deviations=len(pe.plan.deviations),
            plan_deviations=plan_deviation_count(p),
            known_fix_deviations=known_fix_deviation_count(evidence.values(), setup.source),
            critic_patches=len(cstate.stack),
            assumption_evidence_ids=a_ids,
        )
        command = shlex.join(run_argv)
        done = completed_run(evidence.values(), digest, p.claim.metric)
        if done is not None:  # the smoke led to a state that already has a completed run
            out_runs.append(ClaimRun(cid, command, image, digest, "already_completed", pf,
                                     existing=done, spec_faithful=faithful,
                                     decimals=dec))  # fmt: skip
            continue
        if not passed and stop == "awaiting_approval":  # a pre-flight critic patch waits
            out_runs.append(ClaimRun(cid, command, image, digest, "awaiting_approval", pf,
                                     spec_faithful=faithful, decimals=dec,
                                     approval=GateResult("pending", reason)))  # fmt: skip
            continue
        if preflight_only or decision != "run":
            status: Literal["preflight_only", "skipped"] = (
                "skipped" if decision != "run" else "preflight_only"
            )
            out_runs.append(ClaimRun(cid, command, image, digest, status, pf,
                                     spec_faithful=faithful, decimals=dec))  # fmt: skip
            continue

        # 2b. human approval of the full run
        assert estimate is not None
        request = full_run_request(p, source=setup.source, digest=digest, command=command,
                                   image=image, estimate_h=estimate,
                                   preflight_id=pf_ev.evidence_id)  # fmt: skip
        g = full_run_gate(store, request, policy, estimate)
        if g.status in ("pending", "rejected"):
            st: Literal["awaiting_approval", "rejected"] = (
                "awaiting_approval" if g.status == "pending" else "rejected"
            )
            out_runs.append(ClaimRun(cid, command, image, digest, st, pf,
                                     spec_faithful=faithful, decimals=dec,
                                     approval=g))  # fmt: skip
            continue

        # 3. reserve the estimate (a resumed segment: what is left), then execute
        assert timeout is not None and sec is not None
        found = stored_manifest(evidence, setup.source)
        manifest = found[1] if found is not None else None
        shared = shared_touched(manifest, patches) if manifest is not None else ()
        approved = approved_eval_diffs(evidence, setup.source)
        eval_diffs = tuple(d for d in patches if d in approved)
        eval_files = tuple(sorted({f for d in eval_diffs for f in approved[d]}))
        ms = p.plan.metric_source
        metric_lines = [
            str(r.get("line"))
            for r in evidence[ms.metric_line_evidence_id].content.get("result", [])
            if isinstance(r, Mapping)
        ]
        job = RunJob(
            claim_id=cid,
            source=setup.source,
            image=image,
            clone_dir=setup.repo_dir,
            argv=run_argv,
            patches=patches,
            prep_dirs=state.prep_dirs,
            tty=state.tty,
            data_mounts=tuple(
                (*setup.base_mounts, *((setup.cache, m.container) for m in state.mounts))
            ),
            metric=MetricSpec(
                claim_metric=p.claim.metric,
                pattern=ms.pattern,
                which=ms.which,
                conversion=ms.conversion,
                raw_name=raw_metric_name(metric_lines, ms.pattern),
            ),
            run_digest=digest,
            timeout_s=timeout,
            planned_epochs=epochs,
            spec_faithful=faithful,
            assumption_evidence_ids=a_ids,
            links=(p.evidence.evidence_id, pf_ev.evidence_id),
            output_dirs=declared_output_dirs(
                parsed_arguments(evidence, setup.source, p.plan.entrypoint), argv
            ),
            manifest=manifest,
            manifest_evidence_id=found[0].evidence_id if found is not None else None,
            shared_files_patched=shared,
            approved_eval_diffs=eval_diffs,
            eval_code_patched=eval_files,
            resume=resume,
            stall_s=stall_s,
            stall_gpu_max=stall_gpu,
        )
        held = reserve_gpu(
            store, claim_id=cid, digest=digest, estimate_h=estimate, prior_h=prior_h, env=env,
            source=setup.source, links=(p.evidence.evidence_id, pf_ev.evidence_id),
            resume=pf_content.get("resume"),
        )  # fmt: skip
        if held.kind == REFUSED_KIND:
            log(f"  refused:      {held.content['reason']} (budget_refused "
                f"{held.evidence_id[:12]})")  # fmt: skip
            out_runs.append(ClaimRun(cid, command, image, digest, "skipped", pf,
                                     spec_faithful=faithful, decimals=dec,
                                     refusal=held))  # fmt: skip
            continue
        log(f"  reserved:     {held.content['reserved_h']:.2f} GPU h "
            f"(gpu_reserved {held.evidence_id[:12]})")  # fmt: skip
        why = "run_ended"
        try:
            if restart is not None:
                r_ev = run_restarted_evidence(
                    restart, claim_id=cid, digest=digest, source=setup.source,
                    links=(p.evidence.evidence_id, pf_ev.evidence_id),
                )  # fmt: skip
                store.append_evidence(r_ev)
                log(f"  restart:      {restart.run_id} not resumed ({restart.reason}: "
                    f"{restart.detail}); fresh run, run_restarted "
                    f"{r_ev.evidence_id[:12]}")  # fmt: skip
            deps["unload"]()
            log(f"  running:      {command} (timeout {timeout / 3600:.2f} h)")
            report = execute_job(
                job, out, store, runner=deps["runner"], no_checkpoints=no_checkpoints,
                progress=progress, image_exists=deps["image_exists"],
            )  # fmt: skip
        except Exception:
            why = "crashed"
            raise
        except BaseException:
            why = "interrupted"
            raise
        finally:
            rel = release_gpu(store, held, why)
            log(f"  released:     {rel.content['released_h']:.2f} of "
                f"{rel.content['reserved_h']:.2f} GPU h unused ({rel.content['used_h']:.2f} h "
                f"used; gpu_released {rel.evidence_id[:12]})")  # fmt: skip
        if report.completed:  # a scored replacement: abandoned working copies can go
            for gone in cleanup_abandoned_workdirs(out, store, cid, source=setup.source):
                log(f"  cleaned:      working copy of abandoned run {gone.content['run_id']} "
                    f"({gone.content['bytes']} bytes; workdir_cleaned "
                    f"{gone.evidence_id[:12]})")  # fmt: skip
        out_runs.append(ClaimRun(cid, command, image, digest, "ran", pf, report=report,
                                 spec_faithful=faithful, decimals=dec))  # fmt: skip
    return out_runs
