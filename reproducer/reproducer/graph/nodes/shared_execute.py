"""Execute selector plans (D65): one execution per notebook, one ExperimentResult per claim.

Selector plans (RunPlan.metric_source.output_selector) of the same notebook share one run:
their config digest (execute.run_digest over image, fix state, patches and the papermill
command) is the same, so the notebook executes once and every claim's metric is read from that
execution's outputs through its own selector (domain/output_selector.py). Each claim gets its
own run_result evidence pointing at the shared run_id (content shared_run: true); GPU time is
counted once per run_id (execute.spent_gpu_hours).

Run source, in order:
  1. a completed run_result of this claim with the same config digest -> already_completed;
  2. the whole notebook already ran before plan with this config digest (notebook_run,
     graph/nodes/notebook_prerun.py) -> that execution is the run, whatever its outcome:
     notebook_run_reused_as_run evidence (execution, observed), nothing executes (never the
     same config twice);
  3. eval-only notebook (subtask C names no train script) whose newest smoke executed every
     code cell without an error (exit 0, not timed out) -> that execution is the run:
     smoke_reused_as_run evidence (execution, observed), nothing executes;
  4. otherwise the whole notebook runs once (papermill, no time box, the per-run GPU cap as
     timeout and estimate: a notebook has no epoch timing), behind the usual approval gate and
     GPU reservation.
Untrusted code runs only in the locked-down container (smoke.run_smoke)."""

from __future__ import annotations

import shlex
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from reproducer.domain.approval import policy_from_env
from reproducer.domain.contracts import ExperimentResult
from reproducer.domain.device import device_fields
from reproducer.domain.env_rules import env_plan_to_evidence
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.gpu_budget import REFUSED_KIND
from reproducer.domain.hf_assets import pinned_revisions
from reproducer.domain.ledger import make_run_evidence
from reproducer.domain.metric_format import metric_decimals
from reproducer.domain.output_selector import SelectorTerms, read_selector
from reproducer.domain.run_plan import convert
from reproducer.domain.unknowns import fold_unknowns
from reproducer.graph.nodes.execute import (
    ClaimRun,
    IdleRelease,
    MetricReading,
    Preflight,
    RunReport,
    assumption_ids,
    caps_from_env,
    decide,
    full_run_gate,
    full_run_request,
    is_completed,
    is_spec_faithful,
    known_fix_deviation_count,
    plan_deviation_count,
    preflight_evidence,
    reserve_gpu,
    run_digest,
    spent_gpu_hours,
    triage_before_execute,
)
from reproducer.graph.nodes.orchestrator import PlannedClaim
from reproducer.graph.nodes.shared_runs import (
    NOTEBOOK_METRICS,
    NotebookRun,
    eval_only,
    executed_notebook,
    notebook_runs,
    store_terms,
)
from reproducer.graph.nodes.smoke import make_build, prepare_smoke, run_smoke
from reproducer.providers.store import RunStore, make_ref
from reproducer.rules.known_fixes import FixState, colab_path_mount_evidence

PARTIAL_RUN = "partial_run"  # run_result marker: value from a run that did not finish


def is_selector_plan(p: PlannedClaim) -> bool:
    return getattr(p.plan.metric_source, "output_selector", None) is not None


def selector_result(
    p: PlannedClaim, metric_text: str, *, run_id: str, exit_code: int | None, timed_out: bool,
    log_ref: str, digest: str, duration_s: float, executed: Mapping[str, Any] | None = None,
    terms: SelectorTerms | None = None, gpu_usage: Mapping[str, Any] | None = None,
) -> tuple[ExperimentResult, MetricReading]:  # fmt: skip
    """The claim's ExperimentResult from a shared run's outputs, read through its selector
    (with the executed notebook: section-context labels, as the selector was checked). A run
    that did not finish but printed the selector's value gives it as raw only, partial_run
    (is_partial_reading): its exit code stays and the claim metric is left out (never
    completed, never scored by the ledger)."""
    ms = p.plan.metric_source
    sel = str(ms.output_selector)
    code = -1 if exit_code is None else exit_code
    if timed_out and code == 0:
        code = -1
    raw = read_selector(sel, metric_text, executed, terms)  # named as it was checked (D72)
    if raw is None:
        reading = MetricReading(None, None, f"selector {sel} not in the run's outputs")
    else:
        ok = "ok" if code == 0 else (
            f"{PARTIAL_RUN}: the run did not finish "
            f"({'timeout' if timed_out else f'exit {exit_code}'}); the value is an output it "
            "printed before"
        )  # fmt: skip
        try:
            value = convert(raw, ms.conversion)
            # MetricReading.value: completed runs only (a partial run keeps the raw value)
            reading = MetricReading(raw, value if code == 0 else None, ok)
        except ValueError as e:
            reading = MetricReading(raw, None, f"conversion failed: {e}")
    metrics: dict[str, float] = {}
    if reading.raw is not None:
        metrics[f"raw:{sel}"] = reading.raw
    if reading.value is not None:  # None for a partial run: it never completes the claim
        metrics[p.claim.metric] = reading.value
    duration = max(0.0, duration_s)
    return ExperimentResult(
        claim_id=p.claim.claim_id, run_id=run_id, exit_code=code, metrics=metrics,
        log_ref=log_ref, config_digest=digest, duration=round(duration, 1),
        gpu_hours=device_fields(duration, gpu_usage)["gpu_hours"],  # D73: 0 on an idle GPU
    ), reading  # fmt: skip


def is_partial_reading(result: ExperimentResult, reading: MetricReading) -> bool:
    """A value read from a run that did not finish (selector_result)."""
    return result.exit_code != 0 and reading.raw is not None


def completed_claim_run(
    evidence: Mapping[str, Evidence], digest: str, claim_id: str, metric: str
) -> Evidence | None:
    hit = None
    for ev in evidence.values():
        if (
            ev.kind == "run_result"
            and ev.content.get("config_digest") == digest
            and ev.content.get("claim_id") == claim_id
            and is_completed(ev.content, metric)
        ):
            hit = ev  # fmt: skip
    return hit


def reused_evidence(
    *, notebook: str, smoke: Evidence, run_id: str, digest: str, claim_ids: Sequence[str],
    cells: int, source: str,
) -> Evidence:  # fmt: skip
    if smoke.kind == "notebook_run":  # the whole notebook ran once before plan
        return make_evidence(
            kind="notebook_run_reused_as_run", source=source,
            locator=f"notebook_run_reused_as_run:{notebook}",
            content={"notebook": notebook, "notebook_run_evidence_id": smoke.evidence_id,
                     "run_id": run_id, "run_digest": digest, "claim_ids": sorted(claim_ids),
                     "cells_executed": cells},
            confidence="observed", authority="execution", links=(smoke.evidence_id,),
        )  # fmt: skip
    return make_evidence(
        kind="smoke_reused_as_run", source=source, locator=f"smoke_reused_as_run:{notebook}",
        content={"notebook": notebook, "smoke_evidence_id": smoke.evidence_id, "run_id": run_id,
                 "run_digest": digest, "claim_ids": sorted(claim_ids), "cells_executed": cells},
        confidence="observed", authority="execution", links=(smoke.evidence_id,),
    )  # fmt: skip


def _code_cells(run_dir: Path) -> int:
    import json

    try:
        nb = json.loads((run_dir / "out" / "executed.ipynb").read_text(errors="replace"))
    except (OSError, ValueError):
        return 0
    return sum(1 for c in nb.get("cells") or () if c.get("cell_type") == "code")


def run_selector_plans(
    out: Path,
    store: RunStore,
    deps: Mapping[str, Any],
    plans: Sequence[PlannedClaim],
    *,
    plan_digest: str,
    preflight_only: bool = False,
    log: Callable[[str], None] = lambda s: None,
) -> list[ClaimRun]:
    """Selector plans, grouped by notebook (see the module docstring)."""
    import os

    env: Mapping[str, str] = deps.get("env", os.environ)
    policy = policy_from_env(env)
    groups: dict[str, list[PlannedClaim]] = {}
    for p in plans:
        groups.setdefault(p.plan.entrypoint, []).append(p)
    runs_out: list[ClaimRun] = []
    for nb, ps in groups.items():
        live: list[PlannedClaim] = []
        for p in ps:
            tri = triage_before_execute(store, p.claim)
            if tri is not None:
                runs_out.append(ClaimRun(p.claim.claim_id, "", "", "", "triaged", triage=tri,
                                         decimals=metric_decimals(p.claim)))  # fmt: skip
            else:
                live.append(p)
        if not live:
            continue
        setup = prepare_smoke(out, store, nb)
        build = make_build(
            setup, out, store, plan_env=deps["plan_env"], image_exists=deps["image_exists"],
            builder=deps["build_image"], timeout_s=float(deps.get("smoke_timeout_s", 1200)),
            build_timeout=float(deps.get("build_timeout_s", 3600)), log=log,
        )  # fmt: skip
        state: FixState = setup.fix_state0
        patches = tuple(a.diff for a in setup.critic_state0.stack)
        inp = build(state)
        evidence = store.load_evidence()
        nb_run = notebook_runs(evidence, out).get(nb)
        argv = (
            tuple(shlex.split(nb_run.evidence.content["command"]))
            if nb_run
            else tuple(live[0].argv)
        )  # what ran (the smoke's papermill argv), else the plan
        digest = run_digest(image=inp.image, state=state, patches=patches, argv=argv,
                            hf_revisions=pinned_revisions(evidence.values()))  # fmt: skip
        command = shlex.join(argv)
        log(f"shared run:     {nb}: {len(live)} claim(s), one execution (config {digest[:12]})")
        todo: list[PlannedClaim] = []
        for p in live:
            done = completed_claim_run(evidence, digest, p.claim.claim_id, p.claim.metric)
            if done is not None:
                runs_out.append(ClaimRun(p.claim.claim_id, command, inp.image, digest,
                                         "already_completed", existing=done,
                                         decimals=metric_decimals(p.claim)))  # fmt: skip
            else:
                todo.append(p)
        if not todo:
            continue
        pe = deps["plan_env"](out, False)
        env_ev = env_plan_to_evidence(
            pe.plan, pe.spec_evidence.source, links=(pe.spec_evidence.evidence_id,), gpu=pe.gpu
        )
        events = store.load_events()
        states = fold_unknowns(events, evidence)

        def faithful(p: PlannedClaim, n_patches: int) -> tuple[bool, tuple[str, ...]]:
            a_ids = assumption_ids(p, events, states, env_ev.evidence_id)  # noqa: B023
            return is_spec_faithful(
                plan_faithful=p.plan.is_spec_faithful(states),  # noqa: B023
                env_deviations=len(pe.plan.deviations),  # noqa: B023
                plan_deviations=plan_deviation_count(p),
                known_fix_deviations=known_fix_deviation_count(evidence.values(),  # noqa: B023
                                                               setup.source),  # noqa: B023
                critic_patches=n_patches,
                assumption_evidence_ids=a_ids,
            ), a_ids  # fmt: skip

        prerun = (nb_run is not None and nb_run.full_run
                  and nb_run.evidence.content.get("config_digest") == digest)  # fmt: skip
        reusable = prerun or (nb_run is not None and nb_run.whole and nb_run.passed
                              and eval_only(evidence, setup.source, nb))  # fmt: skip
        if reusable:
            assert nb_run is not None
            runs_out += record_reused_run(
                out, store, nb_run, todo, digest=digest, command=command, image=inp.image,
                source=setup.source, faithful=faithful, log=log,
            )  # fmt: skip
            continue

        # 4. the whole notebook, once (no epoch timing: the per-run cap bounds the estimate)
        caps = caps_from_env(env, spent_gpu_hours(evidence.values()))
        estimate = caps.run_h
        decision, reason = decide(True, estimate, caps, 0.0)
        lead = todo[0]
        pf_content = {
            "sec_per_epoch": None, "timing_method": "none", "smoke_wall_s": None,
            "planned_epochs": None, "eval_overhead_s": 0.0, "estimate_h": round(estimate, 3),
            "caps": caps.as_content(), "timeout_s": round(estimate * 3600),
            "decision": decision,
            "reason": f"{reason}; shared notebook run for {[p.claim.claim_id for p in todo]} "
                      "(no epoch timing: the per-run cap is the estimate)",
            "smoke_reused": False, "shared_run": True,
        }  # fmt: skip
        pf_ev = preflight_evidence(
            p=lead, source=setup.source, plan_digest=plan_digest, digest=digest, argv=argv,
            image=inp.image, pf=pf_content,
            smoke_evidence_id=nb_run.evidence.evidence_id if nb_run else None,
        )  # fmt: skip
        store.append_evidence(pf_ev)
        pf = Preflight(
            smoke_passed=bool(nb_run and nb_run.passed), smoke_reused=False,
            smoke_evidence_id=nb_run.evidence.evidence_id if nb_run else None,
            smoke_stop="passed" if nb_run and nb_run.passed else "not_whole", sec_per_epoch=None,
            timing_method="none", epochs=None, overhead_s=0.0, estimate_h=estimate, caps=caps,
            decision=decision, reason=str(pf_content["reason"]), timeout_s=estimate * 3600,
            evidence=pf_ev,
        )  # fmt: skip

        def each(status: Any, **kw: Any) -> None:
            for p in todo:  # noqa: B023
                runs_out.append(ClaimRun(p.claim.claim_id, command, inp.image, digest,  # noqa: B023
                                         status, pf, decimals=metric_decimals(p.claim),  # noqa: B023
                                         **kw))  # fmt: skip

        if preflight_only or decision != "run":
            each("skipped" if decision != "run" else "preflight_only")
            continue
        request = full_run_request(lead, source=setup.source, digest=digest, command=command,
                                   image=inp.image, estimate_h=estimate,
                                   preflight_id=pf_ev.evidence_id)  # fmt: skip
        g = full_run_gate(store, request, policy, estimate)
        if g.status in ("pending", "rejected"):
            each("awaiting_approval" if g.status == "pending" else "rejected", approval=g)
            continue
        held = reserve_gpu(store, claim_id=lead.claim.claim_id, digest=digest,
                           estimate_h=estimate, prior_h=0.0, env=env, source=setup.source,
                           links=(lead.evidence.evidence_id, pf_ev.evidence_id))  # fmt: skip
        if held.kind == REFUSED_KIND:
            each("skipped", refusal=held)
            continue
        why = "run_ended"
        idle = IdleRelease(store, held)  # D73: an idle GPU is handed back at once
        try:
            deps["unload"]()
            log(f"  running:      {command} (whole notebook, timeout {estimate:.2f} h)")
            res = run_smoke(replace(inp, full_run=True, timeout_s=estimate * 3600,
                                    on_gpu_idle=idle), runner=deps["runner"])  # fmt: skip
        except BaseException:
            why = "crashed"
            raise
        finally:
            idle.done(why)
        text = ""
        try:
            text = (res.run_dir / NOTEBOOK_METRICS).read_text(errors="replace")
        except OSError:
            pass
        log_ref = make_ref(out, res.log_path)
        mount_logged = False
        executed = executed_notebook(res.run_dir)
        for p in todo:
            result, reading = selector_result(
                p, text, run_id=res.run_dir.name, exit_code=res.exit_code,
                timed_out=res.timed_out, log_ref=log_ref, digest=digest,
                duration_s=res.duration_s, executed=executed, terms=store_terms(evidence),
                gpu_usage=res.gpu_usage,
            )  # fmt: skip
            ok, a_ids = faithful(p, len(patches))
            ev = _shared_run_evidence(result, ok, a_ids, setup.source,
                                      (p.evidence.evidence_id, pf_ev.evidence_id,
                                       p.plan.metric_source.metric_line_evidence_id),
                                      timed_out=res.timed_out,
                                      partial=is_partial_reading(result, reading),
                                      gpu_usage=res.gpu_usage)  # fmt: skip
            store.append_evidence(ev)
            if not mount_logged and res.notebook is not None and res.notebook.get("path_mounts"):
                store.append_evidence(
                    colab_path_mount_evidence(
                        res.notebook, source=setup.source, run_evidence_id=ev.evidence_id
                    )
                )
                mount_logged = True
            report = RunReport(result=result, reading=reading, evidence=ev, run_dir=res.run_dir,
                               artifacts=(), timed_out=res.timed_out,
                               oom_killed=res.oom_killed)  # fmt: skip
            runs_out.append(ClaimRun(p.claim.claim_id, command, inp.image, digest, "ran", pf,
                                     report=report, spec_faithful=ok,
                                     decimals=metric_decimals(p.claim)))  # fmt: skip
    return runs_out


def record_reused_run(
    out: Path,
    store: RunStore,
    nb_run: NotebookRun,
    todo: Sequence[PlannedClaim],
    *,
    digest: str,
    command: str,
    image: str,
    source: str,
    faithful: Callable[[PlannedClaim, int], tuple[bool, tuple[str, ...]]],
    log: Callable[[str], None] = lambda s: None,
) -> list[ClaimRun]:
    """The smoke that executed the whole eval-only notebook (or the whole-notebook run before
    plan) is the claims' run: one smoke_reused_as_run (notebook_run_reused_as_run) record,
    then per claim a run_result (shared run_id) whose metric is read through the claim's
    selector, with that execution's exit code. Nothing executes."""
    reuse = reused_evidence(
        notebook=nb_run.notebook, smoke=nb_run.evidence, run_id=nb_run.run_id, digest=digest,
        claim_ids=[p.claim.claim_id for p in todo], cells=_code_cells(nb_run.run_dir),
        source=source,
    )  # fmt: skip
    store.append_evidence(reuse)
    log(f"  reused:       {nb_run.run_id} ran the whole notebook: {reuse.kind} "
        f"{reuse.evidence_id[:12]}")  # fmt: skip
    log_ref = make_ref(out, nb_run.run_dir / NOTEBOOK_METRICS)
    n_patches = len(nb_run.evidence.content.get("patches_applied") or ())
    executed = executed_notebook(nb_run.run_dir)
    runs: list[ClaimRun] = []
    for p in todo:
        result, reading = selector_result(
            p, nb_run.metric_text, run_id=nb_run.run_id,
            exit_code=nb_run.evidence.content.get("exit_code", 0) if nb_run.full_run else 0,
            timed_out=bool(nb_run.full_run and nb_run.evidence.content.get("timed_out")),
            log_ref=log_ref, digest=digest,
            duration_s=float(nb_run.evidence.content.get("duration_s") or 0.0),
            executed=executed, terms=nb_run.terms,
            gpu_usage=nb_run.evidence.content.get("gpu_usage"),
        )  # fmt: skip
        ok, a_ids = faithful(p, n_patches)
        links = (p.evidence.evidence_id, reuse.evidence_id,
                 p.plan.metric_source.metric_line_evidence_id)  # fmt: skip
        ev = _shared_run_evidence(
            result, ok, a_ids, source, links, partial=is_partial_reading(result, reading)
        )
        store.append_evidence(ev)
        report = RunReport(result=result, reading=reading, evidence=ev, run_dir=nb_run.run_dir,
                           artifacts=(), timed_out=False, oom_killed=False)  # fmt: skip
        runs.append(ClaimRun(p.claim.claim_id, command, image, digest, "ran", report=report,
                             spec_faithful=ok, decimals=metric_decimals(p.claim)))  # fmt: skip
    return runs


def _device(result: ExperimentResult, usage: Mapping[str, Any] | None) -> dict[str, Any]:
    """D73 additive fields of a shared run_result (gpu_hours stays the contract field)."""
    f = device_fields(result.duration, usage)
    return {k: v for k, v in f.items() if k != "gpu_hours"} if usage else {}


def _shared_run_evidence(
    result: ExperimentResult, faithful: bool, a_ids: Sequence[str], source: str,
    links: Sequence[str], timed_out: bool = False, partial: bool = False,
    gpu_usage: Mapping[str, Any] | None = None,
) -> Evidence:  # fmt: skip
    ev = make_run_evidence(result, spec_faithful=faithful, assumption_evidence_ids=tuple(a_ids),
                           source=source, links=tuple(links), timed_out=timed_out)  # fmt: skip
    # one execution, several claims: marked shared (GPU time counted once per run_id)
    return make_evidence(kind=ev.kind, source=ev.source, locator=ev.locator,
                         content={**ev.content, "shared_run": True,
                                  **({PARTIAL_RUN: True} if partial else {}),
                                  **(_device(result, gpu_usage))},
                         confidence=ev.confidence, authority=ev.authority,
                         links=list(ev.links))  # fmt: skip
