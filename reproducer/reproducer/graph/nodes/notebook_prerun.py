"""The whole notebook, once, BEFORE plan (D65 option a), so output selectors are checked
against a run that reached the metric cells.

A notebook smoke is time-boxed (smoke_plan.TIME_BOX_S): a notebook that computes its results
table after minutes of inference never prints a metric inside the box, so no selector can be
checked and no claim can be planned. Before the orchestrator runs:

  1. the claims (not blocked by triage) are matched BY TERMS (dataset, model terms, metric;
     output_selector.matching_selectors, never a value) against the selectors of every stored
     run of a notebook entrypoint; every claim has a candidate -> nothing runs;
  2. else each notebook entrypoint subtask C names as an eval / train script (shared_runs.
     prerun_targets) runs once: papermill, no time box, no budget parameter, network none
     (the locked-down container, smoke.run_smoke with full_run), the per-run GPU cap as the
     estimate and timeout (a notebook has no epoch timing), behind the GPU-hour approval gate
     (approval_request action full_run, subject notebook:<path>) and a GPU reservation;
  3. the run is stored as notebook_run evidence (execution, observed; the smoke_result fields
     + config_digest, run_id, gpu_hours) and its outputs feed the selector prompt (names only)
     and the selector check; execute reuses it (notebook_run_reused_as_run) and never runs
     the same config twice. A notebook with a notebook_run of the same config digest, or a
     complete stored run, is never run again here.

A pending approval stops the plan node (awaiting_approval, no LLM call); a rejected one is
recorded and plan goes on without that run (its claims open Unknown output_selector_<id>).

A run that fails is routed by the execute rulebook (rules/classify.py, as a failed smoke), the
route stored on the notebook_run (content failure {cls, pattern, reason, route}):
  timeout     -> budget: never the critic; the same config runs again only when the per-run
                 cap now exceeds the timed-out run's duration (a new approval request: its
                 digest covers the new budget)
  known       -> known_fix: the zero-token fix is recorded (known_fix evidence, fix state),
                 so the next pre-plan run is a new config (new approval); the known-fix cap
                 and the no-op guard apply as in the smoke loop
  critic      -> critic: only with a real traceback from a cell (never papermill's own);
                 recorded, the pre-plan node makes no LLM call
  infra / unfixable (an OOM without a batch argument, a dead kernel, ...) -> stop
Its outputs are still offered as selectors (partial run, shared_runs.NotebookRun.partial).
Untrusted code runs only in the container."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from reproducer.domain.approval import (
    HUMAN_SOURCE,
    approval_request_evidence,
    decisions_for,
    find_request,
    policy_from_env,
    request_digest,
)
from reproducer.domain.breaker import MAX_TRIALS_PER_CLAIM
from reproducer.domain.device import device_fields
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.gpu_budget import REFUSED_KIND
from reproducer.domain.hf_assets import pinned_revisions
from reproducer.domain.smoke_plan import plan_notebook_smoke
from reproducer.domain.triage import stored_claim_triage
from reproducer.graph.nodes.execute import (
    IdleRelease,
    caps_from_env,
    decide,
    full_run_gate,
    reserve_gpu,
    run_digest,
    spent_gpu_hours,
)
from reproducer.graph.nodes.orchestrator import notebook_entrypoints, paper_claims
from reproducer.graph.nodes.shared_runs import (
    NOTEBOOK_RUN_KIND,
    claims_without_candidates,
    notebook_runs,
    prerun_targets,
)
from reproducer.graph.nodes.smoke import (
    SmokeResult,
    SmokeSetup,
    failed_content,
    make_build,
    prepare_smoke,
    run_smoke,
)
from reproducer.graph.routing import MAX_KNOWN_FIXES
from reproducer.providers.store import RunStore, make_ref
from reproducer.rules.classify import Classification, classify
from reproducer.rules.known_fixes import (
    FixAction,
    FixState,
    colab_path_mount_evidence,
    fix_for,
    known_fix_evidence,
)

PrerunStatus = Literal["ran", "already_ran", "awaiting_approval", "rejected", "skipped"]
SUBJECT = "notebook:{path}"


@dataclass(frozen=True)
class PrerunItem:
    notebook: str
    status: PrerunStatus
    reason: str
    estimate_h: float | None = None
    command: str = ""
    image: str = ""
    digest: str = ""
    request: Evidence | None = None
    run: Evidence | None = None


@dataclass(frozen=True)
class PrerunReport:
    claims_without_selector: tuple[str, ...]
    items: tuple[PrerunItem, ...]
    note: str

    @property
    def pending(self) -> tuple[PrerunItem, ...]:
        return tuple(i for i in self.items if i.status == "awaiting_approval")


Route = Literal["budget", "known_fix", "critic", "stop"]


@dataclass(frozen=True)
class PrerunFailure:
    route: Route
    cls: str  # timeout | infra | known | critic | unfixable
    pattern: str | None
    reason: str
    classification: Classification | None = None
    action: FixAction | None = None  # route known_fix: the fix to record

    def content(self) -> dict[str, Any]:
        fix = {"fix": self.action.model_dump(mode="json")} if self.action else {}
        return {"route": self.route, "cls": self.cls, "pattern": self.pattern,
                "reason": self.reason, **fix}  # fmt: skip


def classify_prerun(res: SmokeResult, setup: SmokeSetup, state: FixState, image: str,
                    *, known_fixes_used: int = 0) -> PrerunFailure | None:  # fmt: skip
    """The execute rulebook on a pre-plan run (None: it passed). A timeout is a budget
    question, never the critic; otherwise rules/classify.py on the run as a failed smoke."""
    if res.exit_code == 0 and not res.timed_out:
        return None
    if res.timed_out:
        return PrerunFailure("budget", "timeout", "timeout",
                             f"timed out after {res.duration_s:.0f} s (cells ended: "
                             f"{(res.notebook or {}).get('cells_ended')}): raise the per-run "
                             "budget, not a code fix")  # fmt: skip
    mounted = setup.ctx.mounted | {m.container for m in state.mounts}
    c = classify(failed_content(res, image), setup.ctx.model_copy(update={"mounted": mounted}))
    if c.cls == "known":
        action = fix_for(c, state)
        if action is None:
            return PrerunFailure("stop", "unfixable", c.pattern,
                                 f"{c.reason}; fix already applied", c)  # fmt: skip
        if known_fixes_used >= MAX_KNOWN_FIXES:
            why = f"{c.reason}; known-fix cap {MAX_KNOWN_FIXES} reached"
            return PrerunFailure("stop", "known", c.pattern, why, c)
        return PrerunFailure("known_fix", "known", c.pattern, c.reason, c, action)
    if c.cls == "critic" and res.traceback is not None:
        return PrerunFailure("critic", "critic", c.pattern, c.reason, c)
    return PrerunFailure("stop", c.cls, c.pattern, c.reason, c)


ENV_STOP_CAUSES = ("oom", "kernel_died")  # D71: environmental stops (host memory, signal)
MIN_CONDITION_CHARS = 10  # an approval note stating the changed condition, not "ok"


def env_stop_cause(prev: Evidence) -> str | None:
    """D71: the environmental cause of a stopped pre-plan run (oom: the host / container
    OOM-killed it; kernel_died: papermill's dead kernel), else None. A run stored before the
    route was recorded is read from its signal and traceback."""
    c = prev.content
    failure = c.get("failure")
    if isinstance(failure, Mapping):
        return (str(failure.get("pattern")) if failure.get("route") == "stop"
                and failure.get("pattern") in ENV_STOP_CAUSES else None)  # fmt: skip
    if c.get("timed_out") or c.get("exit_code") in (0, None):
        return None
    if c.get("signal") == "oom":
        return "oom"
    exc = str((c.get("traceback") or {}).get("exc_type", ""))
    return "kernel_died" if exc.endswith("DeadKernelError") else None


def config_attempts(evidence: Mapping[str, Evidence], notebook: str, digest: str) -> int:
    """Pre-plan runs of this notebook config (the per-experiment breaker counts them)."""
    return sum(1 for ev in evidence.values() if ev.kind == NOTEBOOK_RUN_KIND
               and ev.content.get("config_digest") == digest
               and (ev.content.get("notebook") or {}).get("path") == notebook)  # fmt: skip


def env_rerun_gate(store: RunStore, request: Evidence, policy: Any
                   ) -> tuple[str, str, Evidence, str]:  # fmt: skip
    """D71: (status approved | awaiting_approval | rejected, reason, filed request, condition)
    for an environmental rerun. Always a human decision, whatever the policy says (an
    automated approval or a handler never allows it): the request is filed (never answered by
    code); only an approval from human:cli whose note states the changed condition (at least
    MIN_CONDITION_CHARS characters) counts; unattended -> rejected (nothing runs)."""
    evidence = store.load_evidence()
    stored = find_request(evidence, str(request.content["input_digest"]))
    if stored is None:
        if policy.unattended:
            return "rejected", "unattended: an environmental rerun needs a human", request, ""
        store.append_evidence(request)
        stored = request
    dec = next((d for d in decisions_for(store.load_evidence(), stored.evidence_id)
                if d.source == HUMAN_SOURCE), None)  # the first human:cli decision  # fmt: skip
    if dec is None:
        return ("awaiting_approval", "environmental rerun: needs a human approval whose note "
                "states the changed condition", stored, "")  # fmt: skip
    note = str(dec.content.get("note", "")).strip()
    if dec.content.get("decision") != "approved":
        return "rejected", f"rejected_by_human: {note or '(no note)'}", stored, ""
    if len(note) < MIN_CONDITION_CHARS:
        return ("rejected", f"the approval note {note!r} does not state the changed condition",
                stored, "")  # fmt: skip
    return "approved", note, stored, note


def budget_rerun(prev: Evidence, cap_h: float) -> bool:
    """A timed-out pre-plan run of this config may run again: the per-run cap now exceeds
    the duration it was stopped at (a timeout always routes to budget, also for a run stored
    before the route was recorded)."""
    c = prev.content
    return bool(c.get("timed_out")) and cap_h * 3600.0 > float(c.get("duration_s") or 0.0) + 60.0


def notebook_run_evidence(
    res: SmokeResult, *, out: Path, notebook: str, image: str, digest: str, source: str,
    missing: Sequence[str], links: Sequence[str], failure: PrerunFailure | None = None,
    rerun: Mapping[str, Any] | None = None,
) -> Evidence:  # fmt: skip
    """The pre-plan whole-notebook run (execution, observed)."""
    ok = res.exit_code == 0 and not res.timed_out
    content = {
        **res.details(attempt=1, log_ref=make_ref(out, res.log_path), image=image),
        "passed": bool(res.passed) and ok,
        "full_run": True,
        "subject": SUBJECT.format(path=notebook),
        "config_digest": digest,
        "run_id": res.run_dir.name,
        **device_fields(res.duration_s, res.gpu_usage),  # D73: device, gpu_hours, cpu_hours
        "claims_without_selector": list(missing),
        **({"failure": failure.content()} if failure is not None else {}),  # additive
        **({"rerun": dict(rerun)} if rerun else {}),  # D71: {of, cause, condition, attempt}
    }
    return make_evidence(kind=NOTEBOOK_RUN_KIND, source=source,
                         locator=f"notebook_run:{res.run_dir.name}", content=content,
                         confidence="observed", authority="execution",
                         links=tuple(links))  # fmt: skip


def stored_notebook_run(evidence: Mapping[str, Evidence], notebook: str,
                        digest: str) -> Evidence | None:  # fmt: skip
    hit = None
    for ev in evidence.values():
        if (ev.kind == NOTEBOOK_RUN_KIND and ev.content.get("config_digest") == digest
                and (ev.content.get("notebook") or {}).get("path") == notebook):  # fmt: skip
            hit = ev
    return hit


def prerun_notebooks(
    out: Path,
    store: RunStore,
    deps: Mapping[str, Any],
    *,
    log: Callable[[str], None] = lambda s: None,
) -> PrerunReport:
    """See the module docstring."""
    env: Mapping[str, str] = deps.get("env", os.environ)
    evidence = store.load_evidence()
    notebooks = notebook_entrypoints(evidence)
    if not notebooks:
        return PrerunReport((), (), "no notebook entrypoint")
    claims = [c for cid, (c, _) in paper_claims(evidence).items()
              if not stored_claim_triage(evidence.values(), cid)[0]]  # fmt: skip
    runs = {nb: r for nb, r in notebook_runs(evidence, out).items() if nb in notebooks}
    missing = tuple(claims_without_candidates(runs, claims))
    if not missing:
        return PrerunReport((), (), "every claim matches a selector of a stored run by terms")
    source = next((ev.source for ev in reversed(evidence.values())
                   if ev.kind == "repo_file" and ev.locator == "inventory"), "")  # fmt: skip
    targets = prerun_targets(evidence, source, notebooks)
    if not targets:
        return PrerunReport(missing, (), "subtask C names no notebook entrypoint as an eval or "
                                         "train script: nothing runs before plan")  # fmt: skip
    policy = policy_from_env(env)
    items: list[PrerunItem] = []
    for nb in targets:
        prev = runs.get(nb)
        if prev is not None and prev.whole and not prev.full_run:
            items.append(PrerunItem(nb, "skipped", f"a complete run ({prev.run_id}) is stored; "
                                    "its outputs match none of these claims"))  # fmt: skip
            continue
        setup = prepare_smoke(out, store, nb)
        build = make_build(
            setup, out, store, plan_env=deps["plan_env"], image_exists=deps["image_exists"],
            builder=deps["build_image"], timeout_s=float(deps.get("smoke_timeout_s", 1200)),
            build_timeout=float(deps.get("build_timeout_s", 3600)), log=log,
        )  # fmt: skip
        state = setup.fix_state0
        patches = tuple(a.diff for a in setup.critic_state0.stack)
        inp = build(state)
        plan, _ = plan_notebook_smoke(nb, inp.arguments, inp.fix_overrides, budget=False)
        evidence = store.load_evidence()
        digest = run_digest(image=inp.image, state=state, patches=patches, argv=plan.argv,
                            hf_revisions=pinned_revisions(evidence.values()))  # fmt: skip
        base = {"command": plan.command, "image": inp.image, "digest": digest}
        done = stored_notebook_run(evidence, nb, digest)
        caps = caps_from_env(env, spent_gpu_hours(evidence.values()))
        rerun = done is not None and budget_rerun(done, caps.run_h)
        cause = env_stop_cause(done) if done is not None and not rerun else None
        if done is not None and not rerun and cause is None:  # never the same config twice
            items.append(PrerunItem(nb, "already_ran", f"notebook_run {done.evidence_id[:12]} "
                                    "has this config", run=done, **base))  # fmt: skip
            continue
        attempts = config_attempts(evidence, nb, digest)
        if cause is not None and attempts >= MAX_TRIALS_PER_CLAIM:  # D71 breaker
            items.append(PrerunItem(nb, "skipped", f"breaker: {attempts} runs of this config "
                                    f"(max {MAX_TRIALS_PER_CLAIM}); last stop {cause}",
                                    run=done, **base))  # fmt: skip
            continue
        estimate = caps.run_h  # no epoch timing: the per-run cap bounds the whole run
        decision, why = decide(True, estimate, caps, 0.0)
        if decision != "run":
            items.append(PrerunItem(nb, "skipped", why, estimate, **base))
            continue
        subject = SUBJECT.format(path=nb)
        request = approval_request_evidence(
            action="full_run", subject=subject, cost={"gpu_h": round(estimate, 3)},
            detail={"command": plan.command, "image": inp.image, "run_digest": digest,
                    "notebook": nb, "mode": "whole notebook before plan: papermill, no time "
                    "box, network none; estimate = per-run GPU cap (no epoch timing)",
                    "claims_without_selector": list(missing),
                    **({"budget_rerun_of": done.evidence_id} if rerun and done else {}),
                    **({"environmental_rerun_of": done.evidence_id, "cause": cause,
                        "requires": "a human approval whose note states the changed condition"}
                       if cause is not None and done else {})},
            # a budget rerun is a new request (an approval covers the budget it was asked for);
            # an environmental rerun is a new request after each stop (D71)
            input_digest=request_digest("full_run", {
                "notebook": nb, "run_digest": digest,
                **({"budget_h": round(estimate, 3)} if rerun else {}),
                **({"rerun_after": done.evidence_id} if cause is not None and done else {})}),
            source=setup.source, links=(setup.entry_evidence.evidence_id,),
        )  # fmt: skip
        rerun_info: dict[str, Any] | None = None
        if cause is not None and done is not None:  # D71: a human, with the changed condition
            status, why, filed, condition = env_rerun_gate(store, request, policy)
            if status != "approved":
                items.append(PrerunItem(nb, status, why, estimate, request=filed, **base))  # type: ignore[arg-type]
                continue
            rerun_info = {"of": done.evidence_id, "cause": cause, "condition": condition,
                          "attempt": attempts + 1}  # fmt: skip
        else:
            g = full_run_gate(store, request, policy, estimate)
            filed = g.request or request
            if g.status == "pending":
                items.append(PrerunItem(nb, "awaiting_approval", g.reason, estimate,
                                        request=filed, **base))  # fmt: skip
                continue
            if g.status == "rejected":
                items.append(PrerunItem(nb, "rejected", g.rejection_text, estimate,
                                        request=filed, **base))  # fmt: skip
                continue
        held = reserve_gpu(store, claim_id=subject, digest=digest, estimate_h=estimate,
                           prior_h=0.0, env=env, source=setup.source,
                           links=(filed.evidence_id,))  # fmt: skip
        if held.kind == REFUSED_KIND:
            items.append(PrerunItem(nb, "skipped", str(held.content.get("reason")), estimate,
                                    request=filed, **base))  # fmt: skip
            continue
        idle = IdleRelease(store, held)  # D73: an idle GPU is handed back at once
        try:
            deps["unload"]()
            log(f"  pre-plan run: {plan.command} (whole notebook, timeout {estimate:.2f} h)")
            res = run_smoke(replace(inp, full_run=True, timeout_s=estimate * 3600,
                                    on_gpu_idle=idle), runner=deps["runner"])  # fmt: skip
            failure = classify_prerun(res, setup, state, inp.image,
                                      known_fixes_used=setup.known_fixes0)  # fmt: skip
            run_ev = notebook_run_evidence(
                res, out=out, notebook=nb, image=inp.image, digest=digest, source=setup.source,
                missing=missing, links=(filed.evidence_id, held.evidence_id), failure=failure,
                rerun=rerun_info,
            )  # fmt: skip
            store.append_evidence(run_ev)
            if failure is not None and failure.route == "known_fix":
                assert failure.action is not None and failure.classification is not None
                store.append_evidence(known_fix_evidence(
                    failure.action, failure.classification, source=setup.source,
                    smoke_evidence_id=run_ev.evidence_id))  # fmt: skip
            if res.notebook is not None and res.notebook.get("path_mounts"):
                store.append_evidence(
                    colab_path_mount_evidence(
                        res.notebook, source=setup.source, run_evidence_id=run_ev.evidence_id
                    )
                )
        except BaseException:
            idle.done("crashed")
            raise
        idle.done("run_ended")
        routed = "" if failure is None else f"; {failure.cls} -> {failure.route}: {failure.reason}"
        items.append(PrerunItem(nb, "ran", f"exit {res.exit_code}, {res.duration_s:.0f} s{routed}",
                                estimate, request=filed, run=run_ev, **base))  # fmt: skip
    return PrerunReport(missing, tuple(items), f"{len(missing)} claim(s) without a selector")
