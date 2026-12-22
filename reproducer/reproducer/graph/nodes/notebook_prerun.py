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
Untrusted code runs only in the container."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from reproducer.domain.approval import approval_request_evidence, policy_from_env, request_digest
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.gpu_budget import REFUSED_KIND
from reproducer.domain.hf_assets import pinned_revisions
from reproducer.domain.smoke_plan import plan_notebook_smoke
from reproducer.domain.triage import stored_claim_triage
from reproducer.graph.nodes.execute import (
    caps_from_env,
    decide,
    full_run_gate,
    release_gpu,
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
from reproducer.graph.nodes.smoke import SmokeResult, make_build, prepare_smoke, run_smoke
from reproducer.providers.store import RunStore, make_ref
from reproducer.rules.known_fixes import colab_path_mount_evidence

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


def notebook_run_evidence(
    res: SmokeResult, *, out: Path, notebook: str, image: str, digest: str, source: str,
    missing: Sequence[str], links: Sequence[str],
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
        "gpu_hours": round(max(0.0, res.duration_s) / 3600.0, 4),
        "claims_without_selector": list(missing),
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
        if done is not None:  # never the same config twice
            items.append(PrerunItem(nb, "already_ran", f"notebook_run {done.evidence_id[:12]} "
                                    "has this config", run=done, **base))  # fmt: skip
            continue
        caps = caps_from_env(env, spent_gpu_hours(evidence.values()))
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
                    "claims_without_selector": list(missing)},
            input_digest=request_digest("full_run", {"notebook": nb, "run_digest": digest}),
            source=setup.source, links=(setup.entry_evidence.evidence_id,),
        )  # fmt: skip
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
        try:
            deps["unload"]()
            log(f"  pre-plan run: {plan.command} (whole notebook, timeout {estimate:.2f} h)")
            res = run_smoke(replace(inp, full_run=True, timeout_s=estimate * 3600),
                            runner=deps["runner"])  # fmt: skip
            run_ev = notebook_run_evidence(
                res, out=out, notebook=nb, image=inp.image, digest=digest, source=setup.source,
                missing=missing, links=(filed.evidence_id, held.evidence_id),
            )  # fmt: skip
            store.append_evidence(run_ev)
            if res.notebook is not None and res.notebook.get("path_mounts"):
                store.append_evidence(
                    colab_path_mount_evidence(
                        res.notebook, source=setup.source, run_evidence_id=run_ev.evidence_id
                    )
                )
        except BaseException:
            release_gpu(store, held, "crashed")
            raise
        release_gpu(store, held, "run_ended")
        items.append(PrerunItem(nb, "ran", f"exit {res.exit_code}, {res.duration_s:.0f} s",
                                estimate, request=filed, run=run_ev, **base))  # fmt: skip
    return PrerunReport(missing, tuple(items), f"{len(missing)} claim(s) without a selector")
