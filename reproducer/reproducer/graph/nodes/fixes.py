"""apply_known_fix node: the zero-token fix for a `known` smoke failure (rules/known_fixes.py).

Records the pending smoke iteration with its fix (smoke_result + known_fix evidence), folds the
fix into the in-state FixState and counts it (known_fixes_used <= MAX_KNOWN_FIXES, enforced
here as well as by route_smoke). add_package changes the env plan (route_fix -> env rebuild);
every other fix goes straight back to smoke. The one code patch, rule_patch (async_kwarg), is
made and checked by critic.rule_patch (frozen eval / shared file / metric lines -> a human,
like any patch) and goes on the patch stack (not a critic attempt); when it needs a human the
loop stops (awaiting_approval, or needs_human_unattended with no approver).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from reproducer.domain.approval import ApprovalPolicy, policy_from_env
from reproducer.graph.nodes.critic import CriticState, rule_patch
from reproducer.graph.nodes.smoke import (
    Iteration,
    RuleFn,
    SmokeSetup,
    record_iteration,
    rule_step,
    summarize_iteration,
)
from reproducer.graph.routing import MAX_KNOWN_FIXES
from reproducer.providers.store import RunStore
from reproducer.rules.known_fixes import FixAction, apply_fix


def make_rule_fn(store: RunStore, setup: SmokeSetup, policy: ApprovalPolicy) -> RuleFn:
    """The rule_patch maker for a smoke setup (the graph node, the CLI smoke loop and the
    pre-flight smoke use the same one)."""

    def fn(it: Iteration, cstate: CriticState, action: FixAction) -> Any:
        tb = it.result.traceback
        assert tb is not None, "a rule patch answers a traceback"
        return rule_patch(store, action.params, tb, it.result.plan.command, cstate.stack, policy,
                          source=setup.source, trigger_ids=(setup.entry_evidence.evidence_id,),
                          clone_dir=setup.repo_dir, repo_files=setup.repo_paths,
                          metric_texts=setup.metric_texts,
                          feeding_texts=setup.feeding_texts)  # fmt: skip

    return fn


def apply_known_fix_node(state: Mapping[str, Any], deps: Mapping[str, Any]) -> dict[str, Any]:
    used = state.get("known_fixes_used", 0)
    if used >= MAX_KNOWN_FIXES:  # route_smoke never sends us here at the cap
        raise RuntimeError(f"known-fix cap {MAX_KNOWN_FIXES} reached ({used} fixes)")
    step = state["pending"]
    action = step.action
    if action is None or step.decision.route != "known":
        raise RuntimeError("apply_known_fix without a pending known fix")
    if action.kind == "rule_patch":
        return _rule_patch_update(state, deps, used)
    it = replace(step.iteration, action=action)
    rec = record_iteration(deps["store"], Path(state["out_dir"]), state["smoke_setup"], it)
    summary = summarize_iteration(state["smoke_iterations"], it, rec)
    return {
        "fix_state": apply_fix(state["fix_state"], action),
        "known_fixes_used": used + 1,
        "last_fix_kind": action.kind,
        "pending": None,
        "smoke_log": [summary],
    }


def _rule_patch_update(
    state: Mapping[str, Any], deps: Mapping[str, Any], used: int
) -> dict[str, Any]:
    step, setup, store = state["pending"], state["smoke_setup"], deps["store"]
    fn = make_rule_fn(store, setup, policy_from_env(deps.get("env", os.environ)))
    cstate = state["critic_state"]
    rs = rule_step(step.iteration, cstate, step.action, fn(step.iteration, cstate, step.action))
    rec = record_iteration(store, Path(state["out_dir"]), setup, rs.iteration)
    update: dict[str, Any] = {
        "pending": None,
        "critic_state": rs.critic_state,
        "last_fix_kind": step.action.kind,
        "smoke_log": [summarize_iteration(state["smoke_iterations"], rs.iteration, rec)],
    }
    if rs.stop is None:
        update.update(
            fix_state=apply_fix(state["fix_state"], step.action), known_fixes_used=used + 1
        )
    elif rs.stop == "awaiting_approval":
        update.update(setup_status="awaiting_approval", stop_reason="awaiting_approval",
                      stop_detail=rs.reason)  # fmt: skip
    else:
        update.update(setup_status="capped", stop_reason=rs.stop, stop_detail=rs.reason)
    return update
