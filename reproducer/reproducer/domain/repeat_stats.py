"""Pass@k / Pass^k per setup stage over k repeat stores of one paper (pure).

  stages     configure  the three configure gates passed (env_spec subtask:A, entrypoints
                        subtask:B, workflow subtask:C stored)
             smoke      a smoke_result passed
             plan       every paper claim has a run_plan
  Pass@k     at least one of the k repeats passed the stage; Pass^k: all k did
  identity   per claim, the newest run plans of the k repeats compared field by field
             (entrypoint, config, args with sources, config_overrides with sources, dataset,
             metric): a field is identical when all k repeats that planned the claim agree
             and every repeat planned it
Full-run outcomes are not repeated: they stay single-run (the agent store).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from reproducer.domain.evidence import Evidence

STAGES = ("configure", "smoke", "plan")
PLAN_FIELDS = ("entrypoint", "config", "args", "config_overrides", "dataset", "metric")
_GATES = (("env_spec", "subtask:A"), ("entrypoints", "subtask:B"), ("workflow", "subtask:C"))


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class StagePass(_Frozen):
    stage: str
    passed: int  # repeats that passed
    k: int
    pass_at_k: bool
    pass_hat_k: bool


class PlanIdentity(_Frozen):
    claim_id: str
    planned: int  # repeats with a plan for the claim
    identical_fields: tuple[str, ...]
    differing_fields: tuple[str, ...]

    @property
    def identical(self) -> bool:
        return not self.differing_fields


class RepeatReport(_Frozen):
    k: int
    stores: tuple[str, ...]
    stages: tuple[StagePass, ...]
    plans: tuple[PlanIdentity, ...]


def stage_passed(stage: str, evidence: Mapping[str, Evidence]) -> bool:
    evs = list(evidence.values())
    if stage == "configure":
        return all(any(ev.kind == k and ev.locator == loc for ev in evs) for k, loc in _GATES)
    if stage == "smoke":
        return any(ev.kind == "smoke_result" and ev.content.get("passed") is True for ev in evs)
    if stage == "plan":
        claims = {str(ev.content.get("claim_id")) for ev in evs if ev.kind == "paper_claim"}
        planned = {str(ev.content.get("claim_id")) for ev in evs if ev.kind == "run_plan"}
        return bool(claims) and claims <= planned
    raise ValueError(f"unknown stage {stage!r}")


def _norm(field: str, plan: Mapping[str, Any]) -> Any:
    v = plan.get(field)
    if field in ("args", "config_overrides"):
        key = "flag" if field == "args" else "key"
        return tuple(sorted((str(i.get(key)), str(i.get("value")), str(i.get("source")))
                            for i in (v or ()) if isinstance(i, Mapping)))  # fmt: skip
    return v


def newest_plans(evidence: Mapping[str, Evidence]) -> dict[str, Mapping[str, Any]]:
    out: dict[str, Mapping[str, Any]] = {}
    for ev in evidence.values():
        if ev.kind == "run_plan" and isinstance(ev.content.get("plan"), Mapping):
            out[str(ev.content.get("claim_id"))] = ev.content["plan"]
    return out


def repeat_report(
    stores: Sequence[tuple[str, Mapping[str, Evidence]]], claim_ids: Sequence[str]
) -> RepeatReport:
    k = len(stores)
    stages = []
    for st in STAGES:
        n = sum(stage_passed(st, ev) for _, ev in stores)
        stages.append(StagePass(stage=st, passed=n, k=k, pass_at_k=n > 0,
                                pass_hat_k=k > 0 and n == k))  # fmt: skip
    plans = [newest_plans(ev) for _, ev in stores]
    ids = list(dict.fromkeys([*claim_ids, *(c for p in plans for c in p)]))
    rows = []
    for cid in ids:
        have = [p[cid] for p in plans if cid in p]
        same, diff = [], []
        for f in PLAN_FIELDS:
            values = {repr(_norm(f, p)) for p in have}
            (same if have and len(have) == k and len(values) == 1 else diff).append(f)
        rows.append(PlanIdentity(claim_id=cid, planned=len(have), identical_fields=tuple(same),
                                 differing_fields=tuple(diff)))  # fmt: skip
    return RepeatReport(k=k, stores=tuple(s for s, _ in stores), stages=tuple(stages),
                        plans=tuple(rows))  # fmt: skip
