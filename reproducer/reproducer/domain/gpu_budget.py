"""GPU-hour reservations against the per-paper and per-run caps (pure: no IO).

Before a full run starts, its estimated GPU hours are reserved (gpu_reserved evidence); the
paper cap counts the hours already used (every run_result's gpu_hours) PLUS every open
reservation, so claims running side by side cannot exceed the cap together. When the run
ends its reservation is released (gpu_released: the hours it actually used, from its
run_result records, and the unused part handed back). A run the caps cannot fit is refused
(budget_refused) and its claim stays open: not_planned: budget_exhausted.

A resumed segment reserves only its remaining estimate: its earlier segments' hours are in
their run_results already (and count against the per-run cap as prior_h).

Open = a gpu_reserved with no gpu_released naming it. The IO side (graph/nodes/execute.py
reserve_gpu / release_gpu) holds the budget lock while it checks and appends, and releases
reservations a dead process left open (stale_reservations) before checking.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from reproducer.domain.evidence import Evidence

RESERVED_KIND = "gpu_reserved"
RELEASED_KIND = "gpu_released"
REFUSED_KIND = "budget_refused"


def _hours(v: object) -> float:
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else 0.0


def released_ids(evidence: Iterable[Evidence]) -> set[str]:
    return {str(ev.content.get("reservation_id")) for ev in evidence if ev.kind == RELEASED_KIND}


def open_reservations(evidence: Mapping[str, Evidence]) -> list[Evidence]:
    """gpu_reserved records no gpu_released names, in store order."""
    done = released_ids(evidence.values())
    return [ev for ev in evidence.values()
            if ev.kind == RESERVED_KIND and ev.evidence_id not in done]  # fmt: skip


def reserved_hours(reservations: Iterable[Evidence]) -> float:
    return sum(_hours(ev.content.get("reserved_h")) for ev in reservations)


def used_hours(
    evidence: Mapping[str, Evidence], reservation: Evidence
) -> tuple[float, tuple[str, ...]]:
    """(GPU hours, run_result ids) of the reservation's run: the run_results of its claim and
    run digest stored after it (store order); for a whole-notebook run before plan (claim_id
    'notebook:<path>') its notebook_run record."""
    c = reservation.content
    seen, total, ids = False, 0.0, []
    for ev in evidence.values():
        if ev.evidence_id == reservation.evidence_id:
            seen = True
            continue
        owner = ev.content.get("subject" if ev.kind == "notebook_run" else "claim_id")
        if (seen and ev.kind in ("run_result", "notebook_run") and owner == c.get("claim_id")
                and ev.content.get("config_digest") == c.get("run_digest")):  # fmt: skip
            total += _hours(ev.content.get("gpu_hours"))
            ids.append(ev.evidence_id)
    return total, tuple(ids)


@dataclass(frozen=True)
class BudgetCheck:
    ok: bool
    cap: str  # "" when ok, else "run" or "paper": the cap the run would exceed
    reason: str
    spent_h: float  # used so far (run_results)
    reserved_h: float  # held by other open reservations
    paper_left_h: float  # paper cap - used - reserved (>= 0)

    def as_content(self) -> dict[str, object]:
        return {"spent_h": round(self.spent_h, 4), "reserved_h": round(self.reserved_h, 4),
                "paper_left_h": round(self.paper_left_h, 4)}  # fmt: skip


def check_reservation(
    estimate_h: float,
    prior_h: float,
    *,
    run_cap_h: float,
    paper_cap_h: float,
    spent_h: float,
    reserved_h: float,
) -> BudgetCheck:
    """May a run with this estimate start? Per-run cap: prior_h (earlier segments of a
    resumed run) + estimate <= run cap. Paper cap: estimate <= cap - used - reserved."""
    left = max(0.0, paper_cap_h - spent_h - reserved_h)

    def out(ok: bool, cap: str, reason: str) -> BudgetCheck:
        return BudgetCheck(ok, cap, reason, spent_h, reserved_h, left)

    if prior_h + estimate_h > run_cap_h:
        what = f"{prior_h:.2f} h used + estimate {estimate_h:.2f} h" if prior_h else (
            f"estimate {estimate_h:.2f} h")  # fmt: skip
        return out(False, "run", f"{what} > per-run cap {run_cap_h:g} h")
    if estimate_h > left:
        return out(False, "paper", (
            f"estimate {estimate_h:.2f} h > paper budget left {left:.2f} h ({paper_cap_h:g} h "
            f"cap - {spent_h:.2f} h used - {reserved_h:.2f} h reserved by running claims)"
        ))  # fmt: skip
    return out(True, "", f"reserved {estimate_h:.2f} h ({left - estimate_h:.2f} h left after)")


def stale_reservations(
    evidence: Mapping[str, Evidence], live: Sequence[str] | set[str]
) -> list[Evidence]:
    """Open reservations no live run of this process holds. One process runs on a store at a
    time (run.lock), so these were left by a process that died: their usage is in their
    run_results (or a later run_lost record) and they no longer hold budget."""
    return [ev for ev in open_reservations(evidence) if ev.evidence_id not in live]


def is_budget_skip(preflight: Evidence) -> bool:
    """A pre-flight that skipped the run for the per-run or paper cap (decision skip_cap with
    a cap reason; skip_cap for a missing estimate is not a budget stop)."""
    c = preflight.content
    reason = str(c.get("reason") or "")
    return c.get("decision") == "skip_cap" and (
        "per-run cap" in reason or "paper budget left" in reason)  # fmt: skip


def current_budget_stop(records: Sequence[Evidence], claim_id: str) -> Evidence | None:
    """The claim's newest budget stop -- a budget_refused, or a pre-flight cap skip
    (is_budget_skip) -- when no run_result, gpu_reserved or other pre-flight of it follows
    (store order): its newest attempt to run was stopped for budget."""
    hit: Evidence | None = None
    for ev in records:
        if ev.content.get("claim_id") != claim_id:
            continue
        if ev.kind == REFUSED_KIND:
            hit = ev
        elif ev.kind == "preflight":
            hit = ev if is_budget_skip(ev) else None
        elif ev.kind in ("run_result", RESERVED_KIND):
            hit = None
    return hit
