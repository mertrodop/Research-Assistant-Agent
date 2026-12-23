"""D70: pre-registration of the claims' tolerances on a store (the one writer).

A claim's tolerance is written once, before any run output exists in the store (smoke,
whole-notebook run, run_result: ledger.OUTPUT_KINDS); the first one stored wins. Once outputs
exist nothing is written (a tolerance chosen after outputs could be seen is rejected; the
ledger ignores such a record anyway) and the claim has no tolerance: it is not planned. A
claim of no known unit gets a record with no bound and Unknown tolerance_<claim_id>."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from reproducer.domain.contracts import ResultClaim
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.ledger import (
    DEFAULT_TOLERANCE_ABS,
    TOLERANCE_RULE_VERSION,
    outputs_exist,
    stored_tolerance_evidence,
    tighter_rule_tolerance,
    tolerance_evidence,
    tolerance_unknowns,
)
from reproducer.domain.unknowns import UnknownOpened
from reproducer.providers.store import RunStore


def register_tolerances(
    store: RunStore,
    claims: Iterable[tuple[ResultClaim, Evidence]],
    default_abs: float = DEFAULT_TOLERANCE_ABS,
) -> dict[str, Evidence]:
    """claim_id -> its pre-registered tolerance evidence (written now when none is stored and
    no output exists yet); claims left out have none (written after outputs: rejected)."""
    evidence: Mapping[str, Evidence] = store.load_evidence()
    late = outputs_exist(evidence)
    have = {e.unknown_id for e in store.load_events() if isinstance(e, UnknownOpened)}
    out: dict[str, Evidence] = {}
    for claim, claim_ev in claims:
        tol = stored_tolerance_evidence(evidence, claim)
        if tol is None and not late:
            tol = tolerance_evidence(claim, claim_evidence_id=claim_ev.evidence_id,
                                     source=claim_ev.source, default_abs=default_abs)  # fmt: skip
            store.append_evidence(tol)
        if tol is None:
            continue
        for u in tolerance_unknowns([tol]):
            if u.unknown_id not in have:
                store.append_event(u)
                have.add(u.unknown_id)
        out[claim.claim_id] = tol
    return out


def retighten_tolerances(
    store: RunStore,
    claims: Iterable[tuple[ResultClaim, Evidence]],
    default_abs: float = DEFAULT_TOLERANCE_ABS,
) -> list[Evidence]:
    """D74: re-register a claim's tolerance after outputs exist when the current rule gives a
    strictly smaller bound than the one in force (never looser; the old record stays, the
    ledger uses the newest valid one). Claims without a registered tolerance are skipped (a
    tolerance is first registered only before outputs). Returns the records written."""
    evidence: Mapping[str, Evidence] = store.load_evidence()
    written: list[Evidence] = []
    for claim, claim_ev in claims:
        current = stored_tolerance_evidence(evidence, claim)
        if current is None:
            continue
        base = tolerance_evidence(claim, claim_evidence_id=claim_ev.evidence_id,
                                  source=claim_ev.source, default_abs=default_abs)  # fmt: skip
        c = base.content
        rec = make_evidence(
            kind="tolerance", source=base.source, locator=base.locator,
            content={**c, "rule_version": TOLERANCE_RULE_VERSION, "default_abs": default_abs,
                     "supersedes": current.evidence_id,
                     "was_abs": current.content.get("abs"),
                     "reason": f"D74 re-registration (tighter, rule {TOLERANCE_RULE_VERSION}): "
                               f"{c['reason']}"},
            confidence="derived", authority="rule",
            links=(claim_ev.evidence_id, current.evidence_id),
        )  # fmt: skip
        if tighter_rule_tolerance(rec, claim, current) is not None:
            continue  # not tighter (or no bound): never looser
        if store.append_evidence(rec):
            written.append(rec)
            evidence = store.load_evidence()
    return written
