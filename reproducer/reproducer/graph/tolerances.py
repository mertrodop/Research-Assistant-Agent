"""D70: pre-registration of the claims' tolerances on a store (the one writer).

A claim's tolerance is written once, before any run output exists in the store (smoke,
whole-notebook run, run_result: ledger.OUTPUT_KINDS); the first one stored wins. Once outputs
exist nothing is written (a tolerance chosen after outputs could be seen is rejected; the
ledger ignores such a record anyway) and the claim has no tolerance: it is not planned. A
claim of no known unit gets a record with no bound and Unknown tolerance_<claim_id>."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from reproducer.domain.contracts import ResultClaim
from reproducer.domain.evidence import Evidence
from reproducer.domain.ledger import (
    DEFAULT_TOLERANCE_ABS,
    outputs_exist,
    stored_tolerance_evidence,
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
