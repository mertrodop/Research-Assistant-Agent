"""D60: prose numbers that contradict a claim's (table) value. Evidence only: they never change
the claim value, status or fidelity; shown in the claim's vault note and in eval-report."""

from __future__ import annotations

from collections.abc import Mapping

from reproducer.domain.evidence import Evidence


def contradictions_of(evidence: Mapping[str, Evidence], claim_id: str) -> list[Evidence]:
    """The claim's paper_contradiction records (file order)."""
    return [ev for ev in evidence.values() if ev.kind == "paper_contradiction"
            and ev.content.get("claim_id") == claim_id]  # fmt: skip


def contradiction_text(ev: Evidence) -> str:
    c = ev.content
    return (
        f"paper internally inconsistent: prose says {c.get('value'):g} at {ev.locator} "
        f'("{c.get("quote")}"); the claim value is {c.get("claim_value"):g} '
        f"({c.get('claim_location')})" + (f". {c['note']}" if c.get("note") else "")
    )
