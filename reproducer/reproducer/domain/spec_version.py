"""Spec versions: the latest ingested spec wins (pure, no IO).

Evidence is append-only, so re-ingesting an edited spec adds new paper_claim / paper_setup
records next to the old ones. A spec_version record (authority rule, derived; written only
when an ingest changes the paper records in effect) names the paper records of the newest
spec: content {spec_digest, paper_evidence_ids (sorted), supersedes: the previous
spec_version id or None}; links: those records. Readers then see only the paper records of
the latest spec_version (store order); the older records stay stored.

A store with no spec_version record (one spec ingested, or every ingest the same) reads all
its paper records: nothing is written for it and nothing changes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping

from reproducer.domain.evidence import Evidence, make_evidence

PAPER_KINDS = ("paper_claim", "paper_setup")


def spec_digest(spec_json: str) -> str:
    return hashlib.sha256(spec_json.encode("utf-8")).hexdigest()


def latest_spec_version(evidence: Mapping[str, Evidence]) -> Evidence | None:
    """The newest spec_version record (store order), or None."""
    return next((ev for ev in reversed(list(evidence.values())) if ev.kind == "spec_version"),
                None)  # fmt: skip


def current_paper_ids(evidence: Mapping[str, Evidence]) -> frozenset[str]:
    """Ids of the paper records in effect: the latest spec_version's, else all of them."""
    latest = latest_spec_version(evidence)
    if latest is not None:
        return frozenset(str(i) for i in latest.content.get("paper_evidence_ids", ()))
    return frozenset(i for i, ev in evidence.items() if ev.kind in PAPER_KINDS)


def drop_superseded(evidence: Mapping[str, Evidence]) -> dict[str, Evidence]:
    """`evidence` without the paper records of older spec versions (same order)."""
    if latest_spec_version(evidence) is None:
        return dict(evidence)
    keep = current_paper_ids(evidence)
    return {i: ev for i, ev in evidence.items() if ev.kind not in PAPER_KINDS or i in keep}


def spec_version_evidence(
    stored: Mapping[str, Evidence], paper: Iterable[Evidence], digest: str, source: str
) -> Evidence | None:
    """The spec_version record an ingest of `paper` (the new spec's paper records) needs, or
    None when the records in effect already are exactly these (first ingest, same spec)."""
    ids = sorted({ev.evidence_id for ev in paper})
    stored_paper = {i for i, ev in stored.items() if ev.kind in PAPER_KINDS}
    if not stored_paper or current_paper_ids(stored) == frozenset(ids):
        return None
    latest = latest_spec_version(stored)
    return make_evidence(
        kind="spec_version",
        source=source,
        locator=f"spec:{digest[:12]}",
        content={
            "spec_digest": digest,
            "paper_evidence_ids": ids,
            "supersedes": None if latest is None else latest.evidence_id,
        },
        confidence="derived",
        authority="rule",
        links=ids,
    )
