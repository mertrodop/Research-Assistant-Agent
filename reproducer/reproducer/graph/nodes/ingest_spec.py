"""ingest_spec node: the paper side of the configure graph.

Loads a ReproSpec JSON (stand-in for the ingestion module's output), turns it into
paper_claim / paper_setup evidence plus UnknownOpened events for null setup values, and
picks the repo to configure from its code_links: the first GitHub link, else the first local
"file:<dir>" link (a folder relative to the spec file, e.g. a SYNTHETIC fixture; configure
snapshots it into <out>/repo as a deterministic one-commit git repo). Reads only the spec
file and the store; writes nothing (persist is the single writer). Without
state["spec_path"] it is a no-op (URL-only entry). Re-ingesting an edited spec into a store
that holds the paper records of another one adds a spec_version record after the new records,
so readers use only the latest spec's (domain/spec_version.py).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from reproducer.domain.contracts import ReproSpec
from reproducer.domain.evidence import Evidence, canonical_json
from reproducer.domain.ledger import DEFAULT_TOLERANCE_ABS, tolerance_evidence, tolerance_unknowns
from reproducer.domain.spec_version import spec_digest, spec_version_evidence
from reproducer.domain.triage import Triage, ingest_outcome, triage_evidence, triage_spec
from reproducer.domain.unknowns import UnknownOpened, spec_to_evidence
from reproducer.graph.nodes.configure import parse_github_url

LOCAL_LINK_PREFIX = "file:"


def paper_source_for(spec_path: str | Path) -> str:
    """evals/cutout/spec.json -> 'paper:cutout' (the spec file's parent folder name)."""
    return f"paper:{Path(spec_path).resolve().parent.name}"


def first_github_link(code_links: tuple[str, ...]) -> str | None:
    for link in code_links:
        try:
            parse_github_url(link)
        except ValueError:
            continue
        return link.strip()
    return None


def first_local_link(code_links: tuple[str, ...], spec_dir: Path) -> str | None:
    """The first 'file:<dir>' link as a 'file:///abs/dir' URL (relative to the spec folder),
    if that folder exists."""
    for link in code_links:
        raw = link.strip()
        if not raw.startswith(LOCAL_LINK_PREFIX):
            continue
        rest = raw[len(LOCAL_LINK_PREFIX) :]
        rest = rest[2:] if rest.startswith("//") else rest
        path = (spec_dir / rest).resolve()
        if path.is_dir():
            return path.as_uri()
    return None


def spec_json(spec: ReproSpec) -> dict[str, Any]:
    """The spec as JSON for its digest; an empty D60 contradictions list is left out, so the
    digest of a spec without contradictions is what it was before the field existed."""
    data = spec.model_dump(mode="json")
    for c in data["claims"]:
        if not c["contradictions"]:
            del c["contradictions"]
    return data


def triage_records(
    spec: ReproSpec,
    source: str,
    triage: Triage,
    stored: Mapping[str, Evidence],
    default_abs: float = DEFAULT_TOLERANCE_ABS,
) -> tuple[list[Evidence], list[UnknownOpened]]:
    """D59: the store of a triaged paper, as a normal run writes it up to the stop: the paper
    evidence (+ spec_version when the store held another spec; stored = all specs' records),
    each claim's pre-registered tolerance, one triage record per finding, then the paper
    outcome. Pure: the caller writes them (persist), no clone, no LLM, no Docker."""
    evidence, opened = spec_to_evidence(spec, source)
    digest = spec_digest(canonical_json(spec_json(spec)))
    version = spec_version_evidence(stored, evidence, digest, source)
    claim_ev = {str(ev.content["claim_id"]): ev for ev in evidence if ev.kind == "paper_claim"}
    tols = [tolerance_evidence(c, claim_evidence_id=claim_ev[c.claim_id].evidence_id,
                               source=source, default_abs=default_abs)
            for c in spec.claims]  # fmt: skip
    found = triage_evidence(triage, source, {c: e.evidence_id for c, e in claim_ev.items()},
                            digest, stored.values())  # fmt: skip
    unknown_tols = [u for u in tolerance_unknowns(tols)
                    if u.unknown_id not in {o.unknown_id for o in opened}]  # D70  # fmt: skip
    return [*evidence, *([version] if version else []), *tols, *found], [*opened, *unknown_tols]


def _failed(reason: str) -> dict[str, Any]:
    return {"status": "configure_failed", "failure_reason": reason}


def ingest_spec(state: Mapping[str, Any], deps: Mapping[str, Any]) -> dict[str, Any]:
    """Graph node. Invalid/unreadable spec or no GitHub code_link -> status
    configure_failed with failure_reason (the graph then ends: nothing is cloned). D59: a spec
    with code_links=[] or claims=[] -> status triaged (domain/triage.py), same end."""
    spec_path = state.get("spec_path")
    if not spec_path:
        return {}
    try:
        raw = Path(spec_path).read_text(encoding="utf-8")
    except OSError as e:
        return _failed(f"cannot read spec {spec_path}: {e}")
    try:
        spec = ReproSpec.model_validate_json(raw)
    except ValidationError as e:
        return _failed(f"invalid ReproSpec {spec_path}: {e}")
    if (t := triage_spec(spec)) is not None:  # D59: never configure, never an LLM
        return {"status": "triaged", "spec": spec, "paper_source": paper_source_for(spec_path),
                "triage": t, "failure_reason": f"triage: {t.outcome} "
                                               f"({', '.join(t.reasons)}): {t.text}"}  # fmt: skip
    url = first_github_link(spec.code_links) or first_local_link(
        spec.code_links, Path(spec_path).resolve().parent
    )
    if url is None:
        return _failed(
            f"no GitHub repository in code_links {list(spec.code_links)} "
            "(nor an existing local file:<folder>)"
        )
    source = paper_source_for(spec_path)
    evidence, opened = spec_to_evidence(spec, source)
    store = deps.get("store")
    if store is not None:
        digest = spec_digest(canonical_json(spec_json(spec)))
        stored = store.load_evidence(all_specs=True)
        version = spec_version_evidence(stored, evidence, digest, source)
        if version is not None:
            evidence = (*evidence, version)
        # D59: the spec in effect (triage records of an older spec no longer count)
        if (outcome := ingest_outcome(stored.values(), digest, source)) is not None:
            evidence = (*evidence, outcome)
    return {
        "spec": spec,
        "paper_source": source,
        "repo_url": url,
        "evidence": list(evidence),
        "events": list(opened),
    }
