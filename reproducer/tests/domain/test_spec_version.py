"""Latest spec wins: re-ingesting an edited spec supersedes the older paper records (kept in
the store, hidden from readers)."""

from __future__ import annotations

import json
from pathlib import Path

from reproducer.domain.contracts import ReproSpec
from reproducer.domain.spec_version import drop_superseded, spec_version_evidence
from reproducer.domain.unknowns import spec_to_evidence
from reproducer.graph.nodes.ingest_spec import ingest_spec
from reproducer.graph.nodes.orchestrator import paper_setup_evidence
from reproducer.providers.store import RunStore

SPEC = Path(__file__).resolve().parents[2] / "evals" / "random_erasing" / "spec.json"
RE_SPLIT = ("re_p", "re_sl", "re_sh", "re_r1")


def _old_spec() -> dict:
    """The spec before the split: one compound re_params field."""
    data = json.loads(SPEC.read_text())
    first = next(i for i, f in enumerate(data["setup"]) if f["name"] == "re_p")
    fields = [f for f in data["setup"] if f["name"] not in RE_SPLIT]
    fields.insert(first, {**data["setup"][first], "name": "re_params",
                          "value": "p=0.5, sl=0.02, sh=0.4, r1=1/r2=0.3"})  # fmt: skip
    return {**data, "setup": fields}


def _ingest(store: RunStore, spec: dict, tmp_path: Path, name: str) -> list:
    path = tmp_path / name / "spec.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(spec))
    out = ingest_spec({"spec_path": str(path)}, {"store": store})
    for ev in out["evidence"]:  # what persist does
        store.append_evidence(ev)
    return list(out["evidence"])


def _setup_names(store: RunStore) -> set[str]:
    return set(paper_setup_evidence(store.load_evidence()))


def test_reingest_of_the_split_spec_supersedes_re_params(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "run")
    old = _old_spec()
    first = _ingest(store, old, tmp_path, "a")
    assert not [e for e in first if e.kind == "spec_version"]  # first ingest: nothing extra
    assert "re_params" in _setup_names(store)

    new = json.loads(SPEC.read_text())
    second = _ingest(store, new, tmp_path, "a")
    (version,) = [e for e in second if e.kind == "spec_version"]
    names = _setup_names(store)
    assert set(RE_SPLIT) <= names and "re_params" not in names
    every = store.load_evidence(all_specs=True)
    assert any(e.content.get("name") == "re_params" for e in every.values())  # still stored
    assert version.content["supersedes"] is None
    assert set(version.links) == {
        e.evidence_id for e in second if e.kind in ("paper_claim", "paper_setup")
    }

    n = len(store.load_evidence(all_specs=True))
    third = _ingest(store, new, tmp_path, "a")  # the same spec again: nothing new
    assert not [e for e in third if e.kind == "spec_version"]
    assert len(store.load_evidence(all_specs=True)) == n

    back = _ingest(store, old, tmp_path, "a")  # back to the old spec: a new version record
    (again,) = [e for e in back if e.kind == "spec_version"]
    assert again.content["supersedes"] == version.evidence_id
    assert "re_params" in _setup_names(store) and "re_p" not in _setup_names(store)


def test_claims_follow_the_latest_spec(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "run")
    new = json.loads(SPEC.read_text())
    _ingest(store, new, tmp_path, "a")
    moved = {**new, "claims": [{**new["claims"][0], "value": 6.5}, new["claims"][1]]}
    _ingest(store, moved, tmp_path, "a")
    values = sorted(e.content["value"] for e in store.load_evidence().values()
                    if e.kind == "paper_claim")  # fmt: skip
    assert values == [6.5, 29.97]


def test_a_store_without_versions_reads_everything() -> None:
    spec = ReproSpec.model_validate_json(SPEC.read_text())
    paper, _ = spec_to_evidence(spec, "paper:x")
    stored = {e.evidence_id: e for e in paper}
    assert drop_superseded(stored) == stored
    assert spec_version_evidence({}, paper, "d", "paper:x") is None  # empty store
    assert spec_version_evidence(stored, paper, "d", "paper:x") is None  # same records
