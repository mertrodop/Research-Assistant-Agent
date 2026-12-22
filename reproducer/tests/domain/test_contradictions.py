"""D60: a prose number that contradicts a claim's table value is evidence on the claim only:
stored as paper_contradiction, shown in the vault and eval-report, never the value, status or
fidelity; specs without contradictions keep their ids and digests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from reproducer.domain.contracts import ReproSpec
from reproducer.domain.eval_report import claim_outcomes
from reproducer.domain.evaluate import evaluate_claims
from reproducer.domain.grounding import quote_in_evidence
from reproducer.domain.ledger import tolerance_evidence
from reproducer.domain.unknowns import fold_unknowns, spec_to_evidence
from reproducer.domain.vault_render import render_vault
from reproducer.graph.nodes.ingest_spec import spec_json

ROOT = Path(__file__).resolve().parents[2] / "evals"
CLAIM: dict[str, Any] = {
    "claim_id": "esnli_st_re", "metric": "pct_total_unfaith", "value": 9.7, "unit": "%",
    "dataset": "e-SNLI", "split": "test", "setting": "ST-Re", "location": "Table 3",
    "quote": "ST-Re 39.99 9.7",
}  # fmt: skip
PROSE = {"quote": "up to 14% for e-SNLI", "location": "Section 3.1", "value": 14.0}


def _spec(contradictions: list[dict[str, Any]] | None) -> ReproSpec:
    claim = dict(CLAIM) if contradictions is None else {**CLAIM, "contradictions": contradictions}
    return ReproSpec.model_validate({"code_links": ["https://github.com/a/b"],
                                     "datasets": ["e-SNLI"], "claims": [claim],
                                     "setup": []})  # fmt: skip


def test_contradictions_default_empty_and_keep_ids_and_digest() -> None:
    plain, with_c = _spec(None), _spec([PROSE])
    assert plain.claims[0].contradictions == ()
    ev_plain, _ = spec_to_evidence(plain, "paper:p")
    ev_c, _ = spec_to_evidence(with_c, "paper:p")
    claim_plain = next(e for e in ev_plain if e.kind == "paper_claim")
    claim_c = next(e for e in ev_c if e.kind == "paper_claim")
    assert claim_plain.evidence_id == claim_c.evidence_id  # value and id unchanged
    assert claim_c.content["value"] == 9.7 and "contradictions" not in claim_c.content
    assert "contradictions" not in json.dumps(spec_json(plain))  # old digests unchanged
    assert "contradictions" in json.dumps(spec_json(with_c))
    with pytest.raises(ValidationError):  # an entry needs a quote
        _spec([{**PROSE, "quote": ""}])


def test_prose_vs_table_contradiction_is_evidence_only() -> None:
    spec = _spec([PROSE])
    records, _ = spec_to_evidence(spec, "paper:p")
    claim_ev = next(e for e in records if e.kind == "paper_claim")
    con = next(e for e in records if e.kind == "paper_contradiction")
    assert (con.authority, con.confidence, con.links) == ("paper", "observed",
                                                         (claim_ev.evidence_id,))  # fmt: skip
    assert con.locator == "Section 3.1"
    assert con.content == {"claim_id": "esnli_st_re", "quote": "up to 14% for e-SNLI",
                           "value": 14.0, "claim_value": 9.7,
                           "claim_location": "Table 3"}  # fmt: skip
    tol = tolerance_evidence(spec.claims[0], claim_evidence_id=claim_ev.evidence_id,
                             source="paper:p")  # fmt: skip
    evidence = {e.evidence_id: e for e in (*records, tol)}
    unknowns = fold_unknowns((), evidence)
    evals = evaluate_claims(spec.claims, evidence, unknowns)
    plain_records, _ = spec_to_evidence(_spec(None), "paper:p")
    plain = {e.evidence_id: e for e in (*plain_records, tol)}
    assert evals == evaluate_claims(spec.claims, plain, fold_unknowns((), plain))  # no effect
    e = evals["esnli_st_re"]
    assert (e.paper_value, e.status, e.fidelity) == (9.7, "open", None)
    want = "paper internally inconsistent: prose says 14 at Section 3.1"
    (row,) = claim_outcomes(spec.claims, evals, evidence)
    assert want in row.stop_text() and row.stop_text().startswith("open")
    notes = render_vault(evidence, (), unknowns, evals)
    assert want in notes["Claims/p__esnli_st_re.md"]


def test_atanasova_prose_maxima_are_contradictions_not_claims() -> None:
    spec = ReproSpec.model_validate_json((ROOT / "atanasova2023" / "spec.json").read_text())
    claims = {c.claim_id: c for c in spec.claims}
    assert "esnli_reconstruct_unfaith_max" not in claims  # prose 14 was a claim value
    assert "comve_reconstruct_unfaith_max" not in claims  # prose 40 = Table 3's 40.3, rounded
    st_re = claims["esnli_st_re_reconstruct_total_unfaith"]
    assert (st_re.value, st_re.location) == (9.7, "Table 3")
    assert [(c.value, c.location) for c in st_re.contradictions] == [(14.0, "Section 3.1")]
    mt_ra = claims["esnli_mt_ra_rand_edit_total_unfaith"]
    assert (mt_ra.value, mt_ra.location) == (31.05, "Table 2")
    assert [c.value for c in mt_ra.contradictions] == [37.04]
    assert claims["esnli_st_ra_rand_edit_total_unfaith"].value == 37.04  # the table's owner
    texts = [(ROOT / "atanasova2023" / n).read_text() for n in ("paper.txt", "paper.raw.txt")]
    for c in (*st_re.contradictions, *mt_ra.contradictions):  # verbatim, like a claim quote
        assert any(quote_in_evidence(c.quote, {"text": t}) for t in texts), c.quote
