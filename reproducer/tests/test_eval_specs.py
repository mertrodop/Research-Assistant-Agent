"""The eval set's specs and gold labels (evals/<paper>/): every spec.json is a valid ReproSpec;
every quote of a paper that ships its extracted text (paper.txt = pdftotext -layout, paper.raw.txt
= reading order) verifies verbatim (grounding.quote_in_evidence, ligatures folded); every
expected.json is a valid ExpectedOutcome whose claim ids match the spec and whose paper outcome
agrees with the code triage; the manifest lists them all."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reproducer.domain.contracts import ReproSpec
from reproducer.domain.grounding import quote_in_evidence
from reproducer.domain.manifest import parse_manifest
from reproducer.domain.triage import ExpectedOutcome

EVALS = Path(__file__).resolve().parents[1] / "evals"
SPECS = sorted(EVALS.glob("*/spec.json"))
PAPER_TEXTS = ("paper.txt", "paper.raw.txt")
NEW_PAPERS = ("atanasova2023", "siegel2024", "kuo2024", "huang2026", "herrewijnen2026",
              "tanneru2024", "mitsuhashi2026", "heyen2024")  # fmt: skip
QUOTED = [p.parent.name for p in SPECS if (p.parent / "paper.txt").is_file()]
LABELLED = sorted(p.parent.name for p in EVALS.glob("*/expected.json"))


def _spec(name: str) -> ReproSpec:
    return ReproSpec.model_validate_json((EVALS / name / "spec.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.parent.name)
def test_every_spec_validates(path: Path) -> None:
    ReproSpec.model_validate_json(path.read_text(encoding="utf-8"))


def test_new_papers_have_pdf_text_spec_and_labels() -> None:
    for name in NEW_PAPERS:
        d = EVALS / name
        for f in ("paper.pdf", *PAPER_TEXTS, "spec.json", "expected.json"):
            assert (d / f).is_file(), f"{name}: {f} missing"
        assert (d / "paper.pdf").read_bytes()[:5] == b"%PDF-", f"{name}: paper.pdf is not a PDF"
    assert set(NEW_PAPERS) <= set(QUOTED) and set(NEW_PAPERS) == set(LABELLED)


@pytest.mark.parametrize("name", QUOTED)
def test_every_quote_verifies(name: str) -> None:
    texts = [{"text": (EVALS / name / f).read_text(encoding="utf-8")} for f in PAPER_TEXTS]
    spec = _spec(name)
    bad = [f"claim {c.claim_id}: {c.quote!r}" for c in spec.claims if c.quote is not None
           and not any(quote_in_evidence(c.quote, t) for t in texts)]  # fmt: skip
    bad += [f"setup {s.name}: {s.quote!r}" for s in spec.setup if s.quote
            and not any(quote_in_evidence(s.quote, t) for t in texts)]  # fmt: skip
    bad += [f"contradiction of {c.claim_id}: {x.quote!r}" for c in spec.claims  # D60
            for x in c.contradictions
            if not any(quote_in_evidence(x.quote, t) for t in texts)]  # fmt: skip
    assert not bad, "quotes not found verbatim in the paper text:\n" + "\n".join(bad)
    # an unstated setup field (Unknown) carries no quote; a stated one always does
    assert all(bool(s.quote) == (s.value is not None) for s in spec.setup)
    # quote=None only for figure values (the contract enforces it; listed here for the report)
    assert all(c.location.startswith(("Figure", "Fig.")) for c in spec.claims if c.quote is None)


@pytest.mark.parametrize("name", LABELLED)
def test_expected_labels_validate_and_match_the_spec(name: str) -> None:
    exp = ExpectedOutcome.model_validate_json(
        (EVALS / name / "expected.json").read_text(encoding="utf-8")
    )
    assert exp.check_spec(_spec(name)) == []


def test_manifest_lists_the_new_papers_in_the_report() -> None:
    papers = {p.name: p for p in parse_manifest(
        json.loads((EVALS / "manifest.json").read_text(encoding="utf-8")))}  # fmt: skip
    for name in NEW_PAPERS:
        p = papers[name]
        assert p.include_in_report and p.spec == f"evals/{name}/spec.json"
        assert (EVALS.parent / p.spec).is_file()
