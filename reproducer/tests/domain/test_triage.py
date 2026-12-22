"""Triage (D58) and the eval set's gold labels (domain/triage.py), plus the ligature fold of
the verbatim quote check (grounding.fold_ligatures)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from reproducer.domain.contracts import ReproSpec
from reproducer.domain.grounding import fold_ligatures, quote_in_evidence
from reproducer.domain.triage import ExpectedOutcome, triage_spec

CLAIM = {"claim_id": "c1", "metric": "acc", "value": 90.1, "dataset": "X", "split": "test",
         "setting": "s", "location": "Table 1", "quote": "acc 90.1"}  # fmt: skip


def _spec(code: list[str], claims: list[dict[str, Any]]) -> ReproSpec:
    return ReproSpec.model_validate({"code_links": code, "datasets": ["X"], "claims": claims,
                                     "setup": []})  # fmt: skip


def test_triage_rules() -> None:
    assert triage_spec(_spec(["https://github.com/a/b"], [CLAIM])) is None
    t = triage_spec(_spec([], [CLAIM]))
    assert t is not None and (t.outcome, t.reasons) == ("blocked", ("no_code_link",))
    t = triage_spec(_spec(["https://github.com/a/b"], []))
    assert t is not None and t.outcome == "no_reproducible_claims"
    t = triage_spec(_spec([], []))
    assert t is not None and t.reasons == ("no_reproducible_claims", "no_code_link")


def test_expected_outcome_model_and_spec_check() -> None:
    spec = _spec([], [CLAIM])
    ok = ExpectedOutcome(paper_outcome="blocked", reasons=("no_code_link",),
                         per_claim={"c1": "no_code_link"})  # fmt: skip
    assert ok.check_spec(spec) == []
    wrong_ids = ok.model_copy(update={"per_claim": {"c9": "no_code_link"}})
    assert len(wrong_ids.check_spec(spec)) == 2
    runnable = ExpectedOutcome(paper_outcome="runnable", reasons=("runnable",),
                               per_claim={"c1": "runnable"})  # fmt: skip
    assert "triage says blocked" in runnable.check_spec(spec)[0]
    with pytest.raises(ValidationError):
        ExpectedOutcome(paper_outcome="blocked", reasons=(), per_claim={})
    with pytest.raises(ValidationError):
        ExpectedOutcome(paper_outcome="runnable", reasons=("no_code_link",), per_claim={})
    with pytest.raises(ValidationError):
        ExpectedOutcome(
            paper_outcome="no_reproducible_claims",
            reasons=("no_reproducible_claims",),
            per_claim={"c1": "runnable"},
        )


def test_reproduce_cli_triages_before_any_llm_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from reproducer import cli

    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("no LLM / clone expected")

    for name in ("llm_for_node", "fallback_llm_for_node", "clone_repo"):
        monkeypatch.setattr(cli, name, boom)
    spec = tmp_path / "evals" / "p" / "spec.json"
    spec.parent.mkdir(parents=True)
    spec.write_text(_spec([], [CLAIM]).model_dump_json())
    out = tmp_path / "runs" / "p"
    assert cli.main(["reproduce", "--spec", str(spec), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "triage:         blocked (no_code_link)" in text and "no LLM call" in text
    assert not out.exists()  # nothing written


def test_quote_check_folds_ligatures_on_both_sides_only() -> None:
    def q(quote: str, text: str) -> bool:
        return quote_in_evidence(quote, {"text": text})

    assert q("fidelity of LLM", "the fdelity of LLM")  # dropped ligature in the PDF text
    assert q("\ufb01delity", "fidelity") and q("fdelity", "\ufb01delity")
    assert q("effect", "e\ufb00ect") and q("effect", "efect") and q("flow", "fow")
    assert q("e\ufb03cient", "efficient") and q("baffle", "ba\ufb04e")
    assert fold_ligatures("\ufb01 \ufb02 \ufb00 \ufb03 \ufb04") == "f f f f f"
    # nothing else is relaxed: case, other letters, missing words and empty quotes still fail
    assert not q("Fidelity", "fidelity") and not q("fidelity x", "fidelity y")
    assert not q("fidelity", "fixdelity") and not q("", "fidelity")
