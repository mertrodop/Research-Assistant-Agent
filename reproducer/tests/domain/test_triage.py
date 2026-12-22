"""Triage (D59) and the eval set's gold labels (domain/triage.py), plus the ligature fold of
the verbatim quote check (grounding.fold_ligatures)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from reproducer.domain.contracts import ReproSpec
from reproducer.domain.grounding import fold_ligatures, quote_in_evidence
from reproducer.domain.triage import (
    ExpectedOutcome,
    Finding,
    api_findings,
    api_model_named,
    claim_reasons,
    compute_check,
    ordered,
    params_of,
    repo_mismatch,
    status_reason,
    triage_spec,
)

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


def test_reproduce_cli_triage_persists_store_ledger_vault_without_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from reproducer import cli
    from reproducer.graph.nodes.pipeline import evaluate_store
    from reproducer.providers.store import RunStore

    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("no LLM / clone / Docker expected")

    for name in ("llm_for_node", "fallback_llm_for_node", "clone_repo", "setup_deps"):
        monkeypatch.setattr(cli, name, boom)
    monkeypatch.delenv("REPRODUCER_VAULT", raising=False)
    spec = tmp_path / "evals" / "p" / "spec.json"
    spec.parent.mkdir(parents=True)
    spec.write_text(_spec([], [CLAIM]).model_dump_json())
    out = tmp_path / "runs" / "p"
    assert cli.main(["reproduce", "--spec", str(spec), "--out", str(out), "--until", "plan"]) == 0
    text = capsys.readouterr().out
    assert "triage:         blocked (no_code_link)" in text and "no LLM call" in text
    store = RunStore(out, create=False)
    ev = store.load_evidence()
    tri = [e for e in ev.values() if e.kind == "triage"]
    finding = next(e for e in tri if e.locator == "code_links")
    assert (finding.confidence, finding.authority) == ("derived", "rule")
    assert finding.content["reason"] == "no_code_link"
    outcome = next(e for e in tri if e.locator == "paper_outcome")
    assert outcome.content["outcome"] == "blocked" and finding.evidence_id in outcome.links
    assert any(e.kind == "tolerance" for e in ev.values())  # as a normal run pre-registers
    _, evals = evaluate_store(store)
    assert (evals["c1"].status, evals["c1"].status_reason) == ("blocked", "triage: no_code_link")
    assert store.load_call_records() == ()  # 0 LLM calls
    note = (out / "vault_out" / "Papers" / "p.md").read_text()
    assert "## Triage" in note and "no_code_link" in note
    claim_note = (out / "vault_out" / "Claims" / "p__c1.md").read_text()
    assert "- Blocked: triage: no_code_link" in claim_note
    # re-running writes nothing new
    assert cli.main(["reproduce", "--spec", str(spec), "--out", str(out), "--until", "plan"]) == 0
    assert "(0 evidence, 0 event(s) written)" in capsys.readouterr().out


def test_no_reproducible_claims_store_has_outcome_vault_and_reads_in_eval_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reproducer import cli

    monkeypatch.delenv("REPRODUCER_VAULT", raising=False)
    spec = tmp_path / "evals" / "q" / "spec.json"
    spec.parent.mkdir(parents=True)
    spec.write_text(_spec([], []).model_dump_json())
    out = tmp_path / "runs" / "q"
    assert cli.main(["reproduce", "--spec", str(spec), "--out", str(out)]) == 0
    assert "no_reproducible_claims" in (out / "vault_out" / "Papers" / "q.md").read_text()
    case = {"name": "q", "spec": str(spec), "out": str(out), "note": ""}
    rep = cli.case_report(case, {})
    assert rep.status == "ok" and rep.claims == ()
    assert rep.reason == "triage: no_reproducible_claims (no_reproducible_claims, no_code_link)"
    assert rep.efficiency is not None and rep.efficiency.llm_calls == 0


def test_eval_report_reads_a_triaged_store_with_claims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reproducer import cli

    monkeypatch.delenv("REPRODUCER_VAULT", raising=False)
    spec = tmp_path / "evals" / "p" / "spec.json"
    spec.parent.mkdir(parents=True)
    spec.write_text(_spec([], [CLAIM]).model_dump_json())
    out = tmp_path / "runs" / "p"
    assert cli.main(["reproduce", "--spec", str(spec), "--out", str(out), "--no-vault"]) == 0
    assert not (out / "vault_out").exists()
    rep = cli.case_report({"name": "p", "spec": str(spec), "out": str(out), "note": ""}, {})
    assert rep.status == "ok" and rep.reason == "triage: blocked (no_code_link)"
    assert [c.stop_text() for c in rep.claims] == ["blocked (triage: no_code_link)"]


# --- reasons ---------------------------------------------------------------------------------


def _claim(cid: str = "c1", **kw: Any) -> dict[str, Any]:
    return {**CLAIM, "claim_id": cid, **kw}


def _setup(name: str, value: str | None) -> dict[str, Any]:
    return {"name": name, "value": value, "location": "Sec 1" if value else "",
            "quote": value or ""}  # fmt: skip


def test_api_model_required_from_claim_setting_and_setup() -> None:
    spec = ReproSpec.model_validate({
        "code_links": [], "datasets": ["X"],
        "claims": [_claim("c1", setting="GPT-3.5, zero-shot"), _claim("c2", setting="Llama-3")],
        "setup": [_setup("paraphraser", "GPT-5.2"), _setup("other", "claude-3-opus model"),
                  _setup("x", "Gemini 1.5 Pro"), _setup("y", "chatgpt"), _setup("z", "GPT-4o")],
    })  # fmt: skip
    t = triage_spec(spec)
    assert t is not None and t.reasons == ("no_code_link", "api_model_required")
    api = [f for f in t.findings if f.reason == "api_model_required"]
    assert api[0].claim_ids == ("c1",) and api[0].field == "claims[].setting"
    assert [f.field for f in api[1:]] == ["setup.paraphraser", "setup.other", "setup.x",
                                          "setup.y", "setup.z"]  # fmt: skip
    assert api_model_named("Llama-3-8B-Instruct") is None
    assert api_model_named("an epoch-4 gpt4all") == "gpt4all"  # table prefix gpt-4*
    # with a repo: a local LM package is a local alternative, else the API is required
    claims, setup = spec.claims, spec.setup
    assert api_findings(claims, setup, ["torch", "transformers"]) == []
    assert api_findings(claims, setup, ["torch", "sentence-transformers"]) == []
    found = api_findings(claims, setup, ["torch", "openai"])
    assert found and "the repo has no local LM package" in found[0].text


def test_dataset_not_public_unnamed_or_own_without_link_or_setup_unknown() -> None:
    def reasons(dataset: str, setup: list[dict[str, Any]] = ()) -> tuple[str, ...]:  # type: ignore[assignment]
        spec = ReproSpec.model_validate({"code_links": ["https://github.com/a/b"],
                                         "datasets": [dataset], "setup": list(setup),
                                         "claims": [_claim(dataset=dataset)]})  # fmt: skip
        t = triage_spec(spec)
        return () if t is None else t.reasons

    assert reasons("stance tweets (dataset not named in the paper)") == ("dataset_not_public",)
    assert reasons("self-built prompts (not released)") == ("dataset_not_public",)
    assert reasons("our own corpus, https://example.org/data") == ()  # own, with a link
    assert reasons("e-SNLI") == ()
    assert reasons("tweets", [_setup("dataset", None)]) == ("dataset_not_public",)
    assert reasons("tweets", [_setup("dataset", "SemEval-2016")]) == ()


def test_repo_mismatch_cites_what_was_searched_and_never_blocks_on_no_information() -> None:
    from reproducer.domain.contracts import ResultClaim

    def c(metric: str) -> ResultClaim:
        return ResultClaim.model_validate(_claim(metric=metric))

    searched = [("e1", {"entrypoints": [{"path": "train.py", "metric": "accuracy"}]}),
                ("e2", {"metric_outputs": ["loss"]})]  # fmt: skip
    f = repo_mismatch(c("comprehensiveness"), searched)
    assert f is not None and f.reason == "repo_mismatch" and f.links == ("e1", "e2")
    assert f.claim_ids == ("c1",) and "comprehensiveness" in f.text
    assert repo_mismatch(c("test_error"), searched) is None  # error ~ accuracy (synonyms)
    assert repo_mismatch(c("acc"), searched) is None
    assert repo_mismatch(c("pct_score"), searched) is None  # no specific term: undecided
    assert repo_mismatch(c("comprehensiveness"), []) is None  # nothing searched: undecided


def test_all_reasons_recorded_primary_is_first_in_pipeline_order() -> None:
    fs = [Finding(reason="compute_out_of_reach", claim_ids=("c1",), field="f", text="t"),
          Finding(reason="dataset_not_public", claim_ids=(), field="f", text="t"),
          Finding(reason="repo_mismatch", claim_ids=("c2",), field="f", text="t"),
          Finding(reason="no_code_link", claim_ids=(), field="f", text="t")]  # fmt: skip
    assert claim_reasons(fs, "c1") == ("no_code_link", "dataset_not_public",
                                       "compute_out_of_reach")  # fmt: skip
    assert claim_reasons(fs, "c2")[0] == "no_code_link"
    assert status_reason(claim_reasons(fs, "c1")) == (
        "triage: no_code_link (also: dataset_not_public, compute_out_of_reach)"
    )
    assert ordered(["compute_out_of_reach", "no_reproducible_claims"]) == (
        "no_reproducible_claims",
        "compute_out_of_reach",
    )


# --- compute_out_of_reach --------------------------------------------------------------------


def test_compute_arithmetic_8b_bf16_on_8gb_is_out_of_reach() -> None:
    params = params_of("LLaMA-3-8B-Instruct (8B)")
    assert params == 8_000_000_000
    est = compute_check("c1", params, 2, "inference", 8188)
    assert est.verdict == "out_of_reach"
    assert est.need_bytes == 19_200_000_000 and est.gpu_memory_bytes == 8188 * 1024 * 1024
    assert "8e+09 params x 2 B x 1.2" in est.arithmetic and "> 8188 MiB" in est.arithmetic
    # even with unknown precision / regime: the smallest footprint (2 bytes, inference)
    assert compute_check("c1", params, None, None, 8188).verdict == "out_of_reach"


def test_compute_arithmetic_184m_deberta_inference_is_in_reach() -> None:
    params = params_of("DeBERTa-v3-base (184M)")
    assert params == 184_000_000
    est = compute_check("c1", params, 4, "inference", 8188)
    assert est.verdict == "in_reach" and est.need_bytes == 883_200_000 and est.factor == 1.2
    assert "<= 8188 MiB" in est.arithmetic


def test_compute_full_finetune_partial_grad_and_unknowns() -> None:
    full = compute_check("c1", 1_000_000_000, 4, "full_finetune", 8188)
    assert full.verdict == "out_of_reach" and full.need_bytes == 16_000_000_000
    part = compute_check("c1", 1_000_000_000, 2, "partial_grad", 8188, trainable=100_000_000)
    assert part.verdict == "in_reach" and part.need_bytes == 2_000_000_000 + 600_000_000
    assert compute_check("c1", 1_000_000_000, 2, "partial_grad", 8188).verdict == "unknown"
    unknown = compute_check("c1", None, 2, "inference", 8188)
    assert unknown.verdict == "unknown" and "parameter count unknown" in unknown.arithmetic
    assert compute_check("c1", 184_000_000, None, "inference", 8188).verdict == "unknown"
    assert compute_check("c1", 8_000_000_000, 2, "inference", None).verdict == "unknown"
    assert params_of("7B and 13B") is None and params_of("ResNet-18") is None


def test_compute_check_before_execute_writes_derived_evidence_and_blocks(tmp_path: Path) -> None:
    from reproducer.domain.evidence import make_evidence
    from reproducer.domain.ledger import unplanned_ledger
    from reproducer.domain.unknowns import fold_unknowns, spec_to_evidence
    from reproducer.graph.nodes.execute import triage_before_execute
    from reproducer.providers.store import RunStore

    spec = ReproSpec.model_validate({
        "code_links": ["https://github.com/a/b"], "datasets": ["X"],
        "claims": [_claim("big", setting="LLaMA-3 (8B)"), _claim("small", setting="DeBERTa (184M)"),
                   _claim("anon", setting="our model")],
        "setup": [_setup("precision", "bf16")],
    })  # fmt: skip
    store = RunStore(tmp_path / "s")
    records, _ = spec_to_evidence(spec, "paper:p")
    for ev in records:
        store.append_evidence(ev)
    store.append_evidence(make_evidence(
        kind="env_spec", source="o/r@" + "a" * 40, locator="env_plan",
        content={"gpu": {"memory_mb": 8188}}, confidence="derived", authority="rule"))  # fmt: skip
    claims = {c.claim_id: c for c in spec.claims}
    tri = triage_before_execute(store, claims["big"])
    assert tri is not None and tri.content["reason"] == "compute_out_of_reach"
    assert triage_before_execute(store, claims["small"]) is None  # regime unknown: no block
    assert triage_before_execute(store, claims["anon"]) is None  # params unknown: no block
    ev = store.load_evidence()
    est = {e.content["claim_id"]: e for e in ev.values() if e.kind == "compute_estimate"}
    assert est["big"].content["verdict"] == "out_of_reach" and tri.links == (
        est["big"].evidence_id, next(e.evidence_id for e in ev.values()
                                     if e.kind == "paper_claim"
                                     and e.content["claim_id"] == "big"))  # fmt: skip
    assert (est["big"].confidence, est["big"].authority) == ("derived", "rule")
    assert est["small"].content["verdict"] == "unknown"
    assert est["anon"].content["arithmetic"] == "model parameter count unknown"
    led = unplanned_ledger(spec.claims, list(ev.values()), fold_unknowns((), ev))
    assert (led["big"].status, led["big"].status_reason) == (
        "blocked",
        "triage: compute_out_of_reach",
    )
    assert led["small"].status == "open"
    assert triage_before_execute(store, claims["big"]) == tri  # stored finding reused


def test_gold_labels_match_code_triage_for_kuo_and_huang() -> None:
    root = Path(__file__).resolve().parents[2] / "evals"
    for slug, want in (("kuo2024", {"no_code_link", "api_model_required", "dataset_not_public"}),
                       ("huang2026", {"no_code_link", "api_model_required",
                                      "dataset_not_public"})):  # fmt: skip
        exp = ExpectedOutcome.model_validate_json((root / slug / "expected.json").read_text())
        spec = ReproSpec.model_validate_json((root / slug / "spec.json").read_text())
        t = triage_spec(spec)
        assert set(exp.reasons) == want and t is not None and set(t.reasons) == want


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
