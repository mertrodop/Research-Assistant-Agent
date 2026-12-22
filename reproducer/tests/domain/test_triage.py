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


def test_repo_mismatch_searches_the_whole_code_view_and_cites_the_files() -> None:
    from reproducer.domain.contracts import ResultClaim

    def c(metric: str) -> ResultClaim:
        return ResultClaim.model_validate(_claim(metric=metric))

    searched = [("e2", {"metric_outputs": ["accuracy_score(y, pred)"]})]  # subtask C's list
    code = {
        "model_eval.py": "acc = accuracy_score(y, pred)\n",
        "explain.ipynb": "# %% [cell 3]\ncomp_list = []\niou_scores = [macro_iou(a, b)]\n",
    }
    # the terms are only in a notebook subtask C did not list: not blocked
    assert repo_mismatch(c("comprehensiveness_agg"), searched, code) is None
    assert repo_mismatch(c("iou"), searched, code) is None
    # a word, not a part of one: 'compute' has no 'comp'
    f = repo_mismatch(c("comprehensiveness_agg"), searched, {"a.py": "compute(x)\n"})
    assert f is not None and "searched code: 1 file(s): a.py" in f.text
    assert f.field == "evidence:entrypoints,workflow,code"
    f = repo_mismatch(c("bleu"), searched, code)
    assert f is not None and "explain.ipynb, model_eval.py" in f.text  # every searched file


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
    assert est.verdict == "out_of_reach" and est.gpu_memory_bytes == 8188 * 1024 * 1024
    assert est.min_bytes == 16_000_000_000 and est.min_bytes_per_param == 2.0
    assert "lower bound 8e+09 params x 2 B (weights only" in est.arithmetic
    assert "> 8188 MiB" in est.arithmetic


def test_compute_lower_bound_decides_before_the_regime() -> None:
    # 8B, precision unknown, no quantization in the repo: 16 GB > 8 GB whatever the regime
    est = compute_check("c1", 8_000_000_000, None, None, 8188)
    assert (est.verdict, est.regime, est.min_bytes) == ("out_of_reach", None, 16_000_000_000)
    assert est.min_precision_source.startswith("no precision stated")
    assert est.need_bytes is None
    # the repo declares 4-bit loading: 4 GB fits -> the regime decides, and it is unknown
    q4 = compute_check("c1", 8_000_000_000, None, None, 8188, quantization=4)
    assert (q4.verdict, q4.min_bytes, q4.min_bytes_per_param) == ("unknown", 4_000_000_000, 0.5)
    assert "training regime unknown" in q4.arithmetic and "<= 8188 MiB" in q4.arithmetic
    q8 = compute_check("c1", 8_000_000_000, None, None, 8188, quantization=8)
    assert (q8.verdict, q8.min_bytes) == ("unknown", 8_000_000_000)
    # a stated precision beats the repo's quantization
    stated = compute_check("c1", 8_000_000_000, 2, "inference", 8188, quantization=4)
    assert stated.verdict == "out_of_reach" and stated.min_bytes_per_param == 2.0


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


SHA = "a" * 40
REPO_SRC = f"lab/pf@{SHA}"
MITSU_SETUP = [_setup("unlearned_parameters", "second FF2 matrix")]


def _configured_store(tmp_path: Path, repo_files: dict[str, str], packages: list[str],
                      list_files: bool = False) -> Any:  # fmt: skip
    """A configured store, by hand: paper records + the spec's outcome, an inventory, subtask
    A packages and subtask B entrypoints (the metric is FF; no control task)."""
    from reproducer.domain.evidence import canonical_json, make_evidence
    from reproducer.domain.inventory import RepoInventory
    from reproducer.domain.spec_version import spec_digest
    from reproducer.domain.triage import ingest_outcome
    from reproducer.domain.unknowns import spec_to_evidence
    from reproducer.graph.nodes.configure import inventory_to_evidence
    from reproducer.graph.nodes.ingest_spec import spec_json
    from reproducer.providers.store import RunStore

    spec = ReproSpec.model_validate({
        "code_links": ["https://github.com/lab/pf"], "datasets": ["ARC"],
        "claims": [_claim("ff", metric="FF", setting="LLaMA-3 (8B), NPO+KL unlearning"),
                   _claim("ff_is", metric="FF_IS", setting="LLaMA-3 (8B), NPO+KL unlearning, "
                                                          "Irrelevant Step (IS) control task")],
        "setup": MITSU_SETUP,
    })  # fmt: skip
    out = tmp_path / "run"
    (out / "repo").mkdir(parents=True)
    for rel, text in repo_files.items():
        (out / "repo" / rel).write_text(text)
    store = RunStore(out)
    records, _ = spec_to_evidence(spec, "paper:p")
    digest = spec_digest(canonical_json(spec_json(spec)))
    outcome = ingest_outcome((), digest, "paper:p")
    assert outcome is not None
    from reproducer.domain.inventory import FileInfo

    files = tuple(FileInfo(path=r, size=len(t), is_symlink=False)
                  for r, t in repo_files.items()) if list_files else ()  # fmt: skip
    inv = RepoInventory(commit=SHA, files=files, readme=None, requirement_files=(),
                        docker_files=(), config_files=(), notebooks=(),
                        python_files=tuple(repo_files), has_submodules=False)  # fmt: skip
    repo = [*inventory_to_evidence(inv, REPO_SRC, {}),
            make_evidence(kind="env_spec", source=REPO_SRC, locator="subtask:A",
                          content={"packages": [{"name": n} for n in packages]},
                          confidence="derived", authority="llm"),
            make_evidence(kind="entrypoints", source=REPO_SRC, locator="subtask:B",
                          content={"entrypoints": [{"path": "unlearn.py",
                                                    "metric": "parametric faithfulness FF"}]},
                          confidence="derived", authority="llm")]  # fmt: skip
    for ev in (*records, outcome, *repo):
        store.append_evidence(ev)
    return store


class _Gpu:
    memory_mb = 8188


def test_triage_node_blocks_8b_on_8gb_and_a_missing_control_task(tmp_path: Path) -> None:
    from reproducer.domain.ledger import unplanned_ledger
    from reproducer.domain.unknowns import fold_unknowns
    from reproducer.graph.nodes.orchestrator import paper_claims
    from reproducer.graph.nodes.triage_node import triage_node

    store = _configured_store(tmp_path, {"unlearn.py": "import torch\n"}, ["torch"])
    upd = triage_node({"out_dir": str(store.root)}, {"store": store, "gpu_query": lambda: _Gpu()})
    assert upd["setup_status"] == "triaged"  # every claim blocked: no env / smoke
    ev = store.load_evidence()
    est = {e.content["claim_id"]: e.content for e in ev.values() if e.kind == "compute_estimate"}
    assert est["ff"]["verdict"] == "out_of_reach" and est["ff"]["regime"] == "partial_grad"
    assert est["ff"]["min_bytes"] == 16_000_000_000 and est["ff"]["need_bytes"] is None
    claims = tuple(c for c, _ in paper_claims(ev).values())
    led = unplanned_ledger(claims, list(ev.values()), fold_unknowns((), ev))
    assert led["ff"].status_reason == "triage: compute_out_of_reach"
    assert led["ff_is"].status_reason == "triage: repo_mismatch (also: compute_out_of_reach)"
    mismatch = next(e for e in ev.values() if e.kind == "triage"
                    and e.content.get("reason") == "repo_mismatch")  # fmt: skip
    assert "irrelevant step" in mismatch.content["text"]
    assert any(ev[i].kind == "entrypoints" for i in mismatch.links)  # cites what it searched
    outcome = [e for e in ev.values() if e.locator == "paper_outcome"][-1]
    assert outcome.content["outcome"] == "blocked"
    assert outcome.content["reasons"] == ["repo_mismatch", "compute_out_of_reach"]


def test_triage_node_4bit_repo_lifts_the_lower_bound(tmp_path: Path) -> None:
    from reproducer.graph.nodes.triage_node import triage_node

    code = "from transformers import BitsAndBytesConfig\ncfg = dict(load_in_4bit=True)\n"
    store = _configured_store(tmp_path, {"unlearn.py": code}, ["torch", "bitsandbytes"])
    upd = triage_node({"out_dir": str(store.root)}, {"store": store, "gpu_query": lambda: _Gpu()})
    assert upd == {}  # ff is not blocked (unknown): env / smoke go on
    est = {e.content["claim_id"]: e.content for e in store.load_evidence().values()
           if e.kind == "compute_estimate"}  # fmt: skip
    assert est["ff"]["verdict"] == "unknown" and est["ff"]["min_bytes"] == 4_000_000_000
    assert "unlearn.py: load_in_4bit" in est["ff"]["min_precision_source"]
    # no GPU query: memory unknown, never a block
    store2 = _configured_store(tmp_path / "b", {"unlearn.py": ""}, ["torch"])
    triage_node({"out_dir": str(store2.root)}, {"store": store2})
    est2 = [e.content for e in store2.load_evidence().values() if e.kind == "compute_estimate"]
    assert {e["verdict"] for e in est2} == {"unknown"}


def test_setup_api_model_is_a_paper_reason_only() -> None:
    spec = ReproSpec.model_validate({
        "code_links": [], "datasets": ["X"],
        "claims": [_claim("llama", setting="Llama-3-8B-Instruct, CoT")],
        "setup": [_setup("models", "Llama-3-8B-Instruct, GPT-3.5-Turbo, GPT-4")],
    })  # fmt: skip
    t = triage_spec(spec)
    assert t is not None and t.reasons == ("no_code_link", "api_model_required")
    assert claim_reasons(t.findings, "llama") == ("no_code_link",)


def test_stale_triage_of_an_older_spec_no_longer_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reproducer import cli
    from reproducer.graph.nodes.pipeline import evaluate_store
    from reproducer.providers.store import RunStore

    monkeypatch.delenv("REPRODUCER_VAULT", raising=False)
    spec = tmp_path / "evals" / "p" / "spec.json"
    spec.parent.mkdir(parents=True)
    out = tmp_path / "runs" / "p"

    def run(dataset: str) -> str:
        claim = _claim(dataset=dataset)
        spec.write_text(ReproSpec.model_validate({"code_links": [], "datasets": [dataset],
                                                  "claims": [claim], "setup": []}
                                                 ).model_dump_json())  # fmt: skip
        assert cli.main(["reproduce", "--spec", str(spec), "--out", str(out), "--no-vault"]) == 0
        return evaluate_store(RunStore(out, create=False))[1]["c1"].status_reason

    a = run("tweets (dataset not named in the paper)")  # spec A: dataset_not_public too
    assert a == "triage: no_code_link (also: dataset_not_public)"
    assert run("SemEval-2016") == "triage: no_code_link"  # spec B removes the cause
    every = RunStore(out, create=False).load_evidence(all_specs=True).values()
    assert any(e.content.get("reason") == "dataset_not_public" for e in every)  # still logged
    assert run("tweets (dataset not named in the paper)") == a  # back to A: counts again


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


TASKS_PY = "def control_task(x):  # the code never names the method\n    return x\n"


def _lift(store: Any, note: str) -> int:
    from reproducer import cli

    return cli.main(["answer", "--out", str(store.root), "ff_is", "--note", note])


def test_human_lift_of_repo_mismatch_with_a_valid_citation_unblocks(tmp_path: Path) -> None:
    from reproducer.domain.triage import stored_claim_triage, stored_findings
    from reproducer.graph.nodes.triage_node import triage_node

    store = _configured_store(tmp_path, {"unlearn.py": "", "tasks.py": TASKS_PY}, ["torch"],
                              list_files=True)  # fmt: skip
    triage_node({"out_dir": str(store.root)}, {"store": store})  # no GPU: compute unknown
    assert stored_claim_triage(store.load_evidence().values(), "ff_is")[0] == ("repo_mismatch",)
    assert _lift(store, "tasks.py:1 implements Irrelevant Step") == 0
    triage_node({"out_dir": str(store.root)}, {"store": store})
    ev = store.load_evidence()
    assert stored_claim_triage(ev.values(), "ff_is")[0] == ()  # unblocked
    lift = next(e for e in ev.values() if e.kind == "triage_lift")
    assert lift.content["valid"] is True and lift.content["commit"] == SHA
    assert (lift.authority, lift.confidence) == ("rule", "derived")
    # the finding stays in the log
    kept = stored_findings(ev.values(), include_lifted=True)
    assert any(f.reason == "repo_mismatch" for _, f in kept)
    ans = ev[lift.content["answer_id"]]
    assert ans.kind == "human_input" and ans.authority == "human"
    assert ans.content["value"] == "tasks.py:1" and ans.content["method"] == "Irrelevant Step"


@pytest.mark.parametrize("note", ["tasks.py:3 implements Irrelevant Step",  # past the end
                                  "tasks.py:0 implements Irrelevant Step",
                                  "missing.py:1 implements Irrelevant Step"])  # fmt: skip
def test_human_lift_with_an_invalid_citation_stays_blocked(tmp_path: Path, note: str) -> None:
    from reproducer.domain.triage import stored_claim_triage
    from reproducer.graph.nodes.triage_node import triage_node

    store = _configured_store(tmp_path, {"unlearn.py": "", "tasks.py": TASKS_PY}, ["torch"],
                              list_files=True)  # fmt: skip
    triage_node({"out_dir": str(store.root)}, {"store": store})
    assert _lift(store, note) == 0
    triage_node({"out_dir": str(store.root)}, {"store": store})
    ev = store.load_evidence()
    assert stored_claim_triage(ev.values(), "ff_is")[0] == ("repo_mismatch",)
    lift = next(e for e in ev.values() if e.kind == "triage_lift")
    assert lift.content["valid"] is False and lift.content["reason"]


def test_a_file_on_disk_but_not_in_the_inventory_at_the_commit_does_not_lift(
    tmp_path: Path,
) -> None:
    from reproducer.domain.triage import stored_claim_triage
    from reproducer.graph.nodes.triage_node import triage_node

    store = _configured_store(tmp_path, {"unlearn.py": ""}, ["torch"], list_files=True)
    (store.root / "repo" / "tasks.py").write_text(TASKS_PY)  # written after the clone
    triage_node({"out_dir": str(store.root)}, {"store": store})
    assert _lift(store, "tasks.py:1 implements Irrelevant Step") == 0
    triage_node({"out_dir": str(store.root)}, {"store": store})
    assert stored_claim_triage(store.load_evidence().values(), "ff_is")[0] == ("repo_mismatch",)


def test_automated_answers_cannot_lift(tmp_path: Path) -> None:
    from reproducer.domain.evidence import make_evidence
    from reproducer.domain.triage import lift_evidence, stored_claim_triage, stored_findings
    from reproducer.graph.nodes.triage_node import triage_node

    store = _configured_store(tmp_path, {"unlearn.py": "", "tasks.py": TASKS_PY}, ["torch"],
                              list_files=True)  # fmt: skip
    triage_node({"out_dir": str(store.root)}, {"store": store})
    fid = next(i for i, f in stored_findings(store.load_evidence().values())
               if f.reason == "repo_mismatch")  # fmt: skip
    real = lift_evidence("ff_is", fid, "tasks.py", 1, "Irrelevant Step", "tasks.py:1 ...")
    for source in ("agent:orchestrator", "llm:haiku"):  # same content, not from the CLI
        store.append_evidence(make_evidence(kind="human_input", source=source,
                                            locator=real.locator, content=dict(real.content),
                                            confidence="observed", authority="human",
                                            links=real.links))  # fmt: skip
    triage_node({"out_dir": str(store.root)}, {"store": store})
    ev = store.load_evidence()
    assert not any(e.kind == "triage_lift" for e in ev.values())
    assert stored_claim_triage(ev.values(), "ff_is")[0] == ("repo_mismatch",)


def test_lift_needs_the_path_line_note_and_a_current_finding(tmp_path: Path) -> None:
    from reproducer.domain.approval import HUMAN_SOURCE
    from reproducer.domain.triage import LIFT_HUMAN_SOURCE, parse_lift_note
    from reproducer.graph.nodes.triage_node import triage_node

    assert LIFT_HUMAN_SOURCE == HUMAN_SOURCE
    assert parse_lift_note("src/a.py:12 implements Word Shuffle") == ("src/a.py", 12,
                                                                      "Word Shuffle")  # fmt: skip
    assert parse_lift_note("it is in src/a.py") is None
    store = _configured_store(tmp_path, {"unlearn.py": ""}, ["torch"], list_files=True)
    triage_node({"out_dir": str(store.root)}, {"store": store})
    assert _lift(store, "somewhere in the repo") == 1  # no path:line
