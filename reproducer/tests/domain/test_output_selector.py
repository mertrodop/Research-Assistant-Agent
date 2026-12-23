"""D65: output selectors checked against a real run, selector plans, shared runs (one
execution, one run_result per claim with the shared run_id), smoke reused as the run."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from reproducer.domain import notebook as nbmod
from reproducer.domain.contracts import OutputSelector, ResultClaim
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.output_selector import (
    check_selector,
    read_selector,
    run_outputs,
    selector_pattern,
)
from reproducer.domain.run_plan import ClaimMapping as PlanMapping
from reproducer.domain.run_plan import build_run_plan, render_command
from reproducer.domain.unknowns import UnknownOpened
from reproducer.graph.nodes.execute import spent_gpu_hours
from reproducer.graph.nodes.orchestrator import open_selector_unknowns
from reproducer.graph.nodes.shared_execute import record_reused_run, selector_result
from reproducer.graph.nodes.shared_runs import (
    NOTEBOOK_METRICS,
    eval_only,
    notebook_runs,
    selector_evidence,
    whole_notebook_executed,
)
from reproducer.providers.store import RunStore

SOURCE = "repo:https://example.org/x@abc"
NB = "Colab_Explainability_Evaluation.ipynb"
RESULTS = {
    "esnli": {"true": list(range(80)),
              "xsmall": {"pred": [1] * 80, "accuracy": 0.9203},
              "small": {"pred": [1] * 80, "accuracy": 0.9248}},
    "mnli": {"xsmall": {"accuracy": 0.8781}},
}  # fmt: skip
# what each code cell printed (the executed notebook's stdout, cell by cell)
CELL_OUTPUTS = (
    "model:  xsmall_nli\n",
    "MNLI average aggregated comprehensiveness xsmall_nli:  0.7851\n"
    "MNLI average aggregated comprehensiveness small_nli:  0.7902\n",
    "- xsmall_nli macro_iou for 100 number of explanations (e-SNLI):  0.27125388337153045\n"
    "- small_nli macro_iou for 100 number of explanations (e-SNLI):  0.2517\n",
    "xsmall: 0.878\nxsmall: 0.920\n",  # printed twice (MNLI, e-SNLI) with different values
)
TEXT = "".join(CELL_OUTPUTS) + f"\n[file results.json]\n{json.dumps(RESULTS)}\n"


def _claim(cid: str, metric: str, dataset: str, size: str, value: float = 0.5) -> ResultClaim:
    return ResultClaim(
        claim_id=cid, metric=metric, value=value, dataset=dataset, split="test",
        setting=f"DeBERTaV3-{size}, LIME", location="Table 1", quote="q",
    )  # fmt: skip


CLAIMS = [
    _claim(f"{ds}_{size}_{m[:4]}", m, dsn, size)
    for ds, dsn in (("mnli", "MNLI"), ("esnli", "e-SNLI"))
    for size in ("xsmall", "small")
    for m in ("accuracy", "comprehensiveness_agg", "iou")
]
BY_ID = {c.claim_id: c for c in CLAIMS}


def test_run_outputs_list_printed_labels_and_fresh_json_leaves_but_not_long_lists() -> None:
    sel = run_outputs(TEXT).selectors()
    assert sel["output:MNLI average aggregated comprehensiveness xsmall_nli"] == 0.7851
    assert sel["output:xsmall_nli macro_iou for 100 number of explanations (e-SNLI)"] == (
        pytest.approx(0.27125388337153045)
    )
    assert sel["file:results.json#esnli.xsmall.accuracy"] == 0.9203
    assert sel["output:xsmall"] is None  # ambiguous: printed with two values
    assert not any(".pred." in s or ".true." in s for s in sel)  # per-example data skipped
    assert "output:model" not in sel  # no number


@pytest.mark.parametrize(("cid", "selector"), [
    ("esnli_xsmall_accu", "file:results.json#esnli.xsmall.accuracy"),
    ("mnli_xsmall_comp", "output:MNLI average aggregated comprehensiveness xsmall_nli"),
    ("esnli_small_iou", "output:small_nli macro_iou for 100 number of explanations (e-SNLI)"),
])  # fmt: skip
def test_selector_naming_dataset_model_and_metric_passes(cid: str, selector: str) -> None:
    got = check_selector(selector, BY_ID[cid], CLAIMS, run_outputs(TEXT))
    assert got.ok, got.reason
    assert got.value == read_selector(selector, TEXT)


@pytest.mark.parametrize(("cid", "selector", "why"), [
    ("esnli_small_accu", "file:results.json#esnli.xsmall.accuracy", "model terms"),
    ("mnli_xsmall_accu", "file:results.json#esnli.xsmall.accuracy", "dataset"),
    ("esnli_xsmall_accu", "file:results.json#esnli.large.accuracy", "not an output"),
    ("mnli_xsmall_accu", "output:xsmall", "different values"),
    ("mnli_xsmall_accu", "output:MNLI average aggregated comprehensiveness xsmall_nli", "metric"),
    ("mnli_xsmall_comp", "results.json#mnli", "must start with"),
])  # fmt: skip
def test_selector_check_rejects(cid: str, selector: str, why: str) -> None:
    got = check_selector(selector, BY_ID[cid], CLAIMS, run_outputs(TEXT))
    assert not got.ok and why in got.reason


def test_large_fresh_json_is_kept_as_its_scalars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(nbmod, "METRIC_FILE_MAX_BYTES", 300)
    (tmp_path / "results.json").write_text(json.dumps(RESULTS))
    assert (tmp_path / "results.json").stat().st_size > 300
    files = nbmod.fresh_files(tmp_path, time.time() - 60, {})
    assert [rel for rel, _ in files] == ["results.json"]
    assert json.loads(files[0][1])["esnli"]["xsmall"] == {"accuracy": 0.9203}


def _sel_ev(cid: str, selector: str, ok: bool = True) -> Evidence:
    return make_evidence(kind="output_selector", source=SOURCE, locator=f"output_selector:{cid}",
                         content={"claim_id": cid, "notebook": NB, "selector": selector,
                                  "conversion": "identity", "ok": ok, "value": 0.9,
                                  "reason": "ok" if ok else "x", "run_evidence_id": None,
                                  "run_id": "smoke-1"},
                         confidence="derived", authority="rule", links=["m"])  # fmt: skip


def _plan_inputs(cid: str, sel_ev: Evidence) -> tuple[ResultClaim, PlanMapping, dict]:
    cmd = make_evidence(kind="command", source=SOURCE, locator=f"{NB}#commands",
                        content={"parser": "commands", "result": [
                            {"path": NB, "line": f"papermill {NB} /out/executed.ipynb",
                             "source": "code"}]},
                        confidence="derived", authority="rule")  # fmt: skip
    claim = BY_ID[cid]
    paper = make_evidence(kind="paper_claim", source="paper:x", locator="Table 1",
                          content=claim.model_dump(mode="json"), confidence="observed",
                          authority="paper")  # fmt: skip
    pm = PlanMapping(claim_id=cid, entrypoint=NB, base_command_evidence_id=cmd.evidence_id,
                     base_command=f"papermill {NB} /out/executed.ipynb",
                     metric_line_evidence_id=sel_ev.evidence_id,
                     metric_line=str(sel_ev.content["selector"]), conversion="identity",
                     output_selector=str(sel_ev.content["selector"]))  # fmt: skip
    return claim, pm, {e.evidence_id: e for e in (cmd, paper, sel_ev)}


def test_selector_plan_runs_the_notebook_and_reads_through_the_selector() -> None:
    sel = "file:results.json#esnli.xsmall.accuracy"
    claim, pm, evidence = _plan_inputs("esnli_xsmall_accu", _sel_ev("esnli_xsmall_accu", sel))
    plan, _, notes = build_run_plan(claim, pm, evidence, (), [], repo_files={NB})
    ms = plan.metric_source
    assert ms.output_selector == sel and ms.pattern == selector_pattern(sel)
    assert ms.metric_line_evidence_id == pm.metric_line_evidence_id and ms.which == "last"
    assert plan.args == () and plan.entrypoint == NB
    assert render_command(plan, ())[:2] == ["papermill", NB]
    assert any("output selector" in n.detail for n in notes)


def test_selector_plan_needs_a_passing_check() -> None:
    sel = "file:results.json#esnli.xsmall.accuracy"
    claim, pm, evidence = _plan_inputs("esnli_xsmall_accu",
                                       _sel_ev("esnli_xsmall_accu", sel, ok=False))  # fmt: skip
    with pytest.raises(ValueError, match="no passing output_selector evidence"):
        build_run_plan(claim, pm, evidence, (), [], repo_files={NB})


def test_failed_check_without_a_run_opens_the_selector_unknown_once(tmp_path: Path) -> None:
    sel = OutputSelector(notebook=NB, selector="output:x 1", conversion="identity")
    ev = selector_evidence(sel, BY_ID["mnli_xsmall_comp"], CLAIMS, None, source=SOURCE,
                           links=("m",))  # fmt: skip
    assert not ev.content["ok"] and "no run of" in ev.content["reason"]
    store = RunStore(tmp_path / "s")
    store.append_evidence(ev)
    first = open_selector_unknowns(store, (), [ev])
    assert [e.name for e in first] == ["output_selector_mnli_xsmall_comp"]
    assert open_selector_unknowns(store, store.load_events(), [ev]) == ()
    assert isinstance(store.load_events()[0], UnknownOpened)


def _executed(n: int, run: int | None = None, error: bool = False,
              outputs: Sequence[str] = ()) -> dict[str, Any]:  # fmt: skip
    cells = [{"cell_type": "code", "source": f"x = {i}",
              "outputs": ([{"output_type": "stream", "name": "stdout", "text": outputs[i]}]
                          if i < len(outputs) else []),
              "execution_count": None if run is not None and i >= run else i + 1}
             for i in range(n)]  # fmt: skip
    if error:
        cells[-1]["outputs"] = [{"output_type": "error", "ename": "E", "evalue": "v"}]
    return {"cells": cells}


def test_whole_notebook_executed() -> None:
    assert whole_notebook_executed(_executed(3))
    assert not whole_notebook_executed(_executed(3, run=2))  # a cell never ran (time box)
    assert not whole_notebook_executed(_executed(3, error=True))
    assert not whole_notebook_executed(None)


def _smoke(root: Path, name: str, *, passed: bool = True, whole: bool = True) -> Evidence:
    run_dir = root / "runs" / name
    (run_dir / "out").mkdir(parents=True)
    (run_dir / "run.log").write_text("")
    (run_dir / NOTEBOOK_METRICS).write_text(TEXT)
    (run_dir / "out" / "executed.ipynb").write_text(
        json.dumps(_executed(4, None if whole else 2, outputs=CELL_OUTPUTS))
    )
    return make_evidence(kind="smoke_result", source=SOURCE, locator=f"smoke:{name}",
                         content={"passed": passed, "exit_code": 0 if passed else 1,
                                  "timed_out": False, "log_ref": f"runs/{name}/run.log",
                                  "duration_s": 1800.0, "command": f"papermill {NB} out.ipynb",
                                  "image": "img", "notebook": {"path": NB}},
                         confidence="observed", authority="execution")  # fmt: skip


def test_newest_run_per_notebook_prefers_a_passed_one(tmp_path: Path) -> None:
    a, b = _smoke(tmp_path, "smoke-a"), _smoke(tmp_path, "smoke-b", passed=False)
    runs = notebook_runs({a.evidence_id: a, b.evidence_id: b}, tmp_path)
    assert runs[NB].run_id == "smoke-a" and runs[NB].whole and runs[NB].passed
    c = _smoke(tmp_path, "smoke-c", whole=False)
    runs = notebook_runs({a.evidence_id: a, c.evidence_id: c}, tmp_path)
    assert runs[NB].run_id == "smoke-c" and not runs[NB].whole


def test_eval_only_from_subtask_c() -> None:
    def wf(train: list[str]) -> dict[str, Evidence]:
        ev = make_evidence(kind="workflow", source=SOURCE, locator="subtask:C",
                           content={"train_scripts": train, "eval_scripts": [NB]},
                           confidence="derived", authority="llm", links=["x"])  # fmt: skip
        return {ev.evidence_id: ev}

    assert eval_only(wf([]), SOURCE, NB)
    assert not eval_only(wf(["train.py"]), SOURCE, NB)
    assert not eval_only({}, SOURCE, NB)  # no workflow evidence: never assumed eval-only


def _todo(cid: str, selector: str) -> Any:
    ms = SimpleNamespace(
        output_selector=selector,
        conversion="identity",
        metric_line_evidence_id=_sel_ev(cid, selector).evidence_id,
    )
    plan_ev = make_evidence(kind="run_plan", source=SOURCE, locator=f"run_plan:{cid}",
                            content={"claim_id": cid}, confidence="derived", authority="rule",
                            links=["m"])  # fmt: skip
    return SimpleNamespace(
        claim=BY_ID[cid], plan=SimpleNamespace(metric_source=ms), evidence=plan_ev
    )


def test_smoke_reused_as_run_gives_one_result_per_claim_on_the_shared_run(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    smoke = _smoke(tmp_path, "smoke-1")
    store.append_evidence(smoke)
    run = notebook_runs({smoke.evidence_id: smoke}, tmp_path)[NB]
    todo = [
        _todo("esnli_xsmall_accu", "file:results.json#esnli.xsmall.accuracy"),
        _todo("mnli_xsmall_comp", "output:MNLI average aggregated comprehensiveness xsmall_nli"),
        _todo("esnli_xsmall_iou",
              "output:xsmall_nli macro_iou for 100 number of explanations (e-SNLI)"),
    ]  # fmt: skip
    runs = record_reused_run(tmp_path, store, run, todo, digest="d1", command="papermill",
                             image="img", source=SOURCE,
                             faithful=lambda p, n: (False, ()))  # fmt: skip
    ev = store.load_evidence()
    reuse = [e for e in ev.values() if e.kind == "smoke_reused_as_run"]
    assert len(reuse) == 1 and reuse[0].content["smoke_evidence_id"] == smoke.evidence_id
    assert reuse[0].content["cells_executed"] == 4 and reuse[0].confidence == "observed"
    results = [e for e in ev.values() if e.kind == "run_result"]
    assert [r.content["claim_id"] for r in results] == [p.claim.claim_id for p in todo]
    assert {r.content["run_id"] for r in results} == {"smoke-1"}
    assert {r.content["config_digest"] for r in results} == {"d1"}
    got = {r.content["claim_id"]: r.content["metrics"] for r in results}
    assert got["esnli_xsmall_accu"]["accuracy"] == 0.9203
    assert got["mnli_xsmall_comp"]["comprehensiveness_agg"] == 0.7851
    assert got["esnli_xsmall_iou"]["iou"] == pytest.approx(0.27125388337153045)
    assert all(r.status == "ran" and r.report and r.report.completed for r in runs)
    assert spent_gpu_hours(ev.values()) == pytest.approx(0.5)  # 1800 s once, not three times
    assert all(reuse[0].evidence_id in r.links for r in results)


def test_failed_shared_run_leaves_the_metric_out() -> None:
    p = _todo("esnli_xsmall_accu", "file:results.json#esnli.xsmall.accuracy")
    res, reading = selector_result(p, TEXT, run_id="r", exit_code=1, timed_out=False,
                                   log_ref="l", digest="d", duration_s=10)  # fmt: skip
    assert (
        "accuracy" not in res.metrics
        and res.metrics["raw:" + p.plan.metric_source.output_selector] == 0.9203
    )
    res, reading = selector_result(p, "nothing", run_id="r", exit_code=0, timed_out=False,
                                   log_ref="l", digest="d", duration_s=10)  # fmt: skip
    assert res.metrics == {} and "not in the run's outputs" in reading.note


def _run_values(text: str) -> set[str]:
    """Every number the run printed or wrote, in the spellings a prompt could carry."""
    import re

    vals: set[str] = set()
    for v in run_outputs(text).selectors().values():
        if v is not None:
            vals |= {repr(v), f"{v:g}", f"{v:.4f}", f"{v:.3f}", f"{v * 100:.2f}"}
    vals |= set(re.findall(r"\d+\.\d+", text))
    return vals


def test_prompt_is_blind_it_lists_selector_names_never_values(tmp_path: Path) -> None:
    from reproducer.graph.nodes.shared_runs import selectors_prompt

    smoke = _smoke(tmp_path, "smoke-1")
    runs = notebook_runs({smoke.evidence_id: smoke}, tmp_path)
    text = selectors_prompt(runs)
    assert '"claim_args": []' in text and 'NO "metric"' in text
    assert f"{NB} :: `file:results.json#esnli.xsmall.accuracy`" in text
    assert "`output:xsmall`" not in text  # ambiguous selectors are not offered
    leaked = sorted(v for v in _run_values(TEXT) if v in text)
    assert not leaked, f"run values in the prompt: {leaked}"
    # stripped at the source: the run's listing holds names only, no value
    assert all(isinstance(n, str) for n in runs[NB].selector_names)
    assert "file:results.json#esnli.xsmall.accuracy" in runs[NB].selector_names
    assert selectors_prompt({}) == ""


def test_selector_is_accepted_by_terms_never_by_closeness_to_the_paper_value() -> None:
    sel = "file:results.json#esnli.xsmall.accuracy"  # run value 0.9203
    far = _claim("esnli_xsmall_accu", "accuracy", "e-SNLI", "xsmall", value=12.5)
    claims = [far if c.claim_id == far.claim_id else c for c in CLAIMS]
    got = check_selector(sel, far, claims, run_outputs(TEXT))
    assert got.ok and got.value == 0.9203  # far from 12.5: still the claim's output by terms
    # the selector whose value equals the paper value but names another model: rejected
    near = _claim("esnli_small_accu", "accuracy", "e-SNLI", "small", value=0.9203)
    claims = [near if c.claim_id == near.claim_id else c for c in CLAIMS]
    got = check_selector(sel, near, claims, run_outputs(TEXT))
    assert not got.ok and "model terms" in got.reason


AMBIG_TEXT = TEXT + (
    "\n[file other.json]\n" + json.dumps({"esnli": {"xsmall": {"accuracy": 0.5}}}) + "\n"
)


def test_two_selectors_matching_a_claims_terms_are_ambiguous(tmp_path: Path) -> None:
    claim = BY_ID["esnli_xsmall_accu"]
    outputs = run_outputs(AMBIG_TEXT)
    got = check_selector("file:results.json#esnli.xsmall.accuracy", claim, CLAIMS, outputs)
    assert not got.ok and got.ambiguous and got.value is None
    assert set(got.candidates) == {"file:results.json#esnli.xsmall.accuracy",
                                   "file:other.json#esnli.xsmall.accuracy"}  # fmt: skip
    # an unambiguous sibling claim in the same run still passes
    ok = check_selector("output:MNLI average aggregated comprehensiveness xsmall_nli",
                        BY_ID["mnli_xsmall_comp"], CLAIMS, outputs)  # fmt: skip
    assert ok.ok and ok.candidates == ("output:MNLI average aggregated comprehensiveness "
                                       "xsmall_nli",)  # fmt: skip


def test_an_ambiguous_claim_opens_ambiguous_selector_and_is_not_planned(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "smoke-1"
    smoke = _smoke(tmp_path, "smoke-1")
    (run_dir / NOTEBOOK_METRICS).write_text(AMBIG_TEXT)
    run = notebook_runs({smoke.evidence_id: smoke}, tmp_path)[NB]
    sel = OutputSelector(notebook=NB, selector="file:results.json#esnli.xsmall.accuracy",
                         conversion="identity")  # fmt: skip
    ev = selector_evidence(sel, BY_ID["esnli_xsmall_accu"], CLAIMS, run, source=SOURCE,
                           links=("m",))  # fmt: skip
    assert not ev.content["ok"] and ev.content["ambiguous"]
    assert len(ev.content["candidates"]) == 2 and "ambiguous" in ev.content["reason"]
    store = RunStore(tmp_path / "s")
    store.append_evidence(ev)
    (opened,) = open_selector_unknowns(store, (), [ev])
    assert opened.name == "ambiguous_selector_esnli_xsmall_accu"
    assert opened.claim_ids == ("esnli_xsmall_accu",)
    # not planned: build_run_plan refuses a selector without a passing check
    claim, pm, evidence = _plan_inputs("esnli_xsmall_accu", ev)
    with pytest.raises(ValueError, match="no passing output_selector evidence"):
        build_run_plan(claim, pm, evidence, (), [], repo_files={NB})


def test_a_selector_only_mapping_links_the_runs_its_selectors_read() -> None:
    from reproducer.domain.contracts import ClaimMap, ClaimMapping
    from reproducer.graph.nodes.orchestrator import _cited_ids

    sel = OutputSelector(notebook=NB, selector="output:x 1", conversion="identity")
    claim = ClaimMap.model_construct(
        claim_id="mnli_xsmall_comp",
        claim_args=(),
        setup_mappings=(),
        metric=None,
        output_selector=sel,
    )
    m = ClaimMapping.model_construct(claims=(claim,), unmapped_setup=(), setup_checks=())
    assert _cited_ids(m, {"selector_run_ids": ("run-b", "run-a")}) == ["run-a", "run-b"]
    assert _cited_ids(m) == []  # no context: nothing invented


def test_a_validated_selector_resolves_its_open_unknowns(tmp_path: Path) -> None:
    from reproducer.domain.unknowns import UnknownResolved, fold_unknowns
    from reproducer.graph.nodes.orchestrator import resolve_selector_unknowns

    store = RunStore(tmp_path / "s")
    cid = "esnli_xsmall_accu"
    sel = OutputSelector(notebook=NB, selector="file:results.json#esnli.xsmall.accuracy",
                         conversion="identity")  # fmt: skip
    # 1. no run yet: the check fails -> output_selector_<id> opens; an ambiguous run -> the
    #    ambiguous_selector_<id> opens too
    no_run = selector_evidence(sel, BY_ID[cid], CLAIMS, None, source=SOURCE, links=("m",))
    smoke = _smoke(tmp_path, "smoke-1")
    (tmp_path / "runs" / "smoke-1" / NOTEBOOK_METRICS).write_text(AMBIG_TEXT)
    amb_run = notebook_runs({smoke.evidence_id: smoke}, tmp_path)[NB]
    amb = selector_evidence(sel, BY_ID[cid], CLAIMS, amb_run, source=SOURCE, links=("m",))
    for e in (smoke, no_run, amb):
        store.append_evidence(e)
    open_selector_unknowns(store, (), [no_run])
    open_selector_unknowns(store, store.load_events(), [amb])
    states = fold_unknowns(store.load_events(), store.load_evidence())
    names = {s.name: s.status for s in states.values()}
    assert names == {f"output_selector_{cid}": "open", f"ambiguous_selector_{cid}": "open"}
    # 2. a run where the selector validates (one match by terms)
    good = _smoke(tmp_path, "smoke-2")
    run = notebook_runs({good.evidence_id: good}, tmp_path)[NB]
    ok = selector_evidence(sel, BY_ID[cid], CLAIMS, run, source=SOURCE, links=("m",))
    assert ok.content["ok"]
    store.append_evidence(good)
    store.append_evidence(ok)
    got = resolve_selector_unknowns(store, store.load_events(), [ok])
    assert len(got) == 2 and all(isinstance(r, UnknownResolved) for r in got)
    evidence = store.load_evidence()
    states = fold_unknowns(store.load_events(), evidence)  # passes the resolution policy
    for s in states.values():
        assert s.status == "resolved" and s.value == sel.selector
        obs = evidence[str(s.resolved_by)]
        assert obs.kind == "selector_observed" and obs.confidence == "observed"
        assert obs.content["output_selector_evidence_id"] == ok.evidence_id
        assert ok.evidence_id in obs.links and good.evidence_id in obs.links
    # 3. validated again on a later plan: nothing written twice
    assert resolve_selector_unknowns(store, store.load_events(), [ok]) == ()
