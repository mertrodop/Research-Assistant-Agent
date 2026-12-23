"""D72: selector names from the notebook structure (markdown heading path + the cell's code
identifiers + label), selector_conflict (and its human answer), the protocol guard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from test_output_selector import CLAIMS as BASE_CLAIMS
from test_output_selector import SOURCE, _claim

from reproducer.domain.contracts import OutputSelector
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.notebook import code_view
from reproducer.domain.output_selector import (
    check_selector,
    code_identifiers,
    notebook_computes,
    prompt_lines,
    read_selector,
    run_outputs,
    selector_terms,
)
from reproducer.domain.unknowns import UnknownOpened, UnknownResolved, unknown_id_for
from reproducer.graph.nodes.orchestrator import open_selector_unknowns, resolve_conflict_unknowns
from reproducer.graph.nodes.shared_runs import (
    NOTEBOOK_METRICS,
    conflict_answer_evidence,
    notebook_runs,
    protocol_guard,
    selector_answer_checks,
    selector_answer_evidence,
    selector_evidence,
)
from reproducer.providers.store import RunStore

CLAIMS = [*BASE_CLAIMS, _claim("cose_xsmall_accu", "accuracy", "CoS-e", "xsmall")]
TERMS = selector_terms(CLAIMS)
BY_ID = {c.claim_id: c for c in CLAIMS}
ESNLI_ACC = BY_ID["esnli_xsmall_accu"]
EVAL_NB, EXPL_NB = "Colab_Model_Evaluation.ipynb", "Colab_Explainability_Evaluation.ipynb"


def _md(text: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "source": text, "metadata": {}}


def _code(src: str, stdout: str = "", ran: bool = True) -> dict[str, Any]:
    outs = [{"output_type": "stream", "name": "stdout", "text": stdout}] if stdout else []
    return {"cell_type": "code", "source": src, "outputs": outs, "metadata": {},
            "execution_count": 1 if ran else None}  # fmt: skip


ACC_SRC = (
    "for i, pred in enumerate(predictions_esnli):\n"
    "    print(f'{model_names[i]}:', accuracy_score(dataset_esnli['test_labels'], pred))"
)
# heyen Colab_Model_Evaluation: "# Natural Langugae Inference" > "## e-SNLI", labels = sizes
MODEL_EVAL = {"cells": [
    _md("# Natural Langugae Inference\n## MNLI"),
    _code(ACC_SRC.replace("esnli", "mnli"), "xsmall: 0.878\nsmall: 0.877\n"),
    _md("## e-SNLI"),
    _code(ACC_SRC, "xsmall: 0.9203\nsmall: 0.9248\n"),
]}  # fmt: skip
# heyen Colab_Explainability cell 67: under "### e-SNLI" the label says (CoS-e)
MISLABEL = {"cells": [
    _md("### e-SNLI"),
    _code("iou = compute_iou(dataset_esnli, explanations_esnli)",
          "xsmall_nli accuracy for 100 explanations (CoS-e): 0.91\n"),
]}  # fmt: skip


def test_names_are_heading_path_code_identifiers_and_label() -> None:
    out = run_outputs("", executed=MODEL_EVAL, terms=TERMS)
    assert set(out.selector_names()) == {
        "output:Natural Langugae Inference > MNLI > accuracy_score dataset_mnli "
        "predictions_mnli > xsmall",
        "output:Natural Langugae Inference > MNLI > accuracy_score dataset_mnli "
        "predictions_mnli > small",
        "output:Natural Langugae Inference > e-SNLI > accuracy_score dataset_esnli "
        "predictions_esnli > xsmall",
        "output:Natural Langugae Inference > e-SNLI > accuracy_score dataset_esnli "
        "predictions_esnli > small",
    }
    # identifiers that name no claim term (enumerate, model_names, pred, i) are left out
    assert code_identifiers(ACC_SRC, TERMS) == ["accuracy_score", "dataset_esnli",
                                                "predictions_esnli"]  # fmt: skip
    sel = ("output:Natural Langugae Inference > e-SNLI > accuracy_score dataset_esnli "
           "predictions_esnli > xsmall")  # fmt: skip
    chk = check_selector(sel, ESNLI_ACC, CLAIMS, out)
    assert chk.ok and chk.value == 0.9203
    assert read_selector(sel, "", MODEL_EVAL, TERMS) == 0.9203  # read as it was checked
    mnli_sel = sel.replace("e-SNLI", "MNLI").replace("esnli", "mnli")
    assert not check_selector(mnli_sel, ESNLI_ACC, CLAIMS, out).ok  # term check unchanged
    prompt = "\n".join(prompt_lines(EVAL_NB, out.selector_names()))
    assert "0.9203" not in prompt and "0.878" not in prompt  # names only


def test_conflicting_dataset_terms_give_a_conflict_not_a_value() -> None:
    out = run_outputs("", executed=MISLABEL, terms=TERMS)
    (name,) = out.selector_names()
    assert name in out.conflicts and out.cells[name] == 1
    chk = check_selector(name, BY_ID["mnli_xsmall_accu"], CLAIMS, out)
    assert not chk.ok  # names no MNLI at all
    claim_cose_free = ESNLI_ACC  # the heading + code say e-SNLI, the label says CoS-e
    chk = check_selector(name, claim_cose_free, CLAIMS, out)
    assert not chk.ok and chk.conflict and chk.value is None
    assert "selector_conflict" in chk.reason
    # a valid human answer citing that cell clears it (validated like the repo_mismatch lift)
    ok = check_selector(name, claim_cose_free, CLAIMS, out, resolved_cell=1)
    assert ok.ok and ok.value == 0.91
    other = check_selector(name, claim_cose_free, CLAIMS, out, resolved_cell=5)
    assert not other.ok and not other.conflict


def _run(root: Path, nb: str, executed: dict[str, Any], *, exit_code: int = 0,
         n: int = 1) -> Evidence:  # fmt: skip
    d = root / "runs" / f"full-{n}"
    (d / "out").mkdir(parents=True)
    (d / "run.log").write_text("")
    (d / NOTEBOOK_METRICS).write_text("")
    (d / "out" / "executed.ipynb").write_text(json.dumps(executed))
    return make_evidence(kind="notebook_run", source=SOURCE, locator=f"notebook_run:full-{n}",
                         content={"passed": exit_code == 0, "exit_code": exit_code,
                                  "timed_out": False, "log_ref": f"runs/full-{n}/run.log",
                                  "duration_s": 10.0, "full_run": True, "run_id": f"full-{n}",
                                  "command": f"papermill {nb}", "notebook": {"path": nb},
                                  "config_digest": f"d{n}"},
                         confidence="observed", authority="execution")  # fmt: skip


def _claim_evs() -> dict[str, Evidence]:
    out = {}
    for c in CLAIMS:
        ev = make_evidence(kind="paper_claim", source="paper:x", locator=c.location,
                           content={**c.model_dump(mode="json", exclude={"location"}),
                                    "claim_id": c.claim_id},
                           confidence="observed", authority="paper")  # fmt: skip
        out[ev.evidence_id] = ev
    return out


EXPL_SRC = ("acc = accuracy_score(dataset_esnli['test_labels'][:100], preds)\n"
            "print('xsmall accuracy:', acc)")  # fmt: skip
EXPL_PARTIAL = {"cells": [_md("## e-SNLI"), _code(EXPL_SRC, ran=False)]}
EXPL_DONE = {"cells": [_md("## e-SNLI"), _code(EXPL_SRC, "xsmall accuracy: 0.93\n")]}


def _views(*nbs: tuple[str, dict[str, Any]]) -> dict[str, str]:
    return {nb: code_view(json.dumps(x)) or "" for nb, x in nbs}


def test_protocol_guard_waits_for_a_notebook_that_computes_the_metric(tmp_path: Path) -> None:
    ev = _claim_evs()
    a = _run(tmp_path, EVAL_NB, MODEL_EVAL, n=1)
    b = _run(tmp_path, EXPL_NB, EXPL_PARTIAL, exit_code=137, n=2)
    ev |= {a.evidence_id: a, b.evidence_id: b}
    runs = notebook_runs(ev, tmp_path)
    views = _views((EVAL_NB, MODEL_EVAL), (EXPL_NB, EXPL_PARTIAL))
    assert notebook_computes(views[EXPL_NB], ESNLI_ACC)
    assert not notebook_computes(views[EXPL_NB], BY_ID["mnli_xsmall_accu"])
    g = protocol_guard(ESNLI_ACC, CLAIMS, EVAL_NB, runs, views)
    assert g is not None and g[0] == "incomplete" and EXPL_NB in g[1]
    # the claim waits: never the other notebook's value, no Unknown opened
    sel = OutputSelector(notebook=EVAL_NB, selector=runs[EVAL_NB].selector_names[2],
                         conversion="identity")  # fmt: skip
    chk = selector_evidence(sel, ESNLI_ACC, CLAIMS, runs[EVAL_NB], source=SOURCE, links=(),
                            guard=g)  # fmt: skip
    assert not chk.content["ok"] and chk.content["notebook_incomplete"]
    store = RunStore(tmp_path / "s")
    assert open_selector_unknowns(store, (), [chk]) == ()
    # MNLI accuracy: only the eval notebook computes it -> no guard
    assert protocol_guard(BY_ID["mnli_xsmall_accu"], CLAIMS, EVAL_NB, runs, views) is None


def test_two_notebooks_producing_the_value_are_ambiguous(tmp_path: Path) -> None:
    ev = _claim_evs()
    a = _run(tmp_path, EVAL_NB, MODEL_EVAL, n=1)
    b = _run(tmp_path, EXPL_NB, EXPL_DONE, n=2)
    ev |= {a.evidence_id: a, b.evidence_id: b}
    runs = notebook_runs(ev, tmp_path)
    views = _views((EVAL_NB, MODEL_EVAL), (EXPL_NB, EXPL_DONE))
    g = protocol_guard(ESNLI_ACC, CLAIMS, EVAL_NB, runs, views)
    assert g is not None and g[0] == "ambiguous"
    sel = OutputSelector(notebook=EVAL_NB, selector=runs[EVAL_NB].selector_names[2],
                         conversion="identity")  # fmt: skip
    chk = selector_evidence(sel, ESNLI_ACC, CLAIMS, runs[EVAL_NB], source=SOURCE, links=(),
                            guard=g)  # fmt: skip
    (u,) = open_selector_unknowns(RunStore(tmp_path / "s"), (), [chk])
    assert u.name == "ambiguous_selector_esnli_xsmall_accu"


def test_conflict_opens_selector_conflict_unknown(tmp_path: Path) -> None:
    ev = _claim_evs()
    r = _run(tmp_path, EXPL_NB, MISLABEL, n=1)
    ev[r.evidence_id] = r
    runs = notebook_runs(ev, tmp_path)
    sel = OutputSelector(notebook=EXPL_NB, selector=runs[EXPL_NB].selector_names[0],
                         conversion="identity")  # fmt: skip
    chk = selector_evidence(sel, ESNLI_ACC, CLAIMS, runs[EXPL_NB], source=SOURCE, links=())
    assert chk.content["conflict"]
    (u,) = open_selector_unknowns(RunStore(tmp_path / "s"), (), [chk])
    assert u.name == "selector_conflict_esnli_xsmall_accu"


def test_conflict_answer_is_valid_only_for_a_line_inside_a_cell_holding_the_claim(
    tmp_path: Path,
) -> None:
    view = code_view(json.dumps(MISLABEL)) or ""
    lines = view.splitlines()
    src_line = next(i for i, ln in enumerate(lines, 1) if "compute_iou" in ln)
    head_line = next(i for i, ln in enumerate(lines, 1) if ln.startswith("# %% [cell"))
    good = conflict_answer_evidence("esnli_xsmall_accu", EXPL_NB, src_line, "computes e-SNLI")
    header = conflict_answer_evidence("esnli_small_accu", EXPL_NB, head_line, "x")
    far = conflict_answer_evidence("mnli_small_accu", EXPL_NB, 999, "x")
    wrong = conflict_answer_evidence("mnli_xsmall_accu", "other.ipynb", src_line, "x")
    auto = make_evidence(kind="human_input", source="handler:auto", locator="lift:x",
                         content={**good.content, "claim_ids": ["esnli_small_iou"]},
                         confidence="observed", authority="human")  # fmt: skip
    ev = _claim_evs()
    r = _run(tmp_path, EXPL_NB, MISLABEL, n=1)
    ev[r.evidence_id] = r
    runs = notebook_runs(ev, tmp_path)
    evs = {e.evidence_id: e for e in (good, header, far, wrong, auto)}
    cells, checks = selector_answer_checks(evs, {EXPL_NB: view}, runs, CLAIMS)
    assert cells == {"esnli_xsmall_accu": (EXPL_NB, 1)}
    assert [c.content["valid"] for c in checks] == [True, False, False, False]  # auto ignored
    assert all(c.kind == "selector_conflict_lift" for c in checks)


# --- group answer: one human record, each claim checked on its own -----------------------

GROUP_CLAIMS = [_claim(f"esnli_{s}_accu", "accuracy", "e-SNLI", s) for s in
                ("xsmall", "small", "base")] + [_claim("mnli_xsmall_accu", "accuracy", "MNLI",
                                                       "xsmall")]  # fmt: skip
GROUP_NB = {"cells": [
    _md("## e-SNLI"),
    _code(ACC_SRC, "xsmall: 0.9203\nsmall: 0.9220\nbase: 0.9314\n"),
    _md("## MNLI"),
    _code(ACC_SRC.replace("esnli", "mnli"), "xsmall: 0.878\n"),
]}  # fmt: skip


def _group_store(tmp_path: Path) -> tuple[RunStore, dict[str, Any], str]:
    store = RunStore(tmp_path)
    for c in GROUP_CLAIMS:
        store.append_evidence(make_evidence(
            kind="paper_claim", source="paper:x", locator=c.location,
            content={**c.model_dump(mode="json", exclude={"location"})},
            confidence="observed", authority="paper"))  # fmt: skip
    store.append_evidence(_run(tmp_path, EVAL_NB, GROUP_NB, n=1))
    for c in GROUP_CLAIMS:
        name = f"ambiguous_selector_{c.claim_id}"
        store.append_event(UnknownOpened(unknown_id=unknown_id_for(name), name=name,
                                         claim_ids=(c.claim_id,), evidence_id="x"))  # fmt: skip
    view = code_view(json.dumps(GROUP_NB)) or ""
    line = next(i for i, ln in enumerate(view.splitlines(), 1)
                if "accuracy_score(dataset_esnli" in ln)  # fmt: skip
    return store, {EVAL_NB: view}, f"{EVAL_NB}:{line} prints the e-SNLI test accuracies"


def test_group_answer_resolves_valid_claims_and_lists_the_invalid_one(tmp_path: Path) -> None:
    store, views, note = _group_store(tmp_path)
    path, line = note.split()[0].split(":")
    ans = selector_answer_evidence("ambiguous_selector", [c.claim_id for c in GROUP_CLAIMS],
                                   path, int(line), note, "*_accu")  # fmt: skip
    store.append_evidence(ans)
    evidence = store.load_evidence()
    runs = notebook_runs(evidence, tmp_path)
    cells, checks = selector_answer_checks(evidence, views, runs, GROUP_CLAIMS)
    assert len(checks) == 4 and all(c.links == (ans.evidence_id,) for c in checks)
    valid = {c.content["claim_id"]: c.content["valid"] for c in checks}
    assert valid == {"esnli_xsmall_accu": True, "esnli_small_accu": True,
                     "esnli_base_accu": True, "mnli_xsmall_accu": False}  # fmt: skip
    resolved = resolve_conflict_unknowns(store, store.load_events(), evidence, checks)
    assert {r.unknown_id for r in resolved} == {
        unknown_id_for(f"ambiguous_selector_esnli_{s}_accu") for s in ("xsmall", "small", "base")
    }
    assert all(r.evidence_id == ans.evidence_id for r in resolved)  # one human record
    # the cited cell now decides the ambiguity: the selector there validates
    run = runs[EVAL_NB]
    claim = GROUP_CLAIMS[0]
    sel = next(n for n in run.selector_names if n.endswith("> xsmall") and "e-SNLI" in n)
    assert check_selector(sel, claim, GROUP_CLAIMS, run.outputs,
                          resolved_cell=cells[claim.claim_id][1]).ok  # fmt: skip
    mnli_sel = next(n for n in run.selector_names if "MNLI" in n)
    assert not check_selector(mnli_sel, GROUP_CLAIMS[3], GROUP_CLAIMS, run.outputs,
                              resolved_cell=cells["esnli_xsmall_accu"][1]).ok  # fmt: skip


def test_cli_group_answer(tmp_path: Path, monkeypatch: Any, capsys: Any) -> None:
    import reproducer.graph.nodes.orchestrator as orch
    from reproducer import cli

    store, views, note = _group_store(tmp_path)
    monkeypatch.setattr(orch, "notebook_entrypoints", lambda ev: [EVAL_NB])
    monkeypatch.setattr(orch, "repo_evidence", lambda ev: ("repo:x", None, {}))
    monkeypatch.setattr(orch, "_code_reader", lambda repo, d: views.get)
    assert cli.main(["answer", "--out", str(tmp_path), "--claims", "*_accu",
                     "ambiguous_selector", "--note", note]) == 0  # fmt: skip
    out = capsys.readouterr().out
    assert "3 resolved; 1 invalid (stay open): ['mnli_xsmall_accu']" in out
    humans = [e for e in store.load_evidence().values() if e.kind == "human_input"]
    assert len(humans) == 1 and len(humans[0].content["claim_ids"]) == 4
    still = {e.unknown_id for e in store.load_events() if isinstance(e, UnknownResolved)}
    assert unknown_id_for("ambiguous_selector_mnli_xsmall_accu") not in still
    assert (
        cli.main(
            [
                "answer",
                "--out",
                str(tmp_path),
                "--claims",
                "*_accu",
                "output_selector",
                "--note",
                note,
            ]
        )
        == 1
    )  # not a cell-answer kind
