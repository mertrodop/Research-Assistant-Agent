"""Section-context selector names, partial notebook runs (partial_run / notebook_incomplete)
and the rulebook routing of a failed pre-plan run (heyen2024: exit 138 / 4 h timeout)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_notebook_prerun import _deps, _store
from test_output_selector import BY_ID, CLAIMS, NB, SOURCE, _todo

from reproducer.domain.approval import approval_decision_evidence
from reproducer.domain.contracts import ClaimMap, OutputSelector
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.output_selector import (
    check_selector,
    printed_outputs,
    prompt_lines,
    read_selector,
    run_outputs,
    selector_pattern,
)
from reproducer.domain.smoke_plan import SmokePlan, Timing
from reproducer.domain.traceback_parse import parse_last_traceback
from reproducer.graph.nodes import notebook_prerun as nbp
from reproducer.graph.nodes.orchestrator import open_selector_unknowns, plan_selector_claim
from reproducer.graph.nodes.shared_execute import record_reused_run
from reproducer.graph.nodes.shared_runs import NOTEBOOK_METRICS, notebook_runs, selector_evidence
from reproducer.graph.nodes.smoke import SmokeResult
from reproducer.providers.store import RunStore
from reproducer.rules.classify import ClassifyContext
from reproducer.rules.known_fixes import FixState


def _cell(stdout: str = "", *, stderr: str = "", ran: bool = True) -> dict[str, Any]:
    outs = []
    if stderr:
        outs.append({"output_type": "stream", "name": "stderr", "text": stderr})
    if stdout:
        outs.append({"output_type": "stream", "name": "stdout", "text": stdout})
    return {"cell_type": "code", "source": "x", "outputs": outs,
            "execution_count": 1 if ran else None}  # fmt: skip


SECTIONED = {"cells": [
    _cell("=== Results ===\nMNLI\nxsmall accuracy: 0.878\nsmall accuracy: 0.877\n"
          "e-SNLI\nxsmall accuracy: 0.920\nsmall accuracy: 0.922\n"),
    _cell("xsmall accuracy: 0.5\n"),  # no header in this cell: headers never cross cells
    _cell("small accuracy: 0.31\n", stderr="MNLI warning: offline\n"),  # stderr: no header
]}  # fmt: skip


def test_printed_labels_carry_the_section_context_of_their_cell() -> None:
    assert set(printed_outputs(SECTIONED)) == {
        "Results > MNLI > xsmall accuracy", "Results > MNLI > small accuracy",
        "e-SNLI > xsmall accuracy", "e-SNLI > small accuracy",  # a header after values
        "xsmall accuracy", "small accuracy",
    }  # fmt: skip
    text = "irrelevant flattened text\n"
    out = run_outputs(text, executed=SECTIONED)
    assert out.selectors()["output:e-SNLI > xsmall accuracy"] == 0.920
    # read the same way it was checked; the plan's pattern is the printed line's own label
    assert read_selector("output:e-SNLI > xsmall accuracy", text, SECTIONED) == 0.920
    pat = selector_pattern("output:e-SNLI > xsmall accuracy")
    assert re.search(pat, "xsmall accuracy: 0.920").group(1) == "0.920"  # type: ignore[union-attr]


def test_term_check_stays_strict_on_the_full_name_and_the_prompt_stays_blind() -> None:
    out = run_outputs("", executed=SECTIONED)
    mnli, esnli = BY_ID["mnli_xsmall_accu"], BY_ID["esnli_xsmall_accu"]
    assert check_selector("output:Results > MNLI > xsmall accuracy", mnli, CLAIMS, out).ok
    assert check_selector("output:e-SNLI > xsmall accuracy", esnli, CLAIMS, out).ok
    no_ds = check_selector("output:xsmall accuracy", mnli, CLAIMS, out)
    assert not no_ds.ok and "does not name the dataset" in no_ds.reason
    other_model = check_selector("output:Results > MNLI > small accuracy", mnli, CLAIMS, out)
    assert not other_model.ok
    no_metric = run_outputs("", executed={"cells": [_cell("MNLI\nxsmall: 0.878\n")]})
    got = check_selector("output:MNLI > xsmall", mnli, CLAIMS, no_metric)
    assert not got.ok and "metric" in got.reason
    prompt = "\n".join(prompt_lines(NB, out.selector_names()))
    assert "e-SNLI > xsmall accuracy" in prompt
    for v in ("0.878", "0.877", "0.92", "0.922", "0.5", "0.31"):
        assert v not in prompt


# --- a whole-notebook run that did not finish -------------------------------------------

PARTIAL = {"cells": [
    _cell("e-SNLI\nxsmall accuracy: 0.9203\nsmall accuracy: 0.9220\n"),
    _cell(ran=False),  # the MNLI cell never ran: the kernel died before it
]}  # fmt: skip


def _partial_run(root: Path, *, exit_code: int = 138, timed_out: bool = False) -> Evidence:
    d = root / "runs" / "smoke-full"
    (d / "out").mkdir(parents=True)
    (d / "run.log").write_text("Ending Cell 1---\n")
    (d / NOTEBOOK_METRICS).write_text("e-SNLI\nxsmall accuracy: 0.9203\nsmall accuracy: 0.9220\n")
    (d / "out" / "executed.ipynb").write_text(json.dumps(PARTIAL))
    return make_evidence(kind="notebook_run", source=SOURCE, locator="notebook_run:smoke-full",
                         content={"passed": False, "exit_code": exit_code,
                                  "timed_out": timed_out, "log_ref": "runs/smoke-full/run.log",
                                  "duration_s": 4903.0, "full_run": True,
                                  "command": f"papermill {NB}", "notebook": {"path": NB},
                                  "config_digest": "d1"},
                         confidence="observed", authority="execution")  # fmt: skip


def test_a_failed_run_offers_its_outputs_marked_partial_and_the_rest_is_incomplete(
    tmp_path: Path,
) -> None:
    ev = _partial_run(tmp_path)
    run = notebook_runs({ev.evidence_id: ev}, tmp_path)[NB]
    assert run.full_run and run.partial and not run.whole
    sel = OutputSelector(notebook=NB, selector="output:e-SNLI > xsmall accuracy",
                         conversion="identity")  # fmt: skip
    ok = selector_evidence(sel, BY_ID["esnli_xsmall_accu"], CLAIMS, run, source=SOURCE,
                           links=("m",))  # fmt: skip
    assert ok.content["ok"] and ok.content["partial_run"] and ok.content["value"] == 0.9203
    # an MNLI claim: no output of the run names it by terms -> notebook_incomplete
    bad = selector_evidence(sel, BY_ID["mnli_xsmall_accu"], CLAIMS, run, source=SOURCE,
                            links=("m",))  # fmt: skip
    assert not bad.content["ok"] and bad.content["notebook_incomplete"]
    assert bad.content["reason"].startswith("notebook_incomplete: run smoke-full exit 138")
    store = RunStore(tmp_path / "s")
    assert open_selector_unknowns(store, (), [bad]) == ()  # a missing run, not an Unknown
    # the plan node: unplanned with reason notebook_incomplete
    cm = ClaimMap.model_construct(claim_id="mnli_xsmall_accu", claim_args=(),
                                  setup_mappings=(), metric=None, output_selector=sel)  # fmt: skip
    dummy = make_evidence(kind="paper_claim", source="paper:x", locator="t", content={},
                          confidence="observed", authority="paper")  # fmt: skip
    _, plan, why = plan_selector_claim(
        cm, BY_ID["mnli_xsmall_accu"], dummy, dummy, {}, SimpleNamespace(source=SOURCE),
        {"notebook_runs": {NB: run}}, CLAIMS, (), None, (),
    )  # fmt: skip
    assert plan is None and why.startswith("not_planned: notebook_incomplete")


def test_a_value_from_a_partial_run_is_marked_and_never_completes_the_claim(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path)
    ev = _partial_run(tmp_path)
    store.append_evidence(ev)
    run = notebook_runs(store.load_evidence(), tmp_path)[NB]
    (r,) = record_reused_run(tmp_path, store, run,
                             [_todo("esnli_xsmall_accu", "output:e-SNLI > xsmall accuracy")],
                             digest="d1", command="papermill", image="img", source=SOURCE,
                             faithful=lambda p, n: (False, ()))  # fmt: skip
    res = next(e for e in store.load_evidence().values() if e.kind == "run_result")
    assert res.content["partial_run"] is True and res.content["exit_code"] == 138
    assert res.content["metrics"] == {"raw:output:e-SNLI > xsmall accuracy": 0.9203}
    assert r.report is not None and r.report.reading.note.startswith("partial_run")


# --- rulebook routing of a failed pre-plan run ------------------------------------------

DEAD_KERNEL = """Executing Cell 29--------------------------------------
Kernel died while waiting for execute reply.
Traceback (most recent call last):
  File "/opt/conda/lib/python3.10/site-packages/papermill/cli.py", line 235, in papermill
    execute_notebook(
  File "/opt/conda/lib/python3.10/site-packages/nbclient/client.py", line 1009, in run_cell
    raise DeadKernelError("Kernel died") from None
nbclient.exceptions.DeadKernelError: Kernel died
"""
CELL_ERROR = """Traceback (most recent call last):
  File "/work/utils.py", line 3, in make_set
    raise ValueError("bad split")
ValueError: bad split
"""
MISSING = """Traceback (most recent call last):
  File "/work/model.py", line 2, in <module>
    import sentencepiece
ImportError: DebertaV2Tokenizer requires the SentencePiece library but it was not found.
"""


def _res(tmp_path: Path, *, exit_code: int | None, timed_out: bool = False, signal: str,
         log: str = "", oom: bool = False) -> SmokeResult:  # fmt: skip
    d = tmp_path / "r"
    d.mkdir(exist_ok=True)
    tb = None if timed_out else parse_last_traceback(log, exit_code)
    plan = SmokePlan(argv=("papermill", NB), command=f"papermill {NB}")
    return SmokeResult(passed=False, signal=signal, stage="run", plan=plan, duration_s=14400.0,  # type: ignore[arg-type]
                       timing=Timing(sec_per_epoch=None, method="none", confidence="none"),
                       progress_seen=True, traceback=tb, exit_code=exit_code,
                       timed_out=timed_out, oom_killed=oom, log_path=d / "run.log", run_dir=d,
                       stage_logs={}, notebook={"path": NB, "cells_ended": 47})  # fmt: skip


SETUP = SimpleNamespace(ctx=ClassifyContext(repo_files=frozenset({"utils.py", "model.py"})),
                        known_fixes0=0)  # fmt: skip


@pytest.mark.parametrize(
    ("kw", "route", "cls", "pattern"),
    [
        ({"exit_code": 137, "timed_out": True, "signal": "passed_progress"},
         "budget", "timeout", "timeout"),
        ({"exit_code": 138, "signal": "oom", "log": DEAD_KERNEL, "oom": True},
         "stop", "unfixable", "oom"),  # heyen Colab_Model_Evaluation: OOM-killed kernel
        ({"exit_code": 138, "signal": "traceback", "log": DEAD_KERNEL},
         "stop", "unfixable", "kernel_died"),  # papermill's frames: never the critic
        ({"exit_code": 1, "signal": "traceback", "log": MISSING},
         "known_fix", "known", "missing_module"),
        ({"exit_code": 1, "signal": "traceback", "log": CELL_ERROR},
         "critic", "critic", None),
    ],
)  # fmt: skip
def test_a_failed_prerun_is_routed_by_the_execute_rulebook(
    tmp_path: Path, kw: dict[str, Any], route: str, cls: str, pattern: str | None
) -> None:
    f = nbp.classify_prerun(_res(tmp_path, **kw), SETUP, FixState(), "img")  # type: ignore[arg-type]
    assert f is not None and (f.route, f.cls, f.pattern) == (route, cls, pattern)
    assert (f.action is not None) == (route == "known_fix")
    capped = nbp.classify_prerun(_res(tmp_path, **kw), SETUP, FixState(), "img",  # type: ignore[arg-type]
                                 known_fixes_used=5)  # the known-fix cap  # fmt: skip
    assert capped is not None and capped.route != "known_fix"


def test_a_timed_out_prerun_runs_again_only_with_a_larger_budget_and_a_new_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, runs = _store(tmp_path, monkeypatch)

    def timed_out(i: Any, *, runner: Any) -> SmokeResult:
        runs.append(i)
        d = tmp_path / "runs" / f"smoke-full-{len(runs)}"
        (d / "out").mkdir(parents=True)
        (d / "run.log").write_text("Ending Cell 1---\n[reproducer] killed after 14400s timeout\n")
        (d / NOTEBOOK_METRICS).write_text("")
        (d / "out" / "executed.ipynb").write_text(json.dumps({"cells": [_cell(ran=False)]}))
        plan = SmokePlan(argv=("papermill", NB), command=f"papermill {NB}")
        return SmokeResult(passed=False, signal="passed_progress", stage="run", plan=plan,
                           duration_s=i.timeout_s, timing=Timing(sec_per_epoch=None,
                                                                 method="none",
                                                                 confidence="none"),
                           progress_seen=True, traceback=None, exit_code=137, timed_out=True,
                           oom_killed=False, log_path=d / "run.log", run_dir=d, stage_logs={},
                           notebook={"path": NB, "cells_ended": 1})  # fmt: skip

    monkeypatch.setattr(nbp, "run_smoke", timed_out)
    env = {"REPRODUCER_APPROVER": "cli", "REPRODUCER_PAPER_GPU_HOURS": "30"}
    first = nbp.prerun_notebooks(tmp_path, store, _deps(env))
    req1 = first.items[0].request
    assert req1 is not None
    store.append_evidence(approval_decision_evidence(req1, "approved", "ok"))
    ran = nbp.prerun_notebooks(tmp_path, store, _deps(env))
    (item,) = ran.items
    assert item.status == "ran" and "timeout -> budget" in item.reason
    assert item.run is not None and item.run.content["failure"]["route"] == "budget"
    # same budget: never again
    again = nbp.prerun_notebooks(tmp_path, store, _deps(env))
    assert [i.status for i in again.items] == ["already_ran"] and len(runs) == 1
    # a larger per-run cap: a NEW request (the old approval covers 4 h only), nothing runs yet
    bigger = nbp.prerun_notebooks(tmp_path, store,
                                  _deps({**env, "REPRODUCER_RUN_GPU_HOURS": "10"}))  # fmt: skip
    (b,) = bigger.items
    assert b.status == "awaiting_approval" and len(runs) == 1
    assert b.request is not None and b.request.evidence_id != req1.evidence_id
    assert b.request.content["detail"]["budget_rerun_of"] == item.run.evidence_id
    assert b.request.content["cost"] == {"gpu_h": 10.0}
