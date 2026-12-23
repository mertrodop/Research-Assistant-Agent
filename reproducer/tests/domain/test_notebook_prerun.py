"""D65 (a): a notebook whose stored runs match no claim by terms runs whole once before plan
(approval gate, GPU reservation, network none in the container), is stored as notebook_run,
is never run twice for the same config, and execute reuses it (notebook_run_reused_as_run)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_output_selector import CLAIMS, NB, SOURCE, TEXT, _todo

from reproducer.domain.approval import approval_decision_evidence
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.smoke_plan import SmokePlan, Timing
from reproducer.graph.nodes import notebook_prerun as nbp
from reproducer.graph.nodes.execute import spent_gpu_hours
from reproducer.graph.nodes.shared_execute import record_reused_run
from reproducer.graph.nodes.shared_runs import NOTEBOOK_METRICS, notebook_runs
from reproducer.graph.nodes.smoke import NotebookExec, SmokeInputs, SmokeResult
from reproducer.providers.store import RunStore
from reproducer.rules.classify import ClassifyContext
from reproducer.rules.known_fixes import FixState

TABLES = "plots_tables_results.ipynb"  # a notebook C does not name: never run before plan


def _store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[RunStore, list[Any]]:
    store = RunStore(tmp_path)
    store.append_evidence(make_evidence(kind="repo_file", source=SOURCE, locator="inventory",
                                        content={}, confidence="observed",
                                        authority="repo"))  # fmt: skip
    store.append_evidence(make_evidence(kind="workflow", source=SOURCE, locator="subtask:C",
                                        content={"train_scripts": [], "eval_scripts": [NB]},
                                        confidence="derived", authority="llm",
                                        links=["x"]))  # fmt: skip
    entry = make_evidence(kind="entrypoints", source=SOURCE, locator="subtask:B",
                          content={"entrypoints": []}, confidence="derived", authority="llm",
                          links=["x"])  # fmt: skip
    store.append_evidence(entry)
    monkeypatch.setattr(nbp, "notebook_entrypoints", lambda ev: [NB, TABLES])
    monkeypatch.setattr(nbp, "paper_claims", lambda ev: {c.claim_id: (c, None) for c in CLAIMS})
    setups: list[str] = []

    def prepare(out: Path, st: Any, path: str) -> Any:
        setups.append(path)
        return SimpleNamespace(source=SOURCE, entry_evidence=entry, fix_state0=FixState(),
                               critic_state0=SimpleNamespace(stack=()), known_fixes0=0,
                               ctx=ClassifyContext(repo_files=frozenset()))  # fmt: skip

    monkeypatch.setattr(nbp, "prepare_smoke", prepare)
    inp = SmokeInputs(image="img:1", clone_dir=tmp_path / "repo", example="", arguments=(),
                      third_party=(), local_modules=(), run_root=tmp_path / "runs",
                      notebook=NotebookExec(path=NB))  # fmt: skip
    monkeypatch.setattr(nbp, "make_build", lambda *a, **k: lambda state: inp)
    runs: list[Any] = []

    def fake_run(i: SmokeInputs, *, runner: Any) -> SmokeResult:
        runs.append(i)
        d = tmp_path / "runs" / f"smoke-full-{len(runs)}"
        (d / "out").mkdir(parents=True)
        (d / "run.log").write_text("Ending Cell 1---\n")
        (d / NOTEBOOK_METRICS).write_text(TEXT)  # the whole run reached the metric cells
        cells = [{"cell_type": "code", "source": "x", "outputs": [], "execution_count": 1}]
        (d / "out" / "executed.ipynb").write_text(json.dumps({"cells": cells}))
        plan = SmokePlan(argv=("papermill", NB), command=f"papermill {NB}")
        return SmokeResult(passed=True, signal="passed_exit0", stage="run", plan=plan,
                           duration_s=5400.0, timing=Timing(sec_per_epoch=None, method="none",
                                                            confidence="none"),
                           progress_seen=True, traceback=None, exit_code=0, timed_out=False,
                           oom_killed=False, log_path=d / "run.log", run_dir=d,
                           stage_logs={}, notebook={"path": NB})  # fmt: skip

    monkeypatch.setattr(nbp, "run_smoke", fake_run)
    return store, runs


def _deps(env: dict[str, str]) -> dict[str, Any]:
    return {"env": env, "plan_env": None, "image_exists": None, "build_image": None,
            "runner": object(), "unload": lambda: None}  # fmt: skip


def _partial_smoke(store: RunStore, root: Path) -> Evidence:
    """The time-boxed smoke: it never reached a metric cell (only 'check 3')."""
    d = root / "runs" / "smoke-1"
    (d / "out").mkdir(parents=True)
    (d / "run.log").write_text("")
    (d / NOTEBOOK_METRICS).write_text("check 3\n")
    (d / "out" / "executed.ipynb").write_text(json.dumps({"cells": []}))
    ev = make_evidence(kind="smoke_result", source=SOURCE, locator="smoke:smoke-1",
                       content={"passed": True, "exit_code": 137, "timed_out": True,
                                "log_ref": "runs/smoke-1/run.log", "command": f"papermill {NB}",
                                "notebook": {"path": NB}},
                       confidence="observed", authority="execution")  # fmt: skip
    store.append_evidence(ev)
    return ev


def test_no_matching_run_files_one_gated_request_per_c_notebook_and_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, runs = _store(tmp_path, monkeypatch)
    _partial_smoke(store, tmp_path)
    rep = nbp.prerun_notebooks(tmp_path, store, _deps({"REPRODUCER_APPROVER": "cli"}))
    assert set(rep.claims_without_selector) == {c.claim_id for c in CLAIMS}
    (item,) = rep.items  # only the notebook subtask C names, never the tables notebook
    assert item.notebook == NB and item.status == "awaiting_approval" and rep.pending
    assert item.estimate_h == 4.0 and "papermill" in item.command  # per-run cap (no timing)
    req = item.request
    assert req is not None and req.kind == "approval_request"
    assert req.content["action"] == "full_run" and req.content["subject"] == f"notebook:{NB}"
    assert req.content["cost"] == {"gpu_h": 4.0} and "network none" in req.content["detail"]["mode"]
    assert runs == []  # nothing ran before a human approved


def test_unattended_the_run_is_rejected_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, runs = _store(tmp_path, monkeypatch)
    rep = nbp.prerun_notebooks(tmp_path, store, _deps({}))
    assert [i.status for i in rep.items] == ["rejected"] and not rep.pending and runs == []
    kinds = [e.kind for e in store.load_evidence().values()]
    assert "approval_auto_rejected" in kinds and "notebook_run" not in kinds


def test_approved_run_is_stored_reserved_counted_and_never_run_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, runs = _store(tmp_path, monkeypatch)
    deps = _deps({"REPRODUCER_APPROVER": "cli"})
    first = nbp.prerun_notebooks(tmp_path, store, deps)
    req = first.items[0].request
    assert req is not None
    store.append_evidence(approval_decision_evidence(req, "approved", "ok"))
    rep = nbp.prerun_notebooks(tmp_path, store, deps)
    (item,) = rep.items
    assert item.status == "ran" and len(runs) == 1
    assert runs[0].full_run and runs[0].timeout_s == pytest.approx(4.0 * 3600)  # no time box
    ev = store.load_evidence()
    (run,) = [e for e in ev.values() if e.kind == "notebook_run"]
    assert run.confidence == "observed" and run.authority == "execution"
    assert run.content["full_run"] and run.content["config_digest"] == item.digest
    assert run.content["gpu_hours"] == pytest.approx(1.5)
    (rel,) = [e for e in ev.values() if e.kind == "gpu_released"]
    assert rel.content["used_h"] == pytest.approx(1.5)  # the reservation saw the run
    assert spent_gpu_hours(ev.values()) == pytest.approx(1.5)
    # the selector prompt and check now read that run (it wins over the partial smoke)
    nb_run = notebook_runs(ev, tmp_path)[NB]
    assert nb_run.full_run and "file:results.json#esnli.xsmall.accuracy" in nb_run.selector_names
    # some claims still have no selector (TEXT lacks them): asked again, it never reruns
    again = nbp.prerun_notebooks(tmp_path, store, deps)
    assert [i.status for i in again.items] == ["already_ran"] and len(runs) == 1
    # execute reuses it: one notebook_run_reused_as_run, results on the same run_id, GPU once
    todo = [_todo("esnli_xsmall_accu", "file:results.json#esnli.xsmall.accuracy")]
    got = record_reused_run(tmp_path, store, nb_run, todo, digest=item.digest,
                            command=item.command, image="img:1", source=SOURCE,
                            faithful=lambda p, n: (True, ()))  # fmt: skip
    ev = store.load_evidence()
    (reuse,) = [e for e in ev.values() if e.kind == "notebook_run_reused_as_run"]
    assert reuse.content["notebook_run_evidence_id"] == run.evidence_id
    (res,) = [e for e in ev.values() if e.kind == "run_result"]
    assert res.content["run_id"] == run.content["run_id"] and res.content["shared_run"]
    assert res.content["metrics"]["accuracy"] == 0.9203 and got[0].status == "ran"
    assert spent_gpu_hours(ev.values()) == pytest.approx(1.5)  # counted once per run_id
    assert len(runs) == 1


def test_every_claim_matching_a_stored_run_runs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, runs = _store(tmp_path, monkeypatch)
    monkeypatch.setattr(nbp, "paper_claims", lambda ev: {CLAIMS[0].claim_id: (CLAIMS[0], None)})
    smoke = _partial_smoke(store, tmp_path)
    (tmp_path / "runs" / "smoke-1" / NOTEBOOK_METRICS).write_text(TEXT)
    assert smoke.kind == "smoke_result"
    rep = nbp.prerun_notebooks(tmp_path, store, _deps({"REPRODUCER_APPROVER": "cli"}))
    assert rep.items == () and rep.claims_without_selector == () and runs == []
