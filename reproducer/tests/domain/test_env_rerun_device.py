"""D71: rerun after an environmental stop (oom / kernel_died) only with a human approval
whose note states the changed condition; breaker max 3. D73: device accounting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_notebook_prerun import _deps, _store
from test_output_selector import NB, SOURCE
from test_partial_runs import DEAD_KERNEL

from reproducer.domain.approval import approval_decision_evidence
from reproducer.domain.device import (
    device_correction_evidence,
    device_fields,
    device_totals,
    gpu_idle,
)
from reproducer.domain.eval_report import efficiency
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.smoke_plan import SmokePlan, Timing
from reproducer.domain.traceback_parse import parse_last_traceback
from reproducer.graph.nodes import notebook_prerun as nbp
from reproducer.graph.nodes.execute import IdleRelease, spent_gpu_hours
from reproducer.graph.nodes.shared_runs import NOTEBOOK_METRICS
from reproducer.graph.nodes.smoke import SmokeResult
from reproducer.providers.docker_runner import GpuUsage
from reproducer.providers.store import RunStore

ENV = {"REPRODUCER_APPROVER": "cli", "REPRODUCER_PAPER_GPU_HOURS": "30"}
CONDITION = "host memory raised from 16 GB to 32 GB (swap off), same config"


def _oom_smoke(tmp_path: Path, runs: list[Any], *, usage: dict[str, Any] | None = None) -> Any:
    def fake(i: Any, *, runner: Any) -> SmokeResult:
        runs.append(i)
        d = tmp_path / "runs" / f"smoke-full-{len(runs)}"
        (d / "out").mkdir(parents=True)
        (d / "run.log").write_text(DEAD_KERNEL)
        (d / NOTEBOOK_METRICS).write_text("")
        (d / "out" / "executed.ipynb").write_text(json.dumps({"cells": []}))
        if i.on_gpu_idle is not None and usage and usage.get("idle"):
            i.on_gpu_idle(usage)
        plan = SmokePlan(argv=("papermill", NB), command=f"papermill {NB}")
        return SmokeResult(passed=False, signal="oom", stage="run", plan=plan,
                           duration_s=4903.0,
                           timing=Timing(sec_per_epoch=None, method="none", confidence="none"),
                           progress_seen=True, traceback=parse_last_traceback(DEAD_KERNEL, 138),
                           exit_code=138, timed_out=False, oom_killed=True,
                           log_path=d / "run.log", run_dir=d, stage_logs={},
                           notebook={"path": NB, "cells_ended": 28},
                           gpu_usage=usage)  # fmt: skip

    return fake


def _first_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, usage: dict[str, Any] | None = None
) -> tuple[RunStore, list[Any], Evidence]:
    store, _ = _store(tmp_path, monkeypatch)
    runs: list[Any] = []
    monkeypatch.setattr(nbp, "run_smoke", _oom_smoke(tmp_path, runs, usage=usage))
    first = nbp.prerun_notebooks(tmp_path, store, _deps(ENV))
    req = first.items[0].request
    assert req is not None
    store.append_evidence(approval_decision_evidence(req, "approved", "ok"))
    (item,) = nbp.prerun_notebooks(tmp_path, store, _deps(ENV)).items
    assert item.status == "ran" and item.run is not None
    f = item.run.content["failure"]
    assert (f["route"], f["pattern"]) == ("stop", "oom")
    return store, runs, item.run


def test_env_stop_reruns_only_with_a_human_note_stating_the_changed_condition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, runs, run1 = _first_stop(tmp_path, monkeypatch)
    assert nbp.env_stop_cause(run1) == "oom"
    (w,) = nbp.prerun_notebooks(tmp_path, store, _deps(ENV)).items
    assert w.status == "awaiting_approval" and len(runs) == 1
    req = w.request
    assert req is not None and req.content["detail"]["environmental_rerun_of"] == run1.evidence_id
    assert req.content["detail"]["cause"] == "oom"
    # an automated approval never allows it
    store.append_evidence(approval_decision_evidence(req, "approved", CONDITION,
                                                     source="handler:auto"))  # fmt: skip
    (a,) = nbp.prerun_notebooks(tmp_path, store, _deps(ENV)).items
    assert a.status == "awaiting_approval" and len(runs) == 1
    store.append_evidence(approval_decision_evidence(req, "approved", CONDITION))
    (r,) = nbp.prerun_notebooks(tmp_path, store, _deps(ENV)).items
    assert r.status == "ran" and len(runs) == 2 and r.run is not None
    assert r.run.content["rerun"] == {"of": run1.evidence_id, "cause": "oom",
                                      "condition": CONDITION, "attempt": 2}  # fmt: skip
    assert run1.content["failure"]["pattern"] == "oom"  # the cause stays recorded
    # the next stop needs its own new approval (a new request)
    (n,) = nbp.prerun_notebooks(tmp_path, store, _deps(ENV)).items
    assert n.status == "awaiting_approval" and n.request is not None
    assert n.request.evidence_id != req.evidence_id
    store.append_evidence(approval_decision_evidence(n.request, "approved", CONDITION + " x2"))
    (r3,) = nbp.prerun_notebooks(tmp_path, store, _deps(ENV)).items
    assert r3.status == "ran" and len(runs) == 3
    (stop,) = nbp.prerun_notebooks(tmp_path, store, _deps(ENV)).items  # breaker: max 3
    assert stop.status == "skipped" and "breaker" in stop.reason and len(runs) == 3


def test_an_approval_note_without_a_condition_does_not_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, runs, _ = _first_stop(tmp_path, monkeypatch)
    (w,) = nbp.prerun_notebooks(tmp_path, store, _deps(ENV)).items
    assert w.request is not None
    store.append_evidence(approval_decision_evidence(w.request, "approved", "ok"))
    (r,) = nbp.prerun_notebooks(tmp_path, store, _deps(ENV)).items
    assert r.status == "rejected" and "changed condition" in r.reason and len(runs) == 1


def test_unattended_never_reruns_an_env_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, runs, _ = _first_stop(tmp_path, monkeypatch)
    (r,) = nbp.prerun_notebooks(tmp_path, store, _deps({"REPRODUCER_PAPER_GPU_HOURS": "30"})).items
    assert r.status in ("rejected", "awaiting_approval") and len(runs) == 1


def test_env_stop_cause_of_runs_stored_before_the_route() -> None:
    def ev(**c: Any) -> Evidence:
        return make_evidence(kind="notebook_run", source=SOURCE, locator="notebook_run:x",
                             content=c, confidence="observed", authority="execution")  # fmt: skip

    assert nbp.env_stop_cause(ev(exit_code=138, signal="oom")) == "oom"
    assert nbp.env_stop_cause(ev(exit_code=138, signal="traceback",
                                 traceback={"exc_type": "nbclient.DeadKernelError"})) == (
        "kernel_died")  # fmt: skip
    assert nbp.env_stop_cause(ev(exit_code=137, timed_out=True, signal="oom")) is None
    assert nbp.env_stop_cause(ev(exit_code=1, failure={"route": "critic", "pattern": None})) is None


# --- D73 ---------------------------------------------------------------------------------


def test_gpu_usage_idle_and_early_release_callback() -> None:
    clock = [0.0]
    utils = iter([0.0, 2.0, 1.0, 0.0])
    got: list[Any] = []
    u = GpuUsage(lambda: next(utils), sample_s=300, idle_release_s=900, on_idle=got.append,
                 mono=lambda: clock[0])  # fmt: skip
    for t in (0, 300, 600, 900):
        clock[0] = float(t)
        assert u() is False
    assert u.idle and u.samples == 4 and len(got) == 1 and got[0]["idle_released_at_s"] == 900
    busy = GpuUsage(iter([0.0, 85.0]).__next__, sample_s=0, mono=lambda: 0.0)
    busy()
    busy()
    assert not busy.idle
    failed = GpuUsage(lambda: None, sample_s=0, mono=lambda: 0.0)
    failed()
    assert not failed.idle and not gpu_idle(failed.info())


def test_device_fields_idle_gpu_is_cpu_time() -> None:
    idle = {"samples": 3, "failed": 0, "max_util": 0.0, "idle": True}
    assert device_fields(7200, idle) == {"device": "cpu", "gpu_hours": 0.0, "cpu_hours": 2.0,
                                         "gpu_usage": idle}  # fmt: skip
    busy = {**idle, "max_util": 90.0, "idle": False}
    assert device_fields(3600, busy)["gpu_hours"] == 1.0
    assert device_fields(3600, None) == {"device": "gpu", "gpu_hours": 1.0, "cpu_hours": 0.0}


def test_idle_run_records_cpu_hours_and_releases_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = {"samples": 40, "failed": 0, "max_util": 0.0, "idle": True,
             "idle_released_at_s": 900.0}  # fmt: skip
    store, _, run = _first_stop(tmp_path, monkeypatch, usage=usage)
    assert (run.content["device"], run.content["gpu_hours"], run.content["cpu_hours"]) == (
        "cpu",
        0.0,
        round(4903 / 3600, 4),
    )
    rel = [ev for ev in store.load_evidence().values() if ev.kind == "gpu_released"]
    assert [r.content["reason"] for r in rel] == ["gpu_idle"]  # released once, early
    assert spent_gpu_hours(store.load_evidence().values()) == 0.0


def test_idle_release_releases_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr("reproducer.graph.nodes.execute.release_gpu",
                        lambda store, held, reason: calls.append(reason))  # fmt: skip
    r = IdleRelease(None, None)  # type: ignore[arg-type]
    r({})
    r({})
    r.done("run_ended")
    assert calls == ["gpu_idle"]


def test_correction_relabels_without_rewriting(tmp_path: Path) -> None:
    run = make_evidence(kind="notebook_run", source=SOURCE, locator="notebook_run:a",
                        content={"run_id": "a", "gpu_hours": 4.0001, "duration_s": 14400.4},
                        confidence="observed", authority="execution")  # fmt: skip
    evs = {run.evidence_id: run}
    assert spent_gpu_hours(evs.values()) == 4.0001
    assert device_totals(evs.values()) == (4.0001, 0.0, "gpu")
    fix = device_correction_evidence(run, "repo never uses CUDA", source="human:cli")
    assert fix.authority == "rule" and fix.links == (run.evidence_id,)
    evs[fix.evidence_id] = fix
    assert run.content["gpu_hours"] == 4.0001  # the run record is unchanged
    assert spent_gpu_hours(evs.values()) == 0.0
    assert device_totals(evs.values()) == (0.0, 4.0001, "cpu")
    ef = efficiency(evs, [])
    assert (ef.device, ef.gpu_hours, ef.cpu_hours) == ("cpu", 0.0, 4.0001)
    with pytest.raises(ValueError):
        device_correction_evidence(fix, "x", source="human:cli")
