"""Per-claim failure isolation (graph/nodes/pipeline.py claim_worker): an unexpected exception
in one claim worker is recorded as claim_crashed, the GPU turn is released normally and the
sibling claims complete; the ledger shows the crashed claim open with internal_error."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from test_pipeline import CLAIMS5, FIVE, PipelineFakes, _install, _ok_fakes, run_pipeline
from test_setup_graph import make_setup_fixture

import reproducer.graph.nodes.pipeline as pl
from reproducer.graph.nodes.execute import ClaimRun, release_gpu, reserve_gpu
from reproducer.providers.store import RunStore


class CrashingFakes(PipelineFakes):
    """k2 dies of an unexpected exception: before any run (phase plan) or after reserving GPU
    hours for its full run (phase run)."""

    def __init__(self, phase: str) -> None:
        super().__init__()
        self.phase = phase

    def _run(self, store: RunStore, deps: dict[str, Any], cid: str) -> list[ClaimRun]:
        if cid != "k2":
            return super()._run(store, deps, cid)
        if self.phase == "run":
            held = reserve_gpu(store, claim_id=cid, digest="d" * 64, estimate_h=0.5,
                               prior_h=0.0, env=deps["env"], source="repo:x@0",
                               links=("p" * 64,))  # fmt: skip
            try:
                raise KeyError("metric_source")  # e.g. a bug while reading the run's output
            finally:
                release_gpu(store, held, "crashed")
        raise KeyError("metric_source")


@pytest.mark.parametrize(("phase", "reason"), [("plan", "not_planned: internal_error"),
                                                ("run", "run_failed: internal_error")])  # fmt: skip
def test_one_claim_crashes_siblings_complete_and_turn_is_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str, reason: str
) -> None:
    out, spec = make_setup_fixture(tmp_path)
    data = json.loads(spec.read_text())
    data["claims"] = CLAIMS5
    spec.write_text(json.dumps(data))
    pf = CrashingFakes(phase)
    _install(monkeypatch, pf)
    turns = pl.GpuTurns()
    monkeypatch.setattr(pl, "GpuTurns", lambda: turns)  # run_pipeline makes a fresh one
    final, nodes = run_pipeline(out, spec, _ok_fakes())

    # siblings complete, in plan order, after the crash (k2 holds the GPU second)
    assert pf.gpu_order == FIVE and nodes.count("claim_worker") == 5
    by = {w.claim_id: w for w in final["worker_results"]}
    assert by["k2"].status == "error" and (by["k2"].error or "").startswith(
        "internal_error: KeyError"
    )
    assert {c: by[c].status for c in FIVE if c != "k2"} == dict.fromkeys(
        ["k1", "k3", "k4", "k5"], "ran")  # fmt: skip
    # the GPU turn was released cleanly: nothing broken, the fan-out record dropped
    assert turns._turns == {}
    with turns.hold(FIVE, "k1"):  # usable again
        pass

    store = RunStore(out)
    [crash] = [ev for ev in store.load_evidence().values() if ev.kind == "claim_crashed"]
    c = crash.content
    assert (c["claim_id"], c["phase"], c["exception_type"]) == ("k2", phase, "KeyError")
    assert c["message"] == "'metric_source'"
    assert c["traceback_tail"][-1] == "KeyError: 'metric_source'"
    assert any("_run" in line for line in c["traceback_tail"])

    evals = final["evaluations"]
    assert (evals["k2"].status, evals["k2"].status_reason) == ("open", reason)
    assert {evals[k].status for k in FIVE if k != "k2"} == {"verified"}
    if phase == "run":  # the crashed run's reservation was handed back
        kinds = [ev.kind for ev in store.load_evidence().values()]
        assert kinds.count("gpu_reserved") == kinds.count("gpu_released") == 1


def test_a_later_successful_run_clears_the_crash_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, spec = make_setup_fixture(tmp_path)
    data = json.loads(spec.read_text())
    data["claims"] = CLAIMS5[:2]
    spec.write_text(json.dumps(data))
    _install(monkeypatch, CrashingFakes("plan"))
    first, _ = run_pipeline(out, spec, _ok_fakes())
    assert first["evaluations"]["k2"].status_reason == "not_planned: internal_error"
    _install(monkeypatch, PipelineFakes())  # the bug is fixed: the next invocation runs it
    second, _ = run_pipeline(out, spec, _ok_fakes())
    assert second["evaluations"]["k2"].status == "verified"


def test_keyboard_interrupt_still_ends_the_fan_out(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "out")

    def interrupted(*a: Any, **k: Any) -> list[ClaimRun]:
        raise KeyboardInterrupt

    deps = {"store": store, "runner": None, "plan_env": None, "image_exists": None,
            "build_image": None, "unload": None, "gpu_turns": pl.GpuTurns(),
            "gpu_lock": threading.Semaphore(1), "run_claims": interrupted}  # fmt: skip
    with pytest.raises(KeyboardInterrupt):
        pl.claim_worker({"worker_claim_id": "a", "out_dir": str(tmp_path / "out")}, deps)
    assert not [ev for ev in store.load_evidence().values() if ev.kind == "claim_crashed"]
