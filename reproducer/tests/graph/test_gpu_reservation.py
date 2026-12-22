"""GPU-hour reservations (domain/gpu_budget.py, graph/nodes/execute.py reserve_gpu /
release_gpu): parallel claims cannot exceed the paper cap together; the unused part of a
reservation is released when its run ends; a refused run leaves its claim open with
not_planned: budget_exhausted."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

import reproducer.graph.nodes.execute as ex
from reproducer.domain.contracts import ExperimentResult, ReproSpec
from reproducer.domain.gpu_budget import check_reservation, open_reservations
from reproducer.domain.ledger import Tolerance, ToleranceConfig, compute_ledger, make_run_evidence
from reproducer.domain.unknowns import spec_to_evidence
from reproducer.providers.store import RunStore

SRC = "repo:x@0"
ENV = {"REPRODUCER_PAPER_GPU_HOURS": "1", "REPRODUCER_RUN_GPU_HOURS": "4"}
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "repro_spec_example.json"


@pytest.fixture(autouse=True)
def no_live_reservations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ex, "_LIVE_RESERVATIONS", set())


def _reserve(store: RunStore, cid: str, estimate: float, prior: float = 0.0):  # type: ignore[no-untyped-def]
    return ex.reserve_gpu(store, claim_id=cid, digest=cid * 32, estimate_h=estimate,
                          prior_h=prior, env=ENV, source=SRC, links=("p" * 64,))  # fmt: skip


def _run_result(store: RunStore, cid: str, gpu_h: float) -> None:
    r = ExperimentResult(claim_id=cid, run_id=f"run-{cid}", exit_code=0,
                         metrics={"top1_accuracy": 95.3}, log_ref="l", config_digest=cid * 32,
                         duration=1.0, gpu_hours=gpu_h)  # fmt: skip
    store.append_evidence(make_run_evidence(r, spec_faithful=True, assumption_evidence_ids=(),
                                            source=SRC))  # fmt: skip


def test_check_reservation_counts_open_reservations_against_the_paper_cap() -> None:
    ok = check_reservation(0.5, 0.0, run_cap_h=4, paper_cap_h=1, spent_h=0.2, reserved_h=0.3)
    assert ok.ok and ok.paper_left_h == pytest.approx(0.5)
    no = check_reservation(0.6, 0.0, run_cap_h=4, paper_cap_h=1, spent_h=0.2, reserved_h=0.3)
    assert (no.ok, no.cap) == (False, "paper") and "0.30 h reserved" in no.reason
    run = check_reservation(0.5, 3.8, run_cap_h=4, paper_cap_h=10, spent_h=0, reserved_h=0)
    assert (run.ok, run.cap) == (False, "run")


def test_two_parallel_claims_over_the_paper_cap_second_refused_first_releases_unused(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path / "out")
    a_reserved, a_may_finish = threading.Event(), threading.Event()
    got: dict[str, object] = {}

    def claim_a() -> None:  # reserves 0.7 h, runs (0.4 h used), then releases
        held = _reserve(store, "a", 0.7)
        got["a"] = held
        a_reserved.set()
        a_may_finish.wait(timeout=10)
        _run_result(store, "a", 0.4)
        got["a_rel"] = ex.release_gpu(store, held)

    def claim_b() -> None:  # starts while a is running: 0.7 + 0.5 > 1 h
        a_reserved.wait(timeout=10)
        got["b"] = _reserve(store, "b", 0.5)
        a_may_finish.set()

    threads = [threading.Thread(target=claim_a), threading.Thread(target=claim_b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    a, b, rel = got["a"], got["b"], got["a_rel"]
    assert a.kind == "gpu_reserved" and a.content["reserved_h"] == 0.7  # type: ignore[union-attr]
    assert b.kind == "budget_refused"  # type: ignore[union-attr]
    bc = b.content  # type: ignore[union-attr]
    assert bc["cap"] == "paper" and bc["open_reservations"] == [a.evidence_id]  # type: ignore[union-attr]
    assert bc["caps"]["reserved_h"] == 0.7 and bc["caps"]["paper_left_h"] == pytest.approx(0.3)
    # a's unused 0.3 h is handed back after its run
    rc = rel.content  # type: ignore[union-attr]
    assert (rc["reserved_h"], rc["used_h"], rc["released_h"], rc["over_h"]) == (0.7, 0.4, 0.3, 0)
    assert rc["reason"] == "run_ended" and len(rc["run_result_ids"]) == 1
    assert open_reservations(store.load_evidence()) == []
    # now b fits: 0.4 h used + 0.5 h <= 1 h
    assert _reserve(store, "b", 0.5).kind == "gpu_reserved"


def test_reservation_left_by_a_dead_process_is_released_as_stale(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "out")
    old = _reserve(store, "a", 0.9)
    ex._LIVE_RESERVATIONS.clear()  # the process that held it died (run.lock: one per store)
    assert _reserve(store, "b", 0.5).kind == "gpu_reserved"
    [rel] = [ev for ev in store.load_evidence().values() if ev.kind == "gpu_released"]
    assert (rel.content["reservation_id"], rel.content["reason"]) == (old.evidence_id, "stale")


def test_refused_claim_is_open_not_planned_budget_exhausted_until_it_runs(
    tmp_path: Path,
) -> None:
    spec = ReproSpec.model_validate_json(FIXTURE.read_text())
    records, _ = spec_to_evidence(spec, "paper:x")
    store = RunStore(tmp_path / "out")
    for ev in records:
        store.append_evidence(ev)
    cid = spec.claims[0].claim_id
    _reserve(store, "other", 0.9)
    assert _reserve(store, cid, 0.5).kind == "budget_refused"
    tol = ToleranceConfig(default=Tolerance(abs=0.5))
    entry = compute_ledger(spec.claims, store.load_evidence(), {}, tol)[cid]
    assert (entry.status, entry.status_reason) == ("open", "not_planned: budget_exhausted")
    # once a later reservation and run go through, the refusal is no longer current
    ex._LIVE_RESERVATIONS.clear()
    assert _reserve(store, cid, 0.5).kind == "gpu_reserved"
    entry = compute_ledger(spec.claims, store.load_evidence(), {}, tol)[cid]
    assert entry.status_reason != "not_planned: budget_exhausted"
