"""CLI reflexion trial history (print_reflexion): one attempt per run, like the ledger;
interrupted / stalled / lost segments shown as segments; lost runs printed."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import pytest

import reproducer.cli as cli
from reproducer.domain.contracts import ExperimentResult, ResultClaim
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.ledger import make_aborted_run_evidence, make_run_evidence
from reproducer.providers.store import RunStore

CLAIM = ResultClaim(claim_id="c10", metric="test_error", value=4.2, unit="%",
                    dataset="cifar10", split="test", setting="mixup", location="Table 1",
                    quote="mixup reaches 4.2% test error")  # fmt: skip
SRC = "repo:x@0"


def _aborted(run_id: str, seconds: float, interruption: str, prev: str | None) -> Evidence:
    return make_aborted_run_evidence(
        claim_id="c10", run_id=run_id, log_ref=f"runs/{run_id}/run.log", config_digest="D",
        duration_s=seconds, reason=f"{interruption}: stopped from outside",
        spec_faithful=False, assumption_evidence_ids=(), source=SRC,
        resume_keys={"resumed_from": prev} if prev else None,
        interruption=interruption,  # type: ignore[arg-type]
    )  # fmt: skip


def _store(tmp_path: Path) -> tuple[RunStore, list[Evidence]]:
    """The runs/mixup_attended shape: 3 restarted runs each interrupted once, then a run whose
    first segment was lost with the CLI and whose resumed segment completed."""
    store = RunStore(tmp_path / "out")
    segs = [_aborted("run-a", 600.0, "signal", None), _aborted("run-b", 700.0, "stalled", None),
            _aborted("run-c", 800.0, "signal", None)]  # fmt: skip
    lost = make_evidence(kind="run_lost", source=SRC, locator="run-d",
                         content={"claim_id": "c10", "run_id": "run-d", "segment": 1,
                                  "last_epoch_seen": 115, "duration_s": 4100.0},
                         confidence="observed", authority="execution")  # fmt: skip
    segs.append(_aborted("run-d", 4100.0, "lost", None))
    done = make_run_evidence(
        ExperimentResult(claim_id="c10", run_id="run-d", exit_code=0,
                         metrics={"test_error": 4.3}, log_ref="runs/run-d/run.resume-1.log",
                         config_digest="D", duration=3000.0, gpu_hours=0.83),
        spec_faithful=False, assumption_evidence_ids=(), source=SRC,
        resume_keys={"resumed_from": segs[-1].evidence_id},
    )  # fmt: skip
    for ev in (*segs[:3], lost, segs[3], done):
        store.append_evidence(ev)
    return store, [*segs, done]


def _print(monkeypatch: pytest.MonkeyPatch, store: RunStore, runs: list[Evidence]) -> None:
    def outcome(ev: Evidence) -> Any:
        if ev.content.get("status") == "aborted":
            return types.SimpleNamespace(cls="not_completed", value=None)
        return types.SimpleNamespace(cls="verified", value=ev.content["metrics"]["test_error"])

    diag = types.SimpleNamespace(
        claim=CLAIM, runs=tuple(types.SimpleNamespace(run=ev, outcome=outcome(ev)) for ev in runs)
    )  # fmt: skip
    evals = {"c10": types.SimpleNamespace(status="verified")}
    monkeypatch.setattr(cli, "evaluate_store", lambda store: ((CLAIM,), evals))
    monkeypatch.setattr(cli, "diagnose", lambda *a, **kw: ([diag], None))
    cli.print_reflexion({"reflexion_log": []}, store.root, store)


def test_trial_history_counts_one_attempt_per_run_and_shows_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store, runs = _store(tmp_path)
    _print(monkeypatch, store, runs)
    out = capsys.readouterr().out
    assert "1 attempt, 4 segments" in out
    assert "trial 1: verified" in out and "trial 2" not in out
    assert out.count("    segment:    ") == 4 and "segment:    stalled" in out
    assert out.count("no trial: run-") == 3  # every segment of those runs was interrupted
    # the lost segment and the completed resumed one are one attempt, printed together
    d = out.index("trial 1: verified")
    assert out.index("segment:    lost", d) > d


def test_trial_history_prints_the_lost_run_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store, runs = _store(tmp_path)
    _print(monkeypatch, store, runs)
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if "lost run:" in ln)
    assert "run-d segment 1 had no run_result" in line and "last epoch seen 115" in line
