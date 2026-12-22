"""resume_trim_unavailable: a resumed run whose earlier segment's log prints no "Epoch N"
header cannot be trimmed back to the checkpoint; the run gets that inferred reason."""

from __future__ import annotations

from pathlib import Path

from reproducer.domain.contracts import ExperimentResult
from reproducer.domain.evaluate import resumed_reasons
from reproducer.domain.ledger import make_run_evidence
from reproducer.domain.resume_scan import has_epoch_headers
from reproducer.graph.nodes.execute import trim_unavailable
from reproducer.graph.nodes.resume import Resume


def _resume(tmp_path: Path, log: str, epoch: int | None = 3) -> Resume:
    p = tmp_path / "run.log"
    p.write_text(log)
    return Resume(run_id="r", run_dir=tmp_path, segment=2, checkpoint="ckpt.pt", kind="last",
                  epoch=epoch, epoch_source="log" if epoch else None, flag="--resume",
                  flag_form="separate", override=("--resume", "ckpt.pt"), prior_ids=("a" * 64,),
                  prior_duration_s=1.0, prior_gpu_h=0.0, prior_logs=(p,),
                  support_evidence_id="s" * 64)  # type: ignore[arg-type]  # fmt: skip


def test_headers_detected_and_trim_unavailable_only_without_them(tmp_path: Path) -> None:
    assert has_epoch_headers("Epoch 1\nacc 0.5\n") and not has_epoch_headers("acc 0.5\n")
    assert trim_unavailable(_resume(tmp_path, "step 10 loss 1.2\nacc 0.5\n"))
    assert not trim_unavailable(_resume(tmp_path, "Epoch: [1]\nacc 0.5\nEpoch: [2]\n"))
    assert not trim_unavailable(_resume(tmp_path, "acc 0.5\n", epoch=None))  # nothing to trim


def _run(extra: dict[str, object]) -> object:
    res = ExperimentResult(claim_id="c", run_id="r", exit_code=0, metrics={"test_error": 5.0},
                           log_ref="runs/r/run.log", config_digest="d" * 64, duration=1.0,
                           gpu_hours=0.0)  # fmt: skip
    keys = {"resumed_from": "a" * 64, "resume": {"epoch": 3, "kind": "last"}, **extra}
    return make_run_evidence(res, spec_faithful=False, assumption_evidence_ids=(), source="s",
                             links=("p" * 64,), resume_keys=keys)  # fmt: skip


def test_resumed_run_without_headers_gets_the_inferred_reason() -> None:
    kinds = [r.kind for r in resumed_reasons(_run({"resume_trim_unavailable": True}))]  # type: ignore[arg-type]
    assert kinds == ["protocol", "resume_trim_unavailable"]
    assert [r.kind for r in resumed_reasons(_run({}))] == ["protocol"]  # type: ignore[arg-type]
