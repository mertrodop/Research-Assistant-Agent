"""Tests for reproducer.domain.resume_scan (static resume detection) and the resume accounting
in ledger / breaker / evaluate (a resumed segment: same attempt, summed GPU hours, inferred)."""

from __future__ import annotations

from reproducer.domain.breaker import breaker_state
from reproducer.domain.contracts import ArgOption, ExperimentResult, ResultClaim
from reproducer.domain.evaluate import evaluate_claims
from reproducer.domain.ledger import (
    is_resumed_segment,
    make_aborted_run_evidence,
    make_run_evidence,
    tolerance_evidence,
)
from reproducer.domain.resume_scan import (
    checkpoint_epoch_from_log,
    checkpoint_epoch_from_name,
    last_epoch_seen,
    resume_flag,
    resume_support,
)

# random_erasing-shaped: --resume PATH, -c/--checkpoint output dir, checkpoint.pth.tar every
# epoch (+ model_best copy on improvement)
RE_SRC = """\
import argparse, os, shutil, torch
parser = argparse.ArgumentParser()
parser.add_argument('--epochs', default=300, type=int)
parser.add_argument('--start-epoch', default=0, type=int)
parser.add_argument('-c', '--checkpoint', default='checkpoint', type=str)
parser.add_argument('--resume', default='', type=str)
args = parser.parse_args()

def main():
    for epoch in range(args.epochs):
        is_best = acc > best_acc
        save_checkpoint({'epoch': epoch + 1}, is_best, checkpoint=args.checkpoint)

def save_checkpoint(state, is_best, checkpoint='checkpoint', filename='checkpoint.pth.tar'):
    filepath = os.path.join(checkpoint, filename)
    torch.save(state, filepath)
    if is_best:
        shutil.copyfile(filepath, os.path.join(checkpoint, 'model_best.pth.tar'))
"""
RE_SPEC = (
    ArgOption(option_strings=("--epochs",), dest="epochs", type="int", default=300,
              action="store"),
    ArgOption(option_strings=("--start-epoch",), dest="start_epoch", type="int", default=0,
              action="store"),
    ArgOption(option_strings=("-c", "--checkpoint"), dest="checkpoint", type="str",
              default="checkpoint", action="store"),
    ArgOption(option_strings=("--resume",), dest="resume", type="str", default="",
              action="store"),
)  # fmt: skip

# mixup-shaped: store_true -r, ./checkpoint/ckpt.t7<name>_<seed> saved on improvement
MX_SRC = """\
import argparse, os, torch
parser = argparse.ArgumentParser()
parser.add_argument('--resume', '-r', action='store_true', help='resume from checkpoint')
parser.add_argument('--name', default='0', type=str)
parser.add_argument('--seed', default=0, type=int)
parser.add_argument('--epoch', default=200, type=int)
args = parser.parse_args()
best_acc = 0

def test(epoch):
    global best_acc
    acc = 1.0
    if epoch == args.epoch - 1 or acc > best_acc:
        checkpoint(acc, epoch)

def checkpoint(acc, epoch):
    print('Saving..')
    state = {'acc': acc, 'epoch': epoch}
    if not os.path.isdir('checkpoint'):
        os.mkdir('checkpoint')
    torch.save(state, './checkpoint/ckpt.t7' + args.name + '_'
               + str(args.seed))

for epoch in range(args.epoch):
    test(epoch)
"""
MX_SPEC = (
    ArgOption(option_strings=("--resume", "-r"), dest="resume", default=False,
              action="store_true"),
    ArgOption(option_strings=("--name",), dest="name", type="str", default="0", action="store"),
    ArgOption(option_strings=("--seed",), dest="seed", type="int", default=0, action="store"),
    ArgOption(option_strings=("--epoch",), dest="epoch", type="int", default=200,
              action="store"),
)  # fmt: skip


def test_random_erasing_shape_path_flag_last_checkpoint() -> None:
    rs = resume_support("cifar.py", RE_SRC, RE_SPEC, ["python", "cifar.py", "--epochs", "3"])
    assert rs.supports_resume
    assert (rs.flag, rs.flag_form) == ("--resume", "path")
    assert rs.start_epoch_flag == "--start-epoch"
    assert rs.checkpoint_pattern == "checkpoint/checkpoint.pth.tar"
    assert rs.checkpoint_kind == "last"
    c = rs.as_content()
    assert c["save_site"]["function"] == "save_checkpoint" and c["save_site"]["guard"] is None


def test_output_dir_checkpoint_option_is_never_the_resume_flag() -> None:
    found = resume_flag(RE_SPEC)
    assert found is not None and found[0].dest == "resume"
    only_out = tuple(o for o in RE_SPEC if o.dest != "resume")
    assert resume_flag(only_out) is None  # -c/--checkpoint is where the repo writes


def test_checkpoint_dir_follows_the_command_value() -> None:
    rs = resume_support("cifar.py", RE_SRC, RE_SPEC,
                        ["python", "cifar.py", "--checkpoint", "out/re"])  # fmt: skip
    # the call passes checkpoint=args.checkpoint, which the command sets
    assert rs.checkpoint_pattern == "out/re/checkpoint.pth.tar"


def test_mixup_shape_store_true_best_only_checkpoint() -> None:
    argv = ["python", "train.py", "--lr", "0.1", "--seed", "20170922"]
    rs = resume_support("train.py", MX_SRC, MX_SPEC, argv)
    assert rs.supports_resume
    assert (rs.flag, rs.flag_form) == ("--resume", "store_true")
    assert rs.flag_option_strings == ("--resume", "-r")
    assert rs.checkpoint_pattern == "checkpoint/ckpt.t70_20170922"  # --name default '0'
    assert rs.checkpoint_kind == "best"
    assert rs.site is not None and rs.site.marker == "Saving.."
    assert "best" in (rs.site.guard or "") and "best, not last" in rs.reason


def test_no_resume_flag_and_start_epoch_alone() -> None:
    spec = tuple(o for o in RE_SPEC if o.dest != "resume")
    rs = resume_support("cifar.py", RE_SRC, spec, ["python", "cifar.py"])
    assert not rs.supports_resume and rs.flag is None
    assert "no resume flag" in rs.reason and "--start-epoch" in rs.reason


def test_flag_without_any_save_is_not_supported() -> None:
    rs = resume_support("train.py", "import argparse\n", MX_SPEC, ["python", "train.py"])
    assert not rs.supports_resume and rs.flag == "--resume"
    assert "no torch.save path" in rs.reason


def test_unresolved_parts_become_wildcards() -> None:
    src = "import torch\nfor epoch in range(3):\n    torch.save(m, f'ckpt/ep_{epoch}.pth')\n"
    rs = resume_support("t.py", src, MX_SPEC, ["python", "t.py"])
    assert rs.checkpoint_pattern == "ckpt/ep_*.pth" and rs.checkpoint_kind == "last"
    assert checkpoint_epoch_from_name("ckpt/ep_17.pth") == 17


def test_checkpoint_epoch_from_log() -> None:
    log = ("Epoch: 0\nAcc 50\nSaving..\nEpoch: 1\nAcc 49\nEpoch: 2\nAcc 55\nSaving..\n"
           "Epoch: 3\nAcc 54\n")  # fmt: skip
    assert checkpoint_epoch_from_log(log, "best", "Saving..") == 2  # the last save marker
    assert checkpoint_epoch_from_log("Epoch: [1 | 3]\nx\nEpoch: [2 | 3]\ny\n", "last", None) == 1
    assert checkpoint_epoch_from_log("Epoch: 4\n", "best", None) is None
    assert last_epoch_seen(log) == 3


# --- accounting ----------------------------------------------------------------------------

CLAIM = ResultClaim(claim_id="c10", metric="test_error", value=30.0, unit="%",
                    dataset="CIFAR-10", split="test", setting=None, location="T1",
                    quote="30.0 ± 0.5")  # fmt: skip
SRC = "repo:x@0"


def _segments(kind: str) -> list:  # type: ignore[type-arg]
    aborted = make_aborted_run_evidence(
        claim_id="c10", run_id="run-c10-1", log_ref="runs/run-c10-1/run.log",
        config_digest="D" * 64, duration_s=1800.0, reason="KeyboardInterrupt",
        spec_faithful=True, assumption_evidence_ids=(), source=SRC,
    )  # fmt: skip
    res = ExperimentResult(claim_id="c10", run_id="run-c10-1", exit_code=0,
                           metrics={"test_error": 30.1}, log_ref="runs/run-c10-1/run.resume-1.log",
                           config_digest="D" * 64, duration=36.0, gpu_hours=0.01)  # fmt: skip
    resumed = make_run_evidence(
        res, spec_faithful=True, assumption_evidence_ids=(), source=SRC,
        resume_keys={"resumed_from": aborted.evidence_id,
                     "resume": {"checkpoint": "c.pt", "kind": kind, "epoch": 7},
                     "segments": [aborted.evidence_id],
                     "run_total": {"duration": 1836.0, "gpu_hours": 0.51, "segments": 2}},
    )  # fmt: skip
    return [aborted, resumed]


def _store(kind: str) -> dict:  # type: ignore[type-arg]
    claim_ev = tolerance_evidence(CLAIM, claim_evidence_id="p" * 64, source="paper")
    return {e.evidence_id: e for e in [claim_ev, *_segments(kind)]}


def test_resumed_segment_is_one_attempt_with_summed_gpu_hours() -> None:
    ev = _store("last")
    aborted, resumed = _segments("last")
    assert is_resumed_segment(resumed.content) and not is_resumed_segment(aborted.content)
    b = breaker_state(["c10"], ev, gpu_h_cap=1.0, token_budget=10, tokens_used=0,
                      max_per_claim=1)  # fmt: skip
    assert b.per_claim["c10"].trials == 1 and b.per_claim["c10"].aborted == 1
    assert b.gpu_h_spent == 0.51  # both segments
    # one trial left of one? no: the resume did not use a new one
    assert b.per_claim["c10"].remaining == 0
    e = evaluate_claims([CLAIM], ev, {})["c10"]
    assert e.attempts == 1 and e.gpu_hours == 0.51 and e.completed_runs == 1


def test_resumed_last_checkpoint_verified_inferred_with_protocol_reason() -> None:
    e = evaluate_claims([CLAIM], _store("last"), {})["c10"]
    assert (e.status, e.fidelity) == ("verified", "inferred")
    texts = [f"[{r.kind}] {r.text}" for r in e.inferred_reasons]
    assert "[protocol] resumed from checkpoint (epoch 7, kind last)" in texts
    assert not any("best epoch" in t for t in texts)


def test_resumed_best_checkpoint_notes_best_not_last() -> None:
    e = evaluate_claims([CLAIM], _store("best"), {})["c10"]
    texts = [f"[{r.kind}] {r.text}" for r in e.inferred_reasons]
    assert "[protocol] resumed from checkpoint (epoch 7, kind best)" in texts
    assert "[protocol] resumed from best epoch, not last" in texts
