"""Tests for reproducer.domain.smoke_plan and the additive smoke evidence fields."""

from __future__ import annotations

import pytest

from reproducer.domain.ledger import make_smoke_evidence
from reproducer.domain.smoke_plan import (
    TIME_BOX_S,
    BudgetArg,
    Override,
    decide_signal,
    epoch_args,
    epoch_boundaries,
    estimate_timing,
    metric_prefixes,
    plan_smoke,
    progress_seen,
)
from reproducer.domain.traceback_parse import ParsedTraceback

CUTOUT_CMD = (
    "python train.py --dataset cifar10 --model resnet18 --data_augmentation --cutout --length 16"
)
CUTOUT_ARGS = (
    BudgetArg(option_strings=("--dataset", "-d"), dest="dataset"),
    BudgetArg(option_strings=("--batch_size",), dest="batch_size"),
    BudgetArg(option_strings=("--epochs",), dest="epochs", type="int"),
    BudgetArg(option_strings=("--cutout",), dest="cutout", action="store_true"),
    BudgetArg(option_strings=("--length",), dest="length"),
)


def test_cutout_plan_appends_epochs_1() -> None:
    plan = plan_smoke(CUTOUT_CMD, CUTOUT_ARGS)
    assert plan.command == CUTOUT_CMD + " --epochs 1"
    assert plan.overrides == (Override(dest="epochs", option="--epochs", value="1"),)
    assert plan.mode == "epoch_override"


MIXUP_CMD = "python train.py --lr=0.1 --seed=20170922 --decay=1e-4"
MIXUP_ARGS = (  # runs/mixup train.py: `--epoch` (dest epoch, type=int, default 200)
    BudgetArg(option_strings=("--lr",), dest="lr", type="float"),
    BudgetArg(option_strings=("--resume", "-r"), dest="resume", action="store_true"),
    BudgetArg(option_strings=("--seed",), dest="seed", type="int"),
    BudgetArg(option_strings=("--batch-size",), dest="batch_size", type="int"),
    BudgetArg(option_strings=("--epoch",), dest="epoch", type="int", default=200),
    BudgetArg(option_strings=("--decay",), dest="decay", type="float"),
)


def test_mixup_epoch_flag_overridden() -> None:
    plan = plan_smoke(MIXUP_CMD, MIXUP_ARGS)
    assert plan.command == MIXUP_CMD + " --epoch 1"
    assert plan.overrides == (Override(dest="epoch", option="--epoch", value="1"),)
    assert plan.mode == "epoch_override"


@pytest.mark.parametrize(
    ("options", "dest"),
    [
        (("--epoch",), "epoch"),
        (("--epochs",), "epochs"),
        (("--num_epochs",), "num_epochs"),
        (("--num-epochs",), "num_epochs"),
        (("--n_epochs",), "n_epochs"),
        (("--max-epochs",), "max_epochs"),
        (("--nb_epoch",), "nb_epoch"),
        (("--total-epochs",), "total_epochs"),
        (("--Epochs",), "Epochs"),
        (("-e", "--epochs"), "n_ep"),  # by long option name, dest set via dest=
        (("--n-ep",), "epochs"),  # by dest
    ],
)
def test_epoch_flag_variants(options: tuple[str, ...], dest: str) -> None:
    arg = BudgetArg(option_strings=options, dest=dest, type="int")
    assert epoch_args([arg]) == [arg]
    plan = plan_smoke("python t.py --lr 0.1", (arg,))
    long = next((o for o in options if o.startswith("--")), options[0])
    assert plan.argv[-2:] == (long, "1") and plan.mode == "epoch_override"


@pytest.mark.parametrize(
    "arg",
    [
        BudgetArg(option_strings=("--epochs",), dest="epochs"),  # no type= -> str
        BudgetArg(option_strings=("--epochs",), dest="epochs", type="float"),
        BudgetArg(option_strings=("--epochs",), dest="epochs", type="int", action="store_true"),
        BudgetArg(option_strings=("epochs",), dest="epochs", type="int"),  # positional
        BudgetArg(option_strings=("--start-epoch",), dest="start_epoch", type="int"),
        BudgetArg(option_strings=("--epoch_size",), dest="epoch_size", type="int"),
        BudgetArg(option_strings=("--warmup_epochs",), dest="warmup_epochs", type="int"),
    ],
)
def test_not_an_epoch_count_flag(arg: BudgetArg) -> None:
    assert epoch_args([arg]) == []
    plan = plan_smoke("python t.py", (arg,))
    assert plan.overrides == () and plan.mode == "time_boxed"


def test_step_budget_mode() -> None:
    plan = plan_smoke(
        "python t.py", (BudgetArg(option_strings=("--max_steps",), dest="max_steps"),)
    )
    assert plan.argv[-2:] == ("--max_steps", "20") and plan.mode == "step_override"


def test_existing_budget_values_replaced_in_place() -> None:
    args = (
        BudgetArg(option_strings=("--epochs", "-e"), dest="epochs", type="int"),
        BudgetArg(option_strings=("--max_steps",), dest="max_steps"),
    )
    plan = plan_smoke("python train.py -e 160 --max_steps=5000 --lr 0.1", args)
    assert plan.argv == ("python", "train.py", "-e", "1", "--max_steps=20", "--lr", "0.1")
    assert [(o.option, o.value, o.previous) for o in plan.overrides] == [
        ("-e", "1", "160"),
        ("--max_steps", "20", "5000"),
    ]


def test_no_budget_arg_no_overrides_unknown_flags_untouched() -> None:
    cmd = "python main.py --weird-flag x --lr=0.1 'quoted arg' --epochs 3"
    plan = plan_smoke(cmd, (BudgetArg(option_strings=("--lr",), dest="lr"),))
    assert plan.overrides == ()
    assert plan.argv == (
        "python",
        "main.py",
        "--weird-flag",
        "x",
        "--lr=0.1",
        "quoted arg",
        "--epochs",
        "3",
    )


def test_positional_or_flag_budget_args_are_not_overridden() -> None:
    args = (
        BudgetArg(option_strings=("epochs",), dest="epochs", type="int"),
        BudgetArg(option_strings=("--iterations",), dest="iterations", action="store_true"),
    )
    assert plan_smoke("python t.py 10", args).overrides == ()


def test_plan_rejects_empty() -> None:
    with pytest.raises(ValueError):
        plan_smoke("   ", ())


# --- progress / timing -------------------------------------------------------------------


TQDM = (
    "Namespace(epochs=1)\n"
    "  0%|          | 0/391 [00:00<?, ?it/s]\r"
    " 50%|#####     | 196/391 [00:12<00:12, 15.8it/s, xentropy=1.9, acc=0.3]\r"
    "100%|##########| 391/391 [00:24<00:00, 16.1it/s, xentropy=1.6, acc=0.4]\n"
    "test_acc: 0.512\n"
)


def test_progress_detection() -> None:
    assert progress_seen(TQDM)
    assert progress_seen("step 3 | 2.50s/it\n")
    assert not progress_seen("loading...\nstill loading\n")
    prefixes = metric_prefixes(["tqdm.write('test_acc: %.3f' % (test_acc))", "print(args)"])
    assert prefixes == ("test_acc:",)
    assert progress_seen("test_acc: 0.4\n", prefixes)
    assert not progress_seen("test_acc: 0.4\n")


def test_timing_from_tqdm_and_wall() -> None:
    ep = "epoch_override"
    t = estimate_timing(TQDM, mode=ep, exit_code=0, duration_s=40.0)
    assert (t.sec_per_epoch, t.method, t.confidence) == (24.0, "tqdm", "medium")
    partial = " 25%|##  | 100/400 [01:00<03:00, 1.7it/s]\r"
    t = estimate_timing(partial, mode=ep, exit_code=None, duration_s=1200)
    assert (t.sec_per_epoch, t.method, t.confidence) == (240.0, "tqdm", "low")
    t = estimate_timing("epoch done\n", mode=ep, exit_code=0, duration_s=33.33)
    assert (t.sec_per_epoch, t.method, t.confidence) == (33.3, "wall", "low")
    t = estimate_timing("epoch done\n", mode="time_boxed", exit_code=0, duration_s=33.3)
    assert t.sec_per_epoch is None and t.method == "none"


# the repo's own progress bar (runs/mixup): not tqdm, epochs marked by "Epoch: N"
MIXUP_BAR = (
    " [====>....]  Step: 70ms | Tot: 4s716ms | Loss: 1.069 | Acc: 67.505% (5789/8576) 67/391 \n"
)
MIXUP_LOG = "==> Preparing data..\n" + "".join(f"\nEpoch: {k}\n" + MIXUP_BAR * 3 for k in range(40))


def test_epoch_markers_and_boundaries() -> None:
    assert epoch_boundaries(MIXUP_LOG) == 39
    assert epoch_boundaries("\nEpoch: 0\n" + MIXUP_BAR) == 0  # started, never finished one
    assert epoch_boundaries("epoch 1/200 loss 2\nEpoch [2/200]\n==> Epoch 3\n") == 2
    assert epoch_boundaries("Epoch 1:  10%|# | 1/10\rEpoch 1:  20%|## | 2/10\r") == 0
    assert epoch_boundaries("best epoch so far: 3\nloaded 12 epochs\n") == 0
    assert progress_seen(MIXUP_LOG)
    assert not progress_seen("\nEpoch: 0\n" + MIXUP_BAR)


def test_timed_out_without_epoch_boundary_has_no_timing() -> None:
    partial = " 25%|##  | 100/400 [01:00<03:00, 1.7it/s]\r"
    for mode in ("epoch_override", "step_override", "time_boxed"):
        t = estimate_timing(partial, mode=mode, exit_code=137, duration_s=1200, timed_out=True)
        assert t.sec_per_epoch is None and t.method == "none", mode
        assert "before any epoch boundary" in t.detail


def test_time_boxed_timing_from_epoch_markers() -> None:
    log = "Epoch: 0\n" + MIXUP_BAR + "Epoch: 1\n" + MIXUP_BAR + "Epoch: 2\n" + MIXUP_BAR
    t = estimate_timing(log, mode="time_boxed", exit_code=137, duration_s=180.0, timed_out=True)
    assert (t.sec_per_epoch, t.method, t.confidence) == (90.0, "markers", "low")  # 2 done
    t = estimate_timing(log, mode="time_boxed", exit_code=0, duration_s=90.0)
    assert (t.sec_per_epoch, t.method) == (30.0, "markers")  # clean exit: all 3 epochs
    assert TIME_BOX_S == 180.0


# --- decision table ----------------------------------------------------------------------


def _tb(kind: str = "python") -> ParsedTraceback:
    return ParsedTraceback(exc_type="E", message="m", raw="r", kind=kind)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kw", "signal"),
    [
        ({"exit_code": 0, "timed_out": False, "progress": True, "traceback": None}, "passed_exit0"),
        (
            {"exit_code": 0, "timed_out": False, "progress": False, "traceback": None},
            "passed_exit0",
        ),
        (
            {"exit_code": 137, "timed_out": True, "progress": True, "traceback": None},
            "passed_progress",
        ),
        (
            {"exit_code": 137, "timed_out": True, "progress": True, "traceback": _tb("killed")},
            "passed_progress",
        ),
        ({"exit_code": 137, "timed_out": True, "progress": True, "traceback": _tb()}, "traceback"),
        (
            {"exit_code": 137, "timed_out": True, "progress": False, "traceback": None},
            "timeout_no_progress",
        ),
        ({"exit_code": 1, "timed_out": False, "progress": True, "traceback": _tb()}, "traceback"),
        (
            {"exit_code": 2, "timed_out": False, "progress": False, "traceback": _tb("exit")},
            "traceback",
        ),
        ({"exit_code": 1, "timed_out": False, "progress": True, "traceback": _tb("oom")}, "oom"),
        (
            {
                "exit_code": 137,
                "timed_out": False,
                "progress": True,
                "traceback": None,
                "oom_killed": True,
            },
            "oom",
        ),
        ({"exit_code": None, "timed_out": False, "progress": False, "traceback": None}, "infra"),
    ],
)
def test_decide_signal(kw: dict[str, object], signal: str) -> None:
    kw.setdefault("oom_killed", False)
    assert decide_signal(**kw) == signal  # type: ignore[arg-type]


# --- evidence ----------------------------------------------------------------------------


def test_smoke_evidence_additive_and_ledger_fields_kept() -> None:
    old = make_smoke_evidence(passed=True, attempts=1, capped=False, source="s", locator="x")
    assert old.content == {"passed": True, "attempts": 1, "capped": False}
    same = make_smoke_evidence(
        passed=True, attempts=1, capped=False, source="s", locator="x", details={}
    )
    assert same.evidence_id == old.evidence_id
    new = make_smoke_evidence(
        passed=False, attempts=2, capped=False, source="s", locator="y",
        details={"signal": "traceback", "traceback": None, "attempt": 2}, links=("e1",),
    )  # fmt: skip
    assert new.kind == "smoke_result" and new.authority == "execution"
    assert new.confidence == "observed" and new.links == ("e1",)
    assert new.content["passed"] is False and new.content["signal"] == "traceback"
    with pytest.raises(ValueError, match="redefine"):
        make_smoke_evidence(
            passed=True,
            attempts=1,
            capped=False,
            source="s",
            locator="z",
            details={"passed": False},
        )
