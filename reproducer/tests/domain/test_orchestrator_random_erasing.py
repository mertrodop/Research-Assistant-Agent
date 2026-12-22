"""Random Erasing shapes: claim flags without argparse choices grounded by verified commands,
compound setup values, %-formatted metric lines with several values, and the orchestrator's
cost guard (no retry when no answer can fix the rejection)."""

from __future__ import annotations

import re
from typing import Any

import pytest
from pydantic import ValidationError

from reproducer.domain.contracts import ArgOption, ClaimMap, ResultClaim
from reproducer.domain.evidence import make_evidence
from reproducer.domain.run_plan import (
    NUMBER_RE,
    extract_metric,
    format_arg_names,
    metric_conversions,
    metric_value_index,
    parse_metric_line,
)
from reproducer.graph.gate import gated_call
from reproducer.graph.nodes.orchestrator import orchestrator_give_up, rejection_errors
from reproducer.providers.llm import Budget, FakeLLM, MeteredLLM

SRC = "repo:zhunzhong07/Random-Erasing@ed05424"
RE_LINE = "print(' Test Loss:  %.8f, Test Acc:  %.2f' % (test_loss, test_acc))"
CUTOUT_LINE = "tqdm.write('test_acc: %.3f' % (test_acc))"
COMMANDS = (
    ("cmds", "python cifar.py --dataset cifar10 --arch resnet --depth 20"),
    ("cmds", "python cifar.py --dataset cifar10 --arch resnet --depth 20 --p 0.5"),
    ("cmds", "python cifar.py --dataset cifar100 --arch resnet --depth 20"),
    ("cmds", "python cifar.py --dataset cifar100 --arch resnet --depth 20 --p 0.5"),
)
ARGS = (
    ArgOption(option_strings=("-d", "--dataset"), dest="dataset", type="str", default="cifar10"),
    ArgOption(option_strings=("--arch", "-a"), dest="arch", default="resnet"),
    ArgOption(option_strings=("--depth",), dest="depth", type="int", default=20),
    ArgOption(option_strings=("--epochs",), dest="epochs", type="int", default=300),
    ArgOption(option_strings=("--p",), dest="p", type="float", default=0),
)
QUOTE = "ResNet-20 7.21 ± 0.17 6.73 ± 0.09 30.84 ± 0.19 29.97 ± 0.11 4.39 ± 0.08 4.02 ± 0.07"
CLAIMS = {
    cid: ResultClaim(
        claim_id=cid, metric="test_error", value=v, unit="%", dataset=ds, split="test",
        setting="ResNet-20 + Random Erasing", location="Table 1, p.5", quote=QUOTE,
    )
    for cid, v, ds in (("c10", 6.73, "cifar10"), ("c100", 29.97, "cifar100"))
}  # fmt: skip
CODE = "prec1 = correct.mul_(100.0 / batch_size)\ntop1.update(prec1)\n"


@pytest.fixture
def ctx() -> dict[str, Any]:
    lines = make_evidence(
        kind="repo_file", source=SRC, locator="cifar.py#metric_lines",
        content={"parser": "metric_lines",
                 "result": [{"path": "cifar.py", "line_no": 159, "line": RE_LINE}]},
        confidence="derived", authority="repo",
    )  # fmt: skip
    texts = {"code": CODE, lines.evidence_id: RE_LINE}
    return {
        "claims": CLAIMS,
        "paper_setup": {"re_p": "0.5", "re_params": "p=0.5, sl=0.02, sh=0.4, r1=1/r2=0.3"},
        "argparse_spec": ARGS,
        "metric_conversions": metric_conversions([lines], CLAIMS.values()),
        "code_evidence_ids": frozenset({"code"}),
        "train_config_ids": frozenset(),
        "texts": texts,
        "aliases": {"E1": "code", "E2": lines.evidence_id},
        "evidence_ids": frozenset(texts),
        "verified_commands": COMMANDS,
    }


def _claim(cid: str, args: list[tuple[str, str]], **kw: Any) -> dict[str, Any]:
    return {
        "claim_id": cid,
        "claim_args": [{"flag": f, "value": v} for f, v in args],
        "setup_mappings": kw.get("setup", [{"setup_name": "re_p", "flag": "--p"}]),
        "metric": {
            "metric_line_ref": "E2",
            "metric_line_quote": {"evidence_id": "E2", "quote": RE_LINE},
            "conversion": "accuracy_percent_to_error_percent",
            "scale_citation": {"evidence_id": "E1", "quote": "correct.mul_(100.0 / batch_size)"},
        },
    }


GOOD = [("--dataset", "cifar10"), ("--arch", "resnet"), ("--depth", "20")]


# --- 1. claim flags without choices ---------------------------------------------------------


def test_choiceless_flags_grounded_by_a_verified_command(ctx: dict[str, Any]) -> None:
    ClaimMap.model_validate(_claim("c10", GOOD), context=ctx)
    c100 = [("-d", "cifar100"), ("-a", "resnet"), ("--depth", "20")]  # other option strings
    ClaimMap.model_validate(_claim("c100", c100), context=ctx)


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (
            [("--dataset", "cifar10"), ("--arch", "resnet20")],  # named by the claim, no command
            "claim_args: --arch 'resnet20' is not passed by a verified command (--arch has no "
            "argparse choices; verified values: ['resnet'])",
        ),
        (
            [("--dataset", "cifar10"), ("--epochs", "300")],  # no verified command sets it
            "claim_args: --epochs has no argparse choices and no verified command sets it",
        ),
        (
            [("--dataset", "cifar100")],  # grounded, but the c10 claim does not name it
            "claim_args: --dataset 'cifar100' is not named by the claim's setting",
        ),
        (
            [("--depth", "twenty")],
            "'twenty' is not a valid int for --depth",
        ),  # not even of the flag's type
    ],
)
def test_ungrounded_values_are_rejected(ctx: dict[str, Any], args: Any, error: str) -> None:
    with pytest.raises(ValidationError, match=re.escape(error)):
        ClaimMap.model_validate(_claim("c10", args), context=ctx)


def test_without_verified_commands_choiceless_flags_stay_rejected(ctx: dict[str, Any]) -> None:
    ctx.pop("verified_commands")
    with pytest.raises(ValidationError, match="no verified command sets it"):
        ClaimMap.model_validate(_claim("c10", GOOD), context=ctx)


# --- 2. compound setup values --------------------------------------------------------------


def test_compound_setup_value_says_split_it(ctx: dict[str, Any]) -> None:
    data = _claim("c10", GOOD, setup=[{"setup_name": "re_params", "flag": "--p"}])
    with pytest.raises(ValidationError, match="split compound setup fields"):
        ClaimMap.model_validate(data, context=ctx)
    one_word = _claim("c10", GOOD, setup=[{"setup_name": "re_p", "flag": "--depth"}])
    with pytest.raises(ValidationError, match="split compound setup fields"):
        ClaimMap.model_validate(one_word, context=ctx)  # 0.5 for an int flag: wrong mapping
    split = _claim("c10", GOOD, setup=[{"setup_name": "re_p", "flag": "--p"}])
    ClaimMap.model_validate(split, context=ctx)  # the split field maps


# --- 3. metric pattern from several formatted values --------------------------------------


def test_random_erasing_line_reads_test_acc() -> None:
    assert format_arg_names(RE_LINE) == ["test_loss", "test_acc"]
    assert metric_value_index(RE_LINE, "test_error", "%") == 1
    mp = parse_metric_line(RE_LINE, 1)
    assert mp.name == "test_acc"
    log = " Test Loss:  0.27181234, Test Acc:  92.71\n Test Loss:  0.25120000, Test Acc:  93.27\n"
    assert extract_metric(log, mp.pattern, "last", "max") == 93.27
    assert extract_metric(log, mp.pattern, "best", "max") == 93.27


def test_conversions_for_the_line_per_claim(ctx: dict[str, Any]) -> None:
    (per_line,) = ctx["metric_conversions"].values()
    assert set(per_line[RE_LINE]["c10"]) == {
        "accuracy_fraction_to_error_percent", "accuracy_percent_to_error_percent",
    }  # fmt: skip
    ClaimMap.model_validate(_claim("c10", GOOD), context=ctx)  # the metric part validates


def test_cutout_line_is_unchanged() -> None:
    mp = parse_metric_line(CUTOUT_LINE)
    assert mp.name == "test_acc"
    assert mp.pattern == rf"(?<!\w)test_acc:\s+(?P<value>{NUMBER_RE})"
    assert metric_value_index(CUTOUT_LINE, "test_error", "%") is None  # one placeholder


@pytest.mark.parametrize(
    ("line", "index", "name"),
    [
        ("print('loss {:.4f} acc {:.2f}'.format(loss, acc))", 1, "acc"),
        ("print(f'loss {loss:.4f} acc {acc.item():.2f}')", 1, "acc"),
        ("print('Epoch %d top1 %.2f' % (epoch, top1.avg))", 1, "top1"),
        ("print('acc %s loss %f' % (val_acc, val_loss))", 0, "val_acc"),
    ],
)
def test_format_styles(line: str, index: int, name: str) -> None:
    assert metric_value_index(line, "test_error", "%") == index
    assert parse_metric_line(line, index).name == name


@pytest.mark.parametrize(
    "line",
    [
        "print('{0} {1}'.format(loss, acc))",  # numbered fields: not read by order
        "print('%(a)s %(b)s' % {'a': loss, 'b': acc})",  # dict-style
        "print('train %.2f test %.2f' % (train_acc, test_acc))",  # two accuracies: ambiguous
        "print('a %.2f b %.2f' % (x, y))",  # names say nothing
        "print('loss %.2f acc %.2f' % (loss,",  # a fragment of a multi-line statement
    ],
)
def test_unreadable_or_ambiguous_lines_give_no_index(line: str) -> None:
    assert metric_value_index(line, "test_error", "%") is None


# --- 4. cost guard ---------------------------------------------------------------------------

LIMITS = (
    "claims.0: Value error, claim_args: -d has no argparse choices and no verified command sets "
    "it; metric: no metric pattern can be built from \"print('x')\"\n"
    "claims.1: Value error, metric: no metric pattern can be built from \"print('x')\"\n"
    "claims: Tuple should have at least 1 item after validation, not 0"
)
FIXABLE = "claims.0: Value error, claim_args: --arch 'resnet20' is not passed by a verified command"


def test_give_up_on_code_limitations_only() -> None:
    assert rejection_errors(LIMITS) == [
        "claim_args: -d has no argparse choices and no verified command sets it",
        "metric: no metric pattern can be built from \"print('x')\"",
        "metric: no metric pattern can be built from \"print('x')\"",
    ]
    assert (
        orchestrator_give_up([LIMITS]) == "every error is a code limitation a new answer cannot fix"
    )
    assert orchestrator_give_up([f"{LIMITS}\n{FIXABLE}"]) is None  # one fixable error: retry


def test_give_up_on_repeated_errors() -> None:
    assert orchestrator_give_up([FIXABLE]) is None
    assert orchestrator_give_up([FIXABLE, FIXABLE]) == "same errors as the previous attempt"
    assert orchestrator_give_up(["other", FIXABLE]) is None


def test_gate_stops_without_another_call() -> None:
    from pydantic import BaseModel, ConfigDict, field_validator

    class Mapping(BaseModel):
        model_config = ConfigDict(extra="forbid")
        claims: list[str]

        @field_validator("claims")
        @classmethod
        def _limit(cls, v: list[str]) -> list[str]:
            raise ValueError("metric: no metric pattern can be built from 'x'")

    llm = MeteredLLM(FakeLLM(['{"claims": ["a"]}', '{"claims": ["b"]}']), Budget(), "orch")
    r = gated_call(llm, system="s", prompt="p", schema=Mapping, context={}, max_tokens=10,
                   required_context=(), give_up=orchestrator_give_up)  # fmt: skip
    assert not r.ok and r.attempts == 1 and len(llm.records()) == 1
    assert r.stopped == "every error is a code limitation a new answer cannot fix"
