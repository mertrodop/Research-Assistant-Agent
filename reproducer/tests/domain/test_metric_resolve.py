"""The metric resolver across repo modules (Random Erasing shape): the value's scale and the
lines computing it in helper modules (flagged when a patch edits them)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from reproducer.domain.contracts import LineEdit, check_metric_scale
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.metric_deps import metric_touch, metric_warnings
from reproducer.domain.metric_resolve import (
    feeding_line_texts,
    resolve_metric_value,
    scale_node,
)
from reproducer.graph.nodes.critic import protected_lines
from reproducer.graph.nodes.orchestrator import PlanTarget, _percent_log_line, scale_facts

# zhunzhong07/Random-Erasing, reduced: the print is in main(), the value comes from test(),
# through an AverageMeter fed by utils.accuracy (a star re-export of utils/eval.py)
CIFAR = """\
from __future__ import print_function
import torch
from utils import Bar, AverageMeter, accuracy


def main():
    if args.evaluate:
        test_loss, test_acc = test(testloader, model)
        print(' Test Loss:  %.8f, Test Acc:  %.2f' % (test_loss, test_acc))
        return


def test(testloader, model):
    losses = AverageMeter()
    top1 = AverageMeter()
    for inputs, targets in testloader:
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        prec1, prec5 = accuracy(outputs.data, targets.data, topk=(1, 5))
        losses.update(loss.item(), inputs.size(0))
        top1.update(prec1.item(), inputs.size(0))
    return (losses.avg, top1.avg)
"""
INIT = "from .misc import *\nfrom .eval import *\n"
MISC = (
    "class AverageMeter(object):\n    def update(self, val, n=1):\n        self.avg = val * 100\n"
)
EVAL = """\
def accuracy(output, target, topk=(1,)):
    maxk = max(topk)
    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res
"""
FILES = {"cifar.py": CIFAR, "utils/__init__.py": INIT, "utils/misc.py": MISC, "utils/eval.py": EVAL}
PRINT = 9


def _resolve(files: dict[str, str], line: int = PRINT, index: int = 1, **kw: Any) -> Any:
    return resolve_metric_value(files.get, frozenset(files), "cifar.py", line, index, **kw)


def test_random_erasing_value_resolves_to_the_x100_in_utils_eval() -> None:
    r = _resolve(FILES)
    assert r.scale is not None
    assert (r.scale.path, r.scale.line) == ("utils/eval.py", 10)
    assert r.scale.quote == "res.append(correct_k.mul_(100.0 / batch_size))"
    assert r.lines["cifar.py"] >= {
        8,
        19,
        21,
        22,
    }  # test(...), prec1 = accuracy(...), top1.update, return
    assert {9, 10} <= set(r.lines["utils/eval.py"])  # correct_k = ..., res.append(...)
    assert "utils/misc.py" not in r.lines  # the AverageMeter class is not entered
    assert r.unresolved == ()


def test_the_loss_value_has_no_scale() -> None:
    r = _resolve(FILES, index=0)
    assert r.scale is None and "utils/eval.py" not in r.lines


def test_cutout_shape_fraction_has_no_scale() -> None:
    text = (
        "def test(loader):\n"
        "    correct = 0.\n"
        "    total = 0.\n"
        "    for images, labels in loader:\n"
        "        correct += (pred == labels).sum().item()\n"
        "        total += labels.size(0)\n"
        "    val_acc = correct / total\n"
        "    return val_acc\n"
        "\n"
        "test_acc = test(test_loader)\n"
        "tqdm.write('test_acc: %.3f' % (test_acc))\n"
    )
    r = resolve_metric_value({"train.py": text}.get, {"train.py"}, "train.py", 11, 0)
    assert r.scale is None
    assert r.lines["train.py"] >= {7, 8, 10}


@pytest.mark.parametrize(
    "expr",
    ["100. * correct / total", "correct / total * 100", "correct.float().mul(100.0 / n)",
     "correct * (100 / n)"],
)  # fmt: skip
def test_scale_shapes(expr: str) -> None:
    import ast

    assert scale_node(ast.parse(expr)) is not None


@pytest.mark.parametrize("expr", ["correct / total", "x * 10", "x + 100", "acc * 1.0"])
def test_not_a_scale(expr: str) -> None:
    import ast

    assert scale_node(ast.parse(expr)) is None


def test_a_helper_module_import_is_one_hop_only() -> None:
    files = {
        **FILES,
        "utils/eval.py": "from .scale import pct\n\ndef accuracy(o, t, topk=(1,)):\n"
        "    return [pct(o, t)]\n",
        "utils/scale.py": "def pct(o, t):\n    return o.eq(t).sum() * 100.0\n",
    }
    r = _resolve(files)
    assert r.scale is None  # pct() lives behind the helper module's own import: not followed
    assert "utils/scale.py" not in r.lines


def test_hop_limit_and_unresolvable_names() -> None:
    r = _resolve(FILES, max_hops=1)
    assert r.scale is None and r.unresolved  # stopped, reported, nothing guessed
    other = CIFAR.replace("from utils import Bar, AverageMeter, accuracy", "import utils")
    other = other.replace("= accuracy(", "= utils.accuracy(")
    r = _resolve({**FILES, "cifar.py": other})
    assert r.scale is None  # a module attribute call is not resolved


def test_print_line_scaling_counts() -> None:
    text = "acc = correct / total\nprint('acc %.2f' % (acc * 100))\n"
    r = resolve_metric_value({"t.py": text}.get, {"t.py"}, "t.py", 2, 0)
    assert r.scale is not None and r.scale.line == 2


# --- use 2: the critic flags a patch to the helper's metric lines -----------------------------


def test_eval_patch_is_flagged_through_the_helper_module() -> None:
    texts = feeding_line_texts(
        FILES.get, frozenset(FILES), "cifar.py", [(PRINT, CIFAR.splitlines()[PRINT - 1])]
    )
    assert "correct_k = correct[:k].view(-1).float().sum(0)" in texts["utils/eval.py"]
    feeding = protected_lines(EVAL, texts["utils/eval.py"])
    old = "        correct_k = correct[:k].view(-1).float().sum(0)"
    new = old.replace("view(", "reshape(")
    edit = LineEdit(start_line=9, end_line=9, original=old, replacement=new)
    assert metric_touch(EVAL, [edit], ()) == {}  # before: no print line in this file
    touch = metric_touch(EVAL, [edit], (), feeding)
    assert touch["lines"] == [9]
    assert metric_warnings(touch)[0].startswith("WARNING: edits lines that compute")


# --- use 1: scale facts and the validator -----------------------------------------------------

LINE = "print(' Test Loss:  %.8f, Test Acc:  %.2f' % (test_loss, test_acc))"
FACT = {"evidence_id": "f", "locator": "utils/eval.py:10", "method": "code",
        "quote": "res.append(correct_k.mul_(100.0 / batch_size))"}  # fmt: skip


def test_percent_conversion_accepts_the_fact_instead_of_a_citation() -> None:
    no_100 = "prec1, prec5 = accuracy(outputs.data, targets.data, topk=(1, 5))"
    check_metric_scale("accuracy_percent_to_error_percent", "%", no_100, FACT)
    with pytest.raises(ValueError, match="metric scale ambiguous"):
        check_metric_scale("accuracy_percent_to_error_percent", "%", no_100, None)
    with pytest.raises(ValueError, match="is a percent"):
        check_metric_scale("accuracy_fraction_to_error_percent", "%", "c / t", FACT)
    check_metric_scale("accuracy_fraction_to_error_percent", "%", "c / t", None)  # as before
    check_metric_scale("accuracy_percent_to_error_percent", "%", "100. * c / t", None)


def test_smoke_log_value_above_one_proves_percent() -> None:
    from reproducer.domain.run_plan import parse_metric_line

    pattern = parse_metric_line(LINE, 1).pattern
    log = "Epoch 1\n Test Loss:  1.23456789, Test Acc:  42.99\ndone\n"
    assert _percent_log_line(log, pattern) == (
        2, 42.99, "Test Loss:  1.23456789, Test Acc:  42.99")  # fmt: skip
    assert _percent_log_line(" Test Loss:  1.2, Test Acc:  0.43\n", pattern) is None
    assert _percent_log_line(" Test Loss:  1.2, Test Acc:  nan\n", pattern) is None
    assert not math.isnan(42.99)


def _evidence(files: dict[str, str], smoke_log: str | None = None) -> dict[str, Evidence]:
    src = "repo:o/r@c"
    inv = make_evidence(
        kind="repo_file", source=src, locator="inventory",
        content={"commit": "c", "files": [], "readme": None, "requirement_files": [],
                 "docker_files": [], "config_files": [], "notebooks": [],
                 "python_files": sorted(files), "has_submodules": False},
        confidence="observed", authority="repo",
    )  # fmt: skip
    code = [
        make_evidence(kind="repo_file", source=src, locator=p, content={"path": p, "head": t},
                      confidence="observed", authority="repo")
        for p, t in files.items()
    ]  # fmt: skip
    lines = make_evidence(
        kind="repo_file", source=src, locator="cifar.py#metric_lines",
        content={"parser": "metric_lines",
                 "result": [{"path": "cifar.py", "line_no": PRINT, "line": LINE.strip()}]},
        confidence="derived", authority="repo",
    )  # fmt: skip
    out = [inv, *code, lines]
    if smoke_log is not None:
        out.append(make_evidence(
            kind="smoke_result", source=src, locator="smoke:s1",
            content={"passed": True, "log_ref": "smoke/s1/run.log",
                     "command": "python cifar.py --epochs 1"},
            confidence="observed", authority="execution",
        ))  # fmt: skip
    return {e.evidence_id: e for e in out}


def _target(files: dict[str, str]) -> PlanTarget:
    return PlanTarget(source="repo:o/r@c", entrypoint="cifar.py", argparse_spec=(),
                      commands=(), repo_files=frozenset(files))  # fmt: skip


def _claims() -> dict[str, Any]:
    from reproducer.domain.contracts import ResultClaim

    return {"c10": ResultClaim(claim_id="c10", metric="test_error", value=6.73, unit="%",
                               dataset="cifar10", split="test", setting=None, location="T1",
                               quote="6.73")}  # fmt: skip


def test_code_scale_fact(tmp_path: Path) -> None:
    facts = scale_facts(_evidence(FILES), _target(FILES), _claims(), None, tmp_path)
    fact = facts[LINE]["c10"]
    assert (fact.kind, fact.authority, fact.confidence) == ("metric_scale", "rule", "derived")
    assert fact.locator == "utils/eval.py:10"
    assert fact.content["quote"] == "res.append(correct_k.mul_(100.0 / batch_size))"
    assert fact.content["value_name"] == "test_acc" and fact.content["method"] == "code"


def test_execution_scale_fact_and_ambiguity(tmp_path: Path) -> None:
    files = {**FILES, "utils/eval.py": EVAL.replace("correct_k.mul_(100.0 / batch_size)",
                                                    "correct_k / batch_size")}  # fmt: skip
    log = tmp_path / "smoke" / "s1" / "run.log"
    log.parent.mkdir(parents=True)
    log.write_text("x\n Test Loss:  0.5, Test Acc:  42.99\n")
    facts = scale_facts(_evidence(files, "log"), _target(files), _claims(), None, tmp_path)
    fact = facts[LINE]["c10"]
    assert (fact.authority, fact.confidence, fact.locator) == (
        "execution",
        "observed",
        "smoke/s1/run.log:2",
    )
    assert fact.content["value"] == 42.99
    log.write_text(" Test Loss:  0.5, Test Acc:  0.43\n")  # a fraction or a tiny percent
    assert scale_facts(_evidence(files, "log"), _target(files), _claims(), None, tmp_path) == {}
    assert scale_facts(_evidence(files), _target(files), _claims(), None, tmp_path) == {}


def test_claim_map_uses_the_fact(tmp_path: Path) -> None:
    from test_orchestrator_random_erasing import GOOD, _claim, ctx  # noqa: F401

    from reproducer.domain.contracts import ClaimMap

    context = ctx.__wrapped__()  # type: ignore[attr-defined]
    data = _claim("c10", GOOD)
    data["metric"]["scale_citation"] = {"evidence_id": "E1", "quote": "top1.update(prec1)"}
    with pytest.raises(ValidationError, match="metric scale ambiguous"):
        ClaimMap.model_validate(data, context=context)
    context["scale_facts"] = {LINE: {"c10": FACT}}
    ClaimMap.model_validate(data, context=context)
