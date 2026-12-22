"""mixup-cifar10 shapes: metric lines written through a repo helper (utils.progress_bar with
sys.stdout.write, \\r and \\b), a model flag grounded by the names of the module it indexes
(models.__dict__[args.model]), and a claim whose dataset the repo never loads."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from reproducer.domain.contracts import ArgOption, ClaimMap, ResultClaim
from reproducer.domain.data_scan import dataset_calls_evidence, find_dataset_calls
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.metric_resolve import helper_writer_calls
from reproducer.domain.namespace_choices import module_names, namespace_uses
from reproducer.domain.run_plan import (
    extract_metric,
    metric_conversions,
    metric_value_index,
    parse_metric_line,
    placeholder_labels,
    render_command,
    strip_env_prefix,
)
from reproducer.graph.nodes.orchestrator import (
    PlanTarget,
    dataset_unreachable,
    namespace_flags,
    namespace_notes,
    pick_base_command,
    smoke_printed,
)
from reproducer.graph.nodes.subtasks import find_metric_lines

SRC = "repo:facebookresearch/mixup-cifar10@eaff31a"

# utils.progress_bar of the repo (shape kept: writes with sys.stdout.write, \b and \r)
UTILS = """\
import os
import sys
import time

TOTAL_BAR_LENGTH = 86.
term_width = 80
last_time = time.time()
begin_time = last_time
def progress_bar(current, total, msg=None):
    global last_time, begin_time
    cur_len = int(TOTAL_BAR_LENGTH*current/total)
    sys.stdout.write(' [')
    for i in range(cur_len):
        sys.stdout.write('=')
    sys.stdout.write('>')
    L = []
    if msg:
        L.append(' | ' + msg)
    msg = ''.join(L)
    sys.stdout.write(msg)
    for i in range(term_width-int(TOTAL_BAR_LENGTH/2)):
        sys.stdout.write('\\b')
    sys.stdout.write(' %d/%d ' % (current+1, total))
    if current < total-1:
        sys.stdout.write('\\r')
    else:
        sys.stdout.write('\\n')
    sys.stdout.flush()

def format_time(seconds):
    return '%dms' % int(seconds * 1000)
"""

# train.py of the repo, the parts that matter (the train() / test() calls verbatim)
TRAIN = """\
import argparse

import torchvision.datasets as datasets

import models
from utils import progress_bar

parser = argparse.ArgumentParser(description='PyTorch CIFAR10 Training')
parser.add_argument('--model', default="ResNet18", type=str,
                    help='model type (default: ResNet18)')
parser.add_argument('--epoch', default=200, type=int,
                    help='total epochs to run')
args = parser.parse_args()

trainset = datasets.CIFAR10(root='~/data', train=True, download=False)
testset = datasets.CIFAR10(root='~/data', train=False, download=False)
net = models.__dict__[args.model]()


def train(epoch):
    print('\\nEpoch: %d' % epoch)
    train_loss = 0
    reg_loss = 0
    correct = 0
    total = 0
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        progress_bar(batch_idx, len(trainloader),
                     'Loss: %.3f | Reg: %.5f | Acc: %.3f%% (%d/%d)'
                     % (train_loss/(batch_idx+1), reg_loss/(batch_idx+1),
                        100.*correct/total, correct, total))
    return (train_loss/batch_idx, reg_loss/batch_idx, 100.*correct/total)


def test(epoch):
    test_loss = 0
    correct = 0
    total = 0
    for batch_idx, (inputs, targets) in enumerate(testloader):
        progress_bar(batch_idx, len(testloader),
                     'Loss: %.3f | Acc: %.3f%% (%d/%d)'
                     % (test_loss/(batch_idx+1), 100.*correct/total,
                        correct, total))
    acc = 100.*correct/total
    return (test_loss/batch_idx, 100.*correct/total)
"""
TRAIN_CALL_LINE = TRAIN.splitlines().index("        progress_bar(batch_idx, len(trainloader),") + 1
TEST_CALL_LINE = TRAIN.splitlines().index("        progress_bar(batch_idx, len(testloader),") + 1
TRAIN_LINE = (
    "progress_bar(batch_idx, len(trainloader), 'Loss: %.3f | Reg: %.5f | Acc: %.3f%% (%d/%d)' "
    "% (train_loss/(batch_idx+1), reg_loss/(batch_idx+1), 100.*correct/total, correct, total))"
)
TEST_LINE = (
    "progress_bar(batch_idx, len(testloader), 'Loss: %.3f | Acc: %.3f%% (%d/%d)' "
    "% (test_loss/(batch_idx+1), 100.*correct/total, correct, total))"
)

MODELS_INIT = """\
from .vgg import *
from .resnet import *
from .mobilenet import *
# from .densenet_efficient_multi_gpu import DenseNet190
from .densenet3 import DenseNet190
"""
RESNET = """\
import torch
import torch.nn as nn

class PreActBlock(nn.Module):
    pass

class ResNet(nn.Module):
    pass

def _helper():
    pass

def ResNet18():
    return ResNet(PreActBlock, [2,2,2,2])

def ResNet34():
    return ResNet(BasicBlock, [3,4,6,3])
"""
VGG = "import torch.nn as nn\n\nclass VGG(nn.Module):\n    pass\n\nclass Block:\n    pass\n"
MOBILENET = "class Block:\n    pass\n\nclass MobileNet:\n    pass\n"
DENSENET3 = "class DenseNet3:\n    pass\n\ndef DenseNet190():\n    return DenseNet3()\n"
FILES = {
    "train.py": TRAIN,
    "utils.py": UTILS,
    "models/__init__.py": MODELS_INIT,
    "models/vgg.py": VGG,
    "models/resnet.py": RESNET,
    "models/mobilenet.py": MOBILENET,
    "models/densenet3.py": DENSENET3,
}


def _reader(files: dict[str, str]):  # type: ignore[no-untyped-def]
    return lambda p: files.get(p)


# the end of epochs 1 and 2 of runs/mixup's smoke run.log, verbatim: \r between progress bar
# updates, 37 \b after each message, a \n after each bar's last batch
_BS = "\b" * 37
_BAR = " [" + "=" * 85 + ">]"
EXCERPT = "\r".join(
    [
        "\nEpoch: 1\n [>" + "." * 85 + "]  Step: 417ms | Tot: 0ms | Loss: 1.919 | Reg: 0.00000 | "
        f"Acc: 33.671% (43/128){_BS} 1/391 ",
        f"{_BAR}  Step: 70ms | Tot: 27s579ms | Loss: 1.716 | Reg: 0.00000 | "
        f"Acc: 41.750% (20841/49920){_BS} 390/391 ",
        f"{_BAR}  Step: 63ms | Tot: 27s642ms | Loss: 1.715 | Reg: 0.00000 | "
        f"Acc: 41.766% (20882/50000){_BS} 391/391 \n [>" + "." * 85 + "]  Step: 306ms | "
        f"Tot: 0ms | Loss: 1.186 | Acc: 59.000% (59/100){_BS} 1/100 ",
        " [" + "=" * 84 + ">.]  Step: 19ms | Tot: 1s851ms | Loss: 1.198 | "
        f"Acc: 59.374% (5878/9900){_BS} 99/100 ",
        f"{_BAR}  Step: 18ms | Tot: 1s870ms | Loss: 1.199 | Acc: 59.270% (5927/10000){_BS} "
        "100/100 \nSaving..\n\nEpoch: 2\n [>" + "." * 85 + "]  Step: 361ms | Tot: 0ms | "
        f"Loss: 1.489 | Reg: 0.00000 | Acc: 50.529% (64/128){_BS} 1/391 ",
        f"{_BAR}  Step: 62ms | Tot: 27s691ms | Loss: 1.553 | Reg: 0.00000 | "
        f"Acc: 49.295% (24647/50000){_BS} 391/391 \n [>" + "." * 85 + "]  Step: 314ms | "
        f"Tot: 0ms | Loss: 0.962 | Acc: 65.000% (65/100){_BS} 1/100 ",
        " [" + "=" * 84 + ">.]  Step: 18ms | Tot: 1s841ms | Loss: 1.002 | "
        f"Acc: 66.202% (6554/9900){_BS} 99/100 ",
        f"{_BAR}  Step: 19ms | Tot: 1s861ms | Loss: 1.002 | Acc: 66.250% (6625/10000){_BS} "
        "100/100 \nSaving..\n",
    ]
)


# --- 1. metric lines through a helper writer ------------------------------------------------


def test_helper_calls_are_metric_lines_cited_at_the_call_site() -> None:
    got = find_metric_lines({"train.py": TRAIN}, _reader(FILES), FILES)
    assert [(m.line_no, m.line) for m in got] == [
        (TRAIN_CALL_LINE, TRAIN_LINE),
        (TEST_CALL_LINE, TEST_LINE),
    ]
    # without a reader (no other repo file): the per-line scan only, as before
    assert find_metric_lines({"train.py": TRAIN}) == ()
    calls = helper_writer_calls(_reader(FILES), FILES, "train.py", lambda s: "Acc" in s)
    assert [c.helper for c in calls] == ["utils.py:9 progress_bar"] * 2


@pytest.mark.parametrize(
    ("helper_body", "found"),
    [
        ("    sys.stdout.write(msg)\n", True),
        ("    print(msg)\n", True),
        ("    print(msg, file=sys.stderr)\n", True),
        ("    sys.stderr.write(msg)\n", True),
        ("    log.write(msg)\n", False),  # a file, not stdout
        ("    print(msg, file=log)\n", False),
        ("    def inner():\n        print(msg)\n    return msg\n", False),  # nested def only
    ],
)
def test_the_helper_must_write_to_stdout(helper_body: str, found: bool) -> None:
    utils = (
        f"import sys\nlog = open('x')\ndef progress_bar(current, total, msg=None):\n{helper_body}"
    )
    files = {**FILES, "utils.py": utils}
    got = find_metric_lines({"train.py": TRAIN}, _reader(files), files)
    assert (len(got) == 2) is found


def test_only_metric_formats_passed_to_repo_helpers() -> None:
    no_metric = TRAIN.replace("'Loss: %.3f | Acc: %.3f%% (%d/%d)'", "'Step %d of %d (%d/%d)'")
    got = find_metric_lines({"train.py": no_metric}, _reader(FILES), FILES)
    assert [m.line_no for m in got] == [TRAIN_CALL_LINE]  # the test call has no metric word
    third_party = TRAIN.replace("from utils import progress_bar", "from tqdm import progress_bar")
    assert find_metric_lines({"train.py": third_party}, _reader(FILES), FILES) == ()


def test_patterns_tell_train_from_test_and_read_the_raw_log() -> None:
    assert placeholder_labels(TEST_LINE) == ["Loss", "Acc", None, None]
    assert placeholder_labels(TRAIN_LINE) == ["Loss", "Reg", "Acc", None, None]
    test_idx = metric_value_index(TEST_LINE, "test_error", "%")
    train_idx = metric_value_index(TRAIN_LINE, "test_error", "%")
    assert (test_idx, train_idx) == (1, 2)  # the Acc placeholder of each line
    test_p = parse_metric_line(TEST_LINE, test_idx)
    train_p = parse_metric_line(TRAIN_LINE, train_idx)
    assert (test_p.name, train_p.name) == ("Acc", "Acc")
    test_vals = [float(m["value"]) for m in re.finditer(test_p.pattern, EXCERPT)]
    train_vals = [float(m["value"]) for m in re.finditer(train_p.pattern, EXCERPT)]
    assert test_vals == [59.0, 59.374, 59.27, 65.0, 66.202, 66.25]  # test bars only
    assert train_vals == [33.671, 41.75, 41.766, 50.529, 49.295]  # train bars only
    # which=last: the final epoch's last test batch (the whole test set, 6625/10000)
    assert extract_metric(EXCERPT, test_p.pattern, "last", "max") == 66.25


def _evidence(files: dict[str, str], log_ref: str | None) -> dict[str, Evidence]:
    inv = make_evidence(
        kind="repo_file", source=SRC, locator="inventory",
        content={"commit": "c", "files": [], "readme": None, "requirement_files": [],
                 "docker_files": [], "config_files": [], "notebooks": [],
                 "python_files": sorted(files), "has_submodules": False},
        confidence="observed", authority="repo",
    )  # fmt: skip
    lines = find_metric_lines({"train.py": files["train.py"]}, _reader(files), files)
    metric = make_evidence(
        kind="repo_file", source=SRC, locator="train.py#metric_lines",
        content={"parser": "metric_lines", "result": [m.model_dump() for m in lines]},
        confidence="derived", authority="repo",
    )  # fmt: skip
    code = [
        make_evidence(kind="repo_file", source=SRC, locator=p, content={"path": p, "head": t},
                      confidence="observed", authority="repo")
        for p, t in files.items()
    ]  # fmt: skip
    scan = dataset_calls_evidence(find_dataset_calls({"train.py": files["train.py"]}), SRC, {})
    out = [inv, metric, *code, *scan]
    if log_ref is not None:
        out.append(make_evidence(
            kind="smoke_result", source=SRC, locator="smoke:s1",
            content={"passed": True, "log_ref": log_ref,
                     "command": "python train.py --lr=0.1 --seed=20170922 --decay=1e-4 --epoch 1"},
            confidence="observed", authority="execution",
        ))  # fmt: skip
    return {e.evidence_id: e for e in out}


ARGS = (
    ArgOption(option_strings=("--lr",), dest="lr", type="float", default=0.1),
    ArgOption(option_strings=("--model",), dest="model", type="str", default="ResNet18"),
    ArgOption(option_strings=("--epoch",), dest="epoch", type="int", default=200),
)
COMMANDS = (("cmds", "python train.py"), ("cmds", "python train.py --lr=0.1 --decay=1e-4"))
QUOTE = "PreAct ResNet-18 5.6 4.2"
CLAIMS = {
    cid: ResultClaim(
        claim_id=cid, metric="test_error", value=v, unit="%", dataset=ds, split="test",
        setting="PreAct ResNet-18, mixup alpha=1", location="Figure 3a", quote=QUOTE,
    )
    for cid, v, ds in (("c10", 4.2, "cifar10"), ("c100", 21.1, "cifar100"))
}  # fmt: skip


def _target(files: dict[str, str] = FILES) -> PlanTarget:
    return PlanTarget(source=SRC, entrypoint="train.py", argparse_spec=ARGS, commands=COMMANDS,
                      repo_files=frozenset(files))  # fmt: skip


def test_smoke_log_check_matches_the_test_line(tmp_path: Path) -> None:
    """D211: the test line's pattern matches the passed smoke log (raw \\r / \\b)."""
    log = tmp_path / "smoke" / "s1" / "run.log"
    log.parent.mkdir(parents=True)
    log.write_bytes(EXCERPT.encode())
    ev = _evidence(FILES, "smoke/s1/run.log")
    got = smoke_printed(ev, _target(), {"c10": CLAIMS["c10"]}, tmp_path)
    assert got is not None
    assert got["lines"][TEST_LINE] == {"c10": True}
    assert got["lines"][TRAIN_LINE] == {"c10": True}  # printed too: the LLM picks by function


# --- 2. model choice grounded by the indexed module's names ---------------------------------


def test_module_names_are_the_repo_definitions() -> None:
    names = module_names(_reader(FILES), frozenset(FILES), "models/__init__.py")
    assert sorted(names) == [
        "Block", "DenseNet190", "MobileNet", "PreActBlock", "ResNet", "ResNet18", "ResNet34",
        "VGG",
    ]  # fmt: skip
    # no torch / nn (third-party), no _helper, DenseNet3 not re-exported (named import only)
    assert names["ResNet18"].path == "models/resnet.py" and names["ResNet18"].line == 13
    assert names["ResNet18"].quote == "def ResNet18():"
    assert names["Block"].path == "models/mobilenet.py"  # a later star import wins, as in Python
    restricted = {**FILES, "models/__init__.py": MODELS_INIT + "__all__ = ['ResNet18', 'VGG']\n"}
    assert sorted(module_names(_reader(restricted), frozenset(restricted),
                               "models/__init__.py")) == ["ResNet18", "VGG"]  # fmt: skip


@pytest.mark.parametrize(
    "use",
    [
        "net = models.__dict__[args.model]()",
        "net = getattr(models, args.model)()",
        "net = vars(models)[args.model]()",
    ],
)
def test_namespace_uses(use: str) -> None:
    train = TRAIN.replace("net = models.__dict__[args.model]()", use)
    files = {**FILES, "train.py": train}
    (u,) = namespace_uses(_reader(files), frozenset(files), "train.py")
    assert (u.dest, u.module, u.quote) == ("model", "models/__init__.py", use)
    assert "ResNet18" in {d.name for d in u.names}
    dotted = train.replace("import models\n", "import models.cifar as models\n")
    assert namespace_uses(_reader({**files, "train.py": dotted}), frozenset(files),
                          "train.py") == []  # fmt: skip


def test_namespace_flags_only_without_choices_and_verified_values() -> None:
    assert namespace_flags(_target()) == ["model", "epoch"]  # --lr: a verified command sets it
    with_model = PlanTarget(source=SRC, entrypoint="train.py", argparse_spec=ARGS,
                            commands=(("c", "python train.py --model ResNet34"),),
                            repo_files=frozenset(FILES))  # fmt: skip
    assert "model" not in namespace_flags(with_model)  # a verified command grounds it


NS = {"model": {"ResNet18": "models/resnet.py:13 def ResNet18():",
                "ResNet34": "models/resnet.py:16 def ResNet34():",
                "VGG": "models/vgg.py:3 class VGG(nn.Module):"}}  # fmt: skip


@pytest.fixture
def ctx() -> dict[str, Any]:
    lines = make_evidence(
        kind="repo_file", source=SRC, locator="train.py#metric_lines",
        content={"parser": "metric_lines",
                 "result": [{"path": "train.py", "line_no": TEST_CALL_LINE, "line": TEST_LINE}]},
        confidence="derived", authority="repo",
    )  # fmt: skip
    texts = {"code": "acc = 100.*correct/total\n", lines.evidence_id: TEST_LINE}
    return {
        "claims": CLAIMS,
        "paper_setup": {"epochs": "200"},
        "argparse_spec": ARGS,
        "metric_conversions": metric_conversions([lines], CLAIMS.values()),
        "code_evidence_ids": frozenset({"code"}),
        "train_config_ids": frozenset(),
        "texts": texts,
        "aliases": {"E1": "code", "E2": lines.evidence_id},
        "evidence_ids": frozenset(texts),
        "verified_commands": COMMANDS,
        "namespace_choices": NS,
    }


def _claim(cid: str, args: list[tuple[str, str]]) -> dict[str, Any]:
    return {
        "claim_id": cid,
        "claim_args": [{"flag": f, "value": v} for f, v in args],
        "setup_mappings": [{"setup_name": "epochs", "flag": "--epoch"}],
        "metric": {
            "metric_line_ref": "E2",
            "metric_line_quote": {"evidence_id": "E2", "quote": TEST_LINE},
            "conversion": "accuracy_percent_to_error_percent",
            "scale_citation": {"evidence_id": "E1", "quote": "acc = 100.*correct/total"},
        },
    }


def test_model_grounded_by_a_module_name(ctx: dict[str, Any]) -> None:
    ClaimMap.model_validate(_claim("c10", [("--model", "ResNet18")]), context=ctx)


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (
            "PreActResNet18",
            "is not a name the repo module defines (--model is a key into it; "
            "names the claim names: ['ResNet18'])",
        ),
        ("ResNet34", "is not named by the claim's setting"),
        ("resnet18", "is not a name the repo module defines"),  # exact key, case matters
    ],
)
def test_model_values_that_are_not_grounded(ctx: dict[str, Any], value: str, error: str) -> None:
    with pytest.raises(ValidationError, match=re.escape(error)):
        ClaimMap.model_validate(_claim("c10", [("--model", value)]), context=ctx)


def test_the_most_specific_named_choice_is_required(ctx: dict[str, Any]) -> None:
    ctx["namespace_choices"] = {
        "model": {**NS["model"], "PreActResNet18": "models/preact.py:20 def PreActResNet18():"}
    }
    with pytest.raises(ValidationError, match=re.escape("more specific choice(s) "
                                                        "['PreActResNet18']")):  # fmt: skip
        ClaimMap.model_validate(_claim("c10", [("--model", "ResNet18")]), context=ctx)
    ClaimMap.model_validate(_claim("c10", [("--model", "PreActResNet18")]), context=ctx)


def test_without_namespace_choices_the_flag_stays_ungrounded(ctx: dict[str, Any]) -> None:
    ctx.pop("namespace_choices")
    with pytest.raises(ValidationError, match="no verified command sets it"):
        ClaimMap.model_validate(_claim("c10", [("--model", "ResNet18")]), context=ctx)


def test_grounding_note_cites_the_definition(ctx: dict[str, Any]) -> None:
    cm = ClaimMap.model_validate(_claim("c10", [("--model", "ResNet18")]), context=ctx)
    (note,) = namespace_notes(cm, _target(), ctx)
    assert note.field == "grounding:--model" and note.status == "consistent"
    assert "ResNet18 is defined at models/resnet.py:13 def ResNet18():" in note.detail


# --- 3. a claim on a dataset the repo never loads ---------------------------------------------


def test_cifar100_claim_on_a_cifar10_only_script_is_not_planned(ctx: dict[str, Any]) -> None:
    ev = _evidence(FILES, None)
    c10 = ClaimMap.model_validate(_claim("c10", [("--model", "ResNet18")]), context=ctx)
    c100 = ClaimMap.model_validate(_claim("c100", [("--model", "ResNet18")]), context=ctx)
    assert dataset_unreachable(CLAIMS["c10"], c10, ev, SRC) is None
    assert dataset_unreachable(CLAIMS["c100"], c100, ev, SRC) == (
        "not_planned: dataset_not_in_repo (cifar100): CIFAR100 is not loaded by the repo: no "
        "claim flag selects it and the scanned dataset calls load only CIFAR10 (train.py:15), "
        "CIFAR10 (train.py:16)"
    )


def test_dataset_check_passes_when_a_flag_selects_it_or_nothing_is_known() -> None:
    selected = ClaimMap.model_construct(claim_id="c100", claim_args=(
        type("F", (), {"flag": "--dataset", "value": "cifar100"})(),
    ))  # fmt: skip
    ev = _evidence(FILES, None)
    assert dataset_unreachable(CLAIMS["c100"], selected, ev, SRC) is None  # --dataset cifar100
    no_scan = {k: e for k, e in ev.items() if not e.locator.endswith("#dataset_calls")}
    plain = ClaimMap.model_construct(claim_id="c100", claim_args=())
    assert dataset_unreachable(CLAIMS["c100"], plain, no_scan, SRC) is None
    imagenet = CLAIMS["c100"].model_copy(update={"dataset": "imagenet"})  # not in the registry
    assert dataset_unreachable(imagenet, plain, ev, SRC) is None


# --- 4. README commands with an env prefix; base-command tie-break by paper values ---------

README = """\
# mixup

```
$ python train.py
$ CUDA_VISIBLE_DEVICES=0 python train.py --lr=0.1 --seed=20170922 --decay=1e-4
```
"""
README_CMD = "CUDA_VISIBLE_DEVICES=0 python train.py --lr=0.1 --seed=20170922 --decay=1e-4"
B_QUOTE = "python train.py --lr=0.1 --seed=20170922 --decay=1e-4"  # subtask B drops the prefix
FULL_ARGS = (
    ArgOption(option_strings=("--lr",), dest="lr", type="float", default=0.1),
    ArgOption(option_strings=("--model",), dest="model", type="str", default="ResNet18"),
    ArgOption(option_strings=("--seed",), dest="seed", type="int", default=0),
    ArgOption(option_strings=("--decay",), dest="decay", type="float", default=1e-4),
    ArgOption(option_strings=("--epoch",), dest="epoch", type="int", default=200),
)


@pytest.mark.parametrize(
    ("line", "stripped"),
    [
        (README_CMD, B_QUOTE),
        ("A=1 B='x y' python t.py", "python t.py"),
        ("  python t.py --a=1", "python t.py --a=1"),  # flags with '=' are not env assignments
        ("python t.py X=1", "python t.py X=1"),  # only a leading prefix
    ],
)
def test_strip_env_prefix(line: str, stripped: str) -> None:
    assert strip_env_prefix(line) == stripped


def _repo_evidence(quote: str) -> dict[str, Evidence]:
    from reproducer.domain.inventory import FileInfo
    from reproducer.graph.nodes.configure import classify_files, inventory_to_evidence
    from reproducer.graph.nodes.subtasks import (
        command_evidence,
        extract_repo_facts,
        metric_line_evidence,
    )

    train = (
        "import argparse\nparser = argparse.ArgumentParser()\n"
        "parser.add_argument('--lr', default=0.1, type=float)\n"
        "parser.add_argument('--seed', default=0, type=int)\n"
        "parser.add_argument('--decay', default=1e-4, type=float)\n"
        "args = parser.parse_args()\n"
        "print('test acc: %.3f' % acc)\n"
    )
    files = {"train.py": train, "README.md": README}
    inv = classify_files([FileInfo(path=p, size=len(t), is_symlink=False)
                          for p, t in files.items()], "c")  # fmt: skip
    texts = {p: (t, False) for p, t in files.items()}
    ev: dict[str, Evidence] = {}
    for e in (*inventory_to_evidence(inv, SRC, texts), *extract_repo_facts(inv, texts, SRC)):
        ev.setdefault(e.evidence_id, e)
    for e in (*metric_line_evidence(ev), *command_evidence(ev)):
        ev.setdefault(e.evidence_id, e)
    cmds = next(i for i, e in ev.items() if e.locator == "README.md#commands")
    b = make_evidence(
        kind="entrypoints", source=SRC, locator="subtask:B",
        content={"entrypoints": [{"path": "train.py", "kind": "train",
                                  "example": {"evidence_id": cmds, "quote": quote}}]},
        confidence="inferred", authority="llm",
    )  # fmt: skip
    return {**ev, b.evidence_id: b}


def test_b_quote_matches_the_readme_line_without_its_env_prefix() -> None:
    from reproducer.graph.nodes.orchestrator import plan_target

    ev = _repo_evidence(B_QUOTE)
    cmds = next(e for e in ev.values() if e.locator == "README.md#commands")
    lines = [r["line"] for r in cmds.content["result"]]
    assert lines == ["python train.py", README_CMD]  # the evidence keeps the prefix
    target = plan_target(ev)
    assert target.commands[0] == (cmds.evidence_id, README_CMD)  # B's example first, as written
    # the quote with the prefix (or a cleaned README line) matches the same way
    assert plan_target(_repo_evidence(README_CMD)).commands[0] == (cmds.evidence_id, README_CMD)
    other = plan_target(_repo_evidence("python train.py --lr=0.2"))  # not a verified line
    assert other.commands[0] == (cmds.evidence_id, "python train.py")


def _mixup_target(commands: tuple[tuple[str, str], ...]) -> PlanTarget:
    return PlanTarget(source=SRC, entrypoint="train.py", argparse_spec=FULL_ARGS,
                      commands=commands, repo_files=frozenset(FILES))  # fmt: skip


def _cm(setup: list[tuple[str, str]], args: list[tuple[str, str]]) -> ClaimMap:
    from reproducer.domain.contracts import ClaimFlag, SetupFlag

    return ClaimMap.model_construct(
        claim_id="c10",
        claim_args=tuple(ClaimFlag.model_construct(flag=f, value=v) for f, v in args),
        setup_mappings=tuple(SetupFlag.model_construct(setup_name=n, flag=f)
                             for n, f in setup),
    )  # fmt: skip


MIXUP_SETUP = {"weight_decay": "1e-4", "epochs": "200", "seed": None,
               "lr_schedule": "start at 0.1, divide by 10 after epochs 100 and 150"}  # fmt: skip
MAPPED = [("weight_decay", "--decay"), ("epochs", "--epoch")]


def test_tie_goes_to_the_command_consistent_with_the_paper() -> None:
    cmds = (("e", "python train.py"), ("e", README_CMD))
    cm = _cm(MAPPED, [("--model", "ResNet18")])  # neither command passes --model: a tie
    assert pick_base_command(cm, _mixup_target(cmds))[1] == "python train.py"  # no setup given
    assert pick_base_command(cm, _mixup_target(cmds), MIXUP_SETUP)[1] == README_CMD
    # parsed with the flag's type: --decay=1e-4 == 0.0001
    assert pick_base_command(cm, _mixup_target(cmds), {"weight_decay": "0.0001"})[1] == README_CMD
    # an inconsistent value does not count; then the first wins
    assert pick_base_command(cm, _mixup_target(cmds), {"weight_decay": "5e-4"})[1] == (
        "python train.py"
    )
    # claim args still come first
    by_claim = (("e", README_CMD), ("e", "python train.py --model ResNet18"))
    assert pick_base_command(cm, _mixup_target(by_claim), MIXUP_SETUP)[1] == (
        "python train.py --model ResNet18"
    )


def test_mixup_plan_takes_the_readme_seed_from_the_repo() -> None:
    """The README command wins: its --seed is the run's value (source repo, from that command),
    and the env prefix is not rendered."""
    import shlex

    from reproducer.domain.run_plan import ClaimMapping as PlanMapping
    from reproducer.domain.run_plan import SetupArg, build_run_plan

    ev = _repo_evidence(B_QUOTE)
    cmds = next(i for i, e in ev.items() if e.locator == "README.md#commands")
    lines_id = next(i for i, e in ev.items() if e.locator == "train.py#metric_lines")
    setup = [
        make_evidence(kind="paper_setup", source="paper:x", locator=f"setup:{n}",
                      content={"name": n, "value": v, "location": "s4", "quote": str(v)},
                      confidence="observed", authority="paper")
        for n, v in (("weight_decay", "1e-4"), ("seed", None))
    ]  # fmt: skip
    cm = _cm([("weight_decay", "--decay")], [])
    ev_id, base = pick_base_command(cm, _mixup_target(((cmds, "python train.py"),
                                                       (cmds, README_CMD))),
                                    {"weight_decay": "1e-4", "seed": None})  # fmt: skip
    assert base == README_CMD
    mapping = PlanMapping(
        claim_id="c10", entrypoint="train.py", base_command_evidence_id=ev_id,
        base_command=base, claim_args=(), setup_args=(SetupArg(setup="weight_decay",
                                                               flag="--decay"),),
        metric_line_evidence_id=lines_id, metric_line="print('test acc: %.3f' % acc)",
        conversion="accuracy_fraction_to_error_percent",
    )  # fmt: skip
    claim = CLAIMS["c10"]
    claim_ev = make_evidence(kind="paper_claim", source="paper:x", locator="claim:c10",
                             content=claim.model_dump(mode="json"), confidence="observed",
                             authority="paper")  # fmt: skip
    plan, assumptions, _ = build_run_plan(
        claim,
        mapping,
        {**ev, claim_ev.evidence_id: claim_ev, **{e.evidence_id: e for e in setup}},
        FULL_ARGS[:1] + FULL_ARGS[2:4],
        setup,
        repo_files={"train.py", "README.md"},
    )
    args = {a.flag: (a.value, a.source) for a in plan.args}
    assert args["--seed"] == ("20170922", "repo")
    assert args["--lr"] == ("0.1", "repo")
    assert args["--decay"] == ("1e-4", "paper")  # the paper value the command passes
    # the paper leaves seed UNKNOWN: filled from repo evidence (the README command, not the
    # argparse default), it is still an assumption the plan depends on (Unknown rule)
    (seed,) = [a for a in assumptions if a.unknown_id == "unk:seed"]
    assert (seed.value, seed.evidence_id) == ("20170922", cmds)
    assert plan.base_command == README_CMD
    assert shlex.join(render_command(plan, FULL_ARGS)) == (
        "python train.py --lr 0.1 --seed 20170922 --decay 1e-4"
    )
