"""Semantic architecture check (domain/architecture.py) on in-memory repos shaped like the real
ones: mixup (models.__dict__[args.model], ResNet18 -> ResNet(PreActBlock, [2,2,2,2])), cutout
(an `if args.model == 'resnet18'` dispatch), random erasing (depth from --depth)."""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from reproducer.domain.architecture import (
    arch_flags,
    check_architecture,
    claim_model,
    normalize_model_name,
)
from reproducer.domain.contracts import ArgOption, ResultClaim

RESNET_HEAD = """import torch.nn as nn
class BasicBlock(nn.Module):
    expansion = 1
class PreActBlock(nn.Module):
    expansion = 1
class Bottleneck(nn.Module):
    expansion = 4
class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super().__init__()
"""
MIXUP_RESNET = (
    RESNET_HEAD
    + """
def ResNet18():
    return ResNet(PreActBlock, [2,2,2,2])

def ResNet50():
    return ResNet(Bottleneck, [3,4,6,3])
"""
)
MIXUP_TRAIN = """import argparse
import models
parser = argparse.ArgumentParser()
parser.add_argument('--model', default="ResNet18", type=str)
args = parser.parse_args()
net = models.__dict__[args.model]()
"""
CUTOUT_RESNET = (
    RESNET_HEAD
    + """
def ResNet18(num_classes=10):
    return ResNet(BasicBlock, [2,2,2,2], num_classes)
"""
)
CUTOUT_TRAIN = """import argparse
from model.resnet import ResNet18
from model.wide_resnet import WideResNet
parser = argparse.ArgumentParser()
parser.add_argument('--model', '-a', default='resnet18', choices=['resnet18', 'wideresnet'])
args = parser.parse_args()
if args.model == 'resnet18':
    cnn = ResNet18(num_classes=10)
elif args.model == 'wideresnet':
    cnn = WideResNet(depth=28, num_classes=10, widen_factor=10)
"""
WIDE = """import torch.nn as nn
class WideResNet(nn.Module):
    def __init__(self, depth, num_classes, widen_factor=1):
        super().__init__()
"""
RE_RESNET = """import torch.nn as nn
class ResNet(nn.Module):
    def __init__(self, depth, num_classes=1000):
        super().__init__()

def resnet(**kwargs):
    return ResNet(**kwargs)
"""
RE_TRAIN = """import argparse
import models.cifar as models
parser = argparse.ArgumentParser()
parser.add_argument('--arch', '-a', default='resnet')
parser.add_argument('--depth', type=int, default=20)
args = parser.parse_args()
model = models.__dict__[args.arch](num_classes=10, depth=args.depth)
"""

MODEL = ArgOption(option_strings=("--model",), dest="model", type="str", default="ResNet18",
                  action="store")  # fmt: skip
CUTOUT_MODEL = ArgOption(option_strings=("--model", "-a"), dest="model", default="resnet18",
                         action="store", choices=("resnet18", "wideresnet"))  # fmt: skip
ARCH = ArgOption(option_strings=("--arch", "-a"), dest="arch", default="resnet", action="store")
DEPTH = ArgOption(option_strings=("--depth",), dest="depth", type="int", default=20,
                  action="store")  # fmt: skip
EPOCHS = ArgOption(option_strings=("--epochs",), dest="epochs", type="int", default=200,
                   action="store")  # fmt: skip


def _claim(setting: str, quote: str = "x 1.0") -> ResultClaim:
    return ResultClaim(
        claim_id="c",
        metric="test_error",
        value=4.2,
        unit="%",
        dataset="CIFAR-10",
        split="test",
        setting=setting,
        location="T1",
        quote=quote,
    )


def _reader(files: Mapping[str, str]):  # type: ignore[no-untyped-def]
    return lambda path: files.get(path)


MIXUP = {"train.py": MIXUP_TRAIN, "models/__init__.py": "from .resnet import *\n",
         "models/resnet.py": MIXUP_RESNET}  # fmt: skip
CUTOUT = {"train.py": CUTOUT_TRAIN, "model/__init__.py": "", "model/resnet.py": CUTOUT_RESNET,
          "model/wide_resnet.py": WIDE}  # fmt: skip
RE = {"cifar.py": RE_TRAIN, "models/__init__.py": "", "models/cifar/__init__.py":
      "from .resnet import *\n", "models/cifar/resnet.py": RE_RESNET}  # fmt: skip


def _check(files: Mapping[str, str], claim: ResultClaim, spec: tuple[ArgOption, ...],
           args: tuple[tuple[str, str | None], ...] = (), entry: str = "train.py"):  # type: ignore[no-untyped-def]  # fmt: skip
    return check_architecture(claim, spec, args, _reader(files), frozenset(files), entry)


# --- parsing ---------------------------------------------------------------------------------


@pytest.mark.parametrize(("setting", "name", "depth"), [
    ("PreAct ResNet-18, mixup alpha=1", "preactresnet18", 18),
    ("ResNet18 + cutout, standard augmentation (C10+)", "resnet18", 18),
    ("ResNet-20 + Random Erasing", "resnet20", 20),
    ("WRN-28-10 with dropout", "wrn28", 28),
    ("Wide ResNet-28-10", "wideresnet28", 28),
    ("pre-activation ResNet 110", "preactresnet110", 110),
])  # fmt: skip
def test_claim_model_is_normalized(setting: str, name: str, depth: int) -> None:
    cm = claim_model(_claim(setting))
    assert cm is not None and (cm.name, cm.depth) == (name, depth)


def test_normalize_and_arch_flags() -> None:
    assert normalize_model_name("PreAct ResNet-18") == "preactresnet18"
    assert [o.dest for o in arch_flags((EPOCHS, MODEL, ARCH))] == ["model", "arch"]
    assert claim_model(_claim("SYNTHETIC toy evaluator on toyC", "toyC 25.00")) is None


# --- outcomes --------------------------------------------------------------------------------


def test_mixup_default_resnet18_is_preact_and_accepted_with_factory_evidence() -> None:
    c = _check(MIXUP, _claim("PreAct ResNet-18, mixup alpha=1"), (MODEL, EPOCHS))
    assert c.status == "accepted" and c.value == "ResNet18" and c.flag == "--model"
    assert c.factory is not None
    assert c.factory.construction == "ResNet(PreActBlock, [2,2,2,2])"
    assert c.factory.text.startswith("ResNet18 -> ResNet(PreActBlock, [2,2,2,2])")
    assert c.factory.depth == 18 and (c.factory.path, c.factory.line) == ("models/resnet.py", 12)
    assert c.factory.via == "namespace models/__init__.py"


def test_repo_with_a_better_value_rejects_the_plan_with_a_suggestion() -> None:
    files = {
        **MIXUP,
        "models/resnet.py": CUTOUT_RESNET
        + """
def PreActResNet18():
    return ResNet(PreActBlock, [2,2,2,2])
""",
    }
    c = _check(files, _claim("PreAct ResNet-18"), (MODEL,))
    assert (c.status, c.value, c.suggestion) == ("rejected", "ResNet18", "PreActResNet18")
    assert c.factory is not None and c.factory.construction.startswith("ResNet(BasicBlock")
    assert "PreActResNet18 matches 'PreAct ResNet-18' better" in c.reason
    # the plan that already uses it is accepted
    ok = _check(files, _claim("PreAct ResNet-18"), (MODEL,), (("--model", "PreActResNet18"),))
    assert (ok.status, ok.value) == ("accepted", "PreActResNet18")


def test_cutout_resnet18_dispatch_is_accepted() -> None:
    c = _check(CUTOUT, _claim("ResNet18 + cutout, standard augmentation (C10+)"),
               (CUTOUT_MODEL,))  # fmt: skip
    assert (c.status, c.value) == ("accepted", "resnet18")
    assert c.factory is not None
    assert c.factory.text == (
        "resnet18 -> ResNet18 -> ResNet(BasicBlock, [2,2,2,2], "
        "num_classes) [depth 18: blocks [2, 2, 2, 2] x 2 convs + 2 = 18]"
    )
    assert c.factory.via == "dispatch train.py:7"


def test_random_erasing_depth_comes_from_the_depth_flag() -> None:
    c = _check(RE, _claim("ResNet-20 + Random Erasing"), (ARCH, DEPTH), entry="cifar.py")
    assert c.status == "accepted" and c.factory is not None and c.factory.depth == 20
    assert c.factory.construction == "ResNet(**kwargs)"
    bad = _check(RE, _claim("ResNet-56"), (ARCH, DEPTH), (("--depth", "20"),), entry="cifar.py")
    assert bad.status == "not_in_repo"  # depth 20 built, 56 claimed: nothing else offered


def test_claimed_model_the_repo_lacks_is_not_in_repo() -> None:
    c = _check(CUTOUT, _claim("DenseNet-BC-100 (k=12)"), (CUTOUT_MODEL,))
    assert c.status == "not_in_repo" and "densenet" in (c.claim_model.name if c.claim_model
                                                       else "")  # fmt: skip
    assert "offered: resnet18, wideresnet" in c.reason


def test_no_model_in_the_claim_or_no_arch_flag_is_unknown_not_blocking() -> None:
    assert _check(CUTOUT, _claim("SYNTHETIC toy evaluator", "toyC 25.0"),
                  (CUTOUT_MODEL,)).status == "unknown"  # fmt: skip
    c = _check(CUTOUT, _claim("ResNet18 + cutout"), (EPOCHS,))
    assert c.status == "unknown" and c.claim_model is not None
    assert "no architecture flag" in c.reason


def test_unresolvable_value_is_unknown() -> None:
    files = {"train.py": "import argparse\nparser = argparse.ArgumentParser()\n"
                         "parser.add_argument('--net', default='fancy')\n"}  # fmt: skip
    net = ArgOption(option_strings=("--net",), dest="net", default="fancy", action="store")
    c = _check(files, _claim("PreAct ResNet-18"), (net,))
    assert (c.status, c.value, c.factory) == ("unknown", "fancy", None)


def test_depth_not_derivable_is_accepted_with_depth_unknown() -> None:
    files = {
        **MIXUP,
        "models/resnet.py": RESNET_HEAD
        + """
def ResNet18():
    return ResNet(PreActBlock, make_blocks())
""",
    }
    c = _check(files, _claim("PreAct ResNet-18"), (MODEL,))
    assert (c.status, c.depth_unknown) == ("accepted", True)
    assert "Unknown(depth)" in c.reason


def test_a_wide_resnet_never_matches_a_plain_resnet_claim() -> None:
    c = _check(CUTOUT, _claim("ResNet18 + cutout"), (CUTOUT_MODEL,), (("--model", "wideresnet"),))
    assert (c.status, c.suggestion) == ("rejected", "resnet18")
