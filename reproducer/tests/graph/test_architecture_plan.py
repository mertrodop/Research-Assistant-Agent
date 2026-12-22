"""The architecture check in the planner (orchestrator.plan_claims / run_orchestrator): a
rejected plan goes back to the orchestrator LLM once with the fix as feedback; a model the
repo lacks is not_planned: architecture_not_in_repo; a claim whose model cannot be checked
gets Unknown(architecture) (not blocked, capped); the baseline mapper gets the same check."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from test_orchestrator import README, SPEC, TRAIN, _make_store, _mapping

from reproducer.domain.unknowns import Assumption, UnknownOpened, fold_unknowns
from reproducer.graph.nodes.baseline import baseline_rule_mapping
from reproducer.graph.nodes.orchestrator import load_current_plans, run_orchestrator
from reproducer.providers.llm import FakeLLM
from reproducer.providers.store import RunStore

RESNET = """import torch.nn as nn
class BasicBlock(nn.Module):
    expansion = 1
class PreActBlock(nn.Module):
    expansion = 1
class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super().__init__()

def ResNet18():
    return ResNet(BasicBlock, [2,2,2,2])

def PreActResNet18():
    return ResNet(PreActBlock, [2,2,2,2])
"""
TRAIN_NS = (
    "import models\n"
    + TRAIN.replace(
        "parser.add_argument('--model', '-a', default='resnet18', choices=model_options)",
        "parser.add_argument('--model', default='ResNet18', type=str)",
    ).replace("args = parser.parse_args()\n",
              "args = parser.parse_args()\ncnn = models.__dict__[args.model]()\n")
)  # fmt: skip
README_NS = README.replace(" --model resnet18", "")
FILES = {"models/__init__.py": "from .resnet import *\n", "models/resnet.py": RESNET}


def _spec(model: str) -> dict[str, Any]:
    data = json.loads(SPEC.read_text())
    for c in data["claims"]:
        c["setting"] = c["setting"].replace("ResNet18", model)
        c["quote"] = c["quote"].replace("ResNet18", model)
    return data


def _ns_mapping(model: str | None) -> dict[str, Any]:
    m = copy.deepcopy(_mapping())
    for c in m["claims"]:
        c["claim_args"] = [a for a in c["claim_args"] if a["flag"] != "--model"]
        if model is not None:
            c["claim_args"].append({"flag": "--model", "value": model})
    return m


def _store(tmp_path: Path, model: str = "PreAct ResNet-18") -> RunStore:
    return _make_store(tmp_path, TRAIN_NS, extra_files=FILES, spec_data=_spec(model),
                       readme=README_NS)  # fmt: skip


def _checks(store: RunStore) -> list[Any]:
    return [ev for ev in store.load_evidence().values()
            if ev.kind == "architecture_check" and "claim_id" in ev.content]  # fmt: skip


def test_rejected_plan_goes_back_to_the_llm_once_with_the_fix(tmp_path: Path) -> None:
    store = _store(tmp_path)
    prompts: list[str] = []

    def answer(system: str, prompt: str) -> str:
        prompts.append(prompt)
        fixed = "Architecture check (code) rejected" in prompt
        return json.dumps(_ns_mapping("PreActResNet18" if fixed else None))

    out = run_orchestrator(store, FakeLLM(answer))
    assert out.ok, out.errors
    assert len(prompts) == 2  # the first answer, then one retry with the feedback
    assert "use --model PreActResNet18" in prompts[1]
    assert "--model ResNet18 builds ResNet(BasicBlock, [2,2,2,2])" in prompts[1]
    assert {
        p.claim.claim_id: dict((a.flag, a.value) for a in p.plan.args)["--model"] for p in out.plans
    } == dict.fromkeys(  # fmt: skip
        ("c10plus_resnet18_cutout", "c100plus_resnet18_cutout"), "PreActResNet18"
    )
    statuses = [c.content["status"] for c in _checks(store)]
    assert statuses.count("rejected") == 2 and statuses[-2:] == ["accepted", "accepted"]
    accepted = _checks(store)[-1].content
    assert accepted["factory"]["construction"] == "ResNet(PreActBlock, [2,2,2,2])"
    newest = [ev for ev in store.load_evidence().values() if ev.kind == "claim_mapping"][-1]
    assert newest.content["architecture_feedback"]
    # read-only re-planning agrees with what was stored
    assert len(load_current_plans(store).plans) == 2


def test_a_second_rejection_stays_a_plan_failure(tmp_path: Path) -> None:
    store = _store(tmp_path)
    calls: list[int] = []

    def answer(system: str, prompt: str) -> str:
        calls.append(1)
        return json.dumps(_ns_mapping(None))  # never fixes it

    out = run_orchestrator(store, FakeLLM(answer))
    assert len(calls) == 2 and not out.plans
    final = [e for e in out.errors if not e.startswith("architecture check:")]
    assert sum("architecture_mismatch" in e and "use --model PreActResNet18" in e
               for e in final) == 2  # fmt: skip


def test_model_the_repo_lacks_is_not_planned_architecture_not_in_repo(tmp_path: Path) -> None:
    store = _store(tmp_path, model="DenseNet-BC-100")
    out = run_orchestrator(store, FakeLLM(lambda s, p: json.dumps(_ns_mapping(None))))
    assert not out.plans
    reasons = [e for e in out.errors if "not_planned: architecture_not_in_repo" in e]
    assert len(reasons) == 2 and "(DenseNet)" in reasons[0]
    assert {c.content["status"] for c in _checks(store)} == {"not_in_repo"}


def test_unresolvable_model_opens_unknown_architecture_and_caps(tmp_path: Path) -> None:
    files = {"models/__init__.py": "from .zoo import build\n",
             "models/zoo.py": "def build():\n    return make()\n"}  # fmt: skip
    train = TRAIN_NS.replace("default='ResNet18'", "default='build'")
    store = _make_store(tmp_path, train, extra_files=files, spec_data=_spec("PreAct ResNet-18"),
                        readme=README_NS)  # fmt: skip
    out = run_orchestrator(store, FakeLLM(lambda s, p: json.dumps(_ns_mapping(None))))
    assert out.ok, out.errors  # not blocked
    for p in out.plans:
        assert "unk:architecture" in p.plan.depends_on_unknowns and p.fidelity == "inferred"
    events = store.load_events()
    [opened] = [e for e in events if isinstance(e, UnknownOpened)
                and e.unknown_id == "unk:architecture"]  # fmt: skip
    assumed = {(e.unknown_id, e.value) for e in events if isinstance(e, Assumption)}
    assert ("unk:architecture", "build") in assumed
    assert fold_unknowns(events, store.load_evidence())["unk:architecture"].status == "open"
    assert {c.content["status"] for c in _checks(store)} == {"unknown"}
    assert len(load_current_plans(store).plans) == 2  # stable on re-plan
    run_orchestrator(store, FakeLLM(lambda s, p: json.dumps(_ns_mapping(None))))
    reopened = [e for e in store.load_events() if isinstance(e, UnknownOpened)
                and e.unknown_id == "unk:architecture"]  # fmt: skip
    assert reopened == [opened]  # opened once


def test_baseline_mapper_gets_the_same_check(tmp_path: Path) -> None:
    store = _store(tmp_path)
    out = run_orchestrator(store, rule_mapper=baseline_rule_mapping)
    assert not out.plans  # the rules keep the default ResNet18: rejected, no LLM to retry
    assert sum("architecture_mismatch" in e and "use --model PreActResNet18" in e
               for e in out.errors) == 2  # fmt: skip
    assert {c.content["status"] for c in _checks(store)} == {"rejected"}
