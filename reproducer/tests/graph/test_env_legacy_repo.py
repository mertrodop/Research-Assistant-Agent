"""A Random-Erasing-shaped repo: no requirements file, imports only in a legacy-syntax
script. Subtask A cites the script's import lines; env planning re-validates those citations
against the script's digest evidence ("head") and leaves the packages unpinned. Plus the
env_builds counter on a planning failure."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from test_configure_graph import ANSWERS, URL, _git, fake_llm_for

from reproducer.domain.contracts import EnvSpec
from reproducer.graph.build import build_configure_graph
from reproducer.graph.nodes.env import env_node, plan_env, stored_env_spec
from reproducer.graph.nodes.subtasks import citable_text
from reproducer.providers.git import clone_repo
from reproducer.providers.llm import Budget, FakeLLM, MeteredLLM
from reproducer.providers.store import RunStore

TRAIN = """'''Training script'''
from __future__ import print_function
import argparse
import torch
import torchvision.datasets as datasets
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--epochs', default=300, type=int)
args = parser.parse_args()

def train(x):
    return x.cuda(async=True)

if __name__ == '__main__':
    train(np.zeros(2))
"""
README = "# demo\n\n    python train.py --epochs 3\n"
IMPORTS = {
    "torch": "import torch",
    "torchvision": "import torchvision.datasets as datasets",
    "numpy": "import numpy as np",
}


def _configured(tmp_path: Path) -> tuple[Path, RunStore]:
    src = tmp_path / "src"
    src.mkdir()
    (src / "README.md").write_text(README)
    (src / "train.py").write_text(TRAIN)
    _git(src, "init", "-q", "-b", "main")
    _git(src, "add", "-A")
    _git(src, "commit", "-q", "-m", "init")
    out = tmp_path / "runs" / "proj"
    clone_repo(src.as_uri(), out / "repo")

    budget = Budget()
    base = fake_llm_for(ANSWERS, budget)

    def answer(node: str, prompt: str) -> Any:
        ids = dict(re.findall(r"## (\S+) \[(E\d+)\]", prompt))  # path -> alias
        if node == "subtask_a":  # what the model did: cite the import lines of the script
            return {
                "packages": [
                    {"name": n, "version": None,
                     "citation": {"evidence_id": ids["train.py"], "quote": q}}
                    for n, q in IMPORTS.items()
                ],
                "gpu_required": None,  # CPU-only plan in the test (no GPU query)
                "unknowns": [],
            }  # fmt: skip
        (alias, line), *_ = re.findall(r'- \[(E\d+)\] "(.*)"', prompt)
        example = {"evidence_id": alias, "quote": line}
        return {"entrypoints": [{"path": "train.py", "kind": "train", "example": example}]}

    def llm_for(node: str) -> MeteredLLM:
        if node not in ("subtask_a", "subtask_b"):
            return base(node)
        return MeteredLLM(FakeLLM(lambda s, p: json.dumps(answer(node, p))), budget, node)

    store = RunStore(out)
    final = build_configure_graph({"store": store, "llm_for": llm_for, "budget": budget}).invoke(
        {
            "out_dir": str(out),
            "repo_url": URL,
            "commit": None,
            "max_chars": 12_000,
            "max_tokens": 1_500,
            "status": "running",
            "configure_attempts": 0,
        }
    )
    assert final["status"] == "configured", final["outcomes"]
    return out, store


def test_import_citations_into_a_digest_revalidate_in_env_planning(tmp_path: Path) -> None:
    out, store = _configured(tmp_path)
    evidence = store.load_evidence()
    spec_ev = stored_env_spec(store)
    (cited,) = spec_ev.links
    src = evidence[cited]
    # the cited record is the script's own observed source evidence: a digest, no "text"
    assert (src.kind, src.locator, src.confidence) == ("repo_file", "train.py", "observed")
    assert "text" not in src.content and isinstance(src.content["head"], str)
    assert citable_text(src) == src.content["head"]
    for quote in IMPORTS.values():
        assert f"\n{quote}\n" in src.content["head"]  # an exact source line

    planned = plan_env(out, True, gpu_query=lambda: None)  # raised "quote not found" before
    env = EnvSpec.model_validate(
        {k: v for k, v in spec_ev.content.items()
         if k not in ("gate_attempts", "model", "code_version")},
        context={"texts": {cited: citable_text(src)}, "evidence_ids": frozenset({cited}),
                 "aliases": {}, "evidence_kinds": {cited: src.kind},
                 "allowed_unknowns": frozenset()},
    )  # fmt: skip
    assert [(p.name, p.version) for p in env.packages] == [(n, None) for n in IMPORTS]
    assert all(p.citation is not None and p.citation.evidence_id == cited for p in env.packages)
    assert [p.citation.quote for p in env.packages] == list(IMPORTS.values())  # type: ignore[union-attr]
    unpinned = {a.name for a in planned.plan.assumptions if a.value is None}
    assert "unpinned:numpy" in unpinned  # stated without a version -> pip resolves
    assert "numpy" in planned.plan.pip_packages


def test_citable_text_rules(tmp_path: Path) -> None:
    out, store = _configured(tmp_path)
    ev = store.load_evidence()
    readme = next(e for e in ev.values() if e.kind == "readme")
    assert citable_text(readme) == readme.content["text"]
    inv = next(e for e in ev.values() if e.locator == "inventory")
    assert citable_text(inv) == ""


def test_planning_failure_counts_no_build(tmp_path: Path) -> None:
    built: list[Any] = []

    def failing_plan(out: Path, cpu_only: bool) -> Any:
        raise ValueError("quote not found")

    deps = {
        "store": RunStore(tmp_path),
        "plan_env": failing_plan,
        "build_image": lambda *a, **k: built.append(a),
        "image_size": lambda tag: None,
    }
    upd = env_node({"out_dir": str(tmp_path), "env_builds": 0}, deps)
    assert upd["setup_status"] == "env_failed" and upd["env_builds"] == 0 and built == []
    upd = env_node({"out_dir": str(tmp_path), "env_builds": 1}, deps)
    assert upd["env_builds"] == 1  # an earlier real build still counts
