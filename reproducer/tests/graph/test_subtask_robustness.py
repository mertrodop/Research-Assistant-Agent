"""Legacy-syntax entrypoints, B fail-fast, the gate's repeat guard, the subtask fallback (D58)
and the configure failure reason (offline: FakeLLM, local fixture repos)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict
from test_configure_graph import ANSWERS, URL, _git, fake_llm_for

from reproducer.graph.build import build_configure_graph
from reproducer.graph.gate import gated_call
from reproducer.graph.nodes.persist import persist
from reproducer.graph.nodes.subtasks import (
    candidate_entrypoints,
    command_evidence,
    facts_to_evidence,
    find_example_commands,
    load_repo_facts,
)
from reproducer.graph.state import SubtaskSummary
from reproducer.providers.git import clone_repo
from reproducer.providers.llm import Budget, FakeLLM, MeteredLLM, fallback_llm_for_node
from reproducer.providers.store import RunStore

# x.cuda(async=True): `async` is a keyword since Python 3.7, so plain ast.parse fails
LEGACY = (
    "import argparse\n"
    "parser = argparse.ArgumentParser()\n"
    "parser.add_argument('-d', '--dataset', default='cifar10', type=str)\n"
    "parser.add_argument('--epochs', default=300, type=int)\n"
    "parser.add_argument('--p', default=0, type=float, help='Random Erasing probability')\n"
    "args = parser.parse_args()\n"
    "def train(x):\n"
    "    return x.cuda(async=True)\n"
    "if __name__ == '__main__':\n"
    "    train(args)\n"
)
PY2 = "import argparse\np = argparse.ArgumentParser()\nprint 'hello'\n"
README = "# demo\n\n    ```\n    python old.py --dataset cifar10 --epochs 3 --p 0.5\n    ```\n"


# --- 1. legacy syntax -------------------------------------------------------------------------


def test_legacy_syntax_file_becomes_a_candidate_with_all_options() -> None:
    scan = candidate_entrypoints({"old.py": LEGACY, "py2.py": PY2})
    (c,) = scan.candidates
    assert c.path == "old.py" and c.uses_argparse and c.has_main_guard
    assert c.arg_names == ("-d", "--dataset", "--epochs", "--p")
    assert [a.dest for a in c.arguments] == ["dataset", "epochs", "p"]
    assert scan.legacy_syntax == ("old.py",)
    assert list(scan.unparsable) == ["py2.py"]  # Python 2 still fails the 3.6 grammar too


def test_modern_file_needs_no_fallback() -> None:
    modern = LEGACY.replace("async=True", "non_blocking=True")
    scan = candidate_entrypoints({"new.py": modern})
    assert [c.path for c in scan.candidates] == ["new.py"] and scan.legacy_syntax == ()


def test_legacy_flag_is_additive_in_parsed_evidence() -> None:
    (c,) = candidate_entrypoints({"old.py": LEGACY}).candidates
    kw: dict[str, Any] = {"source": "repo:o/r@x", "path": "old.py", "parser": "entrypoint"}
    plain = facts_to_evidence(result=c, source_evidence_id="a" * 64, **kw)
    flagged = facts_to_evidence(result=c, source_evidence_id="a" * 64, legacy_syntax=True, **kw)
    assert "legacy_syntax" not in plain.content  # absent -> the id is what it always was
    assert flagged.content["legacy_syntax"] is True and flagged.evidence_id != plain.evidence_id
    _, scan = load_repo_facts({flagged.evidence_id: flagged})
    assert scan.legacy_syntax == ("old.py",) and [x.path for x in scan.candidates] == ["old.py"]


def test_readme_commands_found_for_a_legacy_file() -> None:
    scan = candidate_entrypoints({"old.py": LEGACY})
    (cmd,) = find_example_commands({"README.md": README}, {c.path for c in scan.candidates})
    assert (cmd.path, cmd.line) == ("old.py", "python old.py --dataset cifar10 --epochs 3 --p 0.5")


# --- configure graph on fixture repos ----------------------------------------------------------


def _repo(tmp_path: Path, files: dict[str, str]) -> Path:
    src = tmp_path / "src"
    src.mkdir()
    for name, text in files.items():
        (src / name).write_text(text)
    _git(src, "init", "-q", "-b", "main")
    _git(src, "add", "-A")
    _git(src, "commit", "-q", "-m", "init")
    out = tmp_path / "runs" / "proj"
    clone_repo(src.as_uri(), out / "repo")
    return out


def _run(
    out: Path,
    answers: dict[str, Callable[[dict[str, str]], Any]],
    fallback: Callable[[str], MeteredLLM | None] | None = None,
) -> dict[str, Any]:
    budget = Budget()
    deps: dict[str, Any] = {
        "store": RunStore(out),
        "llm_for": fake_llm_for(answers, budget),
        "budget": budget,
    }
    if fallback is not None:
        deps["llm_fallback_for"] = fallback
    return build_configure_graph(deps).invoke(  # type: ignore[arg-type]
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


def _outcome(final: dict[str, Any], kind: str) -> SubtaskSummary:
    return next(o for o in final["outcomes"] if o.kind == kind)


BASE = {"requirements.txt": "numpy\n"}


def test_legacy_entrypoint_configures_with_its_verified_command(tmp_path: Path) -> None:
    out = _repo(tmp_path, {**BASE, "README.md": README, "old.py": LEGACY})
    seen: list[str] = []

    def answer_b(ids: dict[str, str]) -> Any:
        return {"entrypoints": [{"path": "old.py", "kind": "train", "example": seen[0]}]}

    def respond(system: str, prompt: str) -> str:  # cites the verified command shown by code
        (alias, line), *_ = re.findall(r'- \[(E\d+)\] "(.*)"', prompt)
        seen.append({"evidence_id": alias, "quote": line})  # type: ignore[arg-type]
        return json.dumps(answer_b({}))

    budget = Budget()
    base = fake_llm_for(ANSWERS, budget)

    def llm_for(node: str) -> MeteredLLM:
        return MeteredLLM(FakeLLM(respond), budget, node) if node == "subtask_b" else base(node)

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
        }  # fmt: skip
    )
    assert final["status"] == "configured", final["outcomes"]
    ev = store.load_evidence()
    parsed = next(e for e in ev.values() if e.locator == "old.py#parsed")
    assert parsed.content["legacy_syntax"] is True
    assert len(parsed.content["result"]["arguments"]) == 3
    (cmds,) = command_evidence(ev)
    assert [c["line"] for c in cmds.content["result"]] == [
        "python old.py --dataset cifar10 --epochs 3 --p 0.5"
    ]
    (b,) = [e for e in ev.values() if e.kind == "entrypoints"]
    assert b.content["entrypoints"][0]["args_used"] == ["--dataset", "--epochs", "--p"]
    assert b.content["model"] == "fake:fake"


# --- 2. fail fast ---------------------------------------------------------------------------


def test_b_fails_in_code_when_a_readme_command_runs_an_unparsable_file(tmp_path: Path) -> None:
    readme = "# demo\n\n    python py2.py --epochs 3\n"
    out = _repo(tmp_path, {**BASE, "README.md": readme, "py2.py": PY2})
    final = _run(out, ANSWERS)
    b = _outcome(final, "B")
    assert not b.ok and b.attempts == 0 and b.tokens == 0
    (err,) = b.errors
    assert err.startswith("unparsable entrypoint py2.py: SyntaxError")
    assert "run by README.md: python py2.py --epochs 3" in err
    nodes = [r.node for r in RunStore(out).load_call_records()]
    assert "subtask_b" not in nodes and sorted(nodes) == ["subtask_a", "subtask_c"]
    assert final["failure_reason"].startswith("subtask B failed: unparsable entrypoint py2.py")


def test_unparsable_file_not_run_by_any_command_does_not_block_b(tmp_path: Path) -> None:
    train = (
        "import argparse\np = argparse.ArgumentParser()\np.add_argument('--epochs')\n"
        "if __name__ == '__main__':\n    p.parse_args()\n"
    )
    out = _repo(tmp_path, {**BASE, "README.md": "# demo\n", "py2.py": PY2, "train.py": train})
    final = _run(out, ANSWERS)
    assert _outcome(final, "B").ok and final["status"] == "configured"
    assert "failure_reason" not in final


# --- 3. repeat guard --------------------------------------------------------------------------


class Name(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str


def test_identical_retry_prompt_is_not_sent() -> None:
    llm = MeteredLLM(FakeLLM(['{"bad": 1}'] * 3), Budget(), "n")
    r = gated_call(llm, system="s", prompt="p", schema=Name, context={}, max_tokens=10,
                   required_context=())  # fmt: skip
    assert not r.ok and r.repeated_prompt
    assert r.attempts == 2 and len(r.errors) == 2 and len(llm.records()) == 2
    shas = [rec.prompt_sha256 for rec in llm.records()]
    assert shas[0] != shas[1]  # 1st retry differs (it carries the feedback); 2nd would not


def test_changing_answers_still_get_every_retry() -> None:
    llm = MeteredLLM(FakeLLM(['{"bad": 1}', '{"bad": 2}', '{"bad": 3}']), Budget(), "n")
    r = gated_call(llm, system="s", prompt="p", schema=Name, context={}, max_tokens=10,
                   required_context=())  # fmt: skip
    assert not r.ok and not r.repeated_prompt and r.attempts == 3 and len(llm.records()) == 3


# --- 4. fallback (D58) ------------------------------------------------------------------------


BAD_B: dict[str, Callable[[dict[str, str]], Any]] = {
    **ANSWERS,
    "subtask_b": lambda ids: {"entrypoints": [{"path": "nope.py", "kind": "train"}]},
}
TRAIN = (
    "import argparse\np = argparse.ArgumentParser()\np.add_argument('--epochs')\n"
    "if __name__ == '__main__':\n    p.parse_args()\n"
)


def test_failed_subtask_runs_once_more_with_the_fallback_model(tmp_path: Path) -> None:
    out = _repo(tmp_path, {**BASE, "README.md": "# demo\n", "train.py": TRAIN})
    budget = Budget()
    asked: list[str] = []

    def fallback(node: str) -> MeteredLLM | None:
        asked.append(node)
        good = json.dumps(ANSWERS["subtask_b"]({}))
        inner = FakeLLM([good])
        inner.model = "big-model"  # type: ignore[attr-defined]
        return MeteredLLM(inner, budget, node)

    final = _run(out, BAD_B, fallback)
    assert asked == ["subtask_b"]  # only the failed subtask falls back
    b = _outcome(final, "B")
    assert b.ok and b.attempts == 2 + 1 and len(b.errors) == 2  # 2 local (repeat guard) + 1
    assert final["status"] == "configured"
    store = RunStore(out)
    (ev,) = [e for e in store.load_evidence().values() if e.kind == "entrypoints"]
    assert ev.content["model"] == "fake:big-model"
    assert [r.node for r in store.load_call_records()].count("subtask_b") == 3


def test_no_fallback_configured_keeps_the_failure(tmp_path: Path) -> None:
    out = _repo(tmp_path, {**BASE, "README.md": "# demo\n", "train.py": TRAIN})
    final = _run(out, BAD_B, lambda node: None)
    assert not _outcome(final, "B").ok and final["status"] == "configure_failed"


def test_fallback_llm_for_node_reads_the_env() -> None:
    assert fallback_llm_for_node("subtask_b", Budget(), env={}) is None
    llm = fallback_llm_for_node(
        "subtask_b", Budget(), env={"REPRODUCER_LLM_SUBTASK_B_FALLBACK": "fake:x"}
    )
    assert isinstance(llm, MeteredLLM) and llm.node == "subtask_b"


# --- 5. failure reason + gate errors in telemetry ----------------------------------------------


def test_failure_reason_names_the_first_failed_subtask_and_its_last_error(
    tmp_path: Path,
) -> None:
    out = _repo(tmp_path, {**BASE, "README.md": "# demo\n", "train.py": TRAIN})
    final = _run(out, BAD_B)
    assert final["status"] == "configure_failed"
    assert final["failure_reason"] == (
        "subtask B failed: entrypoints.0.path: Value error, file not in repo: 'nope.py'"
    )
    lines = [json.loads(x) for x in (out / "llm_calls.jsonl").read_text().splitlines()]
    b = [x for x in lines if x["node"] == "subtask_b"]
    assert len(b) == 2 and all("file not in repo: 'nope.py'" in x["gate_error"] for x in b)
    assert all("gate_error" not in x for x in lines if x["node"] != "subtask_b")  # accepted


def test_persist_failure_reason_order_and_ok(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "o")

    def s(kind: str, ok: bool, *errors: str) -> SubtaskSummary:
        return SubtaskSummary(kind=kind, ok=ok, attempts=1, tokens=0, latency_s=0.0,  # type: ignore[arg-type]
                              errors=errors)  # fmt: skip

    deps = {"store": store}
    upd = persist({"outcomes": [s("C", False, "c err"), s("A", True), s("B", False, "x", "y\nz")]},
                  deps)  # fmt: skip
    assert upd["failure_reason"] == "subtask B failed: y"
    ok = persist({"outcomes": [s("A", True), s("B", True), s("C", True)]}, deps)
    assert ok["status"] == "configured" and "failure_reason" not in ok


def test_call_record_line_unchanged_without_gate_error(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "o")
    llm = MeteredLLM(FakeLLM(["{}"]), Budget(), "n", on_record=store.append_call_record)
    llm.complete("s", "p", max_tokens=5)
    (line,) = (tmp_path / "o" / "llm_calls.jsonl").read_text().splitlines()
    assert set(json.loads(line)) == {
        "node", "backend", "model", "input_tokens", "output_tokens", "latency_s", "prompt_sha256",
    }  # fmt: skip


def test_zero_candidates_make_no_llm_call_and_leave_claims_open(tmp_path: Path) -> None:
    from reproducer.domain.contracts import ResultClaim
    from reproducer.domain.ledger import unplanned_ledger

    modules = {"utils.py": "def f(x):\n    return x\n", "model.py": "class M:\n    pass\n"}
    out = _repo(tmp_path, {**BASE, "README.md": "# demo\n", **modules})
    final = _run(out, ANSWERS)
    b = _outcome(final, "B")
    assert not b.ok and b.attempts == 0 and b.tokens == 0
    assert b.errors[0].startswith("no_entrypoint: 0 entrypoint candidates")
    store = RunStore(out)
    nodes = [r.node for r in store.load_call_records()]
    assert "subtask_b" not in nodes  # 0 candidates -> 0 LLM calls for B
    ev = store.load_evidence()
    (ne,) = [e for e in ev.values() if e.kind == "no_entrypoint"]
    inv = next(e for e in ev.values() if e.locator == "inventory")
    assert ne.links == (inv.evidence_id,) and ne.authority == "rule"
    claim = ResultClaim(claim_id="c", metric="acc", value=1.0, dataset="d", split="test",
                        setting="s", location="Table 1", quote="q")  # fmt: skip
    led = unplanned_ledger([claim], list(ev.values()), {})
    assert led["c"].status == "open"
    assert led["c"].status_reason.startswith("not_planned: no_entrypoint")
    assert inv.evidence_id in led["c"].evidence_ids
