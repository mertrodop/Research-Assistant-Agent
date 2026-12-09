"""The SYNTHETIC evals/toy_critic fixture must not leak its bug: the critic's initial prompt
(single and react), built from the real fixture files, names neither the helper's current
keys nor its version. Only utils/metrics.py (reachable through the ReAct tools) names them."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reproducer.domain.traceback_parse import Frame, ParsedTraceback
from reproducer.graph.nodes.critic import CriticMode, run_critic
from reproducer.providers.llm import FakeLLM

TOY = Path(__file__).resolve().parents[1] / "evals" / "toy_critic"
REPO = TOY / "toyrepo"
LEAKS = ("num_correct", "num_seen", "v2")
COMMAND = "python train.py --dataset toyC --epochs 1"
METRIC = 'print("test_acc: %.3f" % (test_acc), flush=True)  # noqa: UP031 (printf metric line)'


def _repo_files() -> frozenset[str]:
    return frozenset(p.relative_to(REPO).as_posix() for p in REPO.rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts)  # fmt: skip


def _bug_line() -> tuple[int, str]:
    lines = (REPO / "train.py").read_text().splitlines()
    n = next(i for i, ln in enumerate(lines, start=1) if 'stats["correct"]' in ln)
    return n, lines[n - 1]


def _traceback() -> ParsedTraceback:
    """The traceback the smoke run produces (same shape as runs/toy_critic_single)."""
    n, code = _bug_line()
    raw = ("Traceback (most recent call last):\n"
           f'  File "train.py", line {n}, in <module>\n    {code.strip()}\n'
           "KeyError: 'correct'")  # fmt: skip
    frame = Frame(file="train.py", line=n, func="<module>")
    return ParsedTraceback(exc_type="KeyError", message="'correct'", frames=(frame,),
                           repo_frame=frame, raw=raw)  # fmt: skip


def _fix() -> dict[str, object]:
    n, code = _bug_line()
    new = code.replace('"correct"', '"num_correct"').replace('"total"', '"num_seen"')
    edit = {"start_line": n, "end_line": n, "original": code, "replacement": new}
    return {"file": "train.py", "rationale": "use the helper's keys", "edits": [edit]}


def test_only_the_helper_names_the_keys() -> None:
    for path in sorted(REPO.rglob("*")) + [TOY / "README.md", TOY / "spec.json"]:
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        text = path.read_text()
        leaked = [s for s in ("num_correct", "num_seen") if s in text]
        assert leaked == [] or path == REPO / "utils" / "metrics.py", (path, leaked)
    train = (REPO / "train.py").read_text()
    assert not [s for s in LEAKS if s in train]


@pytest.mark.parametrize("mode", ["single", "react"])
def test_initial_critic_prompt_does_not_leak_the_fix(mode: CriticMode) -> None:
    before = {p: p.read_bytes() for p in REPO.rglob("*") if p.is_file()}
    llm = FakeLLM([json.dumps(_fix())] * 3, tool_script=[("submit_patch", _fix())])
    out = run_critic(llm, traceback=_traceback(), command=COMMAND, clone_dir=REPO,
                     repo_files=_repo_files(), metric_line_texts={"train.py": [METRIC]},
                     mode=mode)  # fmt: skip
    assert out.status == "patched"  # the prompts below are the ones the model really got
    if mode == "single":
        assert llm.chats == []
        system, prompt = llm.prompts[0]
        initial = system + "\n" + prompt
    else:
        messages, tools = llm.chats[0]
        initial = "\n".join(str(m["content"]) for m in messages) + json.dumps(tools)
    assert 'stats["correct"]' in initial and ">>" in initial  # the real window is in it
    assert [s for s in LEAKS if s in initial] == []
    assert {p: p.read_bytes() for p in REPO.rglob("*") if p.is_file()} == before


def test_ungated_critic_still_holds_a_flagged_patch(tmp_path: Path) -> None:
    """make_critic_fn(approval=None) is fail-closed: the toy fix edits the line that computes
    test_acc, so with no approver it is rejected. Attended (explicitly), it is held as
    awaiting approval (never applied); an explicit approval applies it."""
    from reproducer.domain.approval import ApprovalPolicy, approval_decision_evidence
    from reproducer.graph.nodes.critic import make_critic_fn
    from reproducer.providers.llm import Budget, MeteredLLM
    from reproducer.providers.store import RunStore

    store = RunStore(tmp_path / "out")

    def make(script: list[str], approval: object = None, st: RunStore = store):  # type: ignore[no-untyped-def]
        return make_critic_fn(lambda: MeteredLLM(FakeLLM(script), Budget(), "critic"), st,
                              clone_dir=REPO, repo_files=_repo_files(),
                              metric_texts={"train.py": [METRIC]}, approval=approval,  # type: ignore[arg-type]
                              trigger_ids=("e" * 64,), mode="single")  # fmt: skip

    closed = RunStore(tmp_path / "closed")
    shut = make([json.dumps(_fix())], None, closed)(_traceback(), COMMAND, (), None, ())
    assert shut.status == "rejected" and shut.patch is None
    assert {e.kind for e in closed.load_evidence().values()} >= {"approval_auto_rejected"}

    attended = ApprovalPolicy(mode="off", unattended=False)
    out = make([json.dumps(_fix())], attended)(_traceback(), COMMAND, (), None, ())
    assert out.status == "awaiting_approval" and out.patch is None
    (req,) = [e for e in store.load_evidence().values() if e.kind == "approval_request"]
    assert req.content["detail"]["metric_lines_touched"]["lines"] == [_bug_line()[0]]

    store.append_evidence(approval_decision_evidence(req, "approved", "matches the helper"))
    again = make([], attended)(_traceback(), COMMAND, (), None, ())  # stored: no LLM call
    assert again.status == "patched" and again.patch is not None and again.patch.flagged
