"""Approved critic patches across invocations (graph/nodes/critic.resume_approved, the fold's
revert attribution, request reuse): the runs/mixup_attended pattern. Two patches, each needing
a human (L_TRAIN then L_TEST), across three invocations, with the setup-graph fakes."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from test_setup_graph import Fakes, _git, _patch, run_setup

from reproducer.domain.approval import approval_decision_evidence, pending_requests
from reproducer.domain.evidence import make_evidence
from reproducer.graph.nodes.critic import (
    REVERT_IGNORED,
    critic_request_evidence,
    critic_revert_evidence,
    duplicate_request,
    fold_critic_state,
    patch_from_request,
)
from reproducer.graph.nodes.smoke import PROBE_OK
from reproducer.graph.routing import final_setup_status
from reproducer.providers.git import clone_repo
from reproducer.providers.store import RunStore

TRAIN = (
    "import argparse\n"
    "p = argparse.ArgumentParser()\n"
    "p.add_argument('--epochs', type=int, default=10)\n"
    "args = p.parse_args()\n"
    "import torch\n"
    "\n"
    "\n"
    "def train():\n"
    "    loss = torch.tensor(1.5)\n"
    "    train_loss = loss.data[0]\n"
    "    return train_loss\n"
    "\n"
    "\n"
    "def test():\n"
    "    loss = torch.tensor(0.5)\n"
    "    test_loss = loss.data[0]\n"
    "    return test_loss\n"
    "\n"
    "\n"
    "train()\n"
    "test()\n"
    "print('test_acc: %.3f' % (0.96))\n"
)
LINES = TRAIN.split("\n")
L_TRAIN = LINES.index("    train_loss = loss.data[0]") + 1
L_TEST = LINES.index("    test_loss = loss.data[0]") + 1
SPEC = {
    "code_links": ["https://github.com/org/proj"],
    "datasets": ["CIFAR-10"],
    "claims": [
        {"claim_id": "c1", "metric": "test_acc", "value": 96.0, "dataset": "CIFAR-10",
         "split": "test", "setting": "s", "location": "Table 1", "quote": "96.0"}
    ],
    "setup": [{"name": "batch_size", "value": None, "location": "Sec 4", "quote": "q"}],
}  # fmt: skip
MSG = "invalid index of a 0-dim tensor. Use `tensor.item()` in Python"


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    src = tmp_path / "src"
    (src / "scripts").mkdir(parents=True)
    (src / "README.md").write_text("# demo\n")
    (src / "requirements.txt").write_text("numpy\n")
    (src / "train.py").write_text(TRAIN)
    (src / "scripts" / "run.sh").write_text("python train.py --epochs 3\n")
    _git(src, "init", "-q", "-b", "main")
    _git(src, "add", "-A")
    _git(src, "commit", "-q", "-m", "init")
    out = tmp_path / "runs" / "proj"
    clone_repo(src.as_uri(), out / "repo")
    spec = tmp_path / "evals" / "proj" / "spec.json"
    spec.parent.mkdir(parents=True)
    spec.write_text(json.dumps(SPEC))
    return out, spec


def _scenario(stage: str, image: str, work: Path, n: int) -> tuple[int, str]:
    """The first `.data[0]` line of the per-run copy fails (mixup: train() L158, then
    test() L188); none left -> the run passes."""
    if stage == "probe":
        return 0, PROBE_OK
    if stage == "imports":
        return 0, "REPRODUCER_IMPORTS {}"
    if stage == "run":
        lines = (work / "train.py").read_text().split("\n")
        for i, ln in enumerate(lines, 1):
            if ".data[0]" in ln:
                func = "train" if i < L_TEST else "test"
                return 1, ("Traceback (most recent call last):\n"
                           f'  File "/work/train.py", line {i}, in {func}\n'
                           f"    {ln.strip()}\n"
                           f"IndexError: {MSG}\n")  # fmt: skip
    return 0, "1/1 epoch\ntest_acc: 0.960\n"


def _item_patch(prompt: str, n: int) -> str:
    line = int(re.search(r"innermost repo frame is line (\d+)", prompt).group(1))  # type: ignore[union-attr]
    src = re.search(rf"^\s*>>\s+{line}\| (.*)$", prompt, re.MULTILINE).group(1)  # type: ignore[union-attr]
    return _patch(line, src, src.replace(".data[0]", ".item()"))


def _noop_patch(prompt: str, n: int) -> str:
    """Valid but ineffective: a comment on the failing line."""
    line = int(re.search(r"innermost repo frame is line (\d+)", prompt).group(1))  # type: ignore[union-attr]
    src = re.search(rf"^\s*>>\s+{line}\| (.*)$", prompt, re.MULTILINE).group(1)  # type: ignore[union-attr]
    return _patch(line, src, src + f"  # try {n}")


def _gated(critic: Any = _item_patch) -> Fakes:
    return Fakes(_scenario, critic=critic, approval="default")  # every patch: a human


def _ev(out: Path, kind: str) -> list[Any]:
    return [e for e in RunStore(out).load_evidence().values() if e.kind == kind]


def _decide(out: Path, decision: str = "approved") -> str:
    store = RunStore(out)
    (req,) = pending_requests(store.load_evidence())
    store.append_evidence(approval_decision_evidence(req, decision, "ok"))  # type: ignore[arg-type]
    return req.evidence_id


def _digests(out: Path) -> list[str]:
    return [str(e.content["input_digest"]) for e in _ev(out, "smoke_result")]


def test_two_approved_patches_are_applied_on_resume_before_the_smoke(tmp_path: Path) -> None:
    out, spec = _fixture(tmp_path)
    first = _gated()
    final = run_setup(out, spec, first)  # invocation 1: L_TRAIN -> request 1
    assert final_setup_status(final) == "awaiting_approval" and len(first.critic_prompts) == 1
    r1 = _decide(out)

    second = _gated()
    final = run_setup(out, spec, second)  # invocation 2: patch 1 BEFORE the smoke
    assert final_setup_status(final) == "awaiting_approval"
    d = _digests(out)
    assert len(d) == 2 and d[1] != d[0]  # the run had the approved patch
    (s2,) = [e for e in _ev(out, "smoke_result")][1:]
    assert f"train.py:test:{L_TEST}" in s2.content["signature"]  # the failure moved on
    assert len(second.critic_prompts) == 1 and f"line {L_TEST}" in second.critic_prompts[0]
    (p1,) = _ev(out, "critic_patch")
    assert p1.content["request_id"] == r1 and p1.links == (r1,)
    r2 = _decide(out)

    third = _gated()
    final = run_setup(out, spec, third)  # invocation 3: patch 2 before the smoke: it passes
    assert final_setup_status(final) == "ready", final.get("stop_detail")
    assert third.critic_prompts == []
    d = _digests(out)
    assert len(d) == 3 and len(set(d)) == 3
    assert [s.signal for s in final["smoke_log"]] == ["passed_exit0"]
    assert [p.request_id for p in final["critic_state"].stack] == [r1, r2]
    assert not _ev(out, "critic_revert") and len(_ev(out, "approval_request")) == 2


def test_a_patch_after_which_the_failure_changed_is_never_reverted_later(tmp_path: Path) -> None:
    """Invocation 3 without a decision on request 2: the same L_TEST failure as the newest
    stored run. Patch 1 was judged by that run (L_TRAIN -> L_TEST): never pending again, never
    reverted; the pending request is reused, no new LLM call, no new request."""
    out, spec = _fixture(tmp_path)
    run_setup(out, spec, _gated())
    _decide(out)
    run_setup(out, spec, _gated())
    again = _gated()
    final = run_setup(out, spec, again)
    assert final_setup_status(final) == "awaiting_approval"
    assert not _ev(out, "critic_revert") and again.critic_prompts == []
    assert len(_ev(out, "approval_request")) == 2 and len(final["critic_state"].stack) == 1
    assert fold_critic_state(RunStore(out).load_evidence().values()).pending is None


def test_a_human_approved_patch_is_never_reverted_by_a_rule(tmp_path: Path) -> None:
    """An approved patch that leaves its failure unchanged stays on the stack; a revert
    request (origin revert, a human only) is filed instead of a critic_revert."""
    out, spec = _fixture(tmp_path)
    run_setup(out, spec, _gated(_noop_patch))
    r1 = _decide(out)
    final = run_setup(out, spec, _gated(_noop_patch))
    assert not _ev(out, "critic_revert")
    assert [p.request_id for p in final["critic_state"].stack] == [r1]
    reverts = [r for r in _ev(out, "approval_request")
               if r.content["detail"].get("origin") == "revert"]  # fmt: skip
    (rev,) = reverts
    assert rev.content["detail"]["file"] == "train.py" and rev.evidence_id in {
        r.evidence_id for r in pending_requests(RunStore(out).load_evidence())}  # fmt: skip
    from reproducer.domain.approval import requires_human

    assert requires_human(rev.content) == "the patch reverts a human-approved patch"
    # the revert undoes exactly patch 1
    p1 = final["critic_state"].stack[0]
    undo = patch_from_request(rev)
    assert undo.edits[0].original == p1.edits[0].replacement + "\n"
    assert undo.edits[0].replacement == p1.edits[0].original + "\n"


def test_a_critic_diff_identical_to_a_request_reuses_it() -> None:
    from reproducer.domain.contracts import LineEdit
    from reproducer.domain.patching import unified_diff
    from reproducer.graph.nodes.critic import AppliedPatch

    before = TRAIN
    after = TRAIN.replace("    train_loss = loss.data[0]", "    train_loss = loss.item()")
    edit = LineEdit(start_line=L_TRAIN, end_line=L_TRAIN, original="    train_loss = loss.data[0]",
                    replacement="    train_loss = loss.item()")  # fmt: skip
    p = AppliedPatch(file="train.py", diff=unified_diff("train.py", before, after),
                     edits=(edit,), rationale="r", error_signature="s")  # fmt: skip
    req = critic_request_evidence(p, digest="d" * 64, source="repo:x@0", links=("e" * 64,),
                                  reason="")  # fmt: skip
    ev = {req.evidence_id: req}
    # the same change with other context lines (a 1-line context diff): the same request
    diff1 = unified_diff("train.py", before, after, context=1)
    other = AppliedPatch(file="train.py", diff=diff1, edits=(edit,), rationale="another",
                         error_signature="s2")  # fmt: skip
    assert duplicate_request(ev, other) == req  # pending: reused, no new request
    elsewhere = AppliedPatch(file="test.py", diff=diff1, edits=(edit,), rationale="r",
                             error_signature="s")  # fmt: skip
    assert duplicate_request(ev, elsewhere) is None
    ok = approval_decision_evidence(req, "approved", "fine")
    assert duplicate_request({**ev, ok.evidence_id: ok}, other) == req  # approved: reused
    no = approval_decision_evidence(req, "rejected", "no")
    assert duplicate_request({**ev, no.evidence_id: no}, other) is None  # rejected: not reused


def test_mixup_pattern_store_recovers_on_resume(tmp_path: Path) -> None:
    """runs/mixup_attended: patch 1 approved + applied (L_TRAIN -> L_TEST), request 2 approved,
    then (the old bug) a smoke without patch 2, a RULE revert of patch 1 and a duplicate
    request for patch 2. Resume: the revert is ignored (critic_revert_ignored appended, no
    evidence edited), both patches go on the stack, the smoke passes, no LLM call."""
    out, spec = _fixture(tmp_path)
    run_setup(out, spec, _gated())
    r1 = _decide(out)
    run_setup(out, spec, _gated())
    r2 = _decide(out)
    store = RunStore(out)
    evidence = store.load_evidence()
    (p1_ev,) = _ev(out, "critic_patch")
    last_smoke = _ev(out, "smoke_result")[-1]
    # the old bug's records, in mixup's order (evidence lines 53-55)
    p2 = patch_from_request(evidence[r2])
    dup = critic_request_evidence(p2, digest="7" * 64, source=last_smoke.source,
                                  links=evidence[r2].links, reason="dup")  # fmt: skip
    store.append_evidence(dup)
    stale = make_evidence(kind="smoke_result", source=last_smoke.source,
                          locator="smoke:stale", content={**last_smoke.content, "attempt": 3},
                          confidence="observed", authority="execution",
                          links=last_smoke.links)  # fmt: skip
    store.append_evidence(stale)
    p1 = fold_critic_state(evidence.values()).stack[0]
    store.append_evidence(critic_revert_evidence(p1, source=last_smoke.source,
                                                 patch_evidence_id=p1_ev.evidence_id,
                                                 smoke_evidence_id=stale.evidence_id))  # fmt: skip
    assert [p.patch_id for p in fold_critic_state(store.load_evidence().values()).stack] == [
        p1.patch_id]  # fmt: skip  # the rule revert of an approved patch does not count
    before = list(store.load_evidence())

    fakes = _gated()
    final = run_setup(out, spec, fakes)
    assert final_setup_status(final) == "ready", final.get("stop_detail")
    assert fakes.critic_prompts == []
    assert [p.request_id for p in final["critic_state"].stack] == [r1, r2]
    assert [s.signal for s in final["smoke_log"]] == ["passed_exit0"]
    (ign,) = _ev(out, REVERT_IGNORED)
    assert ign.content["patch_id"] == p1.patch_id and ign.content["request_id"] == r1
    after = list(store.load_evidence())
    assert after[: len(before)] == before  # append-only
    assert len(_ev(out, "approval_request")) == 3  # nothing new filed


def test_an_approved_patch_that_no_longer_applies_is_recorded_and_left_out(
    tmp_path: Path,
) -> None:
    from reproducer.domain.contracts import LineEdit
    from reproducer.domain.patching import unified_diff
    from reproducer.graph.nodes.critic import (
        NOT_APPLICABLE,
        AppliedPatch,
        CriticState,
        resume_approved,
    )

    out, spec = _fixture(tmp_path)
    run_setup(out, spec, _gated())
    r1 = _decide(out)  # approved: train_loss = loss.data[0] -> loss.item()
    store = RunStore(out)
    source = store.load_evidence()[r1].source
    # another patch on the stack already rewrote that line: the approved diff does not apply
    old, new = "    train_loss = loss.data[0]", "    train_loss = float(loss)"
    other = AppliedPatch(
        file="train.py", diff=unified_diff("train.py", TRAIN, TRAIN.replace(old, new)),
        edits=(LineEdit(start_line=L_TRAIN, end_line=L_TRAIN, original=old, replacement=new),),
        rationale="other", error_signature="s",
    )  # fmt: skip
    st0 = CriticState(stack=(other,))
    st, log = resume_approved(store, st0, source=source, clone_dir=out / "repo")
    assert st == st0  # left out; the run goes on with the stack as it was
    (rec,) = _ev(out, NOT_APPLICABLE)
    c = rec.content
    assert (c["request_id"], c["file"], c["stack"]) == (r1, "train.py", [other.patch_id])
    assert f"lines {L_TRAIN}-{L_TRAIN} no longer hold" in c["reason"] and rec.links == (r1,)
    assert any("does not apply" in m for m in log)
    resume_approved(store, st0, source=source, clone_dir=out / "repo")  # same state again
    assert len(_ev(out, NOT_APPLICABLE)) == 1  # recorded once
