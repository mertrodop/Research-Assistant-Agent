"""Support quotes of metric-protocol changes are verified against the stored evidence they cite
(graph/nodes/apply_lesson.py metric_protocol_support / support_quote_verified,
domain/grounding.py quote_in_evidence): an invented quote is no support and goes to the
human-only gate; a verbatim one (whitespace-normalized) is applied with quote_verified=true."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from reproducer.domain.approval import ApprovalPolicy, policy_from_env
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.grounding import quote_in_evidence
from reproducer.graph.nodes.apply_lesson import (
    REJECTED,
    ApplyOutcome,
    _metric_protocol_gate,
    metric_protocol_support,
    support_quote_verified,
)
from reproducer.providers.store import RunStore

SRC = "repo:toy@0"
CODE = (
    "import argparse\n"
    "parser = argparse.ArgumentParser()\n"
    "# the reported numbers are the best epoch over the run\n"
    "parser.add_argument('--epochs', default=3, type=int)\n"
)


def _code() -> Evidence:
    return make_evidence(kind="repo_file", source=SRC, locator="train.py",
                         content={"path": "train.py", "head": CODE}, confidence="observed",
                         authority="repo")  # fmt: skip


def _lesson(change: dict[str, Any]) -> Evidence:
    return make_evidence(kind="lesson", source=SRC, locator="lesson:toyA_err:trial1",
                         content={"claim_id": "toyA_err", "trial": 1,
                                  "lesson": {"step": "eval_protocol", "text": "x",
                                             "proposed_change": change}},
                         confidence="derived", authority="llm", links=("r" * 64,))  # fmt: skip


def _which_best(support: dict[str, Any] | None) -> dict[str, Any]:
    return {"kind": "eval_protocol", "target": "metric_source.which", "new_value": "best",
            "support": support, "rationale": "the best epoch matches"}  # fmt: skip


def _store(tmp_path: Path, *evs: Evidence) -> RunStore:
    store = RunStore(tmp_path / "out")
    for ev in evs:
        store.append_evidence(ev)
    return store


def test_quote_in_evidence_is_verbatim_modulo_whitespace() -> None:
    content = {"head": CODE, "path": "train.py"}
    assert quote_in_evidence("the reported   numbers are\nthe best epoch", content)
    assert not quote_in_evidence("The reported numbers are the best epoch", content)  # case
    assert not quote_in_evidence("train.py", content)  # metadata is not source text
    assert not quote_in_evidence("   ", content)
    rows = {"result": [{"line": "optimizer = SGD(lr=0.1)"}, {"line": "best_acc = max(acc)"}]}
    assert quote_in_evidence("best_acc = max(acc)", rows)
    assert quote_in_evidence("SGD(lr=0.1) best_acc", rows)  # across the joined rows


def test_invented_quote_is_no_support_and_goes_to_the_human_only_gate(tmp_path: Path) -> None:
    code = _code()
    # states "best", so the old keyword check passed it, but the code never says this
    ch = _which_best({"evidence_id": code.evidence_id,
                      "quote": "the paper reports the best epoch on the test set"})  # fmt: skip
    les = _lesson(ch)
    store = _store(tmp_path, code, les)
    sup, why = metric_protocol_support(ch, store.load_evidence())
    assert sup is None and "quote_verified=false" in why
    assert support_quote_verified(ch, store.load_evidence()) is False

    # unattended: the human-only gate rejects it (fail-closed)
    got = _metric_protocol_gate(store, les, ch, ApprovalPolicy())
    assert isinstance(got, dict)
    assert got["authorized_by"] == REJECTED and got["quote_verified"] is False
    auto = [ev for ev in store.load_evidence().values() if ev.kind == "approval_auto_rejected"]
    assert len(auto) == 1 and auto[0].content["action"] == "metric_protocol"

    # with a human approver configured: a request waits for the human
    store2 = _store(tmp_path / "b", code, les)
    wait = _metric_protocol_gate(store2, les, ch, policy_from_env({"REPRODUCER_APPROVER": "cli"}))
    assert isinstance(wait, ApplyOutcome) and wait.action == "stop"
    [req] = [ev for ev in store2.load_evidence().values() if ev.kind == "approval_request"]
    d = req.content["detail"]
    assert req.content["action"] == "metric_protocol"
    assert d["quote_verified"] is False and d["test_set_selection"] is True


def test_quote_at_another_locator_is_not_verified(tmp_path: Path) -> None:
    code = _code()
    ch = _which_best({"evidence_id": code.evidence_id, "locator": "eval.py",
                      "quote": "the reported numbers are the best epoch"})  # fmt: skip
    store = _store(tmp_path, code)
    assert support_quote_verified(ch, store.load_evidence()) is False
    assert metric_protocol_support(ch, store.load_evidence())[0] is None


def test_verbatim_repo_quote_is_applied_with_quote_verified(tmp_path: Path) -> None:
    code = _code()
    ch = _which_best({"evidence_id": code.evidence_id,
                      "quote": "the reported numbers  are the best\n epoch"})  # fmt: skip
    les = _lesson(ch)
    store = _store(tmp_path, code, les)
    got = _metric_protocol_gate(store, les, ch, ApprovalPolicy())
    assert got == {"authorized_by": "support", "support_kind": "repo",
                   "support_evidence_id": code.evidence_id, "quote_verified": True}  # fmt: skip
    assert not [ev for ev in store.load_evidence().values()
                if ev.kind in ("approval_request", "approval_auto_rejected")]  # fmt: skip
