"""Pure approval policy, request / decision evidence, queue and human answers."""

from __future__ import annotations

from dataclasses import replace

import pytest

from reproducer.domain.approval import (
    NO_APPROVER,
    ApprovalPolicy,
    answer_unknown,
    approval_decision_evidence,
    approval_request_evidence,
    escalation_queue,
    file_request,
    find_decision,
    gate,
    needs_approval,
    policy_from_env,
    policy_warning,
    register_approval_handler,
    request_digest,
    request_warnings,
    requires_human,
    resolve_request_id,
    unattended_rejection_evidence,
    unregister_approval_handler,
)
from reproducer.domain.evidence import make_evidence
from reproducer.domain.unknowns import UnknownOpened, fold_unknowns, unknown_id_for

# attended explicitly (a human answers): ApprovalPolicy() alone is fail-closed
STRICT, DEFAULT, OFF = (ApprovalPolicy(mode=m, unattended=False)  # type: ignore[arg-type]
                        for m in ("strict", "default", "off"))  # fmt: skip
SHARED = ApprovalPolicy(mode="default", shared_vault="/vaults/team", unattended=False)


@pytest.mark.parametrize(
    ("action", "cost", "policy", "subject", "expected"),
    [
        ("full_run", 0.1, STRICT, "", True),
        ("critic_patch", 1, STRICT, "", True),
        ("shared_vault_write", 3, STRICT, "/tmp/mine", True),
        ("full_run", 0.99, DEFAULT, "", False),
        ("full_run", 1.0, DEFAULT, "", True),  # threshold is inclusive
        ("full_run", 2.5, DEFAULT, "", True),
        ("critic_patch", 1, DEFAULT, "", True),
        ("shared_vault_write", 3, DEFAULT, "/vaults/team", False),  # no shared vault set
        ("shared_vault_write", 3, SHARED, "/vaults/team", True),
        ("shared_vault_write", 3, SHARED, "/vaults/team/", True),  # normalized
        ("shared_vault_write", 3, SHARED, "/tmp/mine", False),
        ("full_run", 0.99, OFF, "", False),  # off: only optional gates are off
        ("full_run", 99.0, OFF, "", True),  # human-only: at / above the threshold, every mode
        ("critic_patch", 1, OFF, "", False),
        ("shared_vault_write", 3, OFF, "/vaults/team", False),  # no shared vault set
        ("shared_vault_write", 3, replace(SHARED, mode="off"), "/vaults/team", True),
        ("metric_protocol", 1, OFF, "c", True),  # human-only in every mode
        ("metric_protocol", 1, DEFAULT, "c", True),
    ],
)
def test_policy_table(
    action: str, cost: float, policy: ApprovalPolicy, subject: str, expected: bool
) -> None:
    needed, reason = needs_approval(action, cost, policy, subject=subject)  # type: ignore[arg-type]
    assert needed is expected and reason


def test_policy_from_env_and_thresholds() -> None:
    none = policy_from_env({})  # unattended by default: no approver configured
    assert none == ApprovalPolicy("default", 1.0, None, unattended=True,
                                  unattended_reason=NO_APPROVER)  # fmt: skip
    p = policy_from_env({"REPRODUCER_APPROVAL": "Strict", "REPRODUCER_APPROVE_GPU_HOURS": "2.5",
                         "REPRODUCER_SHARED_VAULT": "/v",
                         "REPRODUCER_APPROVER": "cli"})  # fmt: skip
    assert p == ApprovalPolicy("strict", 2.5, "/v", unattended=False, approver="human:cli",
                               unattended_reason="", relays_human=True)  # fmt: skip
    two = policy_from_env({"REPRODUCER_APPROVE_GPU_HOURS": "2"})
    assert needs_approval("full_run", 1.5, two)[0] is False
    assert needs_approval("full_run", 2.0, two)[0] is True
    for bad in ({"REPRODUCER_APPROVAL": "maybe"}, {"REPRODUCER_APPROVE_GPU_HOURS": "x"},
                {"REPRODUCER_APPROVE_GPU_HOURS": "-1"},
                {"REPRODUCER_APPROVER": "nobody"}):  # fmt: skip
        with pytest.raises(ValueError):
            policy_from_env(bad)
    assert policy_warning(OFF) and "human-only gates still hold" in policy_warning(OFF)  # type: ignore[operator]
    assert policy_warning(DEFAULT) is None


def _request(digest: str = "d" * 64, subject: str = "c1") -> object:
    return approval_request_evidence(
        action="full_run", subject=subject, cost={"gpu_h": 2.0}, detail={"command": "python x"},
        input_digest=digest, source="repo:x@0", links=("p" * 64,),
    )  # fmt: skip


def test_decisions_are_human_only_and_find_decision() -> None:
    req = _request()
    ev = {req.evidence_id: req}  # type: ignore[attr-defined]
    assert find_decision(ev, "d" * 64) == "pending"
    assert find_decision({}, "d" * 64) == "pending"
    dec = approval_decision_evidence(req, "approved", "ok")  # type: ignore[arg-type]
    assert dec.authority == "human" and dec.confidence == "observed"
    assert find_decision({**ev, dec.evidence_id: dec}, "d" * 64) == "approved"
    rej = approval_decision_evidence(req, "rejected", "too costly")  # type: ignore[arg-type]
    assert find_decision({**ev, rej.evidence_id: rej}, "d" * 64) == "rejected"
    with pytest.raises(ValueError):  # the LLM (or code) can never approve
        make_evidence(kind="approval_decision", source="llm", locator="x",
                      content={"request_id": req.evidence_id, "decision": "approved", "note": ""},  # type: ignore[attr-defined]
                      confidence="inferred", authority="llm", links=(req.evidence_id,))  # type: ignore[attr-defined]  # fmt: skip
    with pytest.raises(ValueError):  # a request must link its trigger
        make_evidence(kind="approval_request", source="s", locator="x", content={},
                      confidence="derived", authority="rule")  # fmt: skip


def test_gate_files_once_and_follows_the_decision() -> None:
    req = _request()
    g = gate({}, req, DEFAULT, 2.0)  # type: ignore[arg-type]
    assert g.status == "pending" and g.new_request
    assert gate({}, req, DEFAULT, 0.5).status is None  # type: ignore[arg-type]
    ev = {req.evidence_id: req}  # type: ignore[attr-defined]
    again = gate(ev, req, OFF, 2.0)  # type: ignore[arg-type]
    assert again.status == "pending" and not again.new_request  # stored request is kept
    dec = approval_decision_evidence(req, "rejected", "no")  # type: ignore[arg-type]
    g = gate({**ev, dec.evidence_id: dec}, req, DEFAULT, 2.0)  # type: ignore[arg-type]
    assert g.status == "rejected" and g.rejected_reason == "rejected_by_human: no"


def test_resolve_request_id_errors() -> None:
    req = _request()
    ev = {req.evidence_id: req}  # type: ignore[attr-defined]
    assert resolve_request_id(ev, req.evidence_id[:12]) is req  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="no approval request"):
        resolve_request_id(ev, "ffffffffffff")
    with pytest.raises(ValueError, match="too short"):
        resolve_request_id(ev, "ab")
    dec = approval_decision_evidence(req, "approved", "")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="already approved"):
        resolve_request_id({**ev, dec.evidence_id: dec}, req.evidence_id[:12])  # type: ignore[attr-defined]


def test_request_digest_identity() -> None:
    a = request_digest("full_run", {"claim_id": "c1", "run_digest": "r"})
    assert a == request_digest("full_run", {"run_digest": "r", "claim_id": "c1"})
    assert a != request_digest("critic_patch", {"claim_id": "c1", "run_digest": "r"})


# --- human answers to unknowns ---------------------------------------------------------------


def _unknown_store(name: str = "momentum") -> tuple[list[object], dict[str, object]]:
    setup = make_evidence(kind="paper_setup", source="paper:p", locator="Sec 4",
                          content={"name": name, "value": None, "quote": "q"},
                          confidence="observed", authority="paper")  # fmt: skip
    opened = UnknownOpened(
        unknown_id=unknown_id_for(name), name=name, evidence_id=setup.evidence_id
    )
    return [opened], {setup.evidence_id: setup}


def test_answer_resolves_open_unknown_and_conflicts_raise() -> None:
    events, evidence = _unknown_store()
    ans = answer_unknown(events, evidence, "momentum", "0.9", "from the authors' email")  # type: ignore[arg-type]
    assert ans.evidence.kind == "human_input" and ans.evidence.authority == "human"
    assert ans.event is not None and ans.event.value == "0.9"
    events2 = [*events, ans.event]
    evidence2 = {**evidence, ans.evidence.evidence_id: ans.evidence}
    st = fold_unknowns(events2, evidence2)["unk:momentum"]  # type: ignore[arg-type]
    assert st.status == "resolved" and st.resolved_by == ans.evidence.evidence_id
    same = answer_unknown(events2, evidence2, "momentum", "0.9", "again")  # type: ignore[arg-type]
    assert same.event is None  # already resolved to that value: no-op
    with pytest.raises(ValueError, match="conflicting resolution"):
        answer_unknown(events2, evidence2, "momentum", "0.5", "other")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no unknown named"):
        answer_unknown(events, evidence, "nesterov", "true", "x")  # type: ignore[arg-type]


def test_queue_lists_pending_requests_and_open_unknowns() -> None:
    events, evidence = _unknown_store()
    req, decided = _request("a" * 64), _request("b" * 64, subject="c2")
    dec = approval_decision_evidence(decided, "approved", "")  # type: ignore[arg-type]
    ev = {**evidence, req.evidence_id: req, decided.evidence_id: decided, dec.evidence_id: dec}  # type: ignore[attr-defined]
    q = escalation_queue(ev, fold_unknowns(events, ev))  # type: ignore[arg-type]
    assert [r.evidence_id for r in q.requests] == [req.evidence_id]  # type: ignore[attr-defined]
    assert [u.name for u in q.unknowns] == ["momentum"] and not q.empty


def test_answer_shrinks_ledger_reasons_and_shows_in_vault() -> None:
    from vault_fixture import C10, cutout_store

    from reproducer.domain.evaluate import evaluate_claims
    from reproducer.domain.vault_render import _claims_from_evidence, render_vault

    evidence, events, calls = cutout_store()
    claims = tuple(_claims_from_evidence(evidence).values())

    def evaluate(ev, evs):  # type: ignore[no-untyped-def]
        return evaluate_claims(claims, ev, fold_unknowns(evs, ev))

    before = [
        r for r in evaluate(evidence, events)[C10].inferred_reasons if r.kind == "open_unknown"
    ]
    assert any(r.text.startswith("seed ") for r in before)
    ans = answer_unknown(events, evidence, "seed", "0", "repo README: seed 0")
    assert ans.event is not None
    evidence2 = {**evidence, ans.evidence.evidence_id: ans.evidence}
    events2 = [*events, ans.event]
    evals = evaluate(evidence2, events2)
    after = [r for r in evals[C10].inferred_reasons if r.kind == "open_unknown"]
    assert len(after) == len(before) - 1 and not any(r.text.startswith("seed ") for r in after)

    notes = render_vault(evidence2, events2, fold_unknowns(events2, evidence2), evals,
                         call_records=calls)  # fmt: skip
    unk = next(t for p, t in notes.items() if p.startswith("Unknowns/") and p.endswith("seed.md"))
    assert "resolved by human: repo README: seed 0" in unk
    claim = next(t for p, t in notes.items() if p.startswith("Claims/") and p.endswith(f"{C10}.md"))
    assert "(human answer: repo README: seed 0)" in claim


# --- approver configuration: unattended by default ------------------------------------------


def test_no_approver_rejects_every_request_and_logs_why() -> None:
    policy = policy_from_env({})
    assert policy.unattended and policy.approver is None
    assert NO_APPROVER in (policy_warning(policy) or "")
    g = gate({}, _request(), policy, 5.0)  # type: ignore[arg-type]
    assert (g.status, g.unattended, g.new_request, g.proceed) == ("rejected", True, False, False)
    assert NO_APPROVER in g.reason and g.rejection_text.startswith("rejected fail-closed")
    log = unattended_rejection_evidence(g)
    assert log.kind == "approval_auto_rejected" and log.authority == "rule"
    assert log.content["reason"] == "no_approver" and NO_APPROVER in log.content["detail"]
    assert log.links == g.request.links  # type: ignore[union-attr]
    # an action the policy does not gate still proceeds: nothing to approve
    assert gate({}, _request(), policy_from_env({"REPRODUCER_APPROVAL": "off"}), 0.5).proceed  # type: ignore[arg-type]


@pytest.mark.parametrize("forced", ["CI", "REPRODUCER_UNATTENDED"])
def test_ci_or_unattended_env_forces_rejection_even_with_an_approver(forced: str) -> None:
    policy = policy_from_env({"REPRODUCER_APPROVER": "cli", forced: "1"})
    assert policy.unattended and policy.approver == "human:cli"
    assert f"{forced} is set" in policy.unattended_reason
    g = gate({}, _request(), policy, 5.0)  # type: ignore[arg-type]
    assert g.status == "rejected" and g.unattended and f"{forced} is set" in g.reason
    assert not policy_from_env({"REPRODUCER_APPROVER": "cli", forced: "0"}).unattended


def test_cli_approver_files_the_request_and_a_human_decides() -> None:
    policy = policy_from_env({"REPRODUCER_APPROVER": "cli"})
    assert not policy.unattended
    g = gate({}, _request(), policy, 5.0)  # type: ignore[arg-type]
    assert g.status == "pending" and g.new_request
    filed: list = []
    g = file_request(filed.append, g, _request(), policy)  # type: ignore[arg-type]
    assert [e.kind for e in filed] == ["approval_request"] and g.status == "pending"
    evidence = {e.evidence_id: e for e in filed}
    d = approval_decision_evidence(filed[0], "approved", "go")
    evidence[d.evidence_id] = d
    assert gate(evidence, _request(), policy, 5.0).status == "approved"  # type: ignore[arg-type]
    # unattended later: the stored human decision is still honoured, a pending one is not
    assert gate(evidence, _request(), policy_from_env({}), 5.0).status == "approved"  # type: ignore[arg-type]
    pending = {filed[0].evidence_id: filed[0]}
    late = gate(pending, _request(), policy_from_env({}), 5.0)  # type: ignore[arg-type]
    assert late.status == "rejected" and late.unattended


def test_registered_handler_is_the_approver_and_answers_at_once() -> None:
    seen: list = []

    def handler(request):  # type: ignore[no-untyped-def]
        seen.append(request.content["action"])
        return "approved", "ok by the review bot"

    register_approval_handler("bot", handler, relays_human=True)  # relays a human's answer
    try:
        policy = policy_from_env({})
        assert policy.approver == "handler:bot" and not policy.unattended and policy.relays_human
        g = gate({}, _request(), policy, 5.0)  # type: ignore[arg-type]
        filed: list = []
        g = file_request(filed.append, g, _request(), policy)  # type: ignore[arg-type]
        assert seen == ["full_run"] and g.status == "approved" and g.proceed
        req, dec = filed
        assert dec.kind == "approval_decision" and dec.source == "handler:bot"
        assert dec.content["note"] == "ok by the review bot" and dec.links == (req.evidence_id,)
        assert policy_from_env({"CI": "true"}).unattended  # CI still forces fail-closed
        register_approval_handler("other", handler)
        with pytest.raises(ValueError, match="several approval handlers"):
            policy_from_env({})
        assert policy_from_env({"REPRODUCER_APPROVER": "other"}).approver == "handler:other"
    finally:
        unregister_approval_handler("bot")
        unregister_approval_handler("other")
    assert policy_from_env({}).unattended


def test_approval_policy_constructed_directly_is_fail_closed() -> None:
    assert ApprovalPolicy(mode="off").unattended  # nothing gated in off, still fail-closed
    for policy in (ApprovalPolicy(), ApprovalPolicy(mode="strict"), ApprovalPolicy(gpu_hours=0)):
        assert policy.unattended and policy.unattended_reason == NO_APPROVER
        g = gate({}, _request(), policy, 5.0)  # type: ignore[arg-type]
        assert (g.status, g.unattended, g.new_request) == ("rejected", True, False)
        assert NO_APPROVER in g.reason


def _run_request(gpu_h: float, digest: str = "e" * 64) -> object:
    return approval_request_evidence(
        action="full_run", subject="c1", cost={"gpu_h": gpu_h}, detail={"command": "python x"},
        input_digest=digest, source="repo:x@0", links=("p" * 64,),
    )  # fmt: skip


def _automated(request: object, cost: float, env: dict | None = None) -> tuple[object, list]:
    """File `request` with a code-only handler that approves everything."""
    register_approval_handler("bot", lambda r: ("approved", "fine"))  # relays_human False
    try:
        policy = policy_from_env(env or {})
        assert policy.approver == "handler:bot" and not policy.relays_human
        filed: list = []
        g = file_request(filed.append, gate({}, request, policy, cost), request, policy)  # type: ignore[arg-type]
    finally:
        unregister_approval_handler("bot")
    return g, filed


def test_automated_handler_answer_is_never_a_decision() -> None:
    """A full run below the threshold (gated in strict mode): code may approve."""
    from reproducer.domain.approval import (
        AUTOMATED_KIND,
        decision_for,
        pending_requests,
        requires_human,
    )

    g, filed = _automated(_run_request(0.5), 0.5, {"REPRODUCER_APPROVAL": "strict"})
    req, auto = filed
    assert requires_human(req.content, 1.0) is None
    assert auto.kind == AUTOMATED_KIND and auto.authority == "rule" and g.status == "approved"
    ev = {e.evidence_id: e for e in filed}
    assert decision_for(ev, req.evidence_id) == auto and pending_requests(ev) == [req]
    # a human may still decide (and wins): the CLI path resolves the request
    human = approval_decision_evidence(req, "rejected", "no")
    ev[human.evidence_id] = human
    assert decision_for(ev, req.evidence_id) == human


@pytest.mark.parametrize(("gpu_h", "env", "human_only"), [
    (2.0, {}, True),  # above the default 1.0 h threshold
    (1.0, {}, True),  # at the threshold: the same >= as the default gate
    (0.99, {"REPRODUCER_APPROVAL": "strict"}, False),  # below (strict mode files it)
    (3.0, {"REPRODUCER_APPROVE_GPU_HOURS": "4", "REPRODUCER_APPROVAL": "strict"}, False),
    (4.0, {"REPRODUCER_APPROVE_GPU_HOURS": "4"}, True),  # the configured threshold counts
])  # fmt: skip
def test_full_run_above_the_gpu_threshold_needs_a_human(
    gpu_h: float, env: dict, human_only: bool
) -> None:
    from reproducer.domain.approval import AUTOMATED_KIND

    g, filed = _automated(_run_request(gpu_h), gpu_h, env)
    kinds = [e.kind for e in filed]
    if human_only:
        assert g.status == "rejected" and "non_human_approver" in g.reason
        assert kinds == ["approval_request", AUTOMATED_KIND, "approval_auto_rejected"]
        assert filed[2].content["reason"] == "non_human_approver"
        assert "reaches" in filed[2].content["detail"]
        assert filed[1].content["decision"] == "rejected"
    else:
        assert g.status == "approved" and kinds == ["approval_request", AUTOMATED_KIND]
    assert not any(e.kind == "approval_decision" for e in filed)


def test_requires_human_for_vault_writes_and_unreadable_estimates() -> None:
    from reproducer.domain.approval import requires_human

    assert requires_human({"action": "shared_vault_write"}) == "it writes to the shared vault"
    assert requires_human({"action": "full_run", "cost": {}}) is not None
    assert requires_human({"action": "full_run", "cost": {"gpu_h": "nan"}}, 1.0) is not None
    assert requires_human({"action": "full_run", "cost": {"gpu_h": 0.2}}, 1.0) is None


@pytest.mark.parametrize("gpu_h", [0.99, 1.0, 1.01])
def test_gate_and_requires_human_share_the_threshold_rule(gpu_h: float) -> None:
    from reproducer.domain.approval import needs_approval, over_gpu_threshold, requires_human

    gated, _ = needs_approval("full_run", gpu_h, DEFAULT)
    human = requires_human({"action": "full_run", "cost": {"gpu_h": gpu_h}}, 1.0) is not None
    assert gated == human == over_gpu_threshold(gpu_h, 1.0) == (gpu_h >= 1.0)


def test_metric_protocol_request_needs_a_human_and_warns() -> None:
    content = {"action": "metric_protocol", "subject": "c", "cost": {"changes": 1},
               "detail": {"target": "metric_source.which", "new_value": "best",
                          "test_set_selection": True}}  # fmt: skip
    assert requires_human(content) == "it changes how the metric is read"
    warn = request_warnings(content)
    assert any("caps the claim at inferred" in w for w in warn)
    assert any("test_set_selection" in w for w in warn)
    req = approval_request_evidence(action="metric_protocol", subject="c", cost={"changes": 1},
                                    detail=content["detail"], input_digest="d" * 64,
                                    source="repo:x@0", links=("p" * 64,))  # fmt: skip
    g = gate({}, req, ApprovalPolicy(mode="off"), 1.0)  # unattended by default: fail-closed
    assert g.status == "rejected" and g.unattended
