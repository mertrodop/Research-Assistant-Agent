"""Human-approval gates with fakes: full_run (run_claims), critic_patch (setup graph) and
shared_vault_write (pipeline vault node); stop -> human decision -> resume."""

from __future__ import annotations

import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from test_execute import METRIC_LINE, PATTERN, SPEC, FakeRunner
from test_pipeline import CLAIMS, PipelineFakes, _install, _ok_fakes, run_pipeline
from test_setup_graph import (
    Fakes,
    _index_scenario,
    _item_patch,
    _kinds,
    make_setup_fixture,
    run_setup,
)

import reproducer.graph.nodes.execute as ex
from reproducer.domain.approval import approval_decision_evidence, pending_requests
from reproducer.domain.contracts import ResultClaim
from reproducer.domain.evidence import make_evidence
from reproducer.graph.nodes.critic import MAX_CRITIC_ATTEMPTS, CriticState
from reproducer.graph.nodes.pipeline import awaiting_approval
from reproducer.graph.routing import final_setup_status
from reproducer.providers.store import RunStore
from reproducer.rules.known_fixes import FixState


def _decide(out: Path, decision: str, note: str = "") -> str:
    store = RunStore(out)
    (req,) = pending_requests(store.load_evidence())
    store.append_evidence(approval_decision_evidence(req, decision, note))  # type: ignore[arg-type]
    return req.evidence_id


def _requests(out: Path) -> list[Any]:
    return [e for e in RunStore(out).load_evidence().values() if e.kind == "approval_request"]


# --- full_run --------------------------------------------------------------------------------


def _claims_harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sec_per_epoch: float):  # type: ignore[no-untyped-def]
    """run_claims over one fake plan; the stored smoke gives the estimate
    (sec_per_epoch x 200 argparse-default epochs)."""
    out = tmp_path / "out"
    store = RunStore(out)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "train.py").write_text("print('hi')\n")
    metric_ev = make_evidence(kind="repo_file", source="repo:x@0", locator="train.py#metric_lines",
                              content={"result": [{"line": METRIC_LINE}]}, confidence="derived",
                              authority="repo")  # fmt: skip
    plan_ev = make_evidence(kind="run_plan", source="repo:x@0", locator="run_plan:c10",
                            content={"claim_id": "c10"}, confidence="derived", authority="rule",
                            links=("m" * 64,))  # fmt: skip
    smoke_ev = make_evidence(kind="smoke_result", source="repo:x@0", locator="smoke:1",
                             content={"passed": True, "attempts": 1, "capped": False,
                                      "sec_per_epoch": sec_per_epoch, "timing": {"method": "wall"},
                                      "duration_s": 1.0}, confidence="observed",
                             authority="execution")  # fmt: skip
    for ev in (metric_ev, plan_ev, smoke_ev):
        store.append_evidence(ev)
    claim = ResultClaim(claim_id="c10", metric="test_error", value=4.0, unit="%",
                        dataset="CIFAR-10", split="test", setting=None, location="T1",
                        quote="4.0")  # fmt: skip
    plan = types.SimpleNamespace(
        entrypoint="train.py", args=(), depends_on_unknowns=(),
        metric_source=types.SimpleNamespace(metric_line_evidence_id=metric_ev.evidence_id,
                                            pattern=PATTERN, which="last",
                                            conversion="accuracy_fraction_to_error_percent"),
        is_spec_faithful=lambda states: False,
    )  # fmt: skip
    planned = types.SimpleNamespace(claim=claim, plan=plan, evidence=plan_ev, notes=(),
                                    deviations=(), assumptions=(),
                                    command="python train.py")  # fmt: skip
    current = types.SimpleNamespace(target=types.SimpleNamespace(argparse_spec=SPEC),
                                    input_digest="I" * 64, plans=(planned,))  # fmt: skip

    @dataclass(frozen=True)
    class FakeSetup:
        example: str = ""
        source: str = "repo:x@0"
        repo_dir: Path = repo
        fix_state0: FixState = FixState(prep_dirs=("logs", "checkpoints"))
        critic_state0: CriticState = field(default_factory=CriticState)
        known_fixes0: int = 0
        cache: str = str(tmp_path / "cache")
        base_mounts: tuple[tuple[str, str], ...] = ()

    env_ev = make_evidence(kind="env_spec", source="repo:x@0", locator="env_plan",
                           content={"plan": {}}, confidence="derived", authority="rule",
                           links=("e" * 64,))  # fmt: skip
    monkeypatch.setattr(ex, "load_current_plans", lambda store, repo_dir, partial=False: current)
    monkeypatch.setattr(ex, "prepare_smoke", lambda out, store, entrypoint: FakeSetup())
    monkeypatch.setattr(ex, "make_build", lambda setup, out, store, **kw: (
        lambda state: types.SimpleNamespace(image="img:tag", arguments=())))  # fmt: skip
    monkeypatch.setattr(ex, "_stored_smoke", lambda evidence, source, digest: smoke_ev)
    monkeypatch.setattr(ex, "env_plan_to_evidence", lambda *a, **kw: env_ev)
    plan_env = types.SimpleNamespace(
        plan=types.SimpleNamespace(deviations=()), gpu=None,
        spec_evidence=types.SimpleNamespace(source="repo:x@0", evidence_id="s" * 64),
    )  # fmt: skip
    runner = CountingRunner()

    def run(env: dict[str, str] | None = None) -> list[Any]:
        deps = {
            "runner": runner, "plan_env": lambda out, cpu: plan_env,
            "image_exists": lambda image: True, "build_image": None, "unload": lambda: None,
            "make_critic": lambda setup: None,
            "env": {"REPRODUCER_APPROVER": "cli", **(env or {})},
        }  # fmt: skip
        return ex.run_claims(out, store, deps)

    return out, run, runner


class CountingRunner(FakeRunner):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def __call__(self, *a: Any, **kw: Any) -> Any:  # type: ignore[override]
        self.calls += 1
        return super().__call__(*a, **kw)


def test_full_run_pending_then_approved_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, run, runner = _claims_harness(tmp_path, monkeypatch, sec_per_epoch=36.0)  # 2.0 h
    (r,) = run()
    assert r.status == "awaiting_approval" and runner.calls == 0  # nothing executed
    assert r.approval is not None and r.approval.request is not None
    (req,) = _requests(out)
    c = req.content
    assert c["action"] == "full_run" and c["subject"] == "c10" and c["cost"] == {"gpu_h": 2.0}
    assert c["detail"]["command"] == r.command and req.links == (r.preflight.evidence.evidence_id,)
    assert not [e for e in RunStore(out).load_evidence().values() if e.kind == "run_result"]

    (again,) = run()  # re-run: same input digest -> same request, no duplicate
    assert again.status == "awaiting_approval" and runner.calls == 0 and len(_requests(out)) == 1

    _decide(out, "approved", "go")
    (done,) = run()
    assert done.status == "ran" and runner.calls == 1 and done.report is not None
    assert len(_requests(out)) == 1
    (final,) = run()  # completed: skipped by run digest, no new request
    assert final.status == "already_completed" and runner.calls == 1


def test_full_run_rejected_stays_open_with_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reproducer.cli import skip_reason

    out, run, runner = _claims_harness(tmp_path, monkeypatch, sec_per_epoch=36.0)
    run()
    _decide(out, "rejected", "too expensive for this week")
    (r,) = run()
    assert r.status == "rejected" and runner.calls == 0
    assert r.approval.rejected_reason == "rejected_by_human: too expensive for this week"  # type: ignore[union-attr]
    assert skip_reason(RunStore(out).load_evidence(), "c10") == (
        "rejected_by_human: too expensive for this week"
    )
    assert len(_requests(out)) == 1


def test_full_run_below_threshold_or_off_needs_no_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, run, runner = _claims_harness(tmp_path, monkeypatch, sec_per_epoch=36.0)  # 2 h
    # off disables only the optional gate: a run below the threshold needs no approval
    (r,) = run({"REPRODUCER_APPROVAL": "off", "REPRODUCER_APPROVE_GPU_HOURS": "3"})
    assert r.status == "ran" and runner.calls == 1 and _requests(out) == []


def test_off_mode_still_gates_a_full_run_at_the_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, run, runner = _claims_harness(tmp_path, monkeypatch, sec_per_epoch=36.0)  # 2 h >= 1 h
    (r,) = run({"REPRODUCER_APPROVAL": "off"})
    assert r.status == "awaiting_approval" and runner.calls == 0 and len(_requests(out)) == 1


def test_full_run_strict_gates_a_cheap_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out, run, runner = _claims_harness(tmp_path, monkeypatch, sec_per_epoch=1.0)  # 0.06 h
    assert run()[0].status == "ran"  # default: below the 1 h threshold
    out2, run2, runner2 = _claims_harness(tmp_path / "b", monkeypatch, sec_per_epoch=1.0)
    assert run2({"REPRODUCER_APPROVAL": "strict"})[0].status == "awaiting_approval"


# --- critic_patch (setup graph) --------------------------------------------------------------


@pytest.fixture
def setup_fixture(tmp_path: Path) -> tuple[Path, Path]:
    return make_setup_fixture(tmp_path)


def _gated(critic: Any = _item_patch) -> Fakes:
    return Fakes(_index_scenario, critic=critic, approval="default")


def test_critic_patch_pending_keeps_patch_off_the_stack_then_approve_applies(
    setup_fixture: tuple[Path, Path],
) -> None:
    out, spec = setup_fixture
    fakes = _gated()
    final = run_setup(out, spec, fakes)
    assert final_setup_status(final) == "awaiting_approval"
    assert final["stop_reason"] == "awaiting_approval" and awaiting_approval(final)
    # the patch waiting for the human is an attempt (D11 / D28: every critic attempt counts)
    assert final["critic_state"].stack == () and final["critic_attempts"] == 1
    assert _kinds(out).count("critic_patch") == 0  # not stored, not applied
    (req,) = _requests(out)
    assert req.content["action"] == "critic_patch" and req.content["subject"] == "train.py"
    assert ".item()" in req.content["detail"]["diff"] and req.content["cost"]["changed_lines"] == 2
    assert len(fakes.critic_prompts) == 1

    again = _gated()
    final = run_setup(out, spec, again)  # re-run: same request, no LLM call, no duplicate
    assert final_setup_status(final) == "awaiting_approval"
    assert again.critic_prompts == [] and len(_requests(out)) == 1

    _decide(out, "approved")
    after = _gated()
    final = run_setup(out, spec, after)
    assert final_setup_status(final) == "ready" and after.critic_prompts == []  # stored patch
    # the approved patch goes on the stack before the smoke run (resume): the first run
    # passes, the critic is never called in this invocation
    assert [s.signal for s in final["smoke_log"]] == ["passed_exit0"]
    assert len(final["critic_state"].stack) == 1 and final.get("critic_attempts", 0) == 0
    assert _kinds(out).count("critic_patch") == 1 and len(_requests(out)) == 1


def test_critic_patch_rejected_is_a_failed_attempt_and_the_note_reaches_the_critic(
    setup_fixture: tuple[Path, Path],
) -> None:
    out, spec = setup_fixture
    run_setup(out, spec, _gated())
    _decide(out, "rejected", "do not hide the bug, use .item()")
    fakes = _gated()
    final = run_setup(out, spec, fakes)
    assert final_setup_status(final) == "awaiting_approval"  # a new patch for the human
    assert len(fakes.critic_prompts) == 1
    assert "human rejected this patch: do not hide the bug, use .item()" in fakes.critic_prompts[0]
    # the rejection counts (a new invocation: the earlier attempt is one of this one) and
    # so does the new patch waiting for the human
    assert final["critic_attempts"] == 2
    rejected = [e for e in RunStore(out).load_evidence().values()
                if e.kind == "critic_patch" and e.content.get("rejected_by_human")]  # fmt: skip
    assert len(rejected) == 1 and rejected[0].content["ok"] is False
    assert len(_requests(out)) == 2 and final["critic_state"].stack == ()


def test_critic_rejections_count_per_invocation(setup_fixture: tuple[Path, Path]) -> None:
    out, spec = setup_fixture
    run_setup(out, spec, _gated())
    prompts = 0
    for i in range(MAX_CRITIC_ATTEMPTS):
        _decide(out, "rejected", f"no {i}")
        fakes = _gated()
        final = run_setup(out, spec, fakes)
        prompts += len(fakes.critic_prompts)
        # a new invocation starts at 0: the stored rejection is one attempt of THIS
        # invocation (asked again with the note), the earlier ones are audit only
        assert final_setup_status(final) == "awaiting_approval"
        assert final["critic_attempts"] == 2  # the stored rejection + the new pending patch
    assert prompts == MAX_CRITIC_ATTEMPTS  # one new patch for the human per invocation
    ev = RunStore(out).load_evidence()
    assert sum(1 for e in ev.values() if e.kind == "critic_patch"
               and e.content.get("rejected_by_human")) == MAX_CRITIC_ATTEMPTS  # fmt: skip
    assert len(pending_requests(ev)) == 1


def test_new_invocation_on_a_store_with_3_prior_attempts_starts_at_0_and_logs_them(
    setup_fixture: tuple[Path, Path],
) -> None:
    from reproducer.graph.build import build_setup_graph
    from reproducer.graph.nodes.critic import fold_critic_state

    out, spec = setup_fixture
    run_setup(out, spec, _gated())
    for i in range(3):  # each invocation records the previous, human-rejected attempt
        _decide(out, "rejected", f"no {i}")
        run_setup(out, spec, _gated())
    _decide(out, "rejected", "no again")
    prior = fold_critic_state(RunStore(out).load_evidence().values()).attempts
    assert prior == 3  # the store holds 3 attempts by earlier invocations
    fakes, logs = _gated(), []
    deps = {**fakes.deps(RunStore(out)), "log": logs.append}
    final = _graph_run(out, spec, fakes, graph=build_setup_graph(deps))  # type: ignore[arg-type]
    # started at 0: the stored rejection + the new pending patch
    assert final["critic_attempts"] == 2 and len(fakes.critic_prompts) == 1
    assert any("3 attempt(s) by earlier invocations" in m and "starts at 0/" in m
               for m in logs), logs  # fmt: skip
    # the earlier attempts stay in the evidence (audit)
    assert fold_critic_state(RunStore(out).load_evidence().values()).attempts == 4


class _DedupStore(RunStore):
    """Simulates a store that deduplicates identical rejection records: only the FIRST
    rejected critic_patch is kept, so anything counted from stored evidence stays at 1."""

    def append_evidence(self, ev: Any) -> bool:
        if ev.kind == "critic_patch" and not ev.content.get("ok"):
            if any(e.kind == "critic_patch" and not e.content.get("ok")
                   for e in self.load_evidence().values()):  # fmt: skip
                return False
        return super().append_evidence(ev)


def _count_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The in-memory fold does not count either: only the graph state's counter can stop."""
    push = CriticState.push

    def no_count(self: CriticState, outcome: Any, count: bool = True) -> CriticState:
        from dataclasses import replace

        return replace(push(self, outcome, count), attempts=self.attempts)

    monkeypatch.setattr(CriticState, "push", no_count)


def _graph_run(out: Path, spec: Path, fakes: Fakes, graph: Any = None,
               config: dict | None = None) -> dict[str, Any]:  # fmt: skip
    from reproducer.graph.build import SETUP_RECURSION_LIMIT, build_setup_graph

    g = graph or build_setup_graph(fakes.deps(_DedupStore(out)))  # type: ignore[arg-type]
    init = {"out_dir": str(out), "spec_path": str(spec), "commit": None, "max_chars": 12_000,
            "max_tokens": 1_500, "status": "running", "configure_attempts": 0,
            "setup_status": "running", "known_fixes_used": 0, "smoke_iterations": 0,
            "env_builds": 0}  # fmt: skip
    cfg = {"recursion_limit": SETUP_RECURSION_LIMIT, **(config or {})}
    final: dict[str, Any] = {}
    for state in g.stream(init, config=cfg, stream_mode="values"):
        assert state.get("critic_attempts", 0) <= MAX_CRITIC_ATTEMPTS
        final = state
    return final


def test_identical_rejected_patch_stops_at_the_cap_via_the_state_counter(
    setup_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An attended code approver rejects the same patch every time (a rejection that does
    not need a missing human, so the critic may try again); the store keeps one rejection
    record and the in-memory fold counts nothing. The state counter stops the loop at
    exactly MAX_CRITIC_ATTEMPTS attempts."""
    from reproducer.domain.approval import register_approval_handler, unregister_approval_handler

    out, spec = setup_fixture
    _count_nothing(monkeypatch)

    def same_patch(prompt: str, n: int) -> str:
        assert n <= MAX_CRITIC_ATTEMPTS, "the loop must stop at the cap"
        return _item_patch(prompt, n)

    register_approval_handler("reject-bot", lambda r: ("rejected", "no"))
    try:
        fakes = Fakes(_index_scenario, critic=same_patch, approval="default",
                      approver="reject-bot")  # fmt: skip
        final = _graph_run(out, spec, fakes)
    finally:
        unregister_approval_handler("reject-bot")
    assert final_setup_status(final) == "capped" and final["stop_reason"] == "max_critic"
    assert final["critic_attempts"] == MAX_CRITIC_ATTEMPTS
    # the deduplicated store shows the same rejected request again: asked without a prompt
    assert 1 <= len(fakes.critic_prompts) <= MAX_CRITIC_ATTEMPTS
    evidence = RunStore(out).load_evidence().values()
    rejected = [e for e in evidence if e.kind == "critic_patch" and not e.content.get("ok")]
    assert len(rejected) == 1  # the store kept one rejection record (deduplicated)


def test_critic_counter_survives_a_resumed_run_on_the_same_thread(
    setup_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Human rejections, each followed by a resumed run on the same checkpoint thread: the
    counter is kept in the checkpoint (the store keeps one rejection record, the fold counts
    nothing). A patch counts once, when it goes to approval. After the 2nd rejection the
    deduplicated store shows the critic the same rejected request again: each ask is an
    attempt, so that resume reaches the cap."""
    from langgraph.checkpoint.memory import InMemorySaver

    from reproducer.graph.build import build_setup_graph

    out, spec = setup_fixture
    _count_nothing(monkeypatch)
    fakes = _gated()
    graph = build_setup_graph(fakes.deps(_DedupStore(out)), checkpointer=InMemorySaver())  # type: ignore[arg-type]
    thread = {"configurable": {"thread_id": "repro-1"}}
    final = _graph_run(out, spec, fakes, graph, thread)
    assert final["stop_reason"] == "awaiting_approval" and final["critic_attempts"] == 1
    seen = []
    for i in range(MAX_CRITIC_ATTEMPTS):
        if final.get("stop_reason") != "awaiting_approval":
            break
        _decide(out, "rejected", f"no {i}")
        final = _graph_run(out, spec, fakes, graph, thread)
        seen.append(final["critic_attempts"])
    # carried over from the checkpoint, never reset; patch 1 counted once (when it went to
    # approval: its rejection read back on resume is the same attempt), patch 2 -> 2
    assert seen == [2, MAX_CRITIC_ATTEMPTS]
    rejected = [e for e in RunStore(out).load_evidence().values()
                if e.kind == "critic_patch" and not e.content.get("ok")]  # fmt: skip
    assert len(rejected) == 1
    assert final_setup_status(final) == "capped" and final["stop_reason"] == "max_critic"
    assert graph.get_state(thread).values["critic_attempts"] == MAX_CRITIC_ATTEMPTS


# --- shared_vault_write ----------------------------------------------------------------------


@pytest.fixture
def pipeline_fixture(tmp_path: Path) -> tuple[Path, Path]:
    import json

    out, spec = make_setup_fixture(tmp_path)
    data = json.loads(spec.read_text())
    data["claims"] = CLAIMS
    spec.write_text(json.dumps(data))
    return out, spec


def test_shared_vault_write_waits_for_approval(
    pipeline_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    out, spec = pipeline_fixture
    _install(monkeypatch, PipelineFakes())
    vault = out / "vault_out"
    env = {"REPRODUCER_SHARED_VAULT": str(vault), "REPRODUCER_APPROVER": "cli"}
    final, _ = run_pipeline(out, spec, _ok_fakes(), env=env)
    assert final["vault_approval"].status == "pending" and awaiting_approval(final)
    assert "vault_counts" not in final and not vault.exists()  # nothing written
    (req,) = _requests(out)
    assert req.content["action"] == "shared_vault_write"
    assert req.content["subject"] == str(vault.resolve())

    final, _ = run_pipeline(out, spec, _ok_fakes(), env=env)  # same notes -> same request
    assert final["vault_approval"].status == "pending" and len(_requests(out)) == 1

    _decide(out, "approved")
    final, _ = run_pipeline(out, spec, _ok_fakes(), env=env)
    assert final["vault_counts"].created and not awaiting_approval(final)
    assert len(_requests(out)) == 1


def test_private_vault_is_not_gated(
    pipeline_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    out, spec = pipeline_fixture
    _install(monkeypatch, PipelineFakes())
    env = {"REPRODUCER_SHARED_VAULT": str(tmp_path / "team_vault")}
    final, _ = run_pipeline(out, spec, _ok_fakes(), env=env)
    assert final["vault_counts"].created and "vault_approval" not in final
    assert _requests(out) == []


# --- CLI: reproduce exit 4 + queue / approve / reject / answer ------------------------------


def _patch_cli(monkeypatch: pytest.MonkeyPatch, fakes: Fakes) -> Any:
    from reproducer import cli
    from reproducer.providers.llm import Budget

    budget = Budget()
    monkeypatch.setattr(cli, "llm_for_node", lambda node, b: fakes.llm_for(budget)(node))
    for name, fn in {"_plan_env": fakes.plan_env, "build_image": fakes.build_image,
                     "image_size_bytes": lambda tag: 1, "image_exists": fakes.image_exists,
                     "run_container": fakes.runner, "ensure_datasets": fakes.ensure_datasets,
                     "unload_ollama": fakes.unload}.items():  # fmt: skip
        monkeypatch.setattr(cli, name, fn)
    monkeypatch.delenv("REPRODUCER_VAULT", raising=False)
    monkeypatch.delenv("REPRODUCER_APPROVAL", raising=False)
    monkeypatch.setenv("REPRODUCER_APPROVER", "cli")  # a human answers through the CLI
    for name in ("REPRODUCER_UNATTENDED", "CI"):
        monkeypatch.delenv(name, raising=False)
    return cli


def test_cli_reproduce_awaits_then_approve_resumes(
    pipeline_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    out, spec = pipeline_fixture
    _install(monkeypatch, PipelineFakes())
    cli = _patch_cli(monkeypatch, _ok_fakes())
    monkeypatch.setenv("REPRODUCER_SHARED_VAULT", str(out / "vault_out"))
    args = ["reproduce", "--spec", str(spec), "--out", str(out)]
    assert cli.main(args) == 4
    text = capsys.readouterr().out
    assert "=== awaiting approval (final status awaiting_approval) ===" in text
    assert "approval requests: 1 awaiting human" in text and "shared_vault_write" in text
    assert "vault:          awaiting_approval (request" in text

    (req,) = _requests(out)
    rid = req.evidence_id[:12]
    assert f"approve --out {out} {rid}" in text and f"reject --out {out} {rid}" in text
    assert cli.main(["approve", "--out", str(out), "ffffffffffff"]) == 1  # unknown id
    assert cli.main(["approve", "--out", str(out), rid, "--note", "ok"]) == 0
    assert cli.main(["approve", "--out", str(out), rid, "--note", "again"]) == 1  # no change
    capsys.readouterr()
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert "vault:          created=" in text and "awaiting approval" not in text

    # standing approval: a later reject revokes it (no new request), a later approve restores
    assert cli.main(["reject", "--out", str(out), rid, "--note", "late"]) == 0
    assert "revoked:" in capsys.readouterr().out
    assert cli.main(args) == 0  # a human rejection is not a failure
    text = capsys.readouterr().out
    assert "rejected_by_human: late" in text and "nothing written" in text
    assert cli.main(["approve", "--out", str(out), rid, "--note", "ok"]) == 0
    assert "restored:" in capsys.readouterr().out
    assert cli.main(args) == 0
    assert "vault:          created=" in capsys.readouterr().out
    assert len(_requests(out)) == 1


def test_cli_queue_lists_unknowns_and_answer_resolves(
    setup_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    import json

    from reproducer.domain.unknowns import fold_unknowns

    out, spec = setup_fixture
    data = json.loads(spec.read_text())
    momentum = {"name": "momentum", "value": None, "location": "Sec 4", "quote": "SGD"}
    data["setup"] = [*data.get("setup", []), momentum]
    spec.write_text(json.dumps(data))
    cli = _patch_cli(monkeypatch, _gated())
    assert cli.main(["reproduce", "--spec", str(spec), "--out", str(out), "--until", "smoke"]) == 4
    capsys.readouterr()

    store = RunStore(out)
    before = store.load_evidence()
    assert cli.main(["queue", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert store.load_evidence() == before  # read-only
    assert "approval requests: 1 awaiting human" in text and "critic_patch" in text
    assert "| " in text and ".item()" in text  # the diff is shown for review
    assert "open unknowns:" in text and "\n  momentum" in text
    assert f"answer --out {out} momentum <value>" in text

    assert cli.main(["answer", "--out", str(out), "momentum", "0.9", "--note", "authors"]) == 0
    states = fold_unknowns(store.load_events(), store.load_evidence())
    assert states["unk:momentum"].status == "resolved" and states["unk:momentum"].value == "0.9"
    assert cli.main(["answer", "--out", str(out), "momentum", "0.5", "--note", "x"]) == 1
    capsys.readouterr()
    cli.main(["queue", "--out", str(out)])
    assert "\n  momentum" not in capsys.readouterr().out


# --- HITL review fixes: standing vault approval, vault command gate, rejected run exit 0 -----


def test_shared_vault_approval_is_standing_per_path(
    pipeline_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from reproducer.domain.approval import ApprovalPolicy, decisions_for
    from reproducer.graph.nodes.pipeline import vault_gate

    out, _ = pipeline_fixture
    store = RunStore(out)
    store.append_evidence(make_evidence(kind="repo_file", source="t", locator="x", content={},
                                        confidence="derived", authority="rule"))  # fmt: skip
    vault = out / "team_vault"
    policy = ApprovalPolicy(shared_vault=str(vault), unattended=False)  # a human answers
    g = vault_gate(store, vault, {"Papers/a.md": "v1"}, policy)
    assert g.status == "pending" and g.new_request
    rid = _decide(out, "approved", "ok")
    # changed content: same standing request, still approved, no new request
    g = vault_gate(store, vault, {"Papers/a.md": "v2", "Claims/b.md": "x"}, policy)
    assert g.status == "approved" and not g.new_request and len(_requests(out)) == 1
    # a later reject revokes it; a later approve restores it (newest decision counts)
    req = RunStore(out).load_evidence()[rid]
    store.append_evidence(approval_decision_evidence(req, "rejected", "stop", revision=1))
    assert vault_gate(store, vault, {"Papers/a.md": "v3"}, policy).status == "rejected"
    store.append_evidence(approval_decision_evidence(req, "approved", "ok", revision=2))
    assert vault_gate(store, vault, {"Papers/a.md": "v4"}, policy).status == "approved"
    assert len(_requests(out)) == 1 and len(decisions_for(store.load_evidence(), rid)) == 3
    # another vault path is its own standing request
    other = out / "team_vault2"
    g = vault_gate(
        store,
        other,
        {"Papers/a.md": "v4"},
        ApprovalPolicy(shared_vault=str(other), unattended=False),
    )
    assert g.status == "pending" and len(_requests(out)) == 2


@pytest.mark.parametrize("mode", ["default", "off"])
@pytest.mark.parametrize("relays", [False, True])
def test_shared_vault_write_needs_a_human_relaying_handler(
    pipeline_fixture: tuple[Path, Path], relays: bool, mode: str
) -> None:
    """The shared vault is a human-only gate: REPRODUCER_APPROVAL=off does not disable it (a
    code-only handler is still non_human_approver); off skips only the optional gates."""
    from reproducer.domain.approval import (
        policy_from_env,
        register_approval_handler,
        unregister_approval_handler,
    )
    from reproducer.graph.nodes.pipeline import vault_gate

    out, _ = pipeline_fixture
    store = RunStore(out)
    store.append_evidence(make_evidence(kind="repo_file", source="t", locator="x", content={},
                                        confidence="derived", authority="rule"))  # fmt: skip
    vault = out / "team_vault"
    register_approval_handler("vault-bot", lambda r: ("approved", "looks fine"),
                              relays_human=relays)  # fmt: skip
    try:
        policy = policy_from_env({"REPRODUCER_SHARED_VAULT": str(vault),
                                  "REPRODUCER_APPROVAL": mode})  # fmt: skip
        g = vault_gate(store, vault, {"Papers/a.md": "v1"}, policy)
        if mode == "off":  # an optional gate (a private vault) is skipped: nothing is filed
            n = len(store.load_evidence())
            private = vault_gate(store, out / "my_vault", {"Papers/a.md": "v1"}, policy)
            assert private.proceed and len(store.load_evidence()) == n
    finally:
        unregister_approval_handler("vault-bot")
    kinds = [e.kind for e in store.load_evidence().values()]
    if relays:
        assert g.status == "approved" and "approval_decision" in kinds
        assert "approval_auto_rejected" not in kinds
    else:
        assert g.status == "rejected" and "approval_decision" not in kinds
        (log,) = [e for e in store.load_evidence().values()
                  if e.kind == "approval_auto_rejected"]  # fmt: skip
        assert log.content["reason"] == "non_human_approver"
        assert "shared vault" in log.content["detail"]
        # standing: the next write is still rejected without asking again
        again = vault_gate(store, vault, {"Papers/a.md": "v2"}, policy)
        assert again.status == "rejected" and len(_requests(out)) == 1


def _vault_store(out: Path) -> RunStore:
    store = RunStore(out)
    store.append_evidence(make_evidence(kind="repo_file", source="t", locator="x", content={},
                                        confidence="derived", authority="rule"))  # fmt: skip
    return store


def _vault_with(name: str, relays: bool, answer: str, store: RunStore, vault: Path,
                notes: dict) -> Any:  # fmt: skip
    from reproducer.domain.approval import (
        policy_from_env,
        register_approval_handler,
        unregister_approval_handler,
    )
    from reproducer.graph.nodes.pipeline import vault_gate

    asked: list[str] = []

    def handler(r: Any) -> tuple[str, str]:
        asked.append(r.evidence_id)
        return answer, f"{name}: {answer}"

    register_approval_handler(name, handler, relays_human=relays)  # type: ignore[arg-type]
    try:
        env = {"REPRODUCER_SHARED_VAULT": str(vault), "REPRODUCER_APPROVER": name}
        return vault_gate(store, vault, notes, policy_from_env(env)), asked
    finally:
        unregister_approval_handler(name)


def test_code_only_vault_rejection_does_not_stand_a_human_is_asked_again(
    pipeline_fixture: tuple[Path, Path],
) -> None:
    from reproducer.domain.approval import decision_for, policy_from_env
    from reproducer.graph.nodes.pipeline import vault_gate

    out, _ = pipeline_fixture
    store, vault = _vault_store(out), out / "team_vault"
    g1, asked1 = _vault_with("bot", False, "approved", store, vault, {"Papers/a.md": "v1"})
    assert g1.status == "rejected" and len(asked1) == 1  # non_human_approver
    (req,) = _requests(out)
    # the next write: the same standing request, asked again; a human-relaying UI approves
    g2, asked2 = _vault_with("ui", True, "approved", store, vault, {"Papers/a.md": "v2"})
    assert g2.status == "approved" and asked2 == [req.evidence_id]
    assert len(_requests(out)) == 1
    dec = decision_for(store.load_evidence(), req.evidence_id)
    assert dec is not None and (dec.kind, dec.authority) == ("approval_decision", "human")
    # a human approval stands: a later write is not asked again
    g3, asked3 = _vault_with("bot", False, "rejected", store, vault, {"Papers/a.md": "v3"})
    assert g3.status == "approved" and asked3 == []
    # and an automated approval never stands either: unattended, a code answer is not reused
    store2 = _vault_store(out / "second")
    _vault_with("bot", False, "approved", store2, vault, {"Papers/a.md": "v1"})
    shut = policy_from_env({"REPRODUCER_SHARED_VAULT": str(vault)})
    assert shut.unattended
    for i in (1, 2):
        g = vault_gate(store2, vault, {"Papers/a.md": f"w{i}"}, shut)
        assert g.status == "rejected" and g.unattended
    logs = [e for e in store2.load_evidence().values() if e.kind == "approval_auto_rejected"
            and e.content["reason"] == "no_approver"]  # fmt: skip
    assert len(logs) == 2  # each later rejection logged


def test_automated_full_run_approval_applies_to_that_call_only(tmp_path: Path) -> None:
    from reproducer.domain.approval import (
        approval_request_evidence,
        policy_from_env,
        register_approval_handler,
        request_digest,
        unregister_approval_handler,
    )
    from reproducer.graph.nodes.execute import full_run_gate

    store = RunStore(tmp_path / "out")
    req = approval_request_evidence(
        action="full_run", subject="c1", cost={"gpu_h": 0.5}, detail={"command": "python x"},
        input_digest=request_digest("full_run", {"claim_id": "c1", "run_digest": "r"}),
        source="repo:x@0", links=("p" * 64,),
    )  # fmt: skip
    answers = iter(["approved", "rejected"])
    register_approval_handler("bot", lambda r: (next(answers), "auto"))
    try:
        policy = policy_from_env({"REPRODUCER_APPROVAL": "strict"})
        assert full_run_gate(store, req, policy, 0.5).status == "approved"
        assert full_run_gate(store, req, policy, 0.5).status == "rejected"  # asked again
    finally:
        unregister_approval_handler("bot")
    autos = [e for e in store.load_evidence().values() if e.kind == "approval_automated"]
    assert [(a.content["ask"], a.content["decision"]) for a in autos] == [
        (0, "approved"),
        (1, "rejected"),
    ]
    assert len([e for e in store.load_evidence().values() if e.kind == "approval_request"]) == 1


def test_cli_queue_shows_a_code_only_answered_request_as_awaiting_human(
    pipeline_fixture: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    from reproducer.cli import print_queue

    out, _ = pipeline_fixture
    store, vault = _vault_store(out), out / "team_vault"
    g, _asked = _vault_with("bot", False, "approved", store, vault, {"Papers/a.md": "v1"})
    assert g.status == "rejected"  # non_human_approver
    (req,) = _requests(out)
    capsys.readouterr()
    assert print_queue(out, RunStore(out)) == 1
    text = capsys.readouterr().out
    assert "approval requests: 1 awaiting human" in text
    assert f"[{req.evidence_id[:12]}] shared_vault_write" in text and "(awaiting human)" in text
    assert ("code answer (newest of 1, not standing): rejected (answered approved: "
            "non_human_approver) by handler:bot") in text  # fmt: skip
    assert f"approve --out {out} {req.evidence_id[:12]}" in text
    # once a human decides, it leaves the queue
    store.append_evidence(approval_decision_evidence(req, "approved", "ok"))
    capsys.readouterr()
    assert print_queue(out, RunStore(out)) == 0


def test_cli_vault_command_is_gated_for_the_shared_vault(
    pipeline_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    out, spec = pipeline_fixture
    _install(monkeypatch, PipelineFakes())
    run_pipeline(out, spec, _ok_fakes(), env={})  # a store with notes to render
    cli = _patch_cli(monkeypatch, _ok_fakes())
    team = out.parent / "team_vault"
    monkeypatch.setenv("REPRODUCER_SHARED_VAULT", str(team))
    capsys.readouterr()

    # a private vault is not gated (and nothing is written to the store)
    before = RunStore(out).load_evidence()
    assert cli.main(["vault", "--out", str(out), "--vault", str(out.parent / "mine")]) == 0
    assert RunStore(out).load_evidence() == before

    args = ["vault", "--out", str(out), "--vault", str(team)]
    assert cli.main(args) == 4
    text = capsys.readouterr().out
    assert "awaiting_approval" in text and "nothing written" in text and not team.exists()
    (req,) = [r for r in _requests(out) if r.content["action"] == "shared_vault_write"]
    rid = req.evidence_id[:12]
    assert f"approve --out {out} {rid}" in text
    assert cli.main(args) == 4 and len(_requests(out)) == 1  # same request, no duplicate

    assert cli.main(["approve", "--out", str(out), rid]) == 0
    capsys.readouterr()
    assert cli.main(args) == 0 and (team / "Papers").is_dir()
    assert "created:" in capsys.readouterr().out

    assert cli.main(["reject", "--out", str(out), rid, "--note", "freeze"]) == 0  # revoke
    capsys.readouterr()
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert "rejected by human: freeze" in text and "nothing written" in text
    assert len(_requests(out)) == 1


def test_rejected_full_run_exits_0_with_clear_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from reproducer import cli
    from reproducer.cli import pipeline_failed
    from reproducer.domain.approval import GateResult
    from reproducer.graph.nodes.pipeline import WorkerResult

    out = tmp_path / "out"
    RunStore(out).append_evidence(make_evidence(kind="repo_file", source="t", locator="x",
                                                content={}, confidence="derived",
                                                authority="rule"))  # fmt: skip
    req = make_evidence(kind="approval_request", source="repo", locator="approval:full_run:c10",
                        content={"action": "full_run", "subject": "c10"}, confidence="derived",
                        authority="rule", links=("p" * 64,))  # fmt: skip
    dec = approval_decision_evidence(req, "rejected", "too expensive")
    rejected = ex.ClaimRun("c10", "python train.py", "img", "d" * 64, "rejected",
                           approval=GateResult("rejected", "too expensive", req, dec))  # fmt: skip
    monkeypatch.setattr(cli, "run_claims", lambda *a, **kw: [rejected])
    monkeypatch.delenv("REPRODUCER_APPROVAL", raising=False)
    assert cli.main(["run", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "status:       rejected by human: too expensive" in text
    assert "the claim stays open" in text
    assert not pipeline_failed({"worker_results": [WorkerResult("c10", (rejected,))]})
    skipped = ex.ClaimRun("c10", "python train.py", "img", "d" * 64, "skipped")
    assert pipeline_failed({"worker_results": [WorkerResult("c10", (skipped,))]})


# --- metric-computation flag: never auto-applied, warned in the queue ------------------------


def _loss_line_patch(prompt: str, n: int) -> str:
    """A valid patch on the `loss = ...` line, which computes the printed test_acc."""
    import re

    from test_setup_graph import _patch

    m = re.search(r"^\s*(\d+)\| (loss = torch\.tensor\(1\.5\).*)$", prompt, re.MULTILINE)
    assert m, prompt
    return _patch(int(m.group(1)), m.group(2), "loss = torch.tensor(1.5)  # fixed")


def test_flagged_patch_awaits_approval_even_when_off(
    setup_fixture: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    from reproducer.cli import print_queue

    out, spec = setup_fixture
    final = run_setup(out, spec, Fakes(_index_scenario, critic=_loss_line_patch, approval="off"))
    assert final_setup_status(final) == "awaiting_approval"
    assert final["critic_state"].stack == () and _kinds(out).count("critic_patch") == 0
    (req,) = _requests(out)
    touch = req.content["detail"]["metric_lines_touched"]
    assert touch["lines"] and touch["replaces_source"] == []
    assert "always needs approval" in req.content["reason"]

    print_queue(out, RunStore(out))
    text = capsys.readouterr().out
    lines = ", ".join(f"L{n}" for n in touch["lines"])
    assert f"WARNING: edits lines that compute the reported metric: {lines}" in text
    assert "replaces the metric source" not in text


def test_unflagged_patch_is_applied_when_off(setup_fixture: tuple[Path, Path]) -> None:
    out, spec = setup_fixture
    final = run_setup(out, spec, Fakes(_index_scenario, critic=_item_patch, approval="off"))
    assert final_setup_status(final) == "ready" and _requests(out) == []
    (patch,) = [e for e in RunStore(out).load_evidence().values() if e.kind == "critic_patch"]
    assert "metric_lines_touched" not in patch.content


def test_cli_smoke_on_a_store_with_3_prior_attempts_starts_at_0_and_logs_them(
    setup_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    """The standalone `smoke` command counts critic attempts per invocation, like reproduce."""
    from reproducer.graph.nodes.critic import fold_critic_state

    out, spec = setup_fixture
    run_setup(out, spec, _gated())
    for i in range(3):
        _decide(out, "rejected", f"no {i}")
        run_setup(out, spec, _gated())
    assert fold_critic_state(RunStore(out).load_evidence().values()).attempts == 3
    fakes = _gated()
    cli = _patch_cli(monkeypatch, fakes)
    monkeypatch.setattr(cli, "image_exists", lambda tag: True)  # built by the setup runs
    loop = cli.smoke_loop
    monkeypatch.setattr(cli, "smoke_loop", lambda *a, **kw: loop(*a, runner=fakes.runner, **kw))
    assert cli.main(["smoke", "--out", str(out), "--auto-fix"]) == 4  # awaits the human
    text = capsys.readouterr().out
    assert "3 attempt(s) by earlier invocations in the store (audit); this invocation starts " \
           f"at 0/{MAX_CRITIC_ATTEMPTS}" in text  # fmt: skip
    # 3 stored attempts >= the cap, yet the loop routes to the critic (which re-asks the
    # stored, undecided request) instead of stopping max_critic: the counter started at 0
    assert "max_critic" not in text and "critic:         awaiting_approval" in text
    assert "stop:           awaiting_approval" in text
    # the undecided request read again is this invocation's one attempt
    assert f"1/{MAX_CRITIC_ATTEMPTS} attempt(s) this invocation (3 in the store)" in text
