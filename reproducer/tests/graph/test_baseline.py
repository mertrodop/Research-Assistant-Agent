"""The rules-only baseline (`reproduce --baseline rules`, graph/nodes/baseline.py) on the real
setup graph with the setup-graph fakes: rule subtasks, rule plan, known-fix-only smoke, no
Reflexion, zero LLM calls; and --baseline-dry's plan comparison."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from test_pipeline import PipelineFakes
from test_setup_graph import Fakes, _git

import reproducer.graph.nodes.pipeline as pl
from reproducer.domain.contracts import ArgOption, ReproSpec
from reproducer.domain.evidence import BASELINE_SYSTEM, make_evidence, system_tag
from reproducer.domain.ledger import (
    Tolerance,
    ToleranceConfig,
    compute_ledger,
    unplanned_ledger,
)
from reproducer.domain.unknowns import fold_unknowns
from reproducer.graph.build import SETUP_RECURSION_LIMIT, build_setup_graph
from reproducer.graph.nodes.baseline import (
    compare_plans,
    dry_report,
    format_dry_report,
    match_setup_flag,
    mentions_dataset,
)
from reproducer.graph.nodes.smoke import PROBE_OK
from reproducer.graph.routing import BASELINE_RULES, final_setup_status
from reproducer.providers.git import clone_repo
from reproducer.providers.store import RunStore

TRAIN = (
    "import argparse\n"
    "p = argparse.ArgumentParser()\n"
    "p.add_argument('--dataset', default='cifar10', choices=['cifar10', 'cifar100', 'svhn'])\n"
    "p.add_argument('--batch_size', type=int, default=128)\n"
    "p.add_argument('--lr', type=float, default=0.1)\n"
    "p.add_argument('--epochs', type=int, default=10)\n"
    "args = p.parse_args()\n"
    "import torch\n"
    "loss = torch.tensor(1.5)\n"
    "x = loss.data[0]\n"
    "open('logs/x.csv', 'w').write('epoch,acc\\n')\n"
    "correct, total = 96, 100\n"
    "acc = 100.0 * correct / total\n"
    "print('test_acc: %.3f' % (acc))\n"
)
LINES = TRAIN.split("\n")
BAD_LINE = LINES.index("x = loss.data[0]") + 1
WRITE_LINE = LINES.index("open('logs/x.csv', 'w').write('epoch,acc\\n')") + 1
README = (
    "# demo\n\nTrain:\n\n```bash\n"
    "python train.py --dataset cifar100 --epochs 3\n"
    "python train.py --dataset cifar10 --epochs 3\n"
    "```\n"
)
SPEC = {
    "code_links": ["https://github.com/org/proj"],
    "datasets": ["CIFAR-10", "SVHN"],
    "claims": [
        {"claim_id": "c1", "metric": "test_acc", "value": 96.0, "unit": "%", "dataset": "CIFAR-10",
         "split": "test", "setting": "ResNet-18", "location": "Table 1", "quote": "96.0"},
        {"claim_id": "c2", "metric": "test_acc", "value": 95.0, "unit": "%", "dataset": "SVHN",
         "split": "test", "setting": "ResNet-18", "location": "Table 1", "quote": "95.0"},
    ],
    "setup": [
        {"name": "batch_size", "value": "64", "location": "Sec 4", "quote": "batch size 64"},
        {"name": "learning_rate", "value": "0.05", "location": "Sec 4", "quote": "lr 0.05"},
        {"name": "dropout", "value": "0.3", "location": "Sec 4", "quote": "dropout 0.3"},
        {"name": "epochs", "value": None, "location": "Sec 4", "quote": "q"},
    ],
}  # fmt: skip
PASS_LOG = "1/1 epoch\ntest_acc: 96.000\n"


def _tb(line: int, exc: str) -> str:
    return (
        "Traceback (most recent call last):\n"
        f'  File "/work/train.py", line {line}, in <module>\n'
        f"    {LINES[line - 1]}\n"
        f"{exc}\n"
    )


NO_DIR_TB = _tb(WRITE_LINE, "FileNotFoundError: [Errno 2] No such file or directory: 'logs/x.csv'")
INDEX_TB = _tb(
    BAD_LINE, "IndexError: invalid index of a 0-dim tensor. Use `tensor.item()` in Python"
)


@pytest.fixture
def fixture(tmp_path: Path) -> tuple[Path, Path]:
    src = tmp_path / "src"
    src.mkdir()
    (src / "README.md").write_text(README)
    (src / "requirements.txt").write_text("numpy==1.21.0\ntqdm\n")
    (src / "train.py").write_text(TRAIN)
    _git(src, "init", "-q", "-b", "main")
    _git(src, "add", "-A")
    _git(src, "commit", "-q", "-m", "init")
    out = tmp_path / "runs" / "proj_baseline"
    clone_repo(src.as_uri(), out / "repo")
    spec = tmp_path / "evals" / "proj" / "spec.json"
    spec.parent.mkdir(parents=True)
    spec.write_text(json.dumps(SPEC))
    return out, spec


def _scenario(smoke: list[tuple[int, str]]) -> Any:
    """Smoke runs answer from `smoke` in order (the last repeats); other stages pass."""

    def run(stage: str, image: str, work: Path, n: int) -> tuple[int, str]:
        if stage == "probe":
            return 0, PROBE_OK
        if stage == "imports":
            return 0, "REPRODUCER_IMPORTS {}"
        if stage == "run":  # the smoke run
            return smoke[min(n, len(smoke)) - 1]
        return 0, PASS_LOG

    return run


def _ok() -> Fakes:
    return Fakes(_scenario([(0, PASS_LOG)]))


def _run(out: Path, spec: Path, fakes: Fakes, **inputs: Any) -> tuple[dict[str, Any], list[str]]:
    """The baseline graph under the system tag (as the CLI runs it): (final state, nodes)."""
    deps = fakes.deps(RunStore(out))
    deps.update(env={}, gpu_lock=threading.Semaphore(1), gpu_turns=pl.GpuTurns(),
                make_critic=lambda setup: None)  # fmt: skip
    init: dict[str, Any] = {
        "out_dir": str(out), "spec_path": str(spec), "commit": None, "max_chars": 12_000,
        "max_tokens": 1_500, "status": "running", "configure_attempts": 0,
        "setup_status": "running", "known_fixes_used": 0, "smoke_iterations": 0,
        "env_builds": 0, "until": "plan", "vault_dir": str(out / "vault_out"),
        "baseline": BASELINE_RULES, "reflect": False, **inputs,
    }  # fmt: skip
    final, nodes = init, []
    with system_tag(BASELINE_SYSTEM):
        graph = build_setup_graph(deps)  # type: ignore[arg-type]
        for mode, chunk in graph.stream(init, config={"recursion_limit": SETUP_RECURSION_LIMIT},
                                        stream_mode=["updates", "values"]):  # fmt: skip
            if mode == "values":
                final = chunk
            else:
                nodes += list(chunk)
    return final, nodes


def _ledger(out: Path, spec: Path, plan_failures: dict[str, str] | None = None) -> Any:
    store = RunStore(out)
    evidence = store.load_evidence()
    claims = ReproSpec.model_validate_json(spec.read_text()).claims
    unknowns = fold_unknowns(store.load_events(), evidence)
    tol = ToleranceConfig(default=Tolerance(abs=0.5))
    return compute_ledger(claims, evidence, unknowns, tol, plan_failures=plan_failures)


def _assert_no_llm(out: Path, fakes: Fakes) -> None:
    assert fakes.llm_nodes == [] and fakes.critic_prompts == []  # no LLM was even made
    assert not RunStore(out).load_call_records()  # and no call was recorded


def _assert_all_tagged(out: Path) -> None:
    evidence = RunStore(out).load_evidence()
    assert evidence and all(ev.content.get("system") == BASELINE_SYSTEM
                            for ev in evidence.values())  # fmt: skip


def _plan(out: Path, cid: str) -> dict[str, Any]:
    plans = [ev for ev in RunStore(out).load_evidence().values()
             if ev.kind == "run_plan" and ev.content["claim_id"] == cid]  # fmt: skip
    assert len(plans) == 1
    return plans[0].content


# --- rules ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "dataset", "hit"),
    [
        ("python train.py --dataset cifar10", "CIFAR-10", True),
        ("python train.py --dataset=CIFAR10", "cifar-10", True),
        ("python train.py --data ./data/cifar-10", "CIFAR 10", True),
        ("python train.py --dataset cifar100", "CIFAR-10", False),
        ("python train.py --dataset cifar10", "CIFAR-100", False),
        ("python train.py --model resnet18", "CIFAR-10", False),
    ],
)
def test_mentions_dataset_is_case_and_punctuation_insensitive(
    line: str, dataset: str, hit: bool
) -> None:
    assert mentions_dataset(line, dataset) is hit


# --- plan ------------------------------------------------------------------------------------


def test_baseline_plan_picks_dataset_command_and_exact_setup_flag(
    fixture: tuple[Path, Path],
) -> None:
    out, spec = fixture
    fakes = _ok()
    final, nodes = _run(out, spec, fakes)
    assert final["plans"] == ["c1"] and nodes[-1] == "plan"
    c1 = _plan(out, "c1")
    # the README command naming CIFAR-10 (not the cifar100 one above it)
    assert c1["plan"]["base_command"] == "python train.py --dataset cifar10 --epochs 3"
    args = {a["flag"]: (a["value"], a["source"]) for a in c1["plan"]["args"]}
    # the dataset flag is the claim arg; the base command already passes that value, so
    # build_run_plan keeps it as the command's (shared rule: source repo)
    assert args["--dataset"][0] == "cifar10"
    assert args["--batch_size"] == ("64", "paper")  # setup name == flag: paper override
    assert args["--lr"] == ("0.05", "paper")  # learning_rate -> --lr through the alias table
    assert "--learning_rate" not in args and "--dropout" not in args  # no flag: repo default
    assert args.get("--epochs", ("3", "repo"))[1] == "repo"  # unstated: the command's value
    assert c1["argv"][:2] == ["python", "train.py"] and "--dropout" not in c1["argv"]
    mapping = [ev for ev in RunStore(out).load_evidence().values()
               if ev.kind == "baseline_mapping"]  # fmt: skip
    assert len(mapping) == 1 and mapping[0].authority == "rule"
    assert mapping[0].evidence_id in RunStore(out).load_evidence()[c1_id(out)].links
    _assert_no_llm(out, fakes)
    _assert_all_tagged(out)


def c1_id(out: Path) -> str:
    return next(i for i, ev in RunStore(out).load_evidence().items()
                if ev.kind == "run_plan" and ev.content["claim_id"] == "c1")  # fmt: skip


def test_no_matching_command_is_open_not_planned(fixture: tuple[Path, Path]) -> None:
    out, spec = fixture
    final, _ = _run(out, spec, _ok())
    assert final["plan_failures"] == {"c2": "not_planned: baseline_no_command"}
    assert not [ev for ev in RunStore(out).load_evidence().values()
                if ev.kind == "run_plan" and ev.content["claim_id"] == "c2"]  # fmt: skip
    entry = _ledger(out, spec, final["plan_failures"])["c2"]
    assert (entry.status, entry.status_reason) == ("open", "not_planned: baseline_no_command")
    # the ledger's own read of the store (CLI `ledger`) gives the same reason
    with system_tag(BASELINE_SYSTEM):
        stored = pl.stored_plan_failures(RunStore(out), out)
    assert stored == {"c2": "not_planned: baseline_no_command"}


def test_no_command_for_any_claim_ends_plan_failed_with_reasons(
    fixture: tuple[Path, Path],
) -> None:
    out, spec = fixture
    data = json.loads(spec.read_text())
    data["claims"] = [c for c in data["claims"] if c["claim_id"] == "c2"]
    spec.write_text(json.dumps(data))
    fakes = _ok()
    final, nodes = _run(out, spec, fakes)
    assert final_setup_status(final) == "plan_failed" and nodes[-1] == "plan"
    assert final["plan_failures"] == {"c2": "not_planned: baseline_no_command"}
    _assert_no_llm(out, fakes)


# --- smoke ------------------------------------------------------------------------------------


def test_baseline_smoke_known_fix_with_zero_tokens(fixture: tuple[Path, Path]) -> None:
    out, spec = fixture
    fakes = Fakes(_scenario([(1, NO_DIR_TB), (0, PASS_LOG)]))
    final, nodes = _run(out, spec, fakes, until="smoke")
    assert final_setup_status(final) == "ready" and final["known_fixes_used"] == 1
    assert "apply_known_fix" in nodes and "critic" not in nodes
    kinds = [ev.kind for ev in RunStore(out).load_evidence().values()]
    assert kinds.count("known_fix") == 1 and kinds.count("smoke_result") == 2
    _assert_no_llm(out, fakes)
    _assert_all_tagged(out)


def test_baseline_smoke_other_crash_stops_without_critic(fixture: tuple[Path, Path]) -> None:
    out, spec = fixture
    fakes = Fakes(_scenario([(1, INDEX_TB)]))
    final, nodes = _run(out, spec, fakes)
    assert final_setup_status(final) == "capped" and final["stop_reason"] == "no_rule_fix"
    assert "critic" not in nodes and "plan" not in nodes and fakes.runs["run"] == 1
    _assert_no_llm(out, fakes)
    smoke = [ev for ev in RunStore(out).load_evidence().values() if ev.kind == "smoke_result"]
    assert smoke[-1].content["capped"] is True
    assert smoke[-1].content["stop_reason"] == "no_rule_fix"
    store = RunStore(out)
    claims = ReproSpec.model_validate_json(spec.read_text()).claims
    unknowns = fold_unknowns(store.load_events(), store.load_evidence())
    for entry in (
        _ledger(out, spec)["c1"],
        unplanned_ledger(claims, list(store.load_evidence().values()), unknowns)["c1"],
    ):
        assert entry.status == "open"
        assert entry.status_reason == "not_planned: smoke_cap (no_rule_fix)"


# --- end to end -------------------------------------------------------------------------------


def test_baseline_end_to_end_zero_llm_one_attempt(
    fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    out, spec = fixture
    pf = PipelineFakes()
    monkeypatch.setattr(pl, "run_claims", pf.run_claims)  # the real plan, a faked full run
    fakes = _ok()
    final, nodes = _run(out, spec, fakes, until="vault", no_vault=True)
    assert pf.full_runs == ["c1"] and nodes.count("claim_worker") == 1
    assert "reflect" not in nodes and "apply_lesson" not in nodes  # no Reflexion
    evals = final["evaluations"]
    assert evals["c1"].status == "verified"  # the shared evaluator / ledger
    assert final["plan_failures"] == {"c2": "not_planned: baseline_no_command"}
    _assert_no_llm(out, fakes)
    # every record this run wrote carries the tag (the fake run writes through make_evidence)
    _assert_all_tagged(out)


# --- --baseline-dry ---------------------------------------------------------------------------


AGENT_PLAN = {
    "entrypoint": "train.py", "config": None, "dataset": "CIFAR-10", "metric": "test_acc",
    "args": [{"flag": "--dataset", "value": "cifar10", "source": "claim", "evidence_id": "a"},
             {"flag": "--batch_size", "value": "64", "source": "paper", "evidence_id": "b"}],
    "config_overrides": [],
}  # fmt: skip


def test_compare_plans_identical_ignores_evidence_ids() -> None:
    other = {**AGENT_PLAN, "args": [{**a, "evidence_id": "zz"} for a in AGENT_PLAN["args"]]}
    r = compare_plans("c1", AGENT_PLAN, other)
    assert (r.status, r.diffs) == ("identical", ())


def test_compare_plans_reports_field_level_diff() -> None:
    base = {
        **AGENT_PLAN,
        "args": [AGENT_PLAN["args"][0],
                 {"flag": "--lr", "value": "0.05", "source": "paper", "evidence_id": "c"}],
        "metric": "test_err",
    }  # fmt: skip
    r = compare_plans("c1", AGENT_PLAN, base)
    assert r.status == "different"
    assert r.diffs == (
        "args --batch_size: agent 64 (paper) | baseline -",
        "args --lr: agent - | baseline 0.05 (paper)",
        "metric: agent 'test_acc' | baseline 'test_err'",
    )
    src = {**AGENT_PLAN, "args": [AGENT_PLAN["args"][0], {**AGENT_PLAN["args"][1],
                                                          "source": "repo"}]}  # fmt: skip
    same = compare_plans("c1", AGENT_PLAN, src)
    assert (same.status, same.diffs) == (
        "same_values",
        ("args --batch_size: agent 64 (paper) | baseline 64 (repo)",),
    )  # the same value from another source: listed, but not "different"
    ov = {"key": "optim.lr", "value": "0.1", "source": "paper"}
    a_ov = {**AGENT_PLAN, "config_overrides": [ov]}
    b_same = {**AGENT_PLAN, "config_overrides": [{**ov, "source": "repo"}]}
    b_diff = {**AGENT_PLAN, "config_overrides": [{**ov, "value": "0.2", "source": "repo"}]}
    assert compare_plans("c1", a_ov, b_same).status == "same_values"
    assert compare_plans("c1", a_ov, b_diff).status == "different"  # a value differs
    assert compare_plans("c1", a_ov, AGENT_PLAN).status == "different"  # a key is missing
    assert format_dry_report([compare_plans("c1", a_ov, b_same)])[0] == (
        "c1: same values (provenance differs)"
    )
    assert compare_plans("c2", AGENT_PLAN, None, "not_planned: baseline_no_command").status == (
        "baseline_not_planned"
    )
    assert compare_plans("c3", None, AGENT_PLAN).status == "agent_not_planned"


def _store_plan(store: RunStore, cid: str, plan: dict[str, Any]) -> None:
    store.append_evidence(make_evidence(
        kind="run_plan", source="repo:x@0", locator=f"run_plan:{cid}",
        content={"claim_id": cid, "plan": plan}, confidence="derived", authority="rule",
        links=("x" * 64,),
    ))  # fmt: skip


def test_dry_report_on_two_stores(fixture: tuple[Path, Path]) -> None:
    out, spec = fixture
    _run(out, spec, _ok())  # the baseline store: c1 planned, c2 not
    agent = RunStore(out.parent / "proj_agent")
    baseline_c1 = _plan(out, "c1")["plan"]
    _store_plan(agent, "c1", {**baseline_c1, "args": [
        {**a, "evidence_id": "other"} for a in baseline_c1["args"]]})  # fmt: skip
    _store_plan(agent, "c2", AGENT_PLAN)
    rows = dry_report(RunStore(out), agent, ["c1", "c2"])
    assert [(r.claim_id, r.status) for r in rows] == [
        ("c1", "identical"), ("c2", "baseline_not_planned")]  # fmt: skip
    assert rows[1].detail == "not_planned: baseline_no_command"  # from the baseline_mapping
    text = format_dry_report(rows)
    assert text[-1] == (
        "identical 1 / same values (provenance differs) 0 / different 0 / "
        "not planned 1 of 2 claim(s) (vs the agent's first plans)"
    )
    assert all(r.after_lessons is None for r in rows)  # one agent plan per claim: no column


def test_dry_report_first_plan_is_main_newest_is_after_lessons(
    fixture: tuple[Path, Path],
) -> None:
    out, spec = fixture
    _run(out, spec, _ok())
    agent = RunStore(out.parent / "proj_agent")
    first = {**_plan(out, "c1")["plan"], "metric": "test_acc"}
    _store_plan(agent, "c1", first)  # pre-lesson: the same as the baseline's
    # a Reflexion lesson re-planned c1: another --lr and a config
    newest = {**first, "config": "cfg.yaml",
              "args": [{**a, "value": "0.01"} if a["flag"] == "--lr" else a
                       for a in first["args"]]}  # fmt: skip
    _store_plan(agent, "c1", newest)
    row = dry_report(RunStore(out), agent, ["c1"])[0]
    assert (row.status, row.diffs) == ("identical", ())  # main result: the FIRST agent plan
    later = row.after_lessons
    assert later is not None and later.status == "different"
    assert later.diffs == (
        "config: agent 'cfg.yaml' | baseline None",
        "args --lr: agent 0.01 (paper) | baseline 0.05 (paper)",
    )
    text = format_dry_report([row])
    assert text[:4] == [
        "c1: identical [vs agent's first plan]",
        "  after Reflexion lessons (agent's newest plan): different",
        "    config: agent 'cfg.yaml' | baseline None",
        "    args --lr: agent 0.01 (paper) | baseline 0.05 (paper)",
    ]
    assert text[-1] == (
        "after Reflexion lessons: 1 claim(s) re-planned: identical 0 / same "
        "values (provenance differs) 0 / different 1"
    )


# --- CLI --------------------------------------------------------------------------------------


def _cli_fakes(monkeypatch: pytest.MonkeyPatch, fakes: Fakes) -> list[str]:
    """Fake IO for `reproduce`; every LLM factory records its node (none may be made)."""
    from reproducer import cli

    made: list[str] = []

    def no_llm(node: str, b: Any) -> Any:
        made.append(node)
        raise AssertionError(f"LLM made for {node}")

    monkeypatch.setattr(cli, "llm_for_node", no_llm)
    monkeypatch.setattr(cli, "fallback_llm_for_node", no_llm)
    for name, fn in {"_plan_env": fakes.plan_env, "build_image": fakes.build_image,
                     "image_size_bytes": lambda tag: 1, "image_exists": fakes.image_exists,
                     "run_container": fakes.runner, "ensure_datasets": fakes.ensure_datasets,
                     "unload_ollama": fakes.unload}.items():  # fmt: skip
        monkeypatch.setattr(cli, name, fn)
    monkeypatch.delenv("REPRODUCER_VAULT", raising=False)
    return made


def test_cli_baseline_dry_compares_with_agent_store(
    fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    from reproducer import cli

    out, spec = fixture
    agent_dir = out.parent / "proj_agent"
    agent = RunStore(agent_dir)
    _store_plan(agent, "c2", AGENT_PLAN)
    fakes = _ok()
    made = _cli_fakes(monkeypatch, fakes)
    base = ["reproduce", "--spec", str(spec), "--out", str(out)]
    assert cli.main([*base, "--baseline-dry"]) == 2  # needs --agent-out
    assert "--baseline-dry needs --agent-out" in capsys.readouterr().err
    assert cli.main([*base, "--baseline-dry", "--agent-out", str(agent_dir)]) == 0
    text = capsys.readouterr().out
    assert "=== baseline-dry: baseline RunPlan vs agent RunPlan" in text
    assert "c1: agent_not_planned (no run_plan for this claim in the agent store)" in text
    assert "c2: baseline_not_planned (not_planned: baseline_no_command)" in text
    assert "LLM:            0 call(s)" in text and made == []
    assert fakes.runs.get("run") == 1  # the smoke ran; no full run (stopped after the plan)
    report = json.loads((out / "baseline_dry.json").read_text())
    assert [c["status"] for c in report["claims"]] == ["agent_not_planned", "baseline_not_planned"]
    _assert_all_tagged(out)
    # a different agent plan for c1: field-level diff (the store is reused: no new smoke)
    c1 = _plan(out, "c1")["plan"]
    _store_plan(agent, "c1", {**c1, "args": [a for a in c1["args"] if a["flag"] != "--batch_size"]})
    assert cli.main([*base, "--baseline-dry", "--agent-out", str(agent_dir)]) == 0
    text = capsys.readouterr().out
    assert "c1: different" in text
    assert "  args --batch_size: agent - | baseline 64 (paper)" in text
    assert (
        "identical 0 / same values (provenance differs) 0 / different 1 / not planned 1 "
        "of 2 claim(s) (vs the agent's first plans)"
    ) in text and made == []
    # the ledger of the baseline store (tag from its marker): c2 open, not planned
    assert cli.main(["ledger", "--out", str(out)]) == 0
    assert "not_planned: baseline_no_command" in capsys.readouterr().out


def test_cli_baseline_and_agent_stores_never_mix(
    fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    from reproducer import cli

    out, spec = fixture
    agent_dir = out.parent / "proj_agent"
    _store_plan(RunStore(agent_dir), "c1", AGENT_PLAN)
    _cli_fakes(monkeypatch, _ok())
    # the baseline into a store holding agent evidence
    args = ["reproduce", "--spec", str(spec), "--out", str(agent_dir), "--baseline", "rules"]
    assert cli.main(args) == 2
    assert "holds agent evidence" in capsys.readouterr().err
    # the agent into a baseline store
    assert cli.main(["reproduce", "--spec", str(spec), "--out", str(out), "--baseline", "rules",
                     "--until", "smoke"]) == 0  # fmt: skip
    capsys.readouterr()
    assert (out / "baseline_rules.json").is_file()
    assert cli.main(["reproduce", "--spec", str(spec), "--out", str(out)]) == 2
    assert "is a rules-only baseline store" in capsys.readouterr().err
    # --agent-out must be an agent store
    args = ["reproduce", "--spec", str(spec), "--out", str(out), "--baseline-dry",
            "--agent-out", str(out)]  # fmt: skip
    assert cli.main(args) == 2


def test_dry_report_agent_store_that_never_planned(fixture: tuple[Path, Path]) -> None:
    out, spec = fixture
    _run(out, spec, _ok())
    agent = RunStore(out.parent / "proj_agent")  # stopped at smoke: its ledger reason
    agent.append_evidence(make_evidence(
        kind="smoke_result", source="repo:x@0", locator="smoke:1",
        content={"passed": False, "capped": True, "stop_reason": "max_critic"},
        confidence="observed", authority="execution",
    ))  # fmt: skip
    rows = dry_report(RunStore(out), agent, ["c1", "c2"])
    assert (rows[0].status, rows[0].detail) == (
        "agent_not_planned", "agent store: not_planned: smoke_cap (max_critic)")  # fmt: skip
    assert rows[1].status == "baseline_not_planned"  # the baseline side is reported first


# --- setup field aliases ----------------------------------------------------------------------


def _spec(*flags: str) -> tuple[ArgOption, ...]:
    return tuple(ArgOption.model_validate({"option_strings": [f], "dest": f.lstrip("-").replace(
        "-", "_"), "type": "float"}) for f in flags)  # fmt: skip


@pytest.mark.parametrize(
    ("name", "flags", "want"),
    [
        ("learning_rate", ("--lr",), ("--lr", "alias:lr")),
        ("learning_rate", ("--lr", "--learning_rate"), ("--learning_rate", "exact")),
        ("learning_rate", ("--lr", "--learning-rate"), ("--learning-rate", "separator")),
        ("batch_size", ("--batch-size",), ("--batch-size", "separator")),
        ("batch_size", ("--bs",), ("--bs", "alias:bs")),
        ("lr", ("--learning_rate",), ("--learning_rate", "alias:learning_rate")),
        ("epochs", ("--n-epochs", "--num_epochs"), ("--num_epochs", "alias:num_epochs")),
        ("weight_decay", ("--wd",), ("--wd", "alias:wd")),
        ("dropout", ("--drop",), None),
    ],
)
def test_setup_flag_alias_table(name: str, flags: tuple[str, ...], want: Any) -> None:
    hit = match_setup_flag(_spec(*flags), name)
    assert (None if hit is None else (hit[1], hit[2])) == want


def test_alias_rule_recorded_in_mapping_and_exact_wins(fixture: tuple[Path, Path]) -> None:
    out, spec = fixture
    _run(out, spec, _ok())
    (m,) = [ev for ev in RunStore(out).load_evidence().values() if ev.kind == "baseline_mapping"]
    assert m.content["setup_rules"] == {
        "batch_size": {"flag": "--batch_size", "rule": "exact"},
        "learning_rate": {"flag": "--lr", "rule": "alias:lr"},
    }
    # a repo with both --learning_rate and --lr: the exact flag wins
    src = out.parent.parent / "src"
    train = TRAIN.replace("p.add_argument('--lr'", "p.add_argument('--learning_rate', "
                          "type=float, default=0.1)\np.add_argument('--lr'")  # fmt: skip
    (src / "train.py").write_text(train)
    _git(src, "commit", "-q", "-am", "both flags")
    out2 = out.parent / "proj_baseline2"
    clone_repo(src.as_uri(), out2 / "repo")
    _run(out2, spec, _ok())
    args = {a["flag"]: (a["value"], a["source"]) for a in _plan(out2, "c1")["plan"]["args"]}
    assert args["--learning_rate"] == ("0.05", "paper") and "--lr" not in args
    (m2,) = [ev for ev in RunStore(out2).load_evidence().values()
             if ev.kind == "baseline_mapping"]  # fmt: skip
    assert m2.content["setup_rules"]["learning_rate"] == {
        "flag": "--learning_rate", "rule": "exact"}  # fmt: skip


# --- ledger when the baseline plans nothing ---------------------------------------------------


def test_cli_ledger_on_baseline_store_without_plans(
    fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    from reproducer import cli

    out, spec = fixture
    data = json.loads(spec.read_text())
    data["claims"] = [c for c in data["claims"] if c["claim_id"] == "c2"] + [
        {**data["claims"][1], "claim_id": "c3", "dataset": "MNIST"}]  # fmt: skip
    spec.write_text(json.dumps(data))
    _cli_fakes(monkeypatch, _ok())
    args = ["reproduce", "--spec", str(spec), "--out", str(out), "--baseline", "rules"]
    assert cli.main(args) == 1  # plan_failed: no claim planned
    capsys.readouterr()
    evidence = RunStore(out).load_evidence()
    assert not [ev for ev in evidence.values() if ev.kind == "run_plan"]
    (m,) = [ev for ev in evidence.values() if ev.kind == "baseline_mapping"]
    assert m.content["mapping"] is None and m.content["system"] == BASELINE_SYSTEM
    assert cli.main(["ledger", "--out", str(out)]) == 0  # later, read-only
    text = capsys.readouterr().out
    assert text.count("status:       open (not_planned: baseline_no_command)") == 2  # c2, c3
    assert text.count("skipped:      not_planned: baseline_no_command") == 2
    assert "missing" not in text.lower() and "error" not in text.lower()
    with system_tag(BASELINE_SYSTEM):
        ledger = _ledger(out, spec, pl.stored_plan_failures(RunStore(out), out))
    assert {c: (e.status, e.status_reason) for c, e in ledger.items()} == {
        "c2": ("open", "not_planned: baseline_no_command"),
        "c3": ("open", "not_planned: baseline_no_command"),
    }
    # re-running finds the stored record and maps again (rules, no LLM): nothing new
    n = len(evidence)
    assert cli.main(args) == 1
    assert len(RunStore(out).load_evidence()) == n


# --- --agent-out without any run_plan ---------------------------------------------------------


def test_cli_refuses_unplanned_agent_store_unless_allowed(
    fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    from reproducer import cli

    out, spec = fixture
    agent = RunStore(out.parent / "proj_agent")  # stopped at smoke: no run_plan
    agent.append_evidence(make_evidence(
        kind="smoke_result", source="repo:x@0", locator="smoke:1",
        content={"passed": False, "capped": True, "stop_reason": "max_critic"},
        confidence="observed", authority="execution",
    ))  # fmt: skip
    fakes = _ok()
    _cli_fakes(monkeypatch, fakes)
    args = ["reproduce", "--spec", str(spec), "--out", str(out), "--baseline-dry",
            "--agent-out", str(agent.root)]  # fmt: skip
    assert cli.main(args) == 2
    err = capsys.readouterr().err
    assert "the agent store has no run_plan" in err and "--allow-unplanned-agent" in err
    assert not fakes.runs and not (out / "baseline_rules.json").exists()  # refused up front
    assert cli.main([*args, "--allow-unplanned-agent"]) == 0
    text = capsys.readouterr().out
    assert "c1: agent_not_planned (agent store: not_planned: smoke_cap (max_critic))" in text
    assert "c2: baseline_not_planned (not_planned: baseline_no_command)" in text


# --- known-fix rule patch (async_kwarg) under the frozen gate, unattended ---------------------


def _async_fixture(tmp_path: Path, old: str, new: str) -> tuple[Path, Path]:
    """The baseline fixture with one `async=True` call (Python 3.7+: SyntaxError)."""
    global TRAIN
    saved = TRAIN
    assert TRAIN.count(old) == 1
    TRAIN = TRAIN.replace(old, new)
    try:
        return fixture.__wrapped__(tmp_path)  # type: ignore[attr-defined]
    finally:
        TRAIN = saved


def _async_scenario(stage: str, image: str, work: Path, n: int) -> tuple[int, str]:
    if stage == "probe":
        return 0, PROBE_OK
    if stage == "imports":
        return 0, "REPRODUCER_IMPORTS {}"
    lines = (work / "train.py").read_text().split("\n")
    bad = [(i, ln) for i, ln in enumerate(lines, 1) if "async=" in ln]
    if stage == "run" and bad:
        i, ln = bad[0]
        return 1, (
            f'  File "train.py", line {i}\n    {ln.strip()}\n    ^\nSyntaxError: invalid syntax\n'
        )
    return 0, PASS_LOG


def test_rule_patch_on_a_training_line_is_applied_and_labelled_known_fix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from reproducer.cli import print_setup_summary

    out, spec = _async_fixture(tmp_path, "loss = torch.tensor(1.5)\n",
                               "loss = torch.tensor(1.5).cuda(async=True)\n")  # fmt: skip
    final, _ = _run(out, spec, Fakes(_async_scenario))
    assert not final.get("fallback_reason")
    log = final["smoke_log"]
    assert log[0].patch_by == "known_fix: async_kwarg" and log[0].patch.startswith("patched")
    assert final["critic_attempts"] == 0 and len(final["critic_state"].stack) == 1
    print_setup_summary(final, [], 0.0)
    text = capsys.readouterr().out
    assert "     known_fix: async_kwarg: patched train.py: known fix async_kwarg" in text
    assert "critic:" not in text.split("smoke:", 1)[1].split("counters:", 1)[0]


def test_rule_patch_rejected_by_the_frozen_gate_unattended_stops_needs_human(
    tmp_path: Path,
) -> None:
    bad = "correct, total = torch.tensor(96).cuda(async=True), 100\n"  # feeds test_acc
    out, spec = _async_fixture(tmp_path, "correct, total = 96, 100\n", bad)
    final, nodes = _run(out, spec, Fakes(_async_scenario))  # env {}: no approver
    assert not final.get("fallback_reason"), final.get("fallback_reason")
    assert "fallback" not in nodes and nodes[-1] == "apply_known_fix"
    assert final["stop_reason"] == "needs_human_unattended"
    assert final_setup_status(final) == "capped"
    detail = final["stop_detail"]
    assert detail.startswith("rule patch: patch to train.py rejected in code: frozen_eval_region")
    assert "no approver available" in detail
    assert final["smoke_log"][-1].patch_by == "known_fix: async_kwarg"
    (rej,) = [e for e in RunStore(out).load_evidence().values() if e.kind == "patch_rejected"]
    assert rej.content["reason"] == "frozen_eval_region"


def test_rule_c_cites_only_the_scanner_lines_a_claim_reads() -> None:
    """random_erasing's cifar.py scanner lines: the constant header and the mixed train / test
    logger line are not cited; the Test Acc print and the two-line best_acc (by its value
    line) are. Nothing a claim reads -> rule_workflow falls back to every line."""
    from reproducer.domain.contracts import ResultClaim
    from reproducer.graph.nodes.baseline import claim_metric_lines

    results = [
        {"path": "cifar.py", "line_no": 169, "line": "logger.set_names(['Learning Rate', "
         "'Train Loss', 'Valid Loss', 'Train Acc.', 'Valid Acc.'])"},
        {"path": "cifar.py", "line_no": 175,
         "line": "print(' Test Loss:  %.8f, Test Acc:  %.2f' % (test_loss, test_acc))"},
        {"path": "cifar.py", "line_no": 188,
         "line": "logger.append([state['lr'], train_loss, test_loss, train_acc, test_acc])"},
        {"path": "cifar.py", "line_no": 205, "line": "print('Best acc:')"},
        {"path": "cifar.py", "line_no": 206, "line": "print(best_acc)"},
    ]  # fmt: skip
    err = ResultClaim(claim_id="c", metric="test_error", value=6.73, unit="%", dataset="cifar10",
                      split="test", setting="s", location="T1", quote="6.73")  # fmt: skip
    assert claim_metric_lines(results, [err]) == [
        ("print(' Test Loss:  %.8f, Test Acc:  %.2f' % (test_loss, test_acc))", "test_acc"),
        ("print(best_acc)", "best_acc"),
    ]
    other = err.model_copy(update={"metric": "bleu", "unit": None})
    assert claim_metric_lines(results, [other]) == []  # -> rule C cites every line
    assert claim_metric_lines(results, []) == []


def test_dry_report_on_a_smoke_capped_baseline_store_shows_the_stop_reason(
    tmp_path: Path,
) -> None:
    """Setup stopped before planning (no baseline_mapping): each claim shows the smoke's stop
    reason and failure instead of "-", in the text and in the JSON row."""
    from reproducer.graph.nodes.baseline import comparison_json

    base = RunStore(tmp_path / "base")
    tb = {"exc_type": "RuntimeError", "message": "view size is not compatible\nmore",
          "frames": [], "repo_frame": {"file": "/work/utils/eval.py", "func": "accuracy",
                                       "line": 16}}  # fmt: skip
    base.append_evidence(make_evidence(
        kind="smoke_result", source="repo:x@0", locator="smoke:1",
        content={"passed": False, "capped": True, "stop_reason": "no_rule_fix", "traceback": tb},
        confidence="observed", authority="execution",
    ))  # fmt: skip
    agent = RunStore(tmp_path / "agent")
    _store_plan(agent, "c1", AGENT_PLAN)
    (row,) = dry_report(base, agent, ["c1"])
    want = ("not_planned: no_rule_fix: RuntimeError: view size is not compatible at "
            "utils/eval.py:16")  # fmt: skip
    assert (row.status, row.detail) == ("baseline_not_planned", want)
    assert format_dry_report([row])[0] == f"c1: baseline_not_planned ({want})"
    assert comparison_json(row)["detail"] == want
    # a store that never smoked: the ledger's reason, never "-"
    (empty,) = dry_report(RunStore(tmp_path / "none"), agent, ["c1"])
    assert empty.detail == "not_planned: no smoke run"
