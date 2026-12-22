"""Pins by code (requirement files win over subtask A), env_deviation in the env plan and the
env_version_deviation inferred reason, stale subtask records, the notebook papermill command
(D63) and the xet cache location."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.providers.store import RunStore

SRC = "repo:x@1"
REQS = "datasets==2.13.1\nlime==0.2.0.1\ntransformers>=4.30\npandas\nnumpy==1.25.0 ; python_version < '3.8'\n"  # noqa: E501


def _req_evidence(text: str = REQS, path: str = "requirements.txt") -> Evidence:
    from reproducer.graph.nodes.subtasks import facts_to_evidence, parse_requirements_txt

    facts = parse_requirements_txt(text)
    return facts_to_evidence(source=SRC, path=path, parser="requirements_txt", result=facts,
                             source_evidence_id="f" * 64)  # fmt: skip


def _spec(store: RunStore, packages: list[dict[str, Any]], **meta: Any) -> Evidence:
    from reproducer.graph.nodes.subtasks import subtask_code_version

    meta.setdefault("code_version", subtask_code_version("A"))
    ev = make_evidence(kind="env_spec", source=SRC, locator="subtask:A",
                       content={"python": None, "packages": packages, "gpu_required": False,
                                "unknowns": [], **meta},
                       confidence="derived", authority="llm")  # fmt: skip
    store.append_evidence(ev)
    return ev


def _plan(tmp_path: Path) -> Any:
    from reproducer.graph.nodes.env import plan_env

    (tmp_path / "repo").mkdir(exist_ok=True)
    (tmp_path / "repo" / "run.py").write_text("print('hi')\n")
    return plan_env(tmp_path, True, gpu_query=lambda: None)


def test_file_pins_skip_markers_dev_files_and_keep_first_file() -> None:
    from reproducer.domain.pins import file_pins

    dev = _req_evidence("datasets==9.9\npytest==8.0\n", "requirements-dev.txt")
    sub = _req_evidence("lime==0.1\n", "docs/requirements.txt")
    pins = file_pins([sub, dev, _req_evidence()], SRC)
    assert {k: p.version for k, p in pins.items()} == {
        "datasets": "2.13.1",
        "lime": "0.2.0.1",
        "transformers": ">=4.30",
        "pandas": None,
    }
    assert pins["datasets"].exact and pins["datasets"].line_no == 1


def test_llm_omitting_a_pinned_package_gets_it_pinned_anyway(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    store.append_evidence(_req_evidence())
    _spec(store, [{"name": "torch", "version": None, "citation": None}])  # A saw only torch
    pe = _plan(tmp_path)
    pip = set(pe.plan.pip_packages)
    assert {"datasets==2.13.1", "lime==0.2.0.1", "transformers>=4.30", "pandas"} <= pip
    assert pe.pin_conflicts == ()


def test_llm_version_differing_from_the_file_uses_the_file_and_records_the_conflict(
    tmp_path: Path,
) -> None:
    from reproducer.graph.nodes.env import prepare_env

    store = RunStore(tmp_path)
    req = _req_evidence()
    store.append_evidence(req)
    spec = _spec(store, [{"name": "datasets", "version": "2.19.0", "citation": None},
                         {"name": "transformers", "version": "4.31.0", "citation": None},
                         {"name": "scipy", "version": "1.10.1", "citation": None}])  # fmt: skip
    pe = _plan(tmp_path)
    pip = set(pe.plan.pip_packages)
    assert "datasets==2.13.1" in pip and "datasets==2.19.0" not in pip  # the file wins
    assert "transformers>=4.30" in pip  # 4.31.0 satisfies the file's clause: no conflict
    assert "scipy==1.10.1" in pip  # a package the files do not list: A may add it
    (c,) = pe.pin_conflicts
    assert c.kind == "pin_conflict" and c.authority == "rule"
    assert c.content == {"package": "datasets", "file_spec": "==2.13.1",
                         "file_path": "requirements.txt", "line_no": 1,
                         "llm_version": "2.19.0", "used": "2.13.1"}  # fmt: skip
    assert c.links == (req.evidence_id, spec.evidence_id)
    prep = prepare_env(tmp_path, store, pe, assumptions=False)
    assert c.evidence_id in store.load_evidence()
    assert req.evidence_id in prep.evidence.links  # the env plan cites the parsed file


def test_env_deviation_changes_only_that_pin_and_marks_runs_inferred(tmp_path: Path) -> None:
    from reproducer.domain.evaluate import _recorded_reasons
    from reproducer.graph.nodes.data import env_deviation_evidence
    from reproducer.graph.nodes.env import prepare_env

    store = RunStore(tmp_path)
    store.append_evidence(_req_evidence())
    _spec(store, [])
    probe = make_evidence(kind="dataset_offline_probe", source=SRC, locator="hf:org/d#offline",
                          content={"ok": False, "error": "offline"}, confidence="observed",
                          authority="execution")  # fmt: skip
    dev = env_deviation_evidence("datasets", "2.13.1", "2.16.0", "cannot load offline",
                                 probe.evidence_id, ["2.16.0: ok"], SRC,
                                 {"pyarrow": "14.0.2", "lime": "0.2.0.9"})  # fmt: skip
    store.append_evidence(probe)
    store.append_evidence(dev)
    pe = _plan(tmp_path)
    pip = set(pe.plan.pip_packages)
    assert "datasets==2.16.0" in pip and "lime==0.2.0.1" in pip  # every other pin kept
    assert "pyarrow==14.0.2" in pip  # unpinned by the repo: the probe-tested version
    (d,) = [d for d in pe.plan.deviations if d.field == "package:datasets"]
    assert (d.stated, d.chosen) == ("2.13.1", "2.16.0")
    plan_ev = prepare_env(tmp_path, store, pe, assumptions=False).evidence
    run = make_evidence(kind="run_result", source=SRC, locator="run:1",
                        content={"claim_id": "c"}, confidence="observed",
                        authority="execution", links=(plan_ev.evidence_id,))  # fmt: skip
    store.append_evidence(run)
    reasons, _ = _recorded_reasons(run, store.load_evidence(), {})
    (r,) = [r for r in reasons if r.kind == "env_version_deviation"]
    assert dev.evidence_id in r.evidence_ids and plan_ev.evidence_id in r.evidence_ids


def test_stale_subtask_a_is_ignored_and_not_resumed(tmp_path: Path) -> None:
    from reproducer.graph.nodes.env import stored_env_spec
    from reproducer.graph.nodes.pipeline import stored_subtask_kinds

    store = RunStore(tmp_path)
    _spec(store, [{"name": "a", "version": "1", "citation": None}], code_version="old")
    with pytest.raises(ValueError, match="stale"):
        stored_env_spec(store)
    assert "A" not in stored_subtask_kinds(store.load_evidence(), SRC)  # recomputed
    fresh = _spec(store, [{"name": "b", "version": "2", "citation": None}])
    assert stored_env_spec(store).evidence_id == fresh.evidence_id  # the stale one ignored
    assert "A" in stored_subtask_kinds(store.load_evidence(), SRC)
    newer = _spec(store, [{"name": "c", "version": "3", "citation": None}])  # a later rerun
    assert stored_env_spec(store).evidence_id == newer.evidence_id


def test_subtask_code_version_follows_the_env_and_pin_code(monkeypatch: Any) -> None:
    from reproducer.domain import pins
    from reproducer.graph.nodes import subtasks

    before = subtasks.subtask_code_version("A")
    real = subtasks.pins.rules_digest if hasattr(subtasks, "pins") else pins.rules_digest
    monkeypatch.setattr(pins, "rules_digest", lambda *t: real(*t, "changed"))
    assert subtasks.subtask_code_version("A") != before


NB = {"cells": [{"cell_type": "code", "metadata": {"tags": ["parameters"]}, "outputs": [],
                 "execution_count": None, "source": ["model = 'base'\n", "n_samples = 100"]},
                {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                 "source": ["print(f'accuracy: {0.9}')"]}],
      "metadata": {}, "nbformat": 4, "nbformat_minor": 5}  # fmt: skip


def test_notebook_command_record_is_made_by_code_and_renders_papermill() -> None:
    from reproducer.domain.contracts import ArgOption
    from reproducer.domain.notebook import code_view
    from reproducer.domain.run_plan import command_flags, render_command, split_command
    from reproducer.graph.nodes.subtasks import (
        candidate_json,
        facts_to_evidence,
        notebook_candidate,
        notebook_command_evidence,
    )

    view = code_view(json.dumps(NB)) or ""
    cand = notebook_candidate("eval.ipynb", view)
    inv = make_evidence(kind="repo_file", source=SRC, locator="inventory",
                        content={"files": []}, confidence="observed", authority="repo")  # fmt: skip
    parsed = facts_to_evidence(source=SRC, path="eval.ipynb", parser="entrypoint",
                               result=candidate_json(cand),
                               source_evidence_id="e" * 64)  # fmt: skip
    (cmd,) = notebook_command_evidence({inv.evidence_id: inv, parsed.evidence_id: parsed})
    assert cmd.kind == "command" and cmd.authority == "rule" and cmd.confidence == "derived"
    assert cmd.locator == "eval.ipynb#commands" and cmd.links == (parsed.evidence_id,)
    (row,) = cmd.content["result"]
    line = row["line"]
    assert line == "papermill eval.ipynb /out/executed.ipynb -p model base -p n_samples 100"
    spec = tuple(ArgOption.model_validate(a.model_dump()) for a in cand.arguments)
    assert command_flags(line, "eval.ipynb", spec) == [("--model", "base"),
                                                       ("--n_samples", "100")]  # fmt: skip
    assert split_command(line, "eval.ipynb", spec)[0] == [
        "papermill",
        "eval.ipynb",
        "/out/executed.ipynb",
    ]
    with pytest.raises(ValueError, match="not a parameter"):
        command_flags(line + " -p other 1", "eval.ipynb", spec)

    class _Plan:  # the fields render_command reads
        base_command = line
        entrypoint = "eval.ipynb"
        args = [
            type("A", (), {"flag": "--model", "value": "large"})(),
            type("A", (), {"flag": "--n_samples", "value": "100"})(),
        ]

    assert render_command(_Plan(), spec) == [  # type: ignore[arg-type]
        "papermill",
        "eval.ipynb",
        "/out/executed.ipynb",
        "-p",
        "model",
        "large",
        "-p",
        "n_samples",
        "100",
    ]


def test_cli_points_the_xet_cache_into_the_hf_cache_before_any_hf_import(tmp_path: Path) -> None:
    code = ("import sys\nfrom reproducer import cli\n"
            "try:\n    cli.main(['ledger', '--out', sys.argv[1]])\nexcept SystemExit:\n    pass\n"
            "except Exception:\n    pass\n"
            "import huggingface_hub.constants as c\nprint('XET', c.HF_XET_CACHE)\n")  # fmt: skip
    env = {**os.environ, "HOME": str(tmp_path / "home")}
    env.pop("HF_XET_CACHE", None)
    env.pop("REPRODUCER_HF_CACHE", None)
    out = tmp_path / "runs" / "p"
    r = subprocess.run([sys.executable, "-c", code, str(out)], capture_output=True, text=True,
                       env=env, timeout=120)  # fmt: skip
    line = next(ln for ln in r.stdout.splitlines() if ln.startswith("XET "))
    assert line == f"XET {tmp_path / 'runs' / '_cache' / 'hf' / 'xet'}", r.stderr[-2000:]


@pytest.mark.network
def test_host_download_writes_nothing_under_home_cache(tmp_path: Path) -> None:
    home = tmp_path / "home"
    out = tmp_path / "runs" / "p"
    code = ("import sys\nfrom pathlib import Path\n"
            "from reproducer.providers.hf import configure_host_env, download_asset, hf_cache_dir\n"
            "from reproducer.domain.hf_assets import HfAsset\n"
            "out = Path(sys.argv[1]); configure_host_env(out)\n"
            "a = HfAsset(kind='model', repo_id='hf-internal-testing/tiny-random-bert', config=None,"
            " citations=(), source='repo')\n"
            "d = download_asset(a, hf_cache_dir(out))\n"
            "print('STATUS', d.status, d.error)\n")  # fmt: skip
    env = {**os.environ, "HOME": str(home)}
    for k in ("HF_XET_CACHE", "HF_HOME", "REPRODUCER_HF_CACHE", "HF_TOKEN", "XDG_CACHE_HOME"):
        env.pop(k, None)
    r = subprocess.run([sys.executable, "-c", code, str(out)], capture_output=True, text=True,
                       env=env, timeout=600)  # fmt: skip
    assert "STATUS ok" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
    assert not (home / ".cache" / "huggingface").exists()
    assert (tmp_path / "runs" / "_cache" / "hf" / "hub").is_dir()
