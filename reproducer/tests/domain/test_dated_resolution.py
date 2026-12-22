"""Date-matched resolution: pinned pip first, the repo's exact pins without deps and without a
cutoff, then everything (pins held by the constraints file) with --uploaded-prior-to the repo
commit date; env_resolution records the cutoff, every version and pip check."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from reproducer.domain.env_rules import RESOLVER_PIP, EnvPlan, render_dockerfile
from reproducer.domain.evidence import make_evidence
from reproducer.providers.store import RunStore

CUTOFF = "2024-04-26T14:28:22Z"


def _plan(**kw: Any) -> EnvPlan:
    return EnvPlan(base_image="pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime", python="3.10",
                   torch="2.0.1", torchvision="0.15.2", cuda="11.7",
                   pip_packages=("datasets==2.13.1", "lime==0.2.0.1", "matplotlib",
                                 "transformers>=4.30"), **kw)  # fmt: skip


def test_dockerfile_two_phases_with_constraints_and_cutoff() -> None:
    text = render_dockerfile(_plan(resolve_cutoff=CUTOFF, resolver_pip=RESOLVER_PIP))
    lines = [ln.strip() for ln in text.splitlines()]
    i_pip = next(
        i
        for i, ln in enumerate(lines)
        if f"install --disable-pip-version-check {RESOLVER_PIP}" in ln
    )
    i_p1 = next(i for i, ln in enumerate(lines) if "--no-deps" in ln)
    i_c = next(i for i, ln in enumerate(lines) if ">> /tmp/constraints.txt" in ln)
    i_p2 = next(i for i, ln in enumerate(lines) if "--uploaded-prior-to" in ln)
    assert i_pip < i_p1 < i_c < i_p2  # our pip first, then phase 1, pins appended, phase 2
    assert "datasets==2.13.1 lime==0.2.0.1" in lines[i_p1] and "matplotlib" not in lines[i_p1]
    assert "--uploaded-prior-to" not in lines[i_p1]  # exact pins never blocked by the cutoff
    assert "'datasets==2.13.1\\nlime==0.2.0.1\\n'" in lines[i_c]
    # phase 2 installs the pins too (held by the constraints) so their deps resolve dated
    assert f"--uploaded-prior-to {CUTOFF} datasets==2.13.1 lime==0.2.0.1 matplotlib" in lines[i_p2]
    assert "'transformers>=4.30'" in lines[i_p2]
    assert "--uploaded-prior-to" not in render_dockerfile(_plan())  # no cutoff: as before


def test_env_plan_takes_the_commit_date_as_cutoff(tmp_path: Path) -> None:
    from reproducer.graph.nodes.env import plan_env
    from reproducer.graph.nodes.subtasks import subtask_code_version
    from reproducer.providers.git import snapshot_local_repo

    src = tmp_path / "src"
    src.mkdir()
    (src / "run.py").write_text("import matplotlib\n")
    snapshot_local_repo(src, tmp_path / "out" / "repo")  # fixed date 2000-01-01T00:00:00Z
    store = RunStore(tmp_path / "out")
    store.append_evidence(make_evidence(
        kind="env_spec", source="repo:x@1", locator="subtask:A",
        content={"python": None, "packages": [{"name": "lime", "version": "0.2.0.1",
                                                "citation": None},
                                               {"name": "torch", "version": "2.0.1",
                                                "citation": None}],
                 "gpu_required": False, "unknowns": [], "code_version": subtask_code_version("A")},
        confidence="derived", authority="llm"))  # fmt: skip
    pe = plan_env(tmp_path / "out", True, gpu_query=lambda: None)
    assert pe.plan.resolve_cutoff == "2000-01-01T00:00:00Z"
    assert pe.plan.resolver_pip == RESOLVER_PIP


COMMIT_2024 = "2024-04-26T14:28:22Z"
DATES = {"lime==0.2.0.1": "2020-06-26T21:38:15Z", "torch==2.0.1": "2023-05-08T16:28:47Z",
         "datasets==2.13.1": "2023-06-22T18:30:00Z"}  # fmt: skip


def test_freeze_date_is_the_newest_pin_capped_at_the_commit() -> None:
    from reproducer.domain.env_rules import freeze_date

    assert freeze_date(DATES, COMMIT_2024) == ("2023-06-22T18:30:00Z", "pin:datasets==2.13.1")
    assert freeze_date({}, COMMIT_2024) == (COMMIT_2024, "commit")  # no exact pins
    assert freeze_date({**DATES, "x==1": None}, COMMIT_2024) == (COMMIT_2024, "commit_fallback")
    assert freeze_date(DATES, "2023-01-01T00:00:00Z") == ("2023-01-01T00:00:00Z", "commit")


def _pinned_store(tmp_path: Path, monkeypatch: Any) -> Path:
    from reproducer.graph.nodes import env as env_mod
    from reproducer.graph.nodes.subtasks import subtask_code_version
    from reproducer.providers.git import snapshot_local_repo

    src = tmp_path / "src"
    src.mkdir()
    (src / "run.py").write_text("import matplotlib\n")
    out = tmp_path / "out"
    snapshot_local_repo(src, out / "repo")
    monkeypatch.setattr(env_mod, "commit_date_utc", lambda repo_dir: COMMIT_2024)
    RunStore(out).append_evidence(make_evidence(
        kind="env_spec", source="repo:x@1", locator="subtask:A",
        content={"python": None, "packages": [{"name": "lime", "version": "0.2.0.1",
                                                "citation": None},
                                               {"name": "torch", "version": "2.0.1",
                                                "citation": None}],
                 "gpu_required": False, "unknowns": [], "code_version": subtask_code_version("A")},
        confidence="derived", authority="llm"))  # fmt: skip
    return out


def test_env_plan_freezes_at_the_newest_pin_and_stores_each_pin_date(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from reproducer.graph.nodes.env import freeze_content, plan_env

    out = _pinned_store(tmp_path, monkeypatch)
    asked: list[str] = []

    def fetch(name: str, version: str) -> str | None:
        asked.append(f"{name}=={version}")
        return DATES[f"{name}=={version}"]

    pe = plan_env(out, True, gpu_query=lambda: None, release_date=fetch)
    assert pe.plan.resolve_cutoff == "2023-05-08T16:28:47Z"  # mid-2023, not the 2024 commit
    assert pe.plan.freeze_source == "pin:torch==2.0.1" and pe.plan.freeze_cap == COMMIT_2024
    rel = [e for e in RunStore(out).load_evidence().values() if e.kind == "pypi_release"]
    assert {(e.content["package"], e.content["upload_time"]) for e in rel} == {
        ("lime", DATES["lime==0.2.0.1"]),
        ("torch", DATES["torch==2.0.1"]),
    }
    assert all(e.authority == "execution" and e.confidence == "observed" for e in rel)
    again = plan_env(out, True, gpu_query=lambda: None, release_date=fetch)
    assert again.plan == pe.plan and sorted(asked) == ["lime==0.2.0.1", "torch==2.0.1"]  # stored
    assert freeze_content(pe.plan) == {"freeze_date": "2023-05-08T16:28:47Z",
                                       "freeze_pin": "torch==2.0.1", "date_source": "pin",
                                       "freeze_cap": COMMIT_2024}  # fmt: skip


def test_env_plan_without_pypi_falls_back_to_the_commit_date(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from reproducer.graph.nodes.env import freeze_content, plan_env

    out = _pinned_store(tmp_path, monkeypatch)
    pe = plan_env(out, True, gpu_query=lambda: None, release_date=lambda n, v: None)
    assert pe.plan.resolve_cutoff == COMMIT_2024
    assert freeze_content(pe.plan)["date_source"] == "commit_fallback"
    assert not [e for e in RunStore(out).load_evidence().values() if e.kind == "pypi_release"]


def test_env_node_records_resolution_and_fails_on_new_pip_check_problems(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from types import SimpleNamespace

    from reproducer.graph.nodes import env as env_mod

    store = RunStore(tmp_path)
    content = {"python": None, "packages": [], "gpu_required": False, "unknowns": []}
    spec = make_evidence(kind="env_spec", source="repo:x@1", locator="subtask:A",
                         content=content, confidence="derived", authority="llm")  # fmt: skip
    plan = _plan(resolve_cutoff=CUTOFF, resolver_pip=RESOLVER_PIP)
    pe = env_mod.PlannedEnv(plan, None, spec, SimpleNamespace(packages=()), "reproducer/x:abc")
    built = SimpleNamespace(ok=True, cached=False, duration_s=1.0, log_path=None)
    conda = "conda 23.1 requires ruamel-yaml, which is not installed."
    broken = "datasets 2.13.1 has requirement pyarrow>=8, but you have pyarrow 7."
    checks = {"reproducer/x:abc": (False, f"{conda}\n{broken}"),
              plan.base_image: (False, conda)}  # fmt: skip
    deps = {"store": store, "plan_env": lambda out, cpu: pe,
            "build_image": lambda *a, **k: built, "image_size": lambda t: 1,
            "image_packages": lambda t: {"pip": "26.2.2", "pyarrow": "7.0.0"},
            "pip_check": lambda image: checks[image]}  # fmt: skip
    upd = env_mod.env_node({"out_dir": str(tmp_path)}, deps)
    (res,) = [e for e in store.load_evidence().values() if e.kind == "env_resolution"]
    assert res.content["cutoff"] == CUTOFF and res.content["pip"] == "26.2.2"
    assert res.content["packages"]["pyarrow"] == "7.0.0" and res.content["date_matched"] is True
    pc = res.content["pip_check"]
    assert pc["ok"] is False and pc["new_problems"] == [
        "datasets 2.13.1 has requirement pyarrow>=8, but you have pyarrow 7."
    ]  # base's ignored
    assert upd["env_ok"] is False and "pip check" in upd["stop_detail"]
    checks["reproducer/x:abc"] = (True, "No broken requirements found.")
    assert env_mod.env_node({"out_dir": str(tmp_path)}, deps)["env_ok"] is True


def test_prepare_image_fallback_is_recorded_not_silent(tmp_path: Path) -> None:
    from reproducer.graph.nodes.data import dated_prepare_image

    seen: list[dict] = []

    def build(versions: Any, *, log_path: Path, cutoff: str | None = None) -> str:
        if cutoff is not None:
            raise ValueError("prepare image build failed")
        return "prep:nocutoff"

    tag = dated_prepare_image({"datasets": "2.16.0"}, tmp_path / "b.log", CUTOFF,
                              record=seen.append, build=build)  # fmt: skip
    assert tag == "prep:nocutoff"
    (info,) = seen
    assert info["date_matched"] is False and CUTOFF in info["reason"]


@pytest.mark.docker
@pytest.mark.network
def test_dated_prepare_build_resolves_2023_era_versions(tmp_path: Path) -> None:
    from reproducer.providers.docker_runner import installed_packages
    from reproducer.providers.hf import ensure_prepare_image

    tag = ensure_prepare_image({"datasets": "2.13.1"}, log_path=tmp_path / "b.log",
                               cutoff="2023-07-15T00:00:00Z")  # fmt: skip
    pkgs = installed_packages(tag)
    assert pkgs["datasets"] == "2.13.1" and pkgs["pip"] == "26.2.2"
    assert pkgs["pyarrow"].startswith("12."), pkgs["pyarrow"]  # not today's release
    assert int(pkgs["numpy"].split(".")[0]) == 1
    r = subprocess.run(["docker", "run", "--rm", "--network", "none", "--entrypoint", "python",
                        tag, "-c", "import datasets; print(datasets.__version__)"],
                       capture_output=True, text=True)  # fmt: skip
    assert r.stdout.strip() == "2.13.1", r.stderr[-1000:]


def test_a_newer_deviation_candidate_moves_the_prepare_cutoff_to_its_own_date(
    tmp_path: Path,
) -> None:
    from reproducer.graph.nodes.data import prepare_cutoff

    plan = _plan(resolve_cutoff="2023-06-30T07:54:40Z", resolver_pip=RESOLVER_PIP,
                 freeze_source="pin:scikit_learn==1.3.0", freeze_cap=COMMIT_2024)  # fmt: skip
    store = RunStore(tmp_path / "s")
    dates = {("datasets", "2.13.1"): "2023-06-22T18:30:00Z",
             ("datasets", "2.16.0"): "2023-12-22T14:17:40Z",
             ("datasets", "2.19.0"): "2024-04-30T00:00:00Z"}  # fmt: skip

    def fetch(n: str, v: str) -> str | None:
        return dates.get((n, v))

    # the pinned version: the repo image's freeze date
    cut, info = prepare_cutoff(store, plan, {"datasets": "2.13.1"}, "repo:x@1", fetch)
    assert cut == "2023-06-30T07:54:40Z" and info["freeze_pin"] == "scikit_learn==1.3.0"
    # a candidate released later is the newest pin: its upload date
    cut, info = prepare_cutoff(store, plan, {"datasets": "2.16.0"}, "repo:x@1", fetch)
    assert cut == "2023-12-22T14:17:40Z"
    assert info == {"freeze_date": cut, "freeze_pin": "datasets==2.16.0", "date_source": "pin",
                    "freeze_cap": COMMIT_2024}  # fmt: skip
    # ... capped at the commit date
    cut, info = prepare_cutoff(store, plan, {"datasets": "2.19.0"}, "repo:x@1", fetch)
    assert cut == COMMIT_2024 and info["date_source"] == "commit"
    assert prepare_cutoff(store, _plan(), {"datasets": "2.16.0"}, "repo:x@1", fetch) == (None, {})
