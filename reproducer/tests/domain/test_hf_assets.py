"""Hugging Face assets: id resolution from repo code, Unknown when absent, offline container
env, token redaction, gated -> blocked, pinned revision in the run digest."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from reproducer.domain.hf_assets import (
    HF_DATASET_UNKNOWN,
    HF_MODEL_UNKNOWN,
    HfAsset,
    assets_of,
    hf_asset_evidence,
    missing_unknowns,
    pinned_revisions,
    scan_repo,
)

TOKEN = "hf_TESTtokenVALUE0123456789abcdef"
SHA = "a" * 40
REPO_SRC = f"repo:https://github.com/lab/nli@{SHA}"

MODEL_PY = """from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline


class ModelZSC:
    def __init__(self, model_name):
        self.classifier = pipeline("zero-shot-classification", model=model_name)


class ModelNLI:
    def __init__(self, model_name):
        self.m = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.t = AutoTokenizer.from_pretrained("bert-base-uncased")
"""
UTILS_PY = """from datasets import load_dataset
import pandas as pd

def cose():
    return load_dataset("cos_e", 'v1.11')['validation']

def local():
    return pd.read_csv("data/esnli_dev.csv")
"""


def _notebook(cells: list[list[str]]) -> str:
    nb = {"cells": [{"cell_type": "code", "source": src, "metadata": {}, "outputs": []}
                    for src in cells], "nbformat": 4, "nbformat_minor": 0}  # fmt: skip
    return json.dumps(nb, indent=1)


NOTEBOOK = _notebook([
    ["!pip install transformers\n", "from model import ModelNLI\n"],
    ["xsmall = ModelNLI(model_name='cross-encoder/nli-deberta-v3-xsmall')\n",
     "large = ModelNLI(model_name='cross-encoder/nli-deberta-v3-large')\n",
     "df = load('data/esnli_dev.csv')"],
])  # fmt: skip


def _line_of(text: str, needle: str) -> int:
    return next(i for i, ln in enumerate(text.splitlines(), 1) if needle in ln)


def test_ids_resolved_from_py_and_notebooks_with_file_line() -> None:
    scan = scan_repo({"model.py": MODEL_PY, "utils.py": UTILS_PY, "eval.ipynb": NOTEBOOK,
                      "README.md": "uses roberta-large"})  # fmt: skip
    got = {(a.kind, a.repo_id, a.config): a.citations for a in assets_of(scan)}
    xs = _line_of(NOTEBOOK, "nli-deberta-v3-xsmall")
    assert got[("model", "cross-encoder/nli-deberta-v3-xsmall", None)] == (
        f"eval.ipynb:{xs} kwarg:model_name",
    )  # the .ipynb file's own line
    assert ("model", "cross-encoder/nli-deberta-v3-large", None) in got
    bert = _line_of(MODEL_PY, '"bert-base-uncased"')
    assert got[("model", "bert-base-uncased", None)] == (f"model.py:{bert} from_pretrained",)
    assert got[("dataset", "cos_e", "v1.11")] == (
        f"utils.py:{_line_of(UTILS_PY, 'cos_e')} load_dataset",
    )
    # never guessed: the README's prose, variables (model_name), and local files are no ids
    assert not any("roberta" in k[1] or "esnli" in k[1] or k[1] == "model_name" for k in got)
    assert missing_unknowns(scan) == []


def test_no_id_in_the_repo_is_an_unknown_resolvable_by_answer() -> None:
    data_py = "import datasets\nds = datasets.load_dataset(path)\n"
    scan = scan_repo({"model.py": MODEL_PY.replace('"bert-base-uncased"', "name"),
                      "data.py": data_py})  # fmt: skip
    assert assets_of(scan) == []
    names = [n for n, _ in missing_unknowns(scan)]
    assert names == [HF_MODEL_UNKNOWN, HF_DATASET_UNKNOWN]
    answered = assets_of(scan, {HF_MODEL_UNKNOWN: "org/a, org/b", HF_DATASET_UNKNOWN: "glue"})
    assert [(a.kind, a.repo_id, a.source) for a in answered] == [
        ("model", "org/a", "human"),
        ("model", "org/b", "human"),
        ("dataset", "glue", "human"),
    ]
    # a repo with no transformers / datasets import needs no HF id at all
    assert missing_unknowns(scan_repo({"train.py": "import torch\n"})) == []


def test_configure_scan_opens_the_unknown(tmp_path: Path) -> None:
    from reproducer.domain.inventory import RepoInventory
    from reproducer.graph.nodes.configure import hf_scan

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "m.py").write_text(
        "from transformers import AutoModel\nm = AutoModel.from_pretrained(p)\n"
    )
    inv = RepoInventory(commit=SHA, files=(), readme=None, requirement_files=(),
                        docker_files=(), config_files=(), notebooks=(), python_files=("m.py",),
                        has_submodules=False)  # fmt: skip
    ev, events = hf_scan(repo, inv, REPO_SRC)
    assert ev.content["result"] == [] and ev.authority == "repo"
    assert [e.name for e in events] == [HF_MODEL_UNKNOWN]
    assert events[0].evidence_id == ev.evidence_id


def test_container_runs_offline_and_never_gets_the_token(monkeypatch: Any) -> None:
    from reproducer.providers.docker_runner import run_args

    monkeypatch.setenv("HF_TOKEN", TOKEN)
    argv = run_args("img", ["python", "x.py"], name="n", workdir="/work/repo", out_dir="/o",
                    gpu=False, uid=1000, gid=1000)  # fmt: skip
    envs = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
    for want in ("HF_HUB_OFFLINE=1", "HF_DATASETS_OFFLINE=1", "TRANSFORMERS_OFFLINE=1",
                 "HF_HOME=/work/home/.cache/huggingface"):  # fmt: skip
        assert want in envs
    assert not any("TOKEN" in e for e in envs) and TOKEN not in " ".join(argv)
    assert "--network" in argv and argv[argv.index("--network") + 1] == "none"


class _Info:
    sha = SHA


class _Api:
    def __init__(self, exc: Exception | None = None) -> None:
        self.exc, self.tokens = exc, []

    def repo_info(self, repo_id: str, **kw: Any) -> _Info:
        self.tokens.append(kw.get("token"))
        if self.exc is not None:
            raise self.exc
        return _Info()


def _snapshot(cache: Path):  # a fake snapshot_download writing the HF cache layout
    def snap(repo_id: str, *, repo_type: str, revision: str, cache_dir: str, token: Any,
             ignore_patterns: Any = None) -> str:  # fmt: skip
        kind = "models" if repo_type == "model" else "datasets"
        d = Path(cache_dir) / f"{kind}--{repo_id.replace('/', '--')}" / "snapshots" / revision
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text("{}")
        return str(d)

    return snap


def _store_with_scan(tmp_path: Path, code: str) -> Any:
    from reproducer.domain.inventory import RepoInventory
    from reproducer.graph.nodes.configure import hf_scan, inventory_to_evidence
    from reproducer.providers.store import RunStore

    out = tmp_path / "runs" / "p"
    (out / "repo").mkdir(parents=True)
    (out / "repo" / "model.py").write_text(code)
    inv = RepoInventory(commit=SHA, files=(), readme=None, requirement_files=(),
                        docker_files=(), config_files=(), notebooks=(),
                        python_files=("model.py",), has_submodules=False)  # fmt: skip
    store = RunStore(out)
    for ev in inventory_to_evidence(inv, REPO_SRC, {}):
        store.append_evidence(ev)
    store.append_evidence(hf_scan(out / "repo", inv, REPO_SRC)[0])
    return store


GATED_PY = (
    "from transformers import AutoModel\nm = AutoModel.from_pretrained('meta-llama/Llama-3-8B')\n"
)


def _data_deps(store: Any, tmp_path: Path, api: _Api) -> dict[str, Any]:
    from reproducer.providers.hf import download_asset

    env = {"HF_TOKEN": TOKEN, "REPRODUCER_HF_CACHE": str(tmp_path / "hfcache")}

    def dl(asset: HfAsset, cache: Path, env_: Any, revision: str | None = None) -> Any:
        return download_asset(asset, cache, env_, api=api, snapshot=_snapshot(cache),
                              revision=revision)  # fmt: skip

    return {"store": store, "image_exists": lambda _t: True, "unload": lambda: None,
            "ensure_datasets": lambda sel, image, **k: {}, "runner": None,
            "data_cache_dir": lambda: tmp_path / "tv", "hf_download": dl, "env": env,
            "hf_prepare": _prepare, "hf_parquet": lambda repo_id: None,
            "hf_versions": lambda image: {"datasets": "2.19.2", "pyarrow": "16.1.0"},
            "hf_prepare_image": lambda vs: "reproducer/hf-prepare:test",
            "hf_probe": _probe_ok}  # fmt: skip


def _probe_ok(asset: HfAsset, cache: Path, image: str, *, log_path: Path) -> Any:
    from reproducer.providers.hf import Probe

    return Probe(True, None, "2.19.2")


PREPARED: list[str] = []


def _prepare(asset: HfAsset, revision: str, cache: Path, image: str, *, log_path: Path) -> Any:
    from reproducer.providers.hf import Prepared

    PREPARED.append(asset.repo_id)
    d = asset.repo_id.replace("/", "___")
    (cache / "datasets" / d).mkdir(parents=True, exist_ok=True)
    return Prepared(True, (d,), {"train": 2}, "2.19.2")


def _grep_token(root: Path) -> list[str]:
    return [str(p) for p in root.rglob("*") if p.is_file()
            and TOKEN.encode() in p.read_bytes()]  # fmt: skip


def test_gated_model_blocks_the_claims_with_the_model_id_and_never_leaks_the_token(
    tmp_path: Path,
) -> None:
    from huggingface_hub.errors import GatedRepoError

    from reproducer.domain.contracts import ResultClaim
    from reproducer.domain.ledger import blocked_reason, stage_stop
    from reproducer.graph.nodes.data import data_node

    store = _store_with_scan(tmp_path, GATED_PY)
    api = _Api(GatedRepoError(f"403 Forbidden: access to gated repo, token={TOKEN}",
                              response=None))  # fmt: skip
    deps = _data_deps(store, tmp_path, api)
    upd = data_node({"out_dir": str(store.root), "image_tag": "img",
                     "spec": SimpleNamespace(datasets=())}, deps)  # fmt: skip
    assert upd["setup_status"] == "data_failed"  # a stop, not a crash
    assert "meta-llama/Llama-3-8B" in upd["stop_detail"] and TOKEN not in upd["stop_detail"]
    assert api.tokens == [TOKEN]  # the host download step got the token, from env only
    recs = list(store.load_evidence().values())
    stop = stage_stop(recs)
    assert stop is not None and stop.content["failure_pattern"] == "gated_model_access"
    claim = ResultClaim(claim_id="c", metric="acc", value=1.0, dataset="d", split="test",
                        setting="s", location="Table 1", quote="q")  # fmt: skip
    why = blocked_reason(stop, [claim], claim)
    assert why is not None and why.startswith("gated_model_access: meta-llama/Llama-3-8B")
    assert _grep_token(store.root) == []  # store, logs, repo: nowhere
    assert _grep_token(tmp_path / "hfcache") == [] if (tmp_path / "hfcache").exists() else True


def test_download_once_records_the_pinned_sha_and_mounts_read_only(tmp_path: Path) -> None:
    from reproducer.graph.nodes.data import HF_HUB_CONTAINER, data_node, stored_mount_plan

    store = _store_with_scan(tmp_path, GATED_PY.replace("meta-llama/Llama-3-8B", "org/tiny"))
    api = _Api()
    deps = _data_deps(store, tmp_path, api)
    state = {"out_dir": str(store.root), "image_tag": "img", "spec": SimpleNamespace(datasets=())}
    upd = data_node(state, deps)
    assert upd["data_ok"] is True
    rec = next(e for e in store.load_evidence().values() if e.kind == "hf_asset")
    assert rec.content["revision"] == SHA and rec.authority == "execution"
    assert rec.content["citations"] == ["model.py:2 from_pretrained"]
    assert pinned_revisions(store.load_evidence().values()) == {"model:org/tiny": SHA}
    mount = next(m for m in upd["mount_plan"].mounts if m.container == HF_HUB_CONTAINER)
    assert mount.host == str(tmp_path / "hfcache" / "hub")
    data_node(state, deps)  # second run: reused from the cache, no second download
    assert len(api.tokens) == 1
    import os

    os.environ["REPRODUCER_HF_CACHE"] = str(tmp_path / "hfcache")
    try:  # smoke / execute read the same plan back from the store
        plan = stored_mount_plan(store, REPO_SRC)
    finally:
        del os.environ["REPRODUCER_HF_CACHE"]
    assert any(m.container == HF_HUB_CONTAINER for m in plan.mounts)
    assert _grep_token(store.root) == []
    # the data_mounts of a run are rendered :ro by docker_runner
    from reproducer.providers.docker_runner import run_args

    argv = run_args("img", ["python"], name="n", workdir="/w", out_dir="/o", gpu=False,
                    uid=1, gid=1, data_mounts={mount.host: mount.container})  # fmt: skip
    assert f"{mount.host}:{HF_HUB_CONTAINER}:ro" in argv


def test_pinned_revision_is_part_of_the_run_digest() -> None:
    from reproducer.graph.nodes.execute import run_digest
    from reproducer.rules.known_fixes import FixState

    st = FixState()
    a = hf_asset_evidence(HfAsset(kind="model", repo_id="org/m", citations=("m.py:1",)),
                          revision=SHA, requested=None, files=(), source="hf")  # fmt: skip
    b = hf_asset_evidence(HfAsset(kind="model", repo_id="org/m", citations=("m.py:1",)),
                          revision="b" * 40, requested=None, files=(), source="hf")  # fmt: skip
    base = run_digest(image="i", state=st, patches=(), argv=["python", "x.py"])
    assert (
        run_digest(image="i", state=st, patches=(), argv=["python", "x.py"], hf_revisions={})
        == base
    )  # no HF assets: the digest is unchanged
    da = run_digest(image="i", state=st, patches=(), argv=["python", "x.py"],
                    hf_revisions=pinned_revisions([a]))  # fmt: skip
    db = run_digest(
        image="i",
        state=st,
        patches=(),
        argv=["python", "x.py"],
        hf_revisions=pinned_revisions([a, b]),
    )  # newest record wins
    assert len({base, da, db}) == 3  # a changed revision is a new config


def test_redact() -> None:
    from reproducer.providers.hf import hf_cache_dir, redact

    assert redact(f"bad token {TOKEN}!", TOKEN) == "bad token ***!"
    assert redact("x", None) == "x"
    assert hf_cache_dir(Path("/r/runs/heyen2024"), {}) == Path("/r/runs/_cache/hf")


def test_dataset_is_prepared_once_and_its_processed_dir_mounted(tmp_path: Path) -> None:
    from reproducer.graph.nodes.data import data_node
    from reproducer.providers.docker_runner import HF_HOME_CONTAINER

    code = "from datasets import load_dataset\nds = load_dataset('org/tiny-ds')\n"
    store = _store_with_scan(tmp_path, code)
    deps = _data_deps(store, tmp_path, _Api())
    state = {"out_dir": str(store.root), "image_tag": "img", "spec": SimpleNamespace(datasets=())}
    PREPARED.clear()
    upd = data_node(state, deps)
    assert upd["data_ok"] is True and PREPARED == ["org/tiny-ds"]
    rec = next(e for e in store.load_evidence().values() if e.kind == "hf_asset")
    assert rec.content["prepared"]["dirs"] == ["org___tiny-ds"]
    assert rec.content["prepared"]["image"] == "reproducer/hf-prepare:test"  # clean image
    containers = {m.container for m in upd["mount_plan"].mounts}
    assert f"{HF_HOME_CONTAINER}/datasets/org___tiny-ds" in containers
    data_node(state, deps)
    assert PREPARED == ["org/tiny-ds"]  # once


def _script_dataset_deps(tmp_path: Path) -> tuple[Any, dict[str, Any], list[Any]]:
    store = _store_with_scan(tmp_path, "from datasets import load_dataset\nload_dataset('cos_e')\n")
    deps = _data_deps(store, tmp_path, _Api())
    real = deps["hf_download"]
    calls: list[Any] = []

    def with_script(asset: HfAsset, cache: Path, env: Any, revision: str | None = None) -> Any:
        from dataclasses import replace

        calls.append(revision)
        d = real(asset, cache, env, revision=revision)
        if revision is None:  # main carries a loading script; the parquet branch does not
            return replace(d, files=(*d.files, {"path": "cos_e.py", "size": 10}))
        return d

    deps["hf_download"] = with_script
    return store, deps, calls


def test_dataset_with_a_loading_script_and_no_parquet_conversion_is_refused(
    tmp_path: Path,
) -> None:
    from reproducer.graph.nodes.data import data_node

    store, deps, _ = _script_dataset_deps(tmp_path)
    PREPARED.clear()
    upd = data_node({"out_dir": str(store.root), "image_tag": "img",
                     "spec": SimpleNamespace(datasets=())}, deps)  # fmt: skip
    assert upd["setup_status"] == "data_failed" and "loading script" in upd["stop_detail"]
    assert PREPARED == []
    assert not any(e.kind == "hf_asset" for e in store.load_evidence().values())


def test_loading_script_dataset_uses_the_pinned_parquet_conversion(tmp_path: Path) -> None:
    from reproducer.graph.nodes.data import data_node

    store, deps, calls = _script_dataset_deps(tmp_path)
    deps["hf_parquet"] = lambda repo_id: "c" * 40
    PREPARED.clear()
    upd = data_node({"out_dir": str(store.root), "image_tag": "img",
                     "spec": SimpleNamespace(datasets=())}, deps)  # fmt: skip
    assert upd["data_ok"] is True and PREPARED == ["cos_e"]
    assert calls == [None, "c" * 40]
    rec = next(e for e in store.load_evidence().values() if e.kind == "hf_asset")
    assert rec.content["requested_revision"] == "refs/convert/parquet"
    assert rec.content["prepared"]["image"] == "reproducer/hf-prepare:test"  # not the repo's


def _deviation_case(
    tmp_path: Path,
    monkeypatch: Any,
    works: set[str],
    prepare_fails: set[str] = frozenset(),
    code: str = "from datasets import load_dataset\nload_dataset('org/d')\n",
    prepare_fails_for: set[tuple[str, str]] = frozenset(),
) -> tuple[Any, Any, list]:
    """Repo image with datasets 2.13.1 (pinned in requirements.txt); the fake probe loads
    offline only with the versions in `works`. Returns (data_node update, store, images)."""
    from reproducer.domain.evidence import make_evidence
    from reproducer.graph.nodes import env as env_mod
    from reproducer.graph.nodes.data import data_node
    from reproducer.providers.hf import Probe

    store = _store_with_scan(tmp_path, code)
    src = next(e.source for e in store.load_evidence().values() if e.locator == "inventory")
    req = make_evidence(kind="repo_file", source=src, locator="requirements.txt#parsed",
                        content={"parser": "requirements_txt", "result": {"includes": [],
                                 "unsupported": [], "requirements": [
                                     {"name": "datasets", "spec": "==2.13.1", "extras": [],
                                      "marker": None, "raw": "datasets==2.13.1", "line_no": 1}]}},
                        confidence="derived", authority="repo")  # fmt: skip
    store.append_evidence(req)
    deps = _data_deps(store, tmp_path, _Api())
    deps["hf_versions"] = lambda image: {"datasets": "2.13.1", "pyarrow": "12.0.1"}
    images: list[dict] = []
    deps["hf_prepare_image"] = lambda vs: images.append(dict(vs)) or f"prep:{vs['datasets']}"

    def probe(asset: HfAsset, cache: Path, image: str, *, log_path: Path) -> Any:
        v = image.split(":", 1)[1]
        return (
            Probe(True, None, v)
            if v in works
            else Probe(False, "ConnectionError: Couldn't reach 'org/d' on the Hub (offline)", v)
        )

    deps["hf_probe"] = probe

    def prep(asset: HfAsset, revision: str, cache: Path, image: str, *, log_path: Path) -> Any:
        from reproducer.providers.hf import Prepared

        v = image.split(":", 1)[1]
        if v in prepare_fails or (asset.repo_id, v) in prepare_fails_for:
            return Prepared(False, error="AttributeError: module 'pyarrow' has no attribute "
                                         "'PyExtensionType'")  # fmt: skip
        return _prepare(asset, revision, cache, image, log_path=log_path)

    deps["hf_prepare"] = prep
    rebuilt: list[Any] = []
    monkeypatch.setattr(
        env_mod,
        "env_node",
        lambda st, dp: (
            rebuilt.append(1) or {"env_ok": True, "image_tag": "img:rebuilt", "env_builds": 2}
        ),
    )
    upd = data_node({"out_dir": str(store.root), "image_tag": "img",
                     "spec": SimpleNamespace(datasets=())}, deps)  # fmt: skip
    return upd, store, images if not rebuilt else [*images, "rebuilt"]


def test_pinned_datasets_that_loads_offline_needs_no_deviation(
    tmp_path: Path, monkeypatch: Any
) -> None:
    upd, store, images = _deviation_case(tmp_path, monkeypatch, works={"2.13.1"})
    ev = list(store.load_evidence().values())
    assert upd["data_ok"] is True and "image_tag" not in upd
    assert [e.content["ok"] for e in ev if e.kind == "dataset_offline_probe"] == [True]
    assert not [e for e in ev if e.kind == "env_deviation"]  # no failure observed -> none
    assert images == [{"datasets": "2.13.1", "pyarrow": "12.0.1"}]  # no candidate tried


def test_pinned_datasets_failing_offline_bumps_to_the_lowest_working_version(
    tmp_path: Path, monkeypatch: Any
) -> None:
    upd, store, images = _deviation_case(tmp_path, monkeypatch, works={"2.16.1", "2.17.0"})
    ev = list(store.load_evidence().values())
    probes = [e for e in ev if e.kind == "dataset_offline_probe"]
    assert [(p.content["datasets_version"], p.content["ok"]) for p in probes] == [
        ("2.13.1", False),
        ("2.16.0", False),
        ("2.16.1", True),
    ]
    (dev,) = [e for e in ev if e.kind == "env_deviation"]
    assert dev.content["package"] == "datasets" and dev.content["pinned"] == "2.13.1"
    assert dev.content["used"] == "2.16.1"  # ascending from 2.16.0, the lowest that loads
    assert dev.content["error_evidence_id"] == probes[0].evidence_id  # the observed failure
    assert "Couldn't reach" in dev.content["reason"] and dev.links == (probes[0].evidence_id,)
    # only datasets moves (no other pin), then the repo image is rebuilt with it
    assert images[1:] == [{"datasets": "2.16.0"}, {"datasets": "2.16.1"}, "rebuilt"]
    assert upd["data_ok"] is True and upd["image_tag"] == "img:rebuilt"
    asset = next(e for e in ev if e.kind == "hf_asset")
    assert asset.content["prepared"]["image"] == "prep:2.16.1"


def test_a_dataset_failing_to_prepare_before_a_deviation_is_retried_with_it(
    tmp_path: Path, monkeypatch: Any
) -> None:
    code = ("from datasets import load_dataset\nload_dataset('org/a', 'v1.11')\n"
            "load_dataset('org/b')\n")  # fmt: skip
    upd, store, images = _deviation_case(tmp_path, monkeypatch, works={"2.16.0"}, code=code,
                                         prepare_fails_for={("org/a", "2.13.1")})  # fmt: skip
    ev = list(store.load_evidence().values())
    (dev,) = [e for e in ev if e.kind == "env_deviation"]  # observed on org/b's offline load
    probe_b = next(e for e in ev if e.kind == "dataset_offline_probe"
                   and e.content["repo_id"] == "org/b" and not e.content["ok"])  # fmt: skip
    assert dev.content["error_evidence_id"] == probe_b.evidence_id
    # org/a failed to prepare with 2.13.1 first: prepared + probed again with 2.16.0
    probes_a = [
        (e.content["datasets_version"], e.content["ok"])
        for e in ev
        if e.kind == "dataset_offline_probe" and e.content["repo_id"] == "org/a"
    ]
    assert probes_a == [("2.16.0", True)]
    assets = {e.content["repo_id"]: e for e in ev if e.kind == "hf_asset"}
    assert assets["org/a"].content["prepared"]["image"] == "prep:2.16.0"
    assert upd["data_ok"] is True and upd["image_tag"] == "img:rebuilt"


def test_no_version_loading_offline_fails_with_every_reason(tmp_path: Path,
                                                             monkeypatch: Any) -> None:  # fmt: skip
    upd, store, images = _deviation_case(tmp_path, monkeypatch, works=set())
    assert upd["setup_status"] == "data_failed" and "rebuilt" not in images
    assert "offline load fails with datasets 2.13.1" in upd["stop_detail"]
    assert not [e for e in store.load_evidence().values() if e.kind == "env_deviation"]


def test_failed_prepare_with_the_pinned_version_is_no_reason_to_deviate(
    tmp_path: Path, monkeypatch: Any
) -> None:
    upd, store, images = _deviation_case(tmp_path, monkeypatch, works={"2.16.0"},
                                         prepare_fails={"2.13.1"})  # fmt: skip
    ev = list(store.load_evidence().values())
    assert upd["setup_status"] == "data_failed" and "PyExtensionType" in upd["stop_detail"]
    assert not [e for e in ev if e.kind == "env_deviation"]  # no offline load was observed
    assert not [e for e in ev if e.kind == "dataset_offline_probe"]
    assert "rebuilt" not in images and len(images) == 1  # no candidate image built
