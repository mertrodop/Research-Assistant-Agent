"""Real HF integration (network + docker; deselected by default): a tiny model and dataset are
downloaded on the host by providers/hf.py, the cache's hub/ is mounted read-only into a
--network none container with the offline env, and the container loads both and runs one
forward pass. Image: $REPRODUCER_TEST_HF_IMAGE (python + torch + transformers + datasets)."""

from __future__ import annotations

import os
import subprocess
import uuid
from pathlib import Path

import pytest

from reproducer.domain.hf_assets import HfAsset
from reproducer.providers.docker_runner import HF_HOME_CONTAINER, run_container
from reproducer.providers.hf import HUB_DIR, download_asset, prepare_dataset

MODEL = "hf-internal-testing/tiny-random-bert"
DATASET = "hf-internal-testing/tiny-object-detection-aquarium-dataset"
IMAGE = os.environ.get("REPRODUCER_TEST_HF_IMAGE", "reproducer-test/hf-tiny:1")

CODE = f"""
import os, socket
print("ENV", os.environ["HF_HUB_OFFLINE"], os.environ["HF_DATASETS_OFFLINE"],
      os.environ["HF_HOME"], "HF_TOKEN" in os.environ)
import torch
from transformers import AutoModel, AutoTokenizer
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained("{MODEL}")
model = AutoModel.from_pretrained("{MODEL}").eval()
with torch.no_grad():
    out = model(**tok("a tiny forward pass", return_tensors="pt"))
print("FORWARD", tuple(out.last_hidden_state.shape))
ds = load_dataset("{DATASET}", split="train")
print("ROWS", len(ds))
try:
    open(os.path.join(os.environ["HF_HOME"], "hub", "probe"), "w"); print("HUB_WRITABLE")
except OSError:
    print("HUB_RO")
try:
    socket.create_connection(("1.1.1.1", 80), timeout=3); print("NETWORK_OPEN")
except OSError:
    print("NET_BLOCKED")
"""


def _image_ok() -> bool:
    r = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True)
    return r.returncode == 0


@pytest.mark.network
@pytest.mark.docker
def test_tiny_hf_model_and_dataset_download_mount_offline_forward(tmp_path: Path) -> None:
    if not _image_ok():
        pytest.skip(f"no image {IMAGE} (set REPRODUCER_TEST_HF_IMAGE)")
    cache = tmp_path / "_cache" / "hf"
    env = {"HF_TOKEN": "hf_FAKEintegrationTOKEN0000000000"}  # public repos: token unused
    got = {}
    for kind, rid in (("model", MODEL), ("dataset", DATASET)):
        d = download_asset(HfAsset(kind=kind, repo_id=rid, citations=("t.py:1",)), cache, env)  # type: ignore[arg-type]
        assert d.status == "ok", d.error
        assert d.revision is not None and len(d.revision) == 40
        assert "hf_FAKE" not in (d.error or "")
        got[rid] = d
    model_files = {f["path"] for f in got[MODEL].files}
    assert "config.json" in model_files and not any(
        p.startswith("tf_model") or p.endswith(".onnx") for p in model_files
    )
    snap = cache / HUB_DIR / f"models--{MODEL.replace('/', '--')}" / "snapshots"
    assert (snap / str(got[MODEL].revision)).is_dir()  # pinned commit sha layout

    # the processed dataset cache: our script in the image, bridge network, never a token
    ds = HfAsset(kind="dataset", repo_id=DATASET, citations=("t.py:1",))
    pr = prepare_dataset(ds, str(got[DATASET].revision), cache, IMAGE,
                         log_path=tmp_path / "prepare.log")  # fmt: skip
    assert pr.ok, (pr.error, (tmp_path / "prepare.log").read_text()[-3000:])
    assert pr.splits == {"train": 2} and pr.dirs
    assert "hf_FAKE" not in (tmp_path / "prepare.log").read_text()
    mounts = {str(cache / HUB_DIR): HF_HOME_CONTAINER + "/hub"}
    for d in pr.dirs:
        mounts[str(cache / "datasets" / d)] = f"{HF_HOME_CONTAINER}/datasets/{d}"

    work = tmp_path / "work"
    work.mkdir()
    name = f"reproducer-test-{uuid.uuid4().hex[:8]}"
    res = run_container(IMAGE, ["python", "-I", "-c", CODE], workdir=work,
                        out_dir=tmp_path / "out",
                        data_mounts=mounts,
                        gpu=False, timeout_s=300, mem="2g", cpus=1.0,
                        log_path=tmp_path / f"{name}.log", name=name)  # fmt: skip
    log = res.log_path.read_text()
    assert res.exit_code == 0, log[-4000:]
    assert f"ENV 1 1 {HF_HOME_CONTAINER} False" in log  # offline, no token inside
    assert "FORWARD (1, " in log and "ROWS 2" in log
    assert "HUB_RO" in log and "NET_BLOCKED" in log
    assert not (cache / HUB_DIR / "probe").exists()
    assert "hf_FAKE" not in log
