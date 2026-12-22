"""Docker (deselected by default): a fixture notebook with a parameters cell, a Colab cell
and a printed metric runs headless with papermill in the locked-down sandbox (network none,
read-only root); the metric is parsed from the executed notebook's outputs, the Colab shim
is applied, the notebook is unchanged. The clean HF prepare image holds no repo file.
Images: $REPRODUCER_TEST_NB_IMAGE (python + papermill + ipykernel)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from reproducer.domain.notebook import code_view, parameters
from reproducer.domain.smoke_plan import BudgetArg

NB_IMAGE = os.environ.get("REPRODUCER_TEST_NB_IMAGE", "reproducer-test/nb:1")

FIXTURE = {
    "cells": [
        {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
         "source": ["from google.colab import drive\n", "drive.mount('/content/drive')\n",
                    "!pip install lime\n", "import json"]},
        {"cell_type": "code", "metadata": {"tags": ["parameters"]}, "outputs": [],
         "execution_count": None, "source": ["epochs = 3\n", "lr = 0.01"]},
        {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
         "source": ["acc = 0.5 + 0.1 * epochs\n", "print(f'test accuracy: {acc:.4f}')\n",
                    "json.dump({'accuracy': acc}, open('metrics.json', 'w'))"]},
    ],
    "metadata": {"kernelspec": {"name": "python3", "language": "python",
                                "display_name": "Python 3"}},
    "nbformat": 4, "nbformat_minor": 5,
}  # fmt: skip


def _image(tag: str) -> bool:
    return subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode == 0


@pytest.mark.docker
def test_notebook_runs_in_docker_with_papermill_and_metric_is_parsed(tmp_path: Path) -> None:
    if not _image(NB_IMAGE):
        pytest.skip(f"no image {NB_IMAGE} (set REPRODUCER_TEST_NB_IMAGE)")
    from reproducer.domain.run_plan import extract_metric
    from reproducer.graph.nodes.smoke import NotebookExec, SmokeInputs, run_smoke

    clone = tmp_path / "clone"
    clone.mkdir()
    raw = json.dumps(FIXTURE)
    (clone / "eval.ipynb").write_text(raw)
    (clone / "metrics.json").write_text('{"accuracy": 0.123}')  # shipped, precomputed
    shipped = {"metrics.json": hashlib.sha256(b'{"accuracy": 0.123}').hexdigest()}
    before = hashlib.sha256((clone / "eval.ipynb").read_bytes()).hexdigest()
    view = code_view(raw) or ""
    args = tuple(BudgetArg(option_strings=(p.name,), dest=p.name, type=p.type, default=p.default)
                 for p in parameters(view)[1])  # fmt: skip
    inp = SmokeInputs(image=NB_IMAGE, clone_dir=clone, example="papermill eval.ipynb",
                      arguments=args, third_party=("json",), local_modules=(),
                      run_root=tmp_path / "smoke", gpu=False, timeout_s=300, mem="2g",
                      probe_cmd=("python", "-c", "print('REPRODUCER_PROBE_OK')"),
                      notebook=NotebookExec(path="eval.ipynb", shipped=shipped))  # fmt: skip
    res = run_smoke(inp)
    log = res.log_path.read_text()
    assert res.exit_code == 0 and res.passed, log[-4000:]
    nb = res.notebook
    assert nb is not None and nb["executed"] is True
    assert [c["pattern"] for c in nb["colab_applied"]] == [
        "google.colab import",
        "drive.mount",
        "pip install",
    ]
    text = (res.run_dir / "notebook_metrics.txt").read_text()
    # -p epochs 1 (smoke budget through the parameters cell): 0.5 + 0.1 * 1
    assert extract_metric(text, r"test accuracy: (?P<value>[0-9.]+)", "last", "max") == 0.6
    assert nb["metric_files"] == ["metrics.json"]  # rewritten by the run, so read
    assert '"accuracy": 0.6' in text and "0.123" not in text
    assert hashlib.sha256((clone / "eval.ipynb").read_bytes()).hexdigest() == before


@pytest.mark.docker
@pytest.mark.network
def test_prepare_image_contains_no_repo_files(tmp_path: Path) -> None:
    from reproducer.providers.hf import PREPARE_BASE, ensure_prepare_image, prepare_dockerfile

    versions = {"datasets": "2.13.1"}
    assert "COPY" not in prepare_dockerfile(versions) and "ADD" not in prepare_dockerfile(versions)
    tag = ensure_prepare_image(versions, log_path=tmp_path / "build.log")
    if not _image(PREPARE_BASE):
        subprocess.run(["docker", "pull", "-q", PREPARE_BASE], check=True, capture_output=True)
    hist = subprocess.run(
        ["docker", "history", "--no-trunc", "--format", "{{.CreatedBy}}", tag],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    base = subprocess.run(["docker", "history", "--no-trunc", "--format", "{{.CreatedBy}}",
                           PREPARE_BASE], capture_output=True, text=True,
                          check=True).stdout.splitlines()  # fmt: skip
    ours = hist[: len(hist) - len(base)]
    assert len(ours) == 1 and "pip install" in ours[0] and "datasets==2.13.1" in ours[0]
    probe = ("import os, sys\n"
             "hits = [os.path.join(r, f) for r, _, fs in os.walk('/') if not r.startswith(('/proc',"
             " '/sys', '/usr/local/lib', '/usr/lib', '/dev'))\n"
             "        for f in fs if f.endswith(('.ipynb', 'requirements.txt'))]\n"
             "print('WORK', os.path.exists('/work'), 'HITS', hits)\n")  # fmt: skip
    out = subprocess.run(["docker", "run", "--rm", "--network", "none", "--entrypoint", "python",
                          tag, "-I", "-c", probe], capture_output=True, text=True,
                         check=True).stdout  # fmt: skip
    assert "WORK False HITS []" in out, out


@pytest.mark.docker
def test_a_notebook_writing_to_content_drive_gets_a_writable_mount(tmp_path: Path) -> None:
    """Known fix colab_path_mount in the real sandbox (read-only root, network none): the
    notebook writes /content/drive/MyDrive/x.json; the file reaches the run outputs."""
    if not _image(NB_IMAGE):
        pytest.skip(f"no image {NB_IMAGE} (set REPRODUCER_TEST_NB_IMAGE)")
    from reproducer.domain.output_selector import run_outputs
    from reproducer.graph.nodes.smoke import NotebookExec, SmokeInputs, run_smoke

    nb = {"cells": [{"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                     "source": ["import json, os\n",
                                "os.makedirs('/content/drive/MyDrive', exist_ok=True)\n",
                                "json.dump({'esnli': {'xsmall': {'accuracy': 0.9}}},\n",
                                "          open('/content/drive/MyDrive/x.json', 'w'))"]}],
          "metadata": FIXTURE["metadata"], "nbformat": 4, "nbformat_minor": 5}  # fmt: skip
    clone = tmp_path / "clone"
    clone.mkdir()
    (clone / "eval.ipynb").write_text(json.dumps(nb))
    inp = SmokeInputs(image=NB_IMAGE, clone_dir=clone, example="papermill eval.ipynb",
                      arguments=(), third_party=("json",), local_modules=(),
                      run_root=tmp_path / "smoke", gpu=False, timeout_s=300, mem="2g",
                      probe_cmd=("python", "-c", "print('REPRODUCER_PROBE_OK')"),
                      notebook=NotebookExec(path="eval.ipynb"))  # fmt: skip
    res = run_smoke(inp)
    assert res.exit_code == 0, res.log_path.read_text()[-3000:]
    assert res.notebook is not None
    assert res.notebook["metric_files"] == ["_mounts/content/drive/MyDrive/x.json"]
    text = (res.run_dir / "notebook_metrics.txt").read_text()
    sel = "file:_mounts/content/drive/MyDrive/x.json#esnli.xsmall.accuracy"
    assert run_outputs(text).selectors()[sel] == 0.9
