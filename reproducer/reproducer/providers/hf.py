"""Hugging Face provider: download model / dataset repos ONCE on the host, by our code.

Trust boundary: repo code never downloads (its containers run --network none with
HF_HUB_OFFLINE=1 / HF_DATASETS_OFFLINE=1); this module, in our own process, fetches the ids
the repo or a human stated (domain/hf_assets.py) into the shared cache
  <runs>/_cache/hf            (HF_HOME layout; $REPRODUCER_HF_CACHE overrides)
    hub/models--<org>--<name>/snapshots/<commit sha>/...   (refs/main = <commit sha>)
    hub/datasets--<org>--<name>/snapshots/<commit sha>/...
pinned to the commit sha the Hub reports for the requested revision (default main). The cache
`hub/` dir is then mounted read-only into the container.

HF_TOKEN is read from the environment only, passed to huggingface_hub for this download and
nowhere else: never logged, never in evidence / vault / container env. Every message that
leaves this module is redacted (the token value replaced by ***). A gated repo without a token
or with a licence not accepted -> status gated (blocked: gated_model_access), not a crash.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from reproducer.domain.hf_assets import HfAsset

HF_CACHE_ENV = "REPRODUCER_HF_CACHE"
TOKEN_ENV = "HF_TOKEN"
HUB_DIR = "hub"
Status = Literal["ok", "gated", "not_found", "failed"]
# weights of other frameworks a PyTorch repo never loads (a model snapshot skips them)
MODEL_IGNORE = ("*.h5", "*.msgpack", "*.onnx", "onnx/*", "*.ot", "*.tflite", "coreml/*",
                "flax_model*", "tf_model*", "rust_model*", "openvino/*")  # fmt: skip


def hf_cache_dir(out_dir: Path, env: Mapping[str, str] | None = None) -> Path:
    """$REPRODUCER_HF_CACHE, else <out>/../_cache/hf (runs/_cache/hf for runs/<paper>)."""
    env = os.environ if env is None else env
    override = env.get(HF_CACHE_ENV, "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return (Path(out_dir).resolve().parent / "_cache" / "hf").resolve()


def redact(text: str, token: str | None) -> str:
    return text.replace(token, "***") if token else text


@dataclass(frozen=True)
class HfDownload:
    asset: HfAsset
    status: Status
    revision: str | None = None  # the pinned commit sha
    files: tuple[dict[str, Any], ...] = field(default_factory=tuple)  # [{path, size}]
    error: str | None = None  # redacted


def snapshot_files(snapshot: Path) -> list[dict[str, Any]]:
    """[{path (relative to the snapshot), size}] of a snapshot dir (its symlinks point into the
    cache's blobs; sizes are the blobs')."""
    out = []
    for p in sorted(snapshot.rglob("*")):
        if p.is_file():
            out.append({"path": p.relative_to(snapshot).as_posix(), "size": p.stat().st_size})
    return out


def download_asset(
    asset: HfAsset,
    cache: Path,
    env: Mapping[str, str] | None = None,
    *,
    revision: str | None = None,
    api: Any = None,
    snapshot: Callable[..., str] | None = None,
) -> HfDownload:
    """Pin the revision (repo_info -> commit sha), then snapshot_download it into cache/hub.
    api / snapshot: injectable (tests); default huggingface_hub.HfApi / snapshot_download."""
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    env = os.environ if env is None else env
    token = env.get(TOKEN_ENV, "").strip() or None
    api = api if api is not None else HfApi()
    snapshot = snapshot if snapshot is not None else snapshot_download
    repo_type = "model" if asset.kind == "model" else "dataset"
    try:
        info = api.repo_info(asset.repo_id, repo_type=repo_type, revision=revision, token=token)
        sha = str(info.sha)
        ignore = list(MODEL_IGNORE) if asset.kind == "model" else None
        path = snapshot(asset.repo_id, repo_type=repo_type, revision=sha,
                        cache_dir=str(Path(cache) / HUB_DIR), token=token,
                        ignore_patterns=ignore)  # fmt: skip
    except GatedRepoError as e:  # a subclass of RepositoryNotFoundError: first
        why = "no HF_TOKEN set" if token is None else "licence not accepted for this token"
        return HfDownload(asset, "gated", error=redact(f"gated repo ({why}): {e}", token)[:500])
    except RepositoryNotFoundError as e:
        return HfDownload(asset, "not_found", error=redact(str(e), token)[:500])
    except (HfHubHTTPError, OSError, ValueError) as e:
        return HfDownload(asset, "failed", error=redact(f"{type(e).__name__}: {e}", token)[:500])
    write_ref(Path(path), revision or "main", sha)
    return HfDownload(asset, "ok", revision=sha, files=tuple(snapshot_files(Path(path))))


def write_ref(snapshot: Path, name: str, sha: str) -> None:
    """refs/<name> = sha next to the snapshot (huggingface_hub writes no ref for a download by
    commit sha): offline, the repo's code asking for <name> (default main) gets the pinned
    snapshot and nothing else."""
    if "/" in name or name.startswith("."):
        return  # a ref name we will not write as a path
    refs = snapshot.parent.parent / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / name).write_text(sha)


# --- datasets: the processed (Arrow) cache -------------------------------------------------
# `datasets` loads offline only from its processed cache (HF_HOME/datasets/<ns>___<name>), not
# from the raw hub snapshot. Our fixed script builds it once in the repo's image (its
# datasets version) - the trusted pattern of providers/datasets.py: bridge network (the Hub's
# metadata), cache rw, no token, no repo code, -I. A snapshot that carries a loading script
# (*.py at its root) is never prepared: that would run third-party code with network.
PREPARE_SCRIPT = r"""
import json, os, sys
import datasets
from datasets import load_dataset
p = json.loads(sys.argv[1])
d = load_dataset(p["repo_id"], p.get("config"), revision=p["revision"])
root = os.path.join(os.environ["HF_HOME"], "datasets")
files = [f["filename"] for s in d.values() for f in s.cache_files]
dirs = sorted({os.path.relpath(f, root).split(os.sep)[0] for f in files})
print("HF_PREPARE_RESULT " + json.dumps({"dirs": dirs, "splits": {k: len(v) for k, v in d.items()},
                                         "datasets_version": datasets.__version__}))
"""
CONTAINER_HF = "/hf"
RESULT_PREFIX = "HF_PREPARE_RESULT "


@dataclass(frozen=True)
class Prepared:
    ok: bool
    dirs: tuple[str, ...] = ()  # processed dirs under <cache>/datasets
    splits: Mapping[str, int] = field(default_factory=dict)
    datasets_version: str | None = None
    error: str | None = None


def has_loading_script(files: Any) -> bool:
    return any("/" not in str(f.get("path")) and str(f.get("path")).endswith(".py")
               for f in files)  # fmt: skip


def prepare_args(image: str, cache: Path, payload: str, name: str) -> list[str]:
    return ["docker", "run", "--rm", "--name", name, "--network", "bridge",
            "--user", f"{os.getuid()}:{os.getgid()}", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--read-only", "--tmpfs", "/tmp:rw,size=1g",
            "--memory", "4g", "--cpus", "2", "--pids-limit", "256",
            "-e", "HOME=/tmp", "-e", f"HF_HOME={CONTAINER_HF}", "-e", "HF_HUB_DISABLE_TELEMETRY=1",
            "-e", "HF_DATASETS_TRUST_REMOTE_CODE=0",
            "-v", f"{Path(cache).resolve()}:{CONTAINER_HF}:rw", "-w", "/tmp",
            "--entrypoint", "python", image, "-I", "-c", PREPARE_SCRIPT, payload]  # fmt: skip


def prepare_dataset(asset: HfAsset, revision: str, cache: Path, image: str, *, log_path: Path,
                    timeout_s: float = 1800.0) -> Prepared:  # fmt: skip
    """Run the prepare script for one pinned dataset (never with a token)."""
    import json
    import subprocess
    import uuid

    payload = json.dumps({"repo_id": asset.repo_id, "config": asset.config,
                          "revision": revision})  # fmt: skip
    name = f"reproducer-hf-prepare-{uuid.uuid4().hex[:12]}"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        r = subprocess.run(prepare_args(image, cache, payload, name), capture_output=True,
                           text=True, timeout=timeout_s)  # fmt: skip
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        return Prepared(False, error=f"prepare timed out after {timeout_s:.0f}s")
    log_path.write_text(r.stdout + r.stderr)
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith(RESULT_PREFIX)), None)
    if r.returncode != 0 or line is None:
        tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or [""]
        return Prepared(False, error=f"exit {r.returncode}: {tail[0][:300]}")
    res = json.loads(line[len(RESULT_PREFIX) :])
    return Prepared(True, tuple(res.get("dirs", ())), res.get("splits", {}),
                    res.get("datasets_version"))  # fmt: skip
