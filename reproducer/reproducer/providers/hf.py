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


XET_ENV = "HF_XET_CACHE"


def configure_host_env(out_dir: Path, env: Any = None) -> Path:
    """At CLI start-up, before huggingface_hub / hf_xet are imported (both read their env once):
    the xet client's chunk cache and logs go to <cache>/xet, not ~/.cache/huggingface/xet
    (it resolves HF_XET_CACHE, then HF_HOME/xet, then ~/.cache/huggingface/xet). Telemetry off.
    Returns the xet dir."""
    env = os.environ if env is None else env
    xet = hf_cache_dir(Path(out_dir), env) / "xet"
    env[XET_ENV] = str(xet)
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    return xet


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
        names = [str(getattr(f, "rfilename", "")) for f in (getattr(info, "siblings", None) or [])]
        if ignore is not None and "pytorch_model.bin" in names and any(
                n.endswith(".safetensors") for n in names):  # fmt: skip
            ignore.append("*.safetensors")  # the same weights twice: .bin loads everywhere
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
# from the raw hub snapshot. Our fixed script builds it once in a CLEAN prepare image: the
# python base + the repo's `datasets` version (and the pyarrow / huggingface_hub / fsspec
# versions installed next to it in the repo image, so the Arrow files read back there), built
# with `docker build -` (no build context: no repo file can reach it). Bridge network (the
# Hub's metadata), cache rw, no token, -I. A snapshot that carries a loading script (*.py at
# its root) is never run: the Hub's parquet conversion (refs/convert/parquet) is used instead,
# pinned to its sha, or the dataset is refused when there is none.
PREPARE_BASE = "python:3.10-slim"
PARQUET_REF = "refs/convert/parquet"
PREPARE_PINNED = ("datasets", "pyarrow", "huggingface-hub", "fsspec")
VERSION_SCRIPT = r"""
import json, sys
from importlib import metadata
out = {}
for name in json.loads(sys.argv[1]):
    try:
        out[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        pass
print("HF_VERSIONS " + json.dumps(out))
"""


def image_versions(image: str, packages: tuple[str, ...] = PREPARE_PINNED) -> dict[str, str]:
    """Installed versions of `packages` in an image (our script, network none, no repo code)."""
    import json
    import subprocess

    r = subprocess.run(["docker", "run", "--rm", "--network", "none", "--entrypoint", "python",
                        image, "-I", "-c", VERSION_SCRIPT, json.dumps(list(packages))],
                       capture_output=True, text=True, timeout=120)  # fmt: skip
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("HF_VERSIONS ")), None)
    return {} if line is None else dict(json.loads(line[len("HF_VERSIONS ") :]))


def prepare_dockerfile(versions: Mapping[str, str], cutoff: str | None = None) -> str:
    """The prepare image: base + pinned packages, nothing else (no COPY, no context).
    cutoff (the repo commit date, UTC): our pinned pip first, the exact versions without
    dependencies and without a cutoff, then their dependencies resolved with
    --uploaded-prior-to cutoff (env_rules: the repo image does the same). Without a cutoff,
    compatibility bounds for datasets 2.x stand in (numpy < 2, pyarrow < 15, old fsspec)."""
    from reproducer.domain.env_rules import RESOLVER_PIP

    if "datasets" not in versions:
        raise ValueError("no datasets version to build the prepare image with")
    pins = " ".join(f'"{n}=={v}"' for n, v in sorted(versions.items()))
    if cutoff is not None:
        lines = "".join(f"{n}=={v}\\n" for n, v in sorted(versions.items()))
        return (f"FROM {PREPARE_BASE}\n"
                "RUN pip install --no-cache-dir --disable-pip-version-check "
                f"\"{RESOLVER_PIP}\" \\\n"
                f"    && pip install --no-cache-dir --no-deps {pins} \\\n"
                f"    && printf '{lines}' > /tmp/pins.txt \\\n"
                f"    && pip install --no-cache-dir -c /tmp/pins.txt --uploaded-prior-to "
                f"{cutoff} {pins} \\\n"
                f"    && rm /tmp/pins.txt\n")  # fmt: skip
    major = int(str(versions["datasets"]).split(".")[0])
    extra = ' "numpy<2"' if major < 3 else ""  # datasets 2.x predates numpy 2
    if major < 3 and "pyarrow" not in versions:  # no repo image to read it from
        extra += ' "pyarrow<15"'  # pa.PyExtensionType, used by datasets 2.x
    minor = int(str(versions["datasets"]).split(".")[1]) if major == 2 else 99
    if major == 2 and minor < 15 and "fsspec" not in versions:
        extra += ' "fsspec<=2023.6.0"'  # newer fsspec breaks cache loading in datasets < 2.15
    return (f"FROM {PREPARE_BASE}\n"
            f"RUN pip install --no-cache-dir {pins}{extra}\n")  # fmt: skip


def prepare_image_tag(versions: Mapping[str, str], cutoff: str | None = None) -> str:
    import hashlib

    digest = hashlib.sha256(prepare_dockerfile(versions, cutoff).encode()).hexdigest()[:12]
    return f"reproducer/hf-prepare:datasets-{versions['datasets']}-{digest}"


def ensure_prepare_image(versions: Mapping[str, str], *, log_path: Path,
                         timeout_s: float = 1800.0, cutoff: str | None = None) -> str:  # fmt: skip
    """Build the prepare image once (tag = datasets version + Dockerfile digest); returns the
    tag. `docker build -` reads the Dockerfile from stdin: there is no build context."""
    import subprocess

    tag = prepare_image_tag(versions, cutoff)
    if subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode == 0:
        return tag
    log_path.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["docker", "build", "-t", tag, "-"],
                       input=prepare_dockerfile(versions, cutoff),
                       capture_output=True, text=True, timeout=timeout_s)  # fmt: skip
    log_path.write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise ValueError(f"prepare image build failed (see {log_path})")
    return tag


def parquet_conversion(repo_id: str, api: Any = None, token: str | None = None) -> str | None:
    """The commit sha of the Hub's parquet conversion (refs/convert/parquet), or None."""
    from huggingface_hub import HfApi

    api = api if api is not None else HfApi()
    refs = api.list_repo_refs(repo_id, repo_type="dataset", token=token)
    return next((c.target_commit for c in refs.converts if c.ref == PARQUET_REF),
                None)  # fmt: skip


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
    """`docker run` of the prepare script in the CLEAN prepare image (never the repo's)."""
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
    """Run the prepare script for one pinned dataset (never with a token). `image` is the
    clean prepare image (ensure_prepare_image), not the repo's."""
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


# --- offline probe: does this datasets version load the prepared dataset offline? ----------
# Our script (never repo code), network none, in a clean prepare image: the call the repo makes
# (load_dataset(id, config), no revision) with the containers' offline env.
PROBE_SCRIPT = r"""
import json, sys, traceback
p = json.loads(sys.argv[1])
try:
    import datasets
    from datasets import load_dataset
    d = load_dataset(p["repo_id"], p.get("config"))
    print("HF_PROBE_RESULT " + json.dumps({"ok": True, "datasets_version": datasets.__version__,
                                           "splits": {k: len(v) for k, v in d.items()}}))
except Exception as e:
    tb = traceback.format_exc().strip().splitlines()
    print("HF_PROBE_RESULT " + json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"[:600],
                                           "where": tb[-3:]}))
"""
PROBE_PREFIX = "HF_PROBE_RESULT "
# datasets releases tried, ascending, when the repo's pin cannot load offline (2.16.0 is the
# first that reloads a Hub dataset from its processed cache); the lowest that works is used
DATASETS_OFFLINE_CANDIDATES = ("2.16.0", "2.16.1", "2.17.0", "2.17.1", "2.18.0", "2.19.0",
                               "2.19.1", "2.19.2", "2.20.0", "2.21.0", "3.0.0")  # fmt: skip


@dataclass(frozen=True)
class Probe:
    ok: bool
    error: str | None = None
    datasets_version: str | None = None


def probe_args(image: str, cache: Path, payload: str, name: str) -> list[str]:
    return ["docker", "run", "--rm", "--name", name, "--network", "none",
            "--user", f"{os.getuid()}:{os.getgid()}", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--read-only", "--tmpfs", "/tmp:rw,size=1g",
            "--memory", "4g", "--cpus", "2", "--pids-limit", "256",
            "-e", "HOME=/tmp", "-e", f"HF_HOME={CONTAINER_HF}", "-e", "HF_HUB_OFFLINE=1",
            "-e", "HF_DATASETS_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1",
            "-e", "HF_HUB_DISABLE_TELEMETRY=1",
            "-v", f"{Path(cache).resolve()}:{CONTAINER_HF}:rw", "-w", "/tmp",
            "--entrypoint", "python", image, "-I", "-c", PROBE_SCRIPT, payload]  # fmt: skip


def probe_offline(asset: HfAsset, cache: Path, image: str, *, log_path: Path,
                  timeout_s: float = 900.0) -> Probe:  # fmt: skip
    """Load the prepared dataset offline in `image` (a clean prepare image) as the repo would."""
    import json
    import subprocess
    import uuid

    payload = json.dumps({"repo_id": asset.repo_id, "config": asset.config})
    name = f"reproducer-hf-probe-{uuid.uuid4().hex[:12]}"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        r = subprocess.run(probe_args(image, cache, payload, name), capture_output=True,
                           text=True, timeout=timeout_s)  # fmt: skip
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        return Probe(False, error=f"offline probe timed out after {timeout_s:.0f}s")
    log_path.write_text(r.stdout + r.stderr)
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith(PROBE_PREFIX)), None)
    if line is None:
        tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or [""]
        return Probe(False, error=f"exit {r.returncode}: {tail[0][:300]}")
    res = json.loads(line[len(PROBE_PREFIX) :])
    return Probe(bool(res.get("ok")), res.get("error"), res.get("datasets_version"))
