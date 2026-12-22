"""Hugging Face assets: model / dataset ids the repo states, read from its code (pure, no IO).

Ids are never guessed. A ref is recorded only where the repo's own text names it, with its
file:line (for a notebook: the line of the .ipynb file that holds the cell line):
  model    from_pretrained("<id>") / pipeline(..., model="<id>") (any id, also bare "gpt2");
           a model-named keyword (model_name=, model_id=, checkpoint=, ...) or a model-named
           variable assigned a literal "<org>/<name>" (an org is required there)
  dataset  load_dataset("<id>"[, "<config>"])
A repo that imports transformers / datasets but names no model / dataset id gets an Unknown
(hf_model_id / hf_dataset_id), resolvable by `answer` only. The ids are downloaded on the host
by our code (providers/hf.py) and mounted read-only; repo code never downloads (it runs
offline: HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1).
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from reproducer.domain.evidence import Evidence, make_evidence

AssetKind = Literal["model", "dataset"]
HF_MODEL_UNKNOWN = "hf_model_id"
HF_DATASET_UNKNOWN = "hf_dataset_id"
HF_IDS_LOCATOR = "hf_ids"
HF_IDS_PARSER = "hf_ids"
MODEL_KWARGS = frozenset({"model_name", "model_id", "model_name_or_path", "model",
                          "checkpoint", "pretrained_model_name_or_path", "model_path",
                          "model_checkpoint"})  # fmt: skip
_ID = r"[A-Za-z0-9][\w.\-]{0,95}"
ORG_ID_RE = re.compile(rf"^{_ID}/{_ID}$")
BARE_ID_RE = re.compile(rf"^{_ID}$")
_FILE_EXT = re.compile(r"\.(csv|tsv|json|jsonl|txt|py|pt|pth|bin|pkl|ckpt|npy|npz|h5|zip|gz|"
                       r"tar|parquet|arrow|yaml|yml|md|png|jpg)$", re.I)  # fmt: skip
_MAGIC = re.compile(r"^\s*[!%]")


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class HfRef(_Frozen):
    kind: AssetKind
    repo_id: str
    config: str | None = None  # load_dataset's second argument
    path: str
    line: int  # 1-based line of the file (the .ipynb file for a notebook)
    context: str  # from_pretrained | pipeline | load_dataset | kwarg:<name> | var:<name>


class HfScan(_Frozen):
    refs: tuple[HfRef, ...] = ()
    imports_transformers: tuple[str, ...] = ()  # files importing transformers
    imports_datasets: tuple[str, ...] = ()


def _str(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _func_name(func: ast.expr) -> str:
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else ""


def _model_id(value: str | None, *, bare_ok: bool) -> str | None:
    if value is None or _FILE_EXT.search(value) or value.startswith((".", "/")):
        return None
    if ORG_ID_RE.match(value) or (bare_ok and BARE_ID_RE.match(value)):
        return value
    return None


def _modelish(name: str) -> bool:
    n = name.lower()
    return n in MODEL_KWARGS or n.endswith("model_name") or n.endswith("checkpoint")


def scan_source(path: str, text: str, line_of: Sequence[int] | None = None) -> HfScan:
    """Refs of one Python source. line_of: source line (0-based) -> file line (notebooks)."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return HfScan()

    def at(node: ast.AST) -> int:
        n = getattr(node, "lineno", 1)
        return line_of[n - 1] if line_of is not None and 0 < n <= len(line_of) else n

    refs: list[HfRef] = []
    tf = ds = False

    def add(kind: AssetKind, rid: str, node: ast.AST, ctx: str, config: str | None = None) -> None:
        refs.append(HfRef(kind=kind, repo_id=rid, config=config, path=path, line=at(node),
                          context=ctx))  # fmt: skip

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [
                node.module or ""]  # fmt: skip
            tf = tf or any(m.split(".")[0] == "transformers" for m in mods)
            ds = ds or any(m.split(".")[0] == "datasets" for m in mods)
        elif isinstance(node, ast.Call):
            name = _func_name(node.func)
            if name == "load_dataset" and node.args:
                rid = _str(node.args[0])
                if rid is not None and _model_id(rid, bare_ok=True):
                    cfg = _str(node.args[1]) if len(node.args) > 1 else None
                    cfg = cfg or next((_str(k.value) for k in node.keywords if k.arg == "name"),
                                      None)  # fmt: skip
                    add("dataset", rid, node, "load_dataset", cfg)
                continue
            if name == "from_pretrained":
                first = node.args[0] if node.args else next(
                    (k.value for k in node.keywords
                     if k.arg == "pretrained_model_name_or_path"), None)  # fmt: skip
                if (rid := _model_id(_str(first), bare_ok=True)) is not None:
                    add("model", rid, node, "from_pretrained")
                continue
            if name == "pipeline":
                val = next((k.value for k in node.keywords if k.arg == "model"),
                           node.args[1] if len(node.args) > 1 else None)  # fmt: skip
                if (rid := _model_id(_str(val), bare_ok=True)) is not None:
                    add("model", rid, node, "pipeline")
                continue
            for k in node.keywords:
                if k.arg and _modelish(k.arg):
                    if (rid := _model_id(_str(k.value), bare_ok=False)) is not None:
                        add("model", rid, k.value, f"kwarg:{k.arg}")
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name) and _modelish(t.id):
                if (rid := _model_id(_str(node.value), bare_ok=False)) is not None:
                    add("model", rid, node, f"var:{t.id}")
    imp_tf, imp_ds = ((path,) if tf else ()), ((path,) if ds else ())
    return HfScan(refs=tuple(refs), imports_transformers=imp_tf, imports_datasets=imp_ds)


def notebook_source(raw: str) -> tuple[str, list[int]] | None:
    """(code of every code cell, shell / magic lines blanked; file line of each code line)."""
    try:
        nb = json.loads(raw)
    except ValueError:
        return None
    raw_lines = raw.splitlines()
    cursor, code, line_of = 0, [], []
    for cell in nb.get("cells", []) if isinstance(nb, dict) else []:
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        src = cell.get("source", "")
        lines = "".join(src).splitlines() if isinstance(src, list) else str(src).splitlines()
        for ln in lines:
            enc = json.dumps(ln, ensure_ascii=False)[1:-1]
            hit = next((i for i in range(cursor, len(raw_lines)) if enc in raw_lines[i]), None)
            if hit is not None:
                cursor = hit
            line_of.append((hit if hit is not None else cursor) + 1)
            code.append("" if _MAGIC.match(ln) else ln)
        code.append("")  # cell boundary
        line_of.append(cursor + 1)
    return "\n".join(code), line_of


def scan_repo(texts: Mapping[str, str]) -> HfScan:
    """Refs of every .py and .ipynb file (path order)."""
    refs: list[HfRef] = []
    tf: list[str] = []
    ds: list[str] = []
    for path in sorted(texts):
        text = texts[path]
        if path.endswith(".ipynb"):
            nb = notebook_source(text)
            if nb is None:
                continue
            one = scan_source(path, nb[0], nb[1])
        elif path.endswith(".py"):
            one = scan_source(path, text)
        else:
            continue
        refs += sorted(one.refs, key=lambda r: (r.line, r.kind, r.repo_id))
        tf += one.imports_transformers
        ds += one.imports_datasets
    return HfScan(refs=tuple(refs), imports_transformers=tuple(tf), imports_datasets=tuple(ds))


class HfAsset(_Frozen):
    kind: AssetKind
    repo_id: str
    config: str | None = None
    citations: tuple[str, ...]  # "path:line context"
    source: Literal["repo", "human"] = "repo"


def assets_of(scan: HfScan, answered: Mapping[str, str] | None = None) -> list[HfAsset]:
    """One asset per (kind, id, config) the repo names, with every citation; plus ids a human
    answered for an open hf_model_id / hf_dataset_id Unknown (comma-separated)."""
    grouped: dict[tuple[str, str, str | None], list[str]] = {}
    for r in scan.refs:
        grouped.setdefault((r.kind, r.repo_id, r.config), []).append(
            f"{r.path}:{r.line} {r.context}")  # fmt: skip
    out = [HfAsset(kind=k, repo_id=i, config=c, citations=tuple(dict.fromkeys(cs)))  # type: ignore[arg-type]
           for (k, i, c), cs in grouped.items()]  # fmt: skip
    for name, kind in ((HF_MODEL_UNKNOWN, "model"), (HF_DATASET_UNKNOWN, "dataset")):
        for rid in (answered or {}).get(name, "").split(","):
            if rid.strip() and not any(a.kind == kind and a.repo_id == rid.strip() for a in out):
                out.append(HfAsset(kind=kind, repo_id=rid.strip(),  # type: ignore[arg-type]
                                   citations=(f"answer:{name}",), source="human"))  # fmt: skip
    return out


def missing_unknowns(scan: HfScan) -> list[tuple[str, str]]:
    """(unknown name, why) for each id kind the repo needs (imports) but never names."""
    out = []
    if scan.imports_transformers and not any(r.kind == "model" for r in scan.refs):
        out.append((HF_MODEL_UNKNOWN, f"imports transformers ({scan.imports_transformers[0]}) "
                                      "but names no model id"))  # fmt: skip
    if scan.imports_datasets and not any(r.kind == "dataset" for r in scan.refs):
        out.append((HF_DATASET_UNKNOWN, f"imports datasets ({scan.imports_datasets[0]}) "
                                        "but names no dataset id"))  # fmt: skip
    return out


def hf_ids_evidence(scan: HfScan, source: str) -> Evidence:
    """repo_file evidence (repo, observed) of the scan: parser hf_ids."""
    return make_evidence(
        kind="repo_file", source=source, locator=HF_IDS_LOCATOR,
        content={"parser": HF_IDS_PARSER, "result": [r.model_dump(mode="json") for r in scan.refs],
                 "imports_transformers": list(scan.imports_transformers),
                 "imports_datasets": list(scan.imports_datasets)},
        confidence="observed", authority="repo",
    )  # fmt: skip


def stored_scan(evidence: Iterable[Evidence], source: str) -> tuple[HfScan, Evidence] | None:
    """The newest hf_ids scan of a repo source."""
    last = None
    for ev in evidence:
        if ev.source == source and ev.locator == HF_IDS_LOCATOR:
            last = ev
    if last is None:
        return None
    c = last.content
    return HfScan(refs=tuple(HfRef.model_validate(r) for r in c.get("result", [])),
                  imports_transformers=tuple(c.get("imports_transformers", ())),
                  imports_datasets=tuple(c.get("imports_datasets", ()))), last  # fmt: skip


def hf_asset_evidence(asset: HfAsset, *, revision: str, requested: str | None,
                      files: Sequence[Mapping[str, object]], source: str,
                      prepared: Mapping[str, object] | None = None) -> Evidence:  # fmt: skip
    """Observed execution evidence that an asset is in the HF cache at a pinned commit sha
    (no token, ever): {kind, repo_id, config, revision (commit sha), requested_revision,
    files [{path, size}], citations[, prepared {dirs, splits, datasets_version, image}]}
    (prepared: a dataset's processed cache, built by our script)."""
    return make_evidence(
        kind="hf_asset", source=source, locator=f"hf_asset:{asset.kind}:{asset.repo_id}",
        content={"kind": asset.kind, "repo_id": asset.repo_id, "config": asset.config,
                 "revision": revision, "requested_revision": requested,
                 "files": [dict(f) for f in files], "citations": list(asset.citations),
                 "asset_source": asset.source,
                 **({"prepared": dict(prepared)} if prepared is not None else {})},
        confidence="observed", authority="execution",
    )  # fmt: skip


def processed_dirs(evidence: Iterable[Evidence]) -> list[str]:
    """Processed dataset dirs (under <cache>/datasets) of the newest hf_asset per dataset."""
    newest: dict[str, Evidence] = {}
    for ev in evidence:
        if ev.kind == "hf_asset" and ev.content.get("kind") == "dataset":
            newest[str(ev.content.get("repo_id"))] = ev
    out: list[str] = []
    for ev in newest.values():
        prep = ev.content.get("prepared")
        for d in prep.get("dirs", []) if isinstance(prep, Mapping) else []:
            if str(d) not in out:
                out.append(str(d))
    return out


def pinned_revisions(evidence: Iterable[Evidence]) -> dict[str, str]:
    """'<kind>:<repo_id>' -> pinned commit sha (newest hf_asset record per asset)."""
    out: dict[str, str] = {}
    for ev in evidence:
        if ev.kind == "hf_asset":
            out[f"{ev.content.get('kind')}:{ev.content.get('repo_id')}"] = str(
                ev.content.get("revision"))  # fmt: skip
    return dict(sorted(out.items()))
