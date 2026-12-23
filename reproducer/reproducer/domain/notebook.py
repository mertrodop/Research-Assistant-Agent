"""Notebooks as entrypoints (pure, no IO but the fresh-file scan's stat/read of a run workdir).

Code view: what every repo reader (providers/git.read_text) sees for a .ipynb: the code
cells in order, each under a header line `# %% [cell <i>]` (i = the cell's index in the
notebook, `tags: a, b` appended when tagged), as valid Python so the ast-based scanners
(entrypoints, metric lines, frozen regions, imports) work unchanged:
  - a line magic or shell line (`%x`, `!x`) or a Colab-only line (colab_lines: shimmed at
    run time, so no scanner sees `google.colab` as a package) -> `pass  # <the line>`;
  - a non-python cell magic cell (`%%bash`, ...) -> every line commented;
  - a cell that does not parse -> every line commented.
Citations into a notebook quote code-view lines; line numbers are code-view lines.

Execution (graph/nodes/smoke.py): papermill runs a COPY of the notebook in the per-run
workdir. Values reach it only through `papermill -p` for a cell tagged "parameters"; a value
a plan needs for a notebook without such a cell becomes an Unknown (never a cell edit). The
only cell lines ever changed are Colab-only lines (colab_lines: google.colab imports,
drive.mount, files.upload, !pip / %pip), each replaced by a no-op `pass` at its indentation
(known fix colab_shim, zero tokens, logged with the cell index); a cell of the frozen eval
slice is never changed.

Metrics come from the executed notebook's outputs (stream + execute_result text) and from
files the run wrote in its workdir (fresh_files): only files modified after the run started
whose bytes differ from the file the repo ships at that path; precomputed results the repo
ships (results/*.json, tables/*.csv) are never read as our metrics.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

HEADER_RE = re.compile(r"^# %% \[cell (?P<i>\d+)\](?: tags: (?P<tags>.*))?$")
_MAGIC_RE = re.compile(r"^(?P<ind>\s*)(?P<m>[!%].*)$")
PY_CELL_MAGICS = frozenset({"capture", "time", "timeit", "prun", "debug"})
PARAMETERS_TAG = "parameters"
SHIM_MARK = "# reproducer colab_shim:"
EXECUTED_NAME = "executed.ipynb"
METRIC_FILE_SUFFIXES = (".json", ".csv", ".tsv", ".txt", ".log", ".yaml", ".yml")
METRIC_FILE_MAX_BYTES = 2_000_000
LARGE_JSON_MAX_BYTES = 64_000_000  # parsed and reduced to its scalars (json_scalars)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def load_notebook(raw: str) -> dict[str, Any] | None:
    try:
        nb = json.loads(raw)
    except ValueError:
        return None
    return nb if isinstance(nb, dict) and isinstance(nb.get("cells"), list) else None


def cell_source(cell: Mapping[str, Any]) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def cell_tags(cell: Mapping[str, Any]) -> tuple[str, ...]:
    meta = cell.get("metadata")
    tags = meta.get("tags") if isinstance(meta, Mapping) else None
    return tuple(str(t) for t in tags) if isinstance(tags, list) else ()


def code_cells(nb: Mapping[str, Any]) -> list[tuple[int, str, tuple[str, ...]]]:
    """(index in the notebook, source, tags) of each code cell."""
    return [(i, cell_source(c), cell_tags(c)) for i, c in enumerate(nb.get("cells", []))
            if isinstance(c, Mapping) and c.get("cell_type") == "code"]  # fmt: skip


def _view_lines(source: str) -> list[str]:
    lines = source.splitlines()
    first = lines[0].strip() if lines else ""
    if first.startswith("%%") and first[2:].split()[0:1] and (
            first[2:].split()[0] not in PY_CELL_MAGICS):  # fmt: skip
        return [f"# {ln}" for ln in lines]
    out = []
    for ln in lines:
        m = _MAGIC_RE.match(ln)
        if m is None and any(rx.match(ln) for _, rx in COLAB_PATTERNS):  # shimmed at run time
            ind = re.match(r"\s*", ln).group(0)  # type: ignore[union-attr]
            out.append(f"{ind}pass  # {ln.strip()}")
            continue
        out.append(f"{m['ind']}pass  # {m['m']}" if m else ln)
    try:
        ast.parse("\n".join(out))
    except (SyntaxError, ValueError):
        return [f"# {ln}" for ln in lines]
    return out


def cell_view(source: str) -> list[str]:
    """One code cell's source as code-view lines (magics -> pass; see code_view)."""
    return _view_lines(source)


def code_view(raw: str) -> str | None:
    """The code view of a notebook's JSON text (module docstring); None if it is no notebook."""
    nb = load_notebook(raw)
    if nb is None:
        return None
    out: list[str] = []
    for i, src, tags in code_cells(nb):
        out.append(f"# %% [cell {i}]" + (f" tags: {', '.join(tags)}" if tags else ""))
        out += _view_lines(src)
    return "\n".join(out) + ("\n" if out else "")


class ViewCell(_Frozen):
    index: int
    tags: tuple[str, ...]
    first_line: int  # 1-based code-view line of the cell's first source line
    lines: tuple[str, ...]


def view_cells(view: str) -> list[ViewCell]:
    cells: list[ViewCell] = []
    cur: dict[str, Any] | None = None
    for n, ln in enumerate(view.splitlines(), start=1):
        m = HEADER_RE.match(ln)
        if m:
            if cur is not None:
                cells.append(ViewCell(**cur))
            tags = tuple(t.strip() for t in (m["tags"] or "").split(",") if t.strip())
            cur = {"index": int(m["i"]), "tags": tags, "first_line": n + 1, "lines": ()}
        elif cur is not None:
            cur["lines"] = (*cur["lines"], ln)
    if cur is not None:
        cells.append(ViewCell(**cur))
    return cells


def cell_of_line(view: str, line_no: int) -> int | None:
    """The notebook cell index holding a 1-based code-view line."""
    for c in view_cells(view):
        if c.first_line <= line_no < c.first_line + len(c.lines):
            return c.index
    return None


class NotebookParam(_Frozen):
    name: str
    default: str | int | float | bool | None
    type: str | None  # int | float | str | bool (of the literal)


def parameters(view: str) -> tuple[int | None, tuple[NotebookParam, ...]]:
    """(index of the first cell tagged "parameters", its `name = <literal>` assignments)."""
    cell = next((c for c in view_cells(view) if PARAMETERS_TAG in c.tags), None)
    if cell is None:
        return None, ()
    try:
        tree = ast.parse("\n".join(cell.lines))
    except (SyntaxError, ValueError):
        return cell.index, ()
    out: list[NotebookParam] = []
    for node in tree.body:
        target = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 \
            else node.target if isinstance(node, ast.AnnAssign) else None  # fmt: skip
        value = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
        if not isinstance(target, ast.Name) or value is None:
            continue
        try:
            v = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            continue
        if isinstance(v, (str, int, float, bool)) or v is None:
            t = None if v is None else type(v).__name__
            out.append(NotebookParam(name=target.id, default=v, type=t))
    return cell.index, tuple(out)


# --- colab -------------------------------------------------------------------------------------

COLAB_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google.colab import", re.compile(r"^\s*(from\s+google\.colab\b|import\s+google\.colab\b)")),
    ("drive.mount", re.compile(r"^\s*drive\.mount\s*\(")),
    ("files.upload", re.compile(r"^\s*(\w+\s*=\s*)?files\.upload\s*\(")),
    ("pip install", re.compile(r"^\s*[!%]\s*pip3?\s+install\b")),
)


class ColabLine(_Frozen):
    cell: int  # notebook cell index
    line: int  # 0-based line within the cell
    text: str
    pattern: str


def colab_lines(nb: Mapping[str, Any]) -> list[ColabLine]:
    out = []
    for i, src, _ in code_cells(nb):
        for n, ln in enumerate(src.splitlines()):
            hit = next((name for name, rx in COLAB_PATTERNS if rx.match(ln)), None)
            if hit is not None:
                out.append(ColabLine(cell=i, line=n, text=ln, pattern=hit))
    return out


def shim_notebook(nb: Mapping[str, Any], frozen_cells: Iterable[int] = ()
                  ) -> tuple[dict[str, Any], list[ColabLine], list[ColabLine]]:  # fmt: skip
    """(a copy with each Colab line replaced by `pass` at its indentation, applied, skipped:
    lines in a frozen cell, never changed). No other line or cell changes."""
    frozen = set(frozen_cells)
    found = colab_lines(nb)
    applied = [c for c in found if c.cell not in frozen]
    skipped = [c for c in found if c.cell in frozen]
    copy = json.loads(json.dumps(nb))
    by_cell: dict[int, list[ColabLine]] = {}
    for c in applied:
        by_cell.setdefault(c.cell, []).append(c)
    for i, hits in by_cell.items():
        lines = cell_source(copy["cells"][i]).splitlines(keepends=True)
        for c in hits:
            ind = re.match(r"\s*", lines[c.line]).group(0)  # type: ignore[union-attr]
            end = "\n" if lines[c.line].endswith("\n") else ""
            lines[c.line] = f"{ind}pass  {SHIM_MARK} {c.text.strip()}{end}"
        copy["cells"][i]["source"] = lines
    return copy, applied, skipped


def changed_cells(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[int]:
    """Indices of cells whose source differs (the shim's audit)."""
    a, b = before.get("cells", []), after.get("cells", [])
    return [i for i in range(max(len(a), len(b)))
            if i >= len(a) or i >= len(b) or cell_source(a[i]) != cell_source(b[i])]  # fmt: skip


# --- papermill -----------------------------------------------------------------------------------


def papermill_args(params: Sequence[NotebookParam], wanted: Mapping[str, Any]
                   ) -> tuple[list[str], list[str]]:  # fmt: skip
    """(`-p name value` args for the wanted values the parameters cell declares, names it does
    not declare: each an Unknown, never injected)."""
    declared = {p.name for p in params}
    args: list[str] = []
    missing: list[str] = []
    for name, value in wanted.items():
        if name in declared:
            args += ["-p", name, str(value)]
        else:
            missing.append(name)
    return args, missing


def papermill_argv(input_path: str, output_path: str, cwd: str, param_args: Sequence[str]
                   ) -> list[str]:  # fmt: skip
    return ["papermill", input_path, output_path, "--cwd", cwd, "-k", "python3",
            "--log-output", "--no-progress-bar", *param_args]  # fmt: skip


# --- outputs / metric files -----------------------------------------------------------------------


def outputs_text(executed: Mapping[str, Any]) -> str:
    """Stream text and execute_result / display_data text/plain of every code cell, in
    order (what the metric patterns are read from, like a script's stdout)."""
    out: list[str] = []
    for cell in executed.get("cells", []):
        if not isinstance(cell, Mapping) or cell.get("cell_type") != "code":
            continue
        for o in cell.get("outputs", []) or []:
            if not isinstance(o, Mapping):
                continue
            if o.get("output_type") == "stream":
                t = o.get("text", "")
                out.append("".join(t) if isinstance(t, list) else str(t))
            elif o.get("output_type") in ("execute_result", "display_data"):
                t = (o.get("data") or {}).get("text/plain")
                if t is not None:
                    out.append(("".join(t) if isinstance(t, list) else str(t)) + "\n")
    return "".join(out)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fresh_files(workdir: Path, started_at: float, shipped: Mapping[str, str]
                ) -> list[tuple[str, str]]:  # fmt: skip
    """(relative path, text) of metric-like files in a run workdir that the run wrote:
    modified at or after started_at (wall time) and, for a path the repo ships (shipped:
    path -> sha256 of the repo's bytes), with different bytes. Sorted by path."""
    out: list[tuple[str, str]] = []
    root = Path(workdir)
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink() or p.suffix.lower() not in METRIC_FILE_SUFFIXES:
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith((".reproducer/", "home/")) or ".cache" in rel.split("/"):
            continue  # ours, the container's HOME and caches (fonts, hub): not run outputs
        st = p.stat()
        big_json = p.suffix.lower() == ".json" and st.st_size <= LARGE_JSON_MAX_BYTES
        if st.st_mtime < started_at or (st.st_size > METRIC_FILE_MAX_BYTES and not big_json):
            continue
        data = p.read_bytes()
        if rel in shipped and shipped[rel] == sha256_bytes(data):
            continue  # the repo's precomputed file, untouched by the run
        text = data.decode("utf-8", errors="replace")
        if st.st_size > METRIC_FILE_MAX_BYTES:  # a large JSON file: its scalars only
            text = json_scalars(text)
            if text is None or len(text) > METRIC_FILE_MAX_BYTES:
                continue
        out.append((rel, text))
    return out


def _drop_long_lists(obj: Any, max_items: int) -> Any:
    if isinstance(obj, dict):
        return {k: _drop_long_lists(v, max_items) for k, v in obj.items()
                if not (isinstance(v, list) and len(v) > max_items)}  # fmt: skip
    if isinstance(obj, list):
        return [_drop_long_lists(v, max_items) for v in obj]
    return obj


def json_scalars(text: str, max_items: int = 50) -> str | None:
    """A JSON document without its long lists (per-example data such as predictions), so the
    metrics it holds fit the metric text; None if it does not parse."""
    try:
        return json.dumps(_drop_long_lists(json.loads(text), max_items), indent=1)
    except ValueError:
        return None


def metric_text(executed: Mapping[str, Any] | None, files: Sequence[tuple[str, str]]) -> str:
    """The text a notebook run's metrics are read from: its outputs, then each fresh file."""
    parts = [outputs_text(executed)] if executed is not None else []
    parts += [f"\n[file {rel}]\n{text}\n" for rel, text in files]
    return "".join(parts)


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_CELL_END_RE = re.compile(r"^Ending Cell (\d+)-+\s*$", re.MULTILINE)


def cells_ended(log_text: str) -> int:
    """How many cells papermill (--log-output) reported finished: a notebook's progress."""
    return len(set(_CELL_END_RE.findall(log_text)))


def cell_error(nb: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The first error output of an executed notebook: {cell, ename, evalue} (the exception the
    failing cell raised; papermill's own exception only wraps it). None without one."""
    if nb is None:
        return None
    for i, cell in enumerate(nb.get("cells") or ()):
        for out in cell.get("outputs") or ():
            if isinstance(out, Mapping) and out.get("output_type") == "error":
                return {"cell": i, "ename": str(out.get("ename", "")),
                        "evalue": _ANSI_RE.sub("", str(out.get("evalue", "")))}  # fmt: skip
    return None


# --- write paths outside the workdir (known fix colab_path_mount) ---------------------------

MOUNTS_DIR = "_mounts"  # under the run workdir: the host side of each write-path mount
COLAB_ROOT = "/content"  # Colab's working dir: every /content path mounts at /content
# never a mount target (system dirs, ours): a write there stays a failure of the run
DENIED_MOUNT_ROOTS = ("/bin", "/boot", "/dev", "/etc", "/lib", "/lib32", "/lib64", "/opt",
                      "/proc", "/root", "/run", "/sbin", "/srv", "/sys", "/usr", "/var", "/tmp",
                      "/work", "/out", "/hf")  # fmt: skip
_ABS_LITERAL_RE = re.compile(r"""(['"])(/[^'"\s{}]+)\1""")
_WRITE_HINT_RE = re.compile(
    r"""['"](?:w|a|x|wb|ab|xb|w\+|a\+)['"]|mode\s*=|\.to_(?:csv|json|pickle|parquet|excel|"""
    r"""html|feather)\(|savefig\(|\.save(?:_pretrained)?\(|makedirs\(|mkdir\(|"""
    r"""write_(?:text|bytes)\(|\.dump\(|copy(?:file|tree)?\(|move\("""
)


class PathMount(_Frozen):
    """A writable dir the notebook expects outside the workdir: `target` (container path) is
    bind-mounted from <run workdir>/_mounts/<target> (fresh, empty); paths = the literals."""

    target: str
    paths: tuple[str, ...]

    @property
    def host_rel(self) -> str:
        return f"{MOUNTS_DIR}/{self.target.lstrip('/')}"


def _mount_target(path: str, line: str) -> str | None:
    import posixpath

    p = posixpath.normpath(path)
    if p == COLAB_ROOT or p.startswith(COLAB_ROOT + "/"):
        return COLAB_ROOT
    last = p.rsplit("/", 1)[-1]
    is_dir = "." not in last and re.search(r"makedirs\(|mkdir\(", line) is not None
    target = p if is_dir else posixpath.dirname(p)
    if target in ("/", "") or any(target == r or target.startswith(r + "/")
                                  for r in DENIED_MOUNT_ROOTS):  # fmt: skip
        return None
    return target


def write_mounts(nb: Mapping[str, Any]) -> tuple[PathMount, ...]:
    """The dirs outside the workdir the notebook's code writes to: absolute path literals in
    code lines (not comments; run on the shimmed copy, so Colab / shell lines that never run
    are not read) under /content (Colab's working dir: written or read, it must exist), or on
    a line that writes (open(..., 'w'), .to_csv, savefig, json.dump, makedirs, ...). A path
    held in a variable set on another line is seen only under /content. Nested targets fold
    into the outer one; system dirs (DENIED_MOUNT_ROOTS) are never mounted."""
    found: dict[str, list[str]] = {}
    for _, src, _ in code_cells(nb):
        for line in src.splitlines():
            if line.lstrip().startswith("#") or SHIM_MARK in line:
                continue  # a comment, or a shimmed Colab line (never runs)
            code = line
            for m in _ABS_LITERAL_RE.finditer(code):
                path = m.group(2)
                colab = path == COLAB_ROOT or path.startswith(COLAB_ROOT + "/")
                if not colab and _WRITE_HINT_RE.search(code) is None:
                    continue
                target = _mount_target(path, code)
                if target is not None:
                    found.setdefault(target, []).append(path)
    kept: list[str] = []
    for t in sorted(found):
        if not any(t.startswith(k + "/") for k in kept):
            kept.append(t)
    return tuple(
        PathMount(target=k, paths=tuple(dict.fromkeys(
            p for t, ps in found.items() if t == k or t.startswith(k + "/") for p in ps)))
        for k in kept
    )  # fmt: skip
