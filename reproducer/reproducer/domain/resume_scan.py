"""Resume support of an entrypoint (pure: source text + argparse facts in, facts out; nothing
is executed, imported or unpickled).

A full run that was interrupted is resumed through the REPO's own mechanism (never a patch):

  resume flag      an argparse option named like a resume input (--resume, -r, --resume_from,
                   --resume-path, --restore, --load_checkpoint, ...): store_true (the script
                   loads a fixed path, e.g. mixup's -r -> ./checkpoint/ckpt.t7<name>_<seed>) or a
                   path value (random_erasing's --resume PATH). An option that is an output dir
                   (run_outputs.is_output_option: -c/--checkpoint 'checkpoint') is never one.
                   --start-epoch / --start_epoch is recorded but never resumes on its own (it
                   only moves the epoch counter; the weights would start from scratch).
  checkpoint path  every torch.save(obj, PATH) call of the entrypoint: PATH resolved from string
                   constants, + / % / f-strings / .format, os.path.join, str(), args.<dest> (the
                   command's value, else the argparse default), local / module assignments and
                   function parameters (the value the callers pass, else the default). What
                   cannot be resolved becomes '*' (a glob over the run's working copy).
  kind             best: the save is guarded by a condition that names a best value (is_best,
                   acc > best_acc), in its function or at every call of that function: the file
                   holds the best epoch, not the last one (resuming repeats the epochs after
                   it). last: saved unconditionally (or on a periodic guard) every epoch.
                   unknown: the saving function is never called from the entrypoint.
  save marker      a print('<literal>') just before the save in the same function (mixup:
                   'Saving..'): the log line that shows which epoch a checkpoint holds.

checkpoint_epoch_from_log reads the epoch of the newest checkpoint from the run log (the epoch
header before the last save marker; without a marker, for a 'last' checkpoint, the last epoch
that was followed by another one); the number is the one the log prints (0- or 1-based).
"""

from __future__ import annotations

import ast
import posixpath
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from reproducer.domain.contracts import ArgOption
from reproducer.domain.pyparse import parse_python
from reproducer.domain.run_outputs import is_output_option, passed_value

CheckpointKind = Literal["last", "best", "unknown"]
FlagForm = Literal["store_true", "path"]

_RESUME_NAME_RE = re.compile(
    r"^(?:resume(?:[-_]?(?:from|path|checkpoint|ckpt|file))?|restore(?:[-_]from)?|"
    r"load[-_]?(?:checkpoint|ckpt)|checkpoint|ckpt)$"
)
_START_EPOCH_RE = re.compile(r"^start[-_]?epoch$")
_MAX_DEPTH = 8
WILDCARD = "*"
# an epoch header as repos print it: "Epoch: 12", "Epoch 3/200", "Epoch: [4 | 300]", "epoch #5"
EPOCH_RE = re.compile(r"[Ee]poch\s*[:#]?\s*\[?\s*(\d+)")
_CKPT_EPOCH_RE = re.compile(r"(?:epoch|ep)[-_]?(\d+)", re.IGNORECASE)


# --- the resume flag ---------------------------------------------------------------------------


def _names(opt: ArgOption) -> list[str]:
    names = [s.lstrip("-").lower() for s in opt.option_strings if s.startswith("--")]
    if opt.dest:
        names.append(opt.dest.lower())
    return names


def _as_mapping(opt: ArgOption) -> dict[str, Any]:
    return {"option_strings": list(opt.option_strings), "dest": opt.dest}


def resume_flag(spec: Sequence[ArgOption]) -> tuple[ArgOption, FlagForm] | None:
    """The entrypoint's resume option and its form; None if it has none. A store_true option
    or a string/path option (type None or str); the one named exactly 'resume' first."""
    found: list[tuple[int, ArgOption, FlagForm]] = []
    for opt in spec:
        if not any(s.startswith("-") for s in opt.option_strings):
            continue
        names = _names(opt)
        if not any(_RESUME_NAME_RE.match(n) for n in names) or is_output_option(_as_mapping(opt)):
            continue
        if opt.action == "store_true":
            form: FlagForm = "store_true"
        elif opt.takes_value and opt.type in (None, "str") and opt.choices is None:
            form = "path"
        else:
            continue
        found.append((0 if "resume" in names else 1, opt, form))
    if not found:
        return None
    _, opt, form = min(found, key=lambda t: t[0])
    return opt, form


def flag_string(opt: ArgOption) -> str:
    """The option string to pass: the first long one, else the first."""
    return next((s for s in opt.option_strings if s.startswith("--")), opt.option_strings[0])


def start_epoch_flag(spec: Sequence[ArgOption]) -> str | None:
    for opt in spec:
        if any(_START_EPOCH_RE.match(n) for n in _names(opt)) and opt.takes_value:
            return flag_string(opt)
    return None


def arg_values(spec: Sequence[ArgOption], argv: Sequence[str]) -> dict[str, Any]:
    """dest -> the value the command passes (a string), else the argparse default."""
    out: dict[str, Any] = {}
    for opt in spec:
        if not opt.dest:
            continue
        v = passed_value(argv, opt.option_strings) if opt.takes_value else None
        out[opt.dest] = v if v is not None else opt.default
    return out


# --- checkpoint paths --------------------------------------------------------------------------


@dataclass(frozen=True)
class SaveSite:
    line: int
    function: str | None  # the enclosing function, None at module level
    expr: str  # PATH as written
    pattern: str | None  # repo-relative glob (WILDCARD for unresolved parts); None: unknown
    kind: CheckpointKind
    guard: str | None  # the condition that decided the kind, as written
    marker: str | None  # print('<literal>') before the save in the same function

    def as_content(self) -> dict[str, Any]:
        return {"line": self.line, "function": self.function, "expr": self.expr,
                "pattern": self.pattern, "kind": self.kind, "guard": self.guard,
                "marker": self.marker}  # fmt: skip


_FMT_PCT_RE = re.compile(r"%[-#0 +]*\d*(?:\.\d+)?[sdifgeExXor]")
_FMT_BRACE_RE = re.compile(r"\{[^{}]*\}")


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_call_name(node.value)}.{node.attr}"
    return ""


class _Scanner:
    def __init__(self, tree: ast.Module, text: str, args: Mapping[str, Any]) -> None:
        self.tree, self.text, self.args = tree, text, args
        self.parent: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                self.parent[child] = node
        self.funcs: dict[str, ast.FunctionDef] = {
            n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)
        }

    # scope helpers
    def func_of(self, node: ast.AST) -> ast.FunctionDef | None:
        p = self.parent.get(node)
        while p is not None and not isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef)):
            p = self.parent.get(p)
        return p if isinstance(p, ast.FunctionDef) else None

    def _assigned(self, scope: ast.AST, name: str) -> list[ast.expr]:
        vals: list[ast.expr] = []
        body = scope.body if isinstance(scope, (ast.Module, ast.FunctionDef)) else []
        stack = list(body)
        while stack:
            st = stack.pop()
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in st.targets
            ):
                vals.append(st.value)
            for child in ast.iter_child_nodes(st):
                if isinstance(child, ast.stmt):
                    stack.append(child)
        return vals

    def _param_value(self, fn: ast.FunctionDef, name: str, depth: int) -> str | None:
        params = [a.arg for a in (*fn.args.posonlyargs, *fn.args.args)]
        n_def = len(fn.args.defaults)
        defaults = dict(zip(params[len(params) - n_def :], fn.args.defaults, strict=True))
        for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=True):
            params.append(a.arg)
            if d is not None:
                defaults[a.arg] = d
        if name not in params:
            return None
        idx = params.index(name)
        passed: set[str | None] = set()
        not_passed = False
        for call in self.calls_of(fn.name):
            expr = next((k.value for k in call.keywords if k.arg == name), None)
            if expr is None and idx < len(call.args):
                expr = call.args[idx]
            if expr is None:
                not_passed = True
                continue
            passed.add(self.resolve(expr, self.func_of(call), depth + 1))
        if not_passed or not passed:
            if name in defaults:
                passed.add(self.resolve(defaults[name], None, depth + 1))
        if len(passed) == 1:
            return passed.pop()
        return WILDCARD if passed else None

    def calls_of(self, fname: str) -> list[ast.Call]:
        return [n for n in ast.walk(self.tree)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id == fname]  # fmt: skip

    def resolve(self, node: ast.AST, scope: ast.FunctionDef | None, depth: int = 0) -> str | None:
        """A glob for the string expression (WILDCARD for unknown parts); None if nothing of
        it is known."""
        if depth > _MAX_DEPTH:
            return None
        r = lambda n: self.resolve(n, scope, depth + 1)  # noqa: E731
        if isinstance(node, ast.Constant):
            return str(node.value) if isinstance(node.value, (str, int, float)) else None
        if isinstance(node, ast.JoinedStr):
            parts = []
            for v in node.values:
                if isinstance(v, ast.Constant):
                    parts.append(str(v.value))
                elif isinstance(v, ast.FormattedValue):
                    parts.append(r(v.value) or WILDCARD)
            return "".join(parts)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = r(node.left), r(node.right)
            if left is None and right is None:
                return None
            return (left or WILDCARD) + (right or WILDCARD)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            left = r(node.left)
            return None if left is None else _FMT_PCT_RE.sub(WILDCARD, left)
        if isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name.endswith("path.join") or name == "join":
                parts = [r(a) or WILDCARD for a in node.args]
                return posixpath.join(*parts) if parts else None
            if name == "str" and len(node.args) == 1:
                return r(node.args[0])
            if isinstance(node.func, ast.Attribute) and node.func.attr == "format":
                base = r(node.func.value)
                return None if base is None else _FMT_BRACE_RE.sub(WILDCARD, base)
            return None
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.attr in self.args and self.args[node.attr] is not None:
                return str(self.args[node.attr])
            return None
        if isinstance(node, ast.Name):
            if scope is not None:
                vals = self._assigned(scope, node.id)
                if len(vals) == 1:
                    return self.resolve(vals[0], scope, depth + 1)
                if vals:
                    return WILDCARD
                pv = self._param_value(scope, node.id, depth)
                if pv is not None:
                    return pv
            vals = self._assigned(self.tree, node.id)
            if len(vals) == 1:
                return self.resolve(vals[0], None, depth + 1)
            return WILDCARD if vals else None
        return None

    # kind
    def best_guard(self, node: ast.AST, stop: ast.AST | None) -> tuple[bool, str | None]:
        """(best?, guard text) of the innermost If above node, up to stop."""
        guard: str | None = None
        p = self.parent.get(node)
        child = node
        while p is not None and p is not stop:
            if isinstance(p, ast.If) and child is not p.test:
                text = ast.get_source_segment(self.text, p.test) or ast.dump(p.test)
                names = [n.id for n in ast.walk(p.test) if isinstance(n, ast.Name)]
                names += [n.attr for n in ast.walk(p.test) if isinstance(n, ast.Attribute)]
                if any("best" in n.lower() for n in names):
                    return True, text
                guard = guard or text
            child, p = p, self.parent.get(p)
        return False, guard

    def kind(self, call: ast.Call) -> tuple[CheckpointKind, str | None]:
        fn = self.func_of(call)
        best, guard = self.best_guard(call, fn)
        if best:
            return "best", guard
        if fn is None:
            return "last", guard
        sites = self.calls_of(fn.name)
        if not sites:
            return "unknown", guard
        outer = [self.best_guard(c, self.func_of(c)) for c in sites]
        if all(b for b, _ in outer):
            return "best", outer[0][1]
        return "last", guard or next((g for b, g in outer if not b and g), None)

    def marker(self, call: ast.Call) -> str | None:
        fn = self.func_of(call)
        scope: Iterable[ast.AST] = ast.walk(fn) if fn is not None else self.tree.body
        best: tuple[int, str] | None = None
        for n in scope:
            if (isinstance(n, ast.Call) and _call_name(n.func) == "print" and len(n.args) == 1
                    and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str)
                    and n.lineno <= call.lineno):  # fmt: skip
                text = n.args[0].value.strip()
                if text and (best is None or n.lineno > best[0]):
                    best = (n.lineno, text)
        return best[1] if best else None


def _norm_pattern(p: str | None) -> str | None:
    if p is None:
        return None
    p = posixpath.normpath(p)
    if p.startswith(("/", "..")) or p in (".", WILDCARD):
        return None
    return p


def save_sites(
    text: str, args: Mapping[str, Any], filename: str = "<entrypoint>"
) -> list[SaveSite]:
    """Every torch.save(obj, PATH) of the module, PATH resolved (module docstring)."""
    tree, _ = parse_python(text, filename)
    sc = _Scanner(tree, text, args)
    out: list[SaveSite] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and _call_name(node.func).endswith("torch.save")):
            continue
        path = node.args[1] if len(node.args) > 1 else next(
            (k.value for k in node.keywords if k.arg in ("f", "path")), None)  # fmt: skip
        if path is None:
            continue
        fn = sc.func_of(node)
        kind, guard = sc.kind(node)
        out.append(SaveSite(
            line=node.lineno, function=fn.name if fn else None,
            expr=ast.get_source_segment(text, path) or ast.dump(path),
            pattern=_norm_pattern(sc.resolve(path, fn)), kind=kind, guard=guard,
            marker=sc.marker(node),
        ))  # fmt: skip
    return sorted(out, key=lambda s: s.line)


# --- resume support ----------------------------------------------------------------------------


@dataclass(frozen=True)
class ResumeSupport:
    entrypoint: str
    supports_resume: bool
    reason: str
    flag: str | None = None
    flag_option_strings: tuple[str, ...] = ()
    flag_form: FlagForm | None = None
    start_epoch_flag: str | None = None
    site: SaveSite | None = None  # the checkpoint a resume loads
    sites: tuple[SaveSite, ...] = ()

    @property
    def checkpoint_pattern(self) -> str | None:
        return self.site.pattern if self.site else None

    @property
    def checkpoint_kind(self) -> CheckpointKind | None:
        return self.site.kind if self.site else None

    def as_content(self) -> dict[str, Any]:
        return {
            "entrypoint": self.entrypoint,
            "supports_resume": self.supports_resume,
            "reason": self.reason,
            "flag": self.flag,
            "flag_option_strings": list(self.flag_option_strings),
            "flag_form": self.flag_form,
            "start_epoch_flag": self.start_epoch_flag,
            "checkpoint_pattern": self.checkpoint_pattern,
            "checkpoint_kind": self.checkpoint_kind,
            "save_site": self.site.as_content() if self.site else None,
            "save_sites": [s.as_content() for s in self.sites],
        }


_KIND_ORDER = {"last": 0, "best": 1, "unknown": 2}


def resume_support(
    entrypoint: str, text: str | None, spec: Sequence[ArgOption], argv: Sequence[str]
) -> ResumeSupport:
    """The entrypoint's resume support (module docstring). The checkpoint a resume loads: a
    save with a resolved path, 'last' before 'best', the fewest wildcards, first in the file."""
    found = resume_flag(spec)
    se = start_epoch_flag(spec)
    sites: tuple[SaveSite, ...] = ()
    err = ""
    if text is not None:
        try:
            sites = tuple(save_sites(text, arg_values(spec, argv), entrypoint))
        except (SyntaxError, ValueError, RecursionError) as e:
            err = f" ({type(e).__name__} while scanning {entrypoint})"
    usable = [s for s in sites if s.pattern is not None]
    site = min(usable, key=lambda s: (_KIND_ORDER[s.kind], s.pattern.count(WILDCARD),  # type: ignore[union-attr]
                                      s.line), default=None)  # fmt: skip
    flag = flag_string(found[0]) if found else None
    common: dict[str, Any] = {
        "entrypoint": entrypoint, "flag": flag,
        "flag_option_strings": found[0].option_strings if found else (),
        "flag_form": found[1] if found else None, "start_epoch_flag": se, "site": site,
        "sites": sites,
    }  # fmt: skip
    if found is None:
        why = "no resume flag in the entrypoint's argparse"
        if se is not None:
            why += f" ({se} only moves the epoch counter; it never loads a checkpoint)"
        return ResumeSupport(supports_resume=False, reason=why + err, **common)
    if site is None:
        why = f"resume flag {flag} ({found[1]}) but no torch.save path found in {entrypoint}"
        return ResumeSupport(supports_resume=False, reason=why + err, **common)
    what = {
        "last": "saved every epoch (last)",
        "best": "saved on improvement only (best, not last)",
        "unknown": "saving function never called from the entrypoint (kind unknown)",
    }[site.kind]
    return ResumeSupport(
        supports_resume=True,
        reason=f"resume flag {flag} ({found[1]}); checkpoint {site.pattern} {what}",
        **common,
    )


# --- epoch of a checkpoint (logs, file name) ---------------------------------------------------


def last_epoch_seen(log_text: str) -> int | None:
    """The newest epoch header in the log."""
    hits = EPOCH_RE.findall(log_text.replace("\r", "\n"))
    return int(hits[-1]) if hits else None


def has_epoch_headers(log_text: str) -> bool:
    """The log prints "Epoch N" headers (EPOCH_RE): only then can a resume trim it."""
    return any(EPOCH_RE.search(ln) for ln in log_text.replace("\r", "\n").split("\n"))


def trim_after_epoch(log_text: str, epoch: int | None) -> tuple[str, tuple[int, ...]]:
    """An earlier segment's log cut back to the checkpoint a resume restarts from: the lines
    of epochs after `epoch` (the newest epoch header before a line decides its epoch; lines
    before any header are kept) are dropped, since the resumed model never saw that training.
    Returns (kept text, the dropped epochs, sorted). epoch None: nothing is dropped."""
    if epoch is None:
        return log_text, ()
    kept: list[str] = []
    dropped: set[int] = set()
    current: int | None = None
    for line in log_text.replace("\r", "\n").splitlines(keepends=True):
        m = EPOCH_RE.search(line)
        if m:
            current = int(m.group(1))
        if current is not None and current > epoch:
            dropped.add(current)
            continue
        kept.append(line)
    return "".join(kept), tuple(sorted(dropped))


def checkpoint_epoch_from_log(
    log_text: str, kind: CheckpointKind | None, marker: str | None
) -> int | None:
    """The epoch the newest checkpoint holds, as the log prints it (module docstring)."""
    epoch: int | None = None
    at_marker: int | None = None
    headers: list[int] = []
    for line in log_text.replace("\r", "\n").split("\n"):
        m = EPOCH_RE.search(line)
        if m:
            epoch = int(m[1])
            headers.append(epoch)
        if marker and marker in line and epoch is not None:
            at_marker = epoch
    if marker:
        return at_marker
    if kind == "last" and len(headers) >= 2:
        return headers[-2]
    return None


def checkpoint_epoch_from_name(name: str) -> int | None:
    m = _CKPT_EPOCH_RE.search(posixpath.basename(name))
    return int(m[1]) if m else None
