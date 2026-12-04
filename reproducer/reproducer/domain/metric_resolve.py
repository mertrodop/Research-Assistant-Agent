"""Metric resolver: from a printed metric value back to the code computing it (pure: ast only,
never run). One mechanism, two uses: the value's scale (a x100 on its path proves a percent)
and the metric-feeding lines in helper modules (a patch to them is flagged, D203).

  resolve_metric_value  from the value formatted by the print statement (format_arg_exprs),
                        backwards through
                          - assignments in the same scope (metric_deps: nearest plain binding,
                            plus updates after it), the names they read;
                          - method calls that feed a local object (`top1.update(prec1)`,
                            `res.append(x)`: their first argument) for `top1.avg` / `res`;
                          - calls of repo functions: the function's return value (the element
                            at the same position for `a, b = f(...)` and `return (x, y)`), in
                            the function's own scope. A function is a top-level def of the
                            same module, or of a repo module the ENTRYPOINT imports (`from
                            utils import accuracy`, through a package __init__'s `from .eval
                            import *`): one hop; helper modules' own imports are not followed.
                            Arguments of such calls are inputs, not followed; classes are not
                            entered (a constructor is not the value).
                        Bounded: at most max_hops function / object hops, repo files only.
                        What is not found stays unresolved; nothing is guessed.
  scale site            the first expression on that path multiplying by 100 (`x * 100`,
                        `100. * c / t`, `x.mul_(100.0 / n)`, `x *= 100`): the value is a percent.
  running best          the printed name's own binding keeps the best so far
                        (`best_acc = max(test_acc, best_acc)`, or min): the repo reports only
                        the best value, not the last one.
A print without a format string (print(best_acc), the value line of a two-line metric) prints
its one argument.

  helper_writer_calls   metric lines written through a repo helper: a call in the entrypoint
                        `helper(..., '<metric format>' % (...), ...)` whose function (same
                        module or one import hop, as above) itself writes to stdout / stderr
                        (print without file= / with file=sys.stdout|stderr, sys.stdout.write,
                        sys.stderr.write) in its own body. Cited at the call site; the line
                        text is the whole call, one physical line per source line joined by a
                        space (e.g. progress_bar(i, n, 'Loss: %.3f | Acc: %.3f%%' % (l, a))).
"""

from __future__ import annotations

import ast
import posixpath
import string
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from reproducer.domain.metric_deps import _defs, _feeding_defs, _span, _stmt_at, _walk_scope
from reproducer.domain.pyparse import parse_python

MAX_HOPS = 5
MAX_STEPS = 400  # (name, scope, line) visits per resolution
MUTATORS = frozenset({"update", "append", "add", "extend", "add_", "update_state"})


# --- the formatted values of a print statement ------------------------------------------------


def format_arg_exprs(node: ast.AST) -> list[ast.expr] | None:
    """The expressions the FIRST string literal under `node` formats, in placeholder order:
    `'...' % (a, b)` / `'...' % a`, `'{} {:.2f}'.format(a, b)` (auto-numbered fields only),
    f'{a} {b:.2f}'. None when the literal is not formatted by one of those or the args cannot
    be read by position (dict-style %, keyword / numbered fields, *args)."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            return None  # the first literal is not formatted by an expression we read
        if isinstance(sub, ast.JoinedStr):
            return [v.value for v in sub.values if isinstance(v, ast.FormattedValue)]
        if (
            isinstance(sub, ast.BinOp)
            and isinstance(sub.op, ast.Mod)
            and isinstance(sub.left, ast.Constant)
            and isinstance(sub.left.value, str)
        ):
            if isinstance(sub.right, ast.Dict) or "%(" in sub.left.value:
                return None
            args = sub.right.elts if isinstance(sub.right, ast.Tuple) else [sub.right]
            return None if any(isinstance(a, ast.Starred) for a in args) else list(args)
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "format"
            and isinstance(sub.func.value, ast.Constant)
            and isinstance(sub.func.value.value, str)
        ):
            try:
                fields = [f for _, f, _, _ in string.Formatter().parse(sub.func.value.value)]
            except ValueError:
                return None
            if sub.keywords or any(f for f in fields if f is not None):
                return None  # {0} / {name}: not positional by order
            if any(isinstance(a, ast.Starred) for a in sub.args):
                return None
            return list(sub.args)
    return None


# --- results ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ScaleSite:
    path: str
    line: int
    quote: str  # the stripped physical line


@dataclass(frozen=True)
class Resolution:
    lines: Mapping[str, frozenset[int]]  # path -> lines on the value's path (print excluded)
    scale: ScaleSite | None
    unresolved: tuple[str, ...] = ()  # names of calls code could not follow (no guess)
    hops: int = 0
    running_best: ScaleSite | None = None  # `best = max(x, best)` binding the printed name

    def texts(self, files: Mapping[str, str]) -> dict[str, list[str]]:
        """path -> stripped text of each resolved line (to find them again after patches)."""
        out: dict[str, list[str]] = {}
        for path, lines in self.lines.items():
            src = files.get(path, "").splitlines()
            out[path] = [src[n - 1].strip() for n in sorted(lines) if 0 < n <= len(src)]
        return out


# --- modules and names ----------------------------------------------------------------------


def _hundred(e: ast.AST) -> bool:
    """100 / 100.0, or 100 / n (a percent factor)."""
    if isinstance(e, ast.Constant) and type(e.value) in (int, float):
        return float(e.value) == 100.0
    return isinstance(e, ast.BinOp) and isinstance(e.op, ast.Div) and _hundred(e.left)


def scale_node(expr: ast.AST) -> ast.AST | None:
    """The first sub-expression of `expr` multiplying by 100, or None."""
    for sub in ast.walk(expr):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
            if _hundred(sub.left) or _hundred(sub.right):
                return sub
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr in ("mul", "mul_", "multiply")
            and any(_hundred(a) for a in sub.args)
        ):
            return sub
        if isinstance(sub, ast.AugAssign) and isinstance(sub.op, ast.Mult) and _hundred(sub.value):
            return sub
    return None


@dataclass
class _Module:
    path: str
    tree: ast.Module
    text: str
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = field(default_factory=dict)
    classes: set[str] = field(default_factory=set)
    imports: dict[str, tuple[str, str]] = field(default_factory=dict)  # name -> (module, name)
    star: list[str] = field(default_factory=list)  # modules of `from X import *`


def _module_files(dotted: str, level: int, here: str, repo_files: frozenset[str]) -> list[str]:
    """Repo files a module name can be: X.py or X/__init__.py, relative to the importing
    file's package (`level` dots) or the repo root / the entrypoint's directory."""
    base = dotted.replace(".", "/") if dotted else ""
    if level:
        root = here
        for _ in range(level - 1):
            root = posixpath.dirname(root)
        roots = [root]
    else:
        roots = list(dict.fromkeys(("", here)))
    out = []
    for r in roots:
        stem = posixpath.join(r, base) if base else r
        for cand in (f"{stem}.py", f"{stem}/__init__.py"):
            cand = cand.lstrip("/")
            if cand in repo_files:
                out.append(cand)
    return out


class _Repo:
    def __init__(self, read: Callable[[str], str | None], repo_files: frozenset[str]) -> None:
        self.read, self.repo_files = read, repo_files
        self._mods: dict[str, _Module | None] = {}

    def module(self, path: str) -> _Module | None:
        if path not in self._mods:
            self._mods[path] = self._load(path)
        return self._mods[path]

    def _load(self, path: str) -> _Module | None:
        if path not in self.repo_files:
            return None
        text = self.read(path)
        if text is None:
            return None
        try:
            tree, _ = parse_python(text, filename=path)
        except (SyntaxError, ValueError):
            return None
        mod = _Module(path=path, tree=tree, text=text)
        here = posixpath.dirname(path)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                mod.functions[node.name] = node
            elif isinstance(node, ast.ClassDef):
                mod.classes.add(node.name)
            elif isinstance(node, ast.ImportFrom):
                files = _module_files(node.module or "", node.level, here, self.repo_files)
                if not files:
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        mod.star.extend(files)
                    else:
                        mod.imports[alias.asname or alias.name] = (files[0], alias.name)
        return mod

    def function(
        self, mod: _Module, name: str, follow_imports: bool
    ) -> tuple[_Module, ast.FunctionDef | ast.AsyncFunctionDef] | None:
        """The repo function `name` means in `mod`: its own top-level def, else (only when
        follow_imports: the entrypoint) the def it imports from a repo module, looking
        through that module's star / named re-exports (a package __init__)."""
        if name in mod.functions:
            return mod, mod.functions[name]
        if not follow_imports or name not in mod.imports:
            return None
        path, orig = mod.imports[name]
        return self._exported(path, orig, depth=2)

    def _exported(self, path: str, name: str, depth: int):
        mod = self.module(path)
        if mod is None:
            return None
        if name in mod.functions:
            return mod, mod.functions[name]
        if depth == 0 or name in mod.classes:
            return None
        if name in mod.imports:  # `from .eval import accuracy` in a package __init__
            sub, orig = mod.imports[name]
            return self._exported(sub, orig, depth - 1)
        for sub in mod.star:  # `from .eval import *`
            hit = self._exported(sub, name, depth - 1)
            if hit is not None:
                return hit
        return None

    def is_class(self, mod: _Module, name: str, follow_imports: bool) -> bool:
        if name in mod.classes:
            return True
        if follow_imports and name in mod.imports:
            target = self.module(mod.imports[name][0])
            return target is not None and mod.imports[name][1] in target.classes
        return False


# --- the resolver ---------------------------------------------------------------------------


def _scope_of(tree: ast.Module, node: ast.AST) -> ast.AST:
    hit = _stmt_at(tree, node.lineno)  # type: ignore[attr-defined]
    return tree if hit is None else hit[1]


def _mutations(scope: ast.AST, name: str, before: int) -> list[tuple[ast.stmt, ast.expr]]:
    """`name.update(x, ...)` / `name.append(x)` statements in scope before `before`: (statement,
    first argument)."""
    out = []
    for node in _walk_scope(scope):
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr in MUTATORS
            and isinstance(node.value.func.value, ast.Name)
            and node.value.func.value.id == name
            and node.value.args
            and node.lineno < before
        ):
            out.append((node, node.value.args[0]))
    return out


def _target_index(stmt: ast.AST, name: str) -> int | None:
    """Position of `name` in a tuple target (`a, b = f()`), else None."""
    targets = stmt.targets if isinstance(stmt, ast.Assign) else []
    for t in targets:
        if isinstance(t, (ast.Tuple, ast.List)):
            for i, e in enumerate(t.elts):
                if isinstance(e, ast.Name) and e.id == name:
                    return i
    return None


def resolve_metric_value(
    read: Callable[[str], str | None],
    repo_files: Sequence[str] | frozenset[str],
    entrypoint: str,
    print_line: int,
    index: int = 0,
    max_hops: int = MAX_HOPS,
) -> Resolution:
    """The value formatted at `index` by the print statement at `print_line` of `entrypoint`,
    resolved backwards (module docstring). An unreadable statement -> an empty Resolution."""
    repo = _Repo(read, frozenset(repo_files))
    entry = repo.module(entrypoint)
    empty = Resolution(lines={}, scale=None)
    if entry is None:
        return empty
    hit = _stmt_at(entry.tree, print_line)
    if hit is None:
        return empty
    stmt, scope = hit
    args = format_arg_exprs(stmt)
    if args is None and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        call = stmt.value  # print(best_acc): its one argument is the value
        if len(call.args) == 1 and not call.keywords:
            if not isinstance(call.args[0], (ast.Constant, ast.JoinedStr)):
                args = [call.args[0]]
    if args is None or not 0 <= index < len(args):
        return empty

    lines: dict[str, set[int]] = {}
    scale: list[ScaleSite] = []
    best: list[ScaleSite] = []
    unresolved: list[str] = []
    seen: set[tuple[str, int, str, int]] = set()
    hops_used = 0
    # work: (module, scope, expression, line it is read at, hops so far, position of the
    # name in a tuple target the expression is assigned to)
    work: list[tuple[_Module, ast.AST, ast.AST, int, int, int | None]] = [
        (entry, scope, args[index], stmt.lineno, 0, None)
    ]
    steps = 0

    def note_scale(mod: _Module, node: ast.AST) -> None:
        site = scale_node(node)
        if site is not None and not scale:
            n = site.lineno  # type: ignore[attr-defined]
            scale.append(ScaleSite(mod.path, n, mod.text.splitlines()[n - 1].strip()))

    def mark(mod: _Module, node: ast.AST) -> None:
        lines.setdefault(mod.path, set()).update(_span(node))

    while work and steps < MAX_STEPS:
        mod, scope, expr, at, hops, pos = work.pop(0)
        steps += 1
        hops_used = max(hops_used, hops)
        note_scale(mod, expr)
        follow_imports = mod.path == entrypoint
        skip: set[int] = set()  # ids of nodes inside followed repo-call arguments
        for call in [n for n in ast.walk(expr) if isinstance(n, ast.Call)]:
            if id(call) in skip or not isinstance(call.func, ast.Name):
                continue
            fname = call.func.id
            target = repo.function(mod, fname, follow_imports)
            if target is None:
                if repo.is_class(mod, fname, follow_imports):
                    skip.update(id(n) for a in (*call.args, *call.keywords) for n in ast.walk(a))
                continue
            skip.update(id(n) for a in (*call.args, *call.keywords) for n in ast.walk(a))
            if hops + 1 > max_hops:
                unresolved.append(f"{fname}() (hop limit)")
                continue
            fmod, fdef = target
            for ret in (n for n in _walk_scope(fdef) if isinstance(n, ast.Return)):
                if ret.value is None:
                    continue
                mark(fmod, ret)
                value = ret.value
                if pos is not None and isinstance(value, ast.Tuple) and pos < len(value.elts):
                    value = value.elts[pos]
                work.append((fmod, fdef, value, ret.lineno, hops + 1, None))
        for n in ast.walk(expr):
            if id(n) in skip or not (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)):
                continue
            if any(isinstance(c, ast.Call) and c.func is n for c in ast.walk(expr)):
                continue  # a called name: handled above
            key = (mod.path, id(scope), n.id, at)
            if key in seen:
                continue
            seen.add(key)
            for _name, plain, d_line, span, value in _feeding_defs(_defs(scope), n.id, at):
                mark(mod, span)
                if plain and hops == 0 and not best and _keeps_best(value, n.id):
                    best.append(
                        ScaleSite(mod.path, d_line, mod.text.splitlines()[d_line - 1].strip())
                    )
                idx = _target_index(span, n.id) if plain else None
                work.append((mod, scope, value, d_line, hops, idx))
                if not plain:  # x += ..., x[k] = ...: also reads the old x
                    note_scale(mod, span)
            # an object fed by method calls (top1.update(prec1) for top1.avg)
            for st, first in _mutations(scope, n.id, at):
                if hops + 1 > max_hops:
                    unresolved.append(f"{n.id}.update() (hop limit)")
                    continue
                mark(mod, st)
                work.append((mod, scope, first, st.lineno, hops + 1, None))
    out = {p: frozenset(ls) for p, ls in lines.items()}
    if entrypoint in out:
        out[entrypoint] = out[entrypoint] - frozenset(_span(stmt))
    return Resolution(
        lines={p: ls for p, ls in out.items() if ls},
        scale=scale[0] if scale else None,
        unresolved=tuple(dict.fromkeys(unresolved)),
        hops=hops_used,
        running_best=best[0] if best else None,
    )


def _keeps_best(value: ast.AST, name: str) -> bool:
    """`max(..., name)` / `min(name, ...)`: the new value is the best of the old and another."""
    return (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id in ("max", "min")
        and len(value.args) >= 2
        and any(isinstance(a, ast.Name) and a.id == name for a in value.args)
    )


def feeding_line_texts(
    read: Callable[[str], str | None],
    repo_files: Sequence[str] | frozenset[str],
    entrypoint: str,
    metric_lines: Sequence[tuple[int, str]],
    max_hops: int = MAX_HOPS,
) -> dict[str, list[str]]:
    """path -> stripped texts of the lines computing any value the entrypoint's metric lines
    ((line_no, line) pairs) print, across the repo modules it imports (D203: a patch to them is
    flagged). By text, so a patched file's shifted lines are still found."""
    out: dict[str, list[str]] = {}
    for line_no, line in metric_lines:
        try:
            exprs = format_arg_exprs(ast.parse(line.strip()))
        except SyntaxError:
            exprs = None
        for i in range(len(exprs or ())):
            res = resolve_metric_value(read, repo_files, entrypoint, line_no, i, max_hops)
            files = {p: read(p) or "" for p in res.lines}
            for p, texts in res.texts(files).items():
                have = out.setdefault(p, [])
                have.extend(x for x in texts if x and x not in have)
    return out


# --- metric lines written through a repo helper ---------------------------------------------


def _is_std_stream(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr in ("stdout", "stderr")
        and isinstance(node.value, ast.Name)
        and node.value.id == "sys"
    )


def writes_stdout(fn: ast.AST) -> bool:
    """`fn`'s own body (nested defs skipped) writes to stdout / stderr: print (no file=, or
    file=sys.stdout / sys.stderr), sys.stdout.write, sys.stderr.write."""
    for node in _walk_scope(fn):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Name) and f.id == "print":
            dest = next((k.value for k in node.keywords if k.arg == "file"), None)
            if dest is None or _is_std_stream(dest):
                return True
        if isinstance(f, ast.Attribute) and f.attr == "write" and _is_std_stream(f.value):
            return True
    return False


def format_literal(node: ast.AST) -> str | None:
    """The literal text of a formatted string expression: `'...' % x`, `'...'.format(...)`,
    f'...' (its constant parts); None for anything else."""
    if isinstance(node, ast.JoinedStr):
        return "".join(
            v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)
        )
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Mod)
        and isinstance(node.left, ast.Constant)
        and isinstance(node.left.value, str)
    ):
        return node.left.value
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
        and isinstance(node.func.value, ast.Constant)
        and isinstance(node.func.value.value, str)
    ):
        return node.func.value.value
    return None


@dataclass(frozen=True)
class HelperCall:
    line_no: int  # first line of the call (the citation)
    line: str  # the call's source, its physical lines stripped and joined by a space
    literal: str  # the metric format string passed to the helper
    helper: str  # "path:line name" of the helper's def


def helper_writer_calls(
    read: Callable[[str], str | None],
    repo_files: Sequence[str] | frozenset[str],
    entrypoint: str,
    is_metric: Callable[[str], bool],
) -> list[HelperCall]:
    """Calls in `entrypoint` (module docstring) that pass a formatted string whose literal
    is_metric to a repo function writing to stdout / stderr, in line order. A call whose
    joined text does not parse as one expression is skipped (never guessed)."""
    repo = _Repo(read, frozenset(repo_files))
    entry = repo.module(entrypoint)
    if entry is None:
        return []
    out: dict[int, HelperCall] = {}
    for node in ast.walk(entry.tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id == "print" or node.lineno in out:
            continue
        literal = next(
            (lit for a in node.args if (lit := format_literal(a)) is not None and is_metric(lit)),
            None,
        )
        if literal is None:
            continue
        hit = repo.function(entry, node.func.id, follow_imports=True)
        if hit is None or not writes_stdout(hit[1]):
            continue
        segment = ast.get_source_segment(entry.text, node)
        if segment is None:
            continue
        line = " ".join(x.strip() for x in segment.splitlines())
        try:
            ast.parse(line, mode="eval")
        except SyntaxError:
            continue
        mod, fn = hit
        out[node.lineno] = HelperCall(
            line_no=node.lineno, line=line, literal=literal,
            helper=f"{mod.path}:{fn.lineno} {fn.name}",
        )  # fmt: skip
    return [out[k] for k in sorted(out)]
