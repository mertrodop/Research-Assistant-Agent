"""Metric-feeding lines: the lines that COMPUTE a reported metric (pure: ast only, never run).

The critic validator protects the lines that PRINT a metric (metric_lines). A patch can still
change the metric by rewriting the lines that compute what is printed (e.g. recomputing
accuracy inline instead of calling the repo's helper). This module finds those lines so a
patch touching them is FLAGGED (never rejected: a legit fix may need to touch them).

  metric_feeding_lines  from the print line(s), the Name loads they read, then backwards in
                        the same scope (the enclosing function, else the module; nested
                        defs / classes / lambdas are not entered) to the assignments that feed
                        them, transitively, at most MAX_DEPTH hops, same file only. For a name
                        read at line L: the nearest plain assignment before L (Assign,
                        AnnAssign, For target, with-as, walrus; a tuple target counts for each
                        name) and every augmented / subscript / attribute assignment to it
                        between that one and L. The print lines themselves are not included
                        (they are protected separately). No control dependencies (an `if` or
                        loop header is not followed).
  metric_touch          the metric-feeding lines a patch edits (`lines`), and the lines among
                        them whose edit drops an original metric SOURCE (`replaces_source`):
                        a function called by name (batch_stats(...)) or a metric-feeding
                        variable read by the original statements that the replacement no
                        longer calls / reads. A renamed key (stats["n"] for stats["correct"])
                        keeps the source; an inline recomputation replacing the helper drops it.
  metric_warnings       the warning lines shown in the approval queue.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping, Sequence, Set
from typing import Any

from reproducer.domain.patching import Edit, apply_line_edits, split_lines
from reproducer.domain.pyparse import parse_python

MAX_DEPTH = 5
TOUCH_KEY = "metric_lines_touched"  # critic_patch content / approval_request detail
TOUCH_WARNING = "WARNING: edits lines that compute the reported metric: "
SOURCE_WARNING = "WARNING: replaces the metric source: "

_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)
_NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def _span(node: ast.AST) -> range:
    return range(node.lineno, (node.end_lineno or node.lineno) + 1)  # type: ignore[attr-defined]


def _walk_scope(node: ast.AST) -> Iterable[ast.AST]:
    """Nodes of one scope: children recursively, nested defs / classes / lambdas skipped."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, _NESTED):
            continue
        yield child
        yield from _walk_scope(child)


def _stmt_at(tree: ast.Module, line: int) -> tuple[ast.stmt, ast.AST] | None:
    """The innermost statement spanning `line` and its scope (function or module)."""
    best: tuple[ast.stmt, ast.AST] | None = None

    def visit(node: ast.AST, scope: ast.AST) -> None:
        nonlocal best
        for child in ast.iter_child_nodes(node):
            if not hasattr(child, "lineno") or line not in _span(child):
                continue
            if isinstance(child, ast.stmt):
                best = (child, scope)
            visit(child, child if isinstance(child, _SCOPES) else scope)

    visit(tree, tree)
    return best


def _loads(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _base_name(target: ast.AST) -> str | None:
    while isinstance(target, (ast.Subscript, ast.Attribute, ast.Starred)):
        target = target.value
    return target.id if isinstance(target, ast.Name) else None


def _bound_names(target: ast.AST) -> set[str]:
    """Names a plain assignment target binds (x, (a, b), [a, *b])."""
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*(_bound_names(e) for e in target.elts)) if target.elts else set()
    if isinstance(target, ast.Starred):
        return _bound_names(target.value)
    return set()


def _defs(scope: ast.AST) -> list[tuple[str, bool, int, ast.AST, ast.AST]]:
    """(name, plain, line, statement span node, value read) for every assignment in scope.
    plain: rebinds the name (Assign / AnnAssign / For / with / walrus); else it updates it
    (AugAssign, subscript / attribute store), which also reads the old value."""
    out: list[tuple[str, bool, int, ast.AST, ast.AST]] = []

    def add_targets(targets: Sequence[ast.AST], node: ast.AST, value: ast.AST) -> None:
        for t in targets:
            for name in _bound_names(t):
                out.append((name, True, node.lineno, node, value))  # type: ignore[attr-defined]
            if not isinstance(t, (ast.Name, ast.Tuple, ast.List, ast.Starred)):
                name = _base_name(t)
                if name:
                    out.append((name, False, node.lineno, node, value))  # type: ignore[attr-defined]

    for node in _walk_scope(scope):
        if isinstance(node, ast.Assign):
            add_targets(node.targets, node, node.value)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            add_targets([node.target], node, node.value)
        elif isinstance(node, ast.AugAssign):
            name = _base_name(node.target)
            if name:
                out.append((name, False, node.lineno, node, node.value))
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            for name in _bound_names(node.target):
                out.append((name, True, node.lineno, node.target, node.iter))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    for name in _bound_names(item.optional_vars):
                        out.append((name, True, node.lineno, item.optional_vars, item.context_expr))
        elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
            out.append((node.target.id, True, node.lineno, node, node.value))
    return out


def _feeding_defs(defs: Sequence[tuple[str, bool, int, ast.AST, ast.AST]], name: str, line: int):
    """The assignments that feed `name` as read at `line` (module docstring)."""
    before = [d for d in defs if d[0] == name and d[2] < line]
    plain = [d for d in before if d[1]]
    floor = max((d[2] for d in plain), default=0)
    return [d for d in before if d[2] >= floor and (d[1] is False or d[2] == floor)]


def metric_feeding_lines(
    source: str, metric_lines: Iterable[int], max_depth: int = MAX_DEPTH
) -> frozenset[int]:
    """Lines (1-based) of the assignments that compute what the metric print line(s) read.
    A source that does not parse -> empty (nothing can be traced)."""
    try:
        tree, _ = parse_python(source)
    except SyntaxError:
        return frozenset()
    printed = set(metric_lines)
    out: set[int] = set()
    for pl in sorted(printed):
        hit = _stmt_at(tree, pl)
        if hit is None:
            continue
        stmt, scope = hit
        defs = _defs(scope)
        frontier = [(n, stmt.lineno) for n in _loads(stmt)]
        seen: set[tuple[str, int]] = set()
        for _depth in range(max_depth):
            nxt: list[tuple[str, int]] = []
            for name, line in frontier:
                if (name, line) in seen:
                    continue
                seen.add((name, line))
                for d_name, plain, d_line, span, value in _feeding_defs(defs, name, line):
                    out.update(_span(span))
                    reads = _loads(value) | ({d_name} if not plain else set())
                    nxt.extend((n, d_line) for n in reads)
            frontier = nxt
    return frozenset(out - printed)


# --- a patch against the metric-feeding lines -----------------------------------------------


def _sources(tree: ast.Module, lines: Set[int], feeding_names: Set[str]) -> set[str]:
    """Functions called by name and metric-feeding names read by the statements in lines."""
    out: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt) or isinstance(node, (*_SCOPES, ast.ClassDef)):
            continue
        if isinstance(node, (ast.If, ast.For, ast.While, ast.With, ast.Try)):
            continue  # compound: its body statements are visited on their own
        if not lines.intersection(_span(node)):
            continue
        for n in ast.walk(node):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                out.add(f"{n.func.id}()")
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in feeding_names:
                out.add(n.id)
    return out


def _new_ranges(edits: Sequence[Edit]) -> list[tuple[Edit, range]]:
    """Each edit with the line range its replacement occupies in the patched file."""
    out, shift = [], 0
    for e in sorted(edits, key=lambda e: e.start_line):
        n_new = len(split_lines(e.replacement)) if e.replacement else 0
        start = e.start_line + shift
        out.append((e, range(start, start + n_new)))
        shift += n_new - (e.end_line - e.start_line + 1)
    return out


def metric_touch(
    text: str,
    edits: Sequence[Edit],
    metric_lines: Iterable[int],
    extra_feeding: Set[int] = frozenset(),
) -> dict[str, list[int]]:
    """{} when no edit touches a metric-feeding line; else {"lines": the touched feeding lines,
    "replaces_source": those whose edit drops an original source} (line numbers of `text`,
    the file before the patch). extra_feeding: feeding lines found across modules
    (metric_resolve: e.g. a helper module's accuracy() that has no print line of its own)."""
    feeding = metric_feeding_lines(text, metric_lines) | frozenset(extra_feeding)
    if not feeding:
        return {}
    try:
        before, _ = parse_python(text)
        after, _ = parse_python(apply_line_edits(text, edits))
    except SyntaxError:
        return {}
    names = {d[0] for d in _defs(before) if feeding.intersection(_span(d[3]))}
    for node in ast.walk(before):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names |= {d[0] for d in _defs(node) if feeding.intersection(_span(d[3]))}
    touched: set[int] = set()
    replaced: set[int] = set()
    for e, new in _new_ranges(edits):
        hit = feeding.intersection(range(e.start_line, e.end_line + 1))
        if not hit:
            continue
        touched |= hit
        old_src = _sources(before, hit, names)
        new_src = _sources(after, set(new), names)
        if old_src - new_src:
            replaced |= hit
    if not touched:
        return {}
    return {"lines": sorted(touched), "replaces_source": sorted(replaced)}


def metric_warnings(touch: Mapping[str, Any] | None) -> list[str]:
    """Queue warning lines for a stored metric_lines_touched value ([] when absent)."""
    if not touch or not touch.get("lines"):
        return []
    out = [TOUCH_WARNING + ", ".join(f"L{n}" for n in touch["lines"])]
    if touch.get("replaces_source"):
        out.append(SOURCE_WARNING + ", ".join(f"L{n}" for n in touch["replaces_source"]))
    return out
