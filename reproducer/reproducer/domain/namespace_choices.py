"""Code-derived choices of a flag used as a key into a repo module's namespace (pure: ast only).

`net = models.__dict__[args.model]()`, `getattr(models, args.model)`, `vars(models)[args.model]`
in the entrypoint, with `import models` a repo module (models.py or models/__init__.py): the
values the flag can take are the names that module defines or re-exports, found by code:
  - its own top-level `def` / `class` names (not starting with '_');
  - names it re-exports from repo modules: `from .resnet import *` (that module's names, or
    its literal `__all__`), `from .densenet3 import DenseNet190` (that one name, if defined);
  - a literal `__all__` of the module itself limits the result to those names.
Each name carries its definition (path, line, the stripped `def` / `class` line): the citation.
Third-party names a star import would also bring along (torch, nn, ...) are not repo
definitions and are not choices. Bounded: re-exports followed MAX_DEPTH levels.
"""

from __future__ import annotations

import ast
import posixpath
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from reproducer.domain.metric_resolve import _module_files
from reproducer.domain.pyparse import parse_python

MAX_DEPTH = 3


@dataclass(frozen=True)
class Definition:
    name: str
    path: str
    line: int
    quote: str  # the stripped `def` / `class` line


@dataclass(frozen=True)
class NamespaceUse:
    dest: str  # argparse dest used as the key
    module: str  # the repo module file whose namespace is indexed
    line: int  # where the entrypoint indexes it
    quote: str  # that stripped source line
    names: tuple[Definition, ...]  # the code-derived choices, sorted by name


def _parse(read: Callable[[str], str | None], path: str) -> tuple[ast.Module, str] | None:
    text = read(path)
    if text is None:
        return None
    try:
        return parse_python(text, filename=path)[0], text
    except (SyntaxError, ValueError):
        return None


def _literal_all(tree: ast.Module) -> list[str] | None:
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
            and isinstance(node.value, (ast.List, ast.Tuple))
            and all(
                isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.value.elts
            )
        ):
            return [str(e.value) for e in node.value.elts]  # type: ignore[attr-defined]
    return None


def module_names(
    read: Callable[[str], str | None],
    repo_files: frozenset[str],
    path: str,
    depth: int = MAX_DEPTH,
    _seen: frozenset[str] = frozenset(),
) -> dict[str, Definition]:
    """name -> definition of every repo-defined name module `path` exports (module docstring)."""
    parsed = None if path in _seen else _parse(read, path)
    if parsed is None:
        return {}
    tree, text = parsed
    lines = text.splitlines()
    here = posixpath.dirname(path)
    seen = _seen | {path}
    out: dict[str, Definition] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.name.startswith("_"):
                quote = lines[node.lineno - 1].strip() if node.lineno <= len(lines) else ""
                out[node.name] = Definition(node.name, path, node.lineno, quote)
        elif isinstance(node, ast.ImportFrom) and depth > 0:
            files = _module_files(node.module or "", node.level, here, repo_files)
            if not files:
                continue  # not a repo module: its names are no repo definitions
            sub = module_names(read, repo_files, files[0], depth - 1, seen)
            for alias in node.names:
                if alias.name == "*":  # in body order: a later binding wins, as in Python
                    out.update(sub)
                elif alias.name in sub:
                    out[alias.asname or alias.name] = sub[alias.name]
    wanted = _literal_all(tree)
    if wanted is not None:
        out = {n: d for n, d in out.items() if n in wanted}
    return out


def _key_dest(node: ast.AST, module_alias: str) -> str | None:
    """dest of `<alias>.__dict__[x.dest]`, `vars(<alias>)[x.dest]`, `getattr(<alias>, x.dest)`."""
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Attribute):
        base = node.value
        dict_of = (
            isinstance(base, ast.Attribute)
            and base.attr == "__dict__"
            and isinstance(base.value, ast.Name)
            and base.value.id == module_alias
        )
        vars_of = (
            isinstance(base, ast.Call)
            and isinstance(base.func, ast.Name)
            and base.func.id == "vars"
            and len(base.args) == 1
            and isinstance(base.args[0], ast.Name)
            and base.args[0].id == module_alias
        )
        if dict_of or vars_of:
            return node.slice.attr
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) >= 2
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == module_alias
        and isinstance(node.args[1], ast.Attribute)
    ):
        return node.args[1].attr
    return None


def namespace_uses(
    read: Callable[[str], str | None],
    repo_files: Sequence[str] | frozenset[str],
    entrypoint: str,
    dests: Sequence[str] | None = None,
) -> list[NamespaceUse]:
    """Every (dest, repo module) the entrypoint indexes by a flag value (first use cited), with
    the module's names; only `dests` when given. Sorted by dest."""
    files = frozenset(repo_files)
    parsed = _parse(read, entrypoint)
    if parsed is None:
        return []
    tree, text = parsed
    lines = text.splitlines()
    here = posixpath.dirname(entrypoint)
    modules: dict[str, str] = {}  # alias -> module file
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                found = _module_files(alias.name, 0, here, files)
                if found and "." not in alias.name:
                    modules[alias.asname or alias.name] = found[0]
    out: dict[str, NamespaceUse] = {}
    for node in ast.walk(tree):
        for alias, module in modules.items():
            dest = _key_dest(node, alias)
            if dest is None or dest in out or (dests is not None and dest not in dests):
                continue
            line = node.lineno  # type: ignore[attr-defined]
            names = module_names(read, files, module)
            out[dest] = NamespaceUse(
                dest=dest, module=module, line=line,
                quote=lines[line - 1].strip() if line <= len(lines) else "",
                names=tuple(sorted(names.values(), key=lambda d: d.name)),
            )  # fmt: skip
    return [out[d] for d in sorted(out)]
