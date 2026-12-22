"""Unmapped paper setup fields (pure): the stated paper values no flag sets, as INFO for the
ledger and the eval report (never affects status or fidelity).

  fields    the newest stored mapping's unmapped_setup (claim_mapping, else baseline_mapping)
            whose paper_setup value is stated (an UNKNOWN field is an Unknown, listed there)
  repo side a setup_check of the mapping for the field: its repo citation and verdict; else
            the repo default found by parsing the repo's Python (AST only, nothing runs): a
            function parameter named like the field (the full name, or without a short prefix:
            re_sl -> sl) with a literal default; one equal to the paper value wins, then the
            first in file order. Owner: the class of an __init__, else the function.
e.g. "re_sl=0.02: no flag; repo RandomErasing default 0.02 at utils/transforms.py:22".
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from reproducer.domain.evidence import Evidence
from reproducer.domain.pyparse import parse_python

MAX_FILES = 400


@dataclass(frozen=True)
class RepoDefault:
    owner: str
    value: str
    path: str
    line: int

    @property
    def text(self) -> str:
        return f"repo {self.owner} default {self.value} at {self.path}:{self.line}"


@dataclass(frozen=True)
class UnmappedField:
    name: str
    value: str
    reason: str
    repo: str  # what the repo side shows ("-" if nothing found)

    @property
    def text(self) -> str:
        return f"{self.name}={self.value}: {self.reason}; {self.repo}"


def _candidates(name: str) -> list[str]:
    n = name.lower()
    parts = n.split("_")
    out = [n]
    if len(parts) > 1 and len(parts[0]) <= 3:
        out.append("_".join(parts[1:]))
    return out


def _same(a: object, b: str) -> bool:
    try:
        return float(str(a)) == float(b)
    except ValueError:
        return str(a).strip().lower() == b.strip().lower()


def repo_default(
    name: str, value: str, read: Callable[[str], str | None], files: Sequence[str]
) -> RepoDefault | None:
    want = _candidates(name)
    first: RepoDefault | None = None
    for path in list(files)[:MAX_FILES]:
        if not path.endswith(".py"):
            continue
        text = read(path)
        if not text:
            continue
        try:
            tree, _ = parse_python(text, path)
        except (SyntaxError, ValueError, RecursionError):
            continue
        owners: dict[ast.AST, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    owners[sub] = node.name
        funcs = sorted((n for n in ast.walk(tree)
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
                       key=lambda n: (n.lineno, n.col_offset))  # file order  # fmt: skip
        for node in funcs:
            a = node.args
            pos = list(a.posonlyargs) + list(a.args)
            pairs = list(zip(pos[len(pos) - len(a.defaults) :], a.defaults, strict=True))
            pairs += [(k, d) for k, d in zip(a.kwonlyargs, a.kw_defaults, strict=True) if d]
            for arg, default in pairs:
                if arg.arg.lower() not in want:
                    continue
                try:
                    lit = ast.literal_eval(default)
                except (ValueError, SyntaxError, TypeError):
                    continue
                owner = owners.get(node, node.name) if node.name == "__init__" else node.name
                hit = RepoDefault(owner, repr(lit) if isinstance(lit, str) else str(lit), path,
                                  node.lineno)  # fmt: skip
                if _same(lit, value):
                    return hit
                first = first or hit
    return first


def _newest_mapping(evidence: Mapping[str, Evidence]) -> Mapping[str, object] | None:
    for kind in ("claim_mapping", "baseline_mapping"):
        hits = [ev for ev in evidence.values() if ev.kind == kind
                and isinstance(ev.content.get("mapping"), Mapping)]  # fmt: skip
        if hits:
            return hits[-1].content["mapping"]  # type: ignore[return-value]
    return None


def unmapped_fields(
    evidence: Mapping[str, Evidence],
    read: Callable[[str], str | None] | None = None,
    files: Sequence[str] = (),
) -> list[UnmappedField]:
    mapping = _newest_mapping(evidence)
    if mapping is None:
        return []
    values: dict[str, str] = {}
    for ev in evidence.values():
        if ev.kind == "paper_setup" and ev.content.get("value") is not None:
            values[str(ev.content.get("name"))] = str(ev.content["value"])
    checks = {str(c.get("setup_name")): c for c in mapping.get("setup_checks") or ()  # type: ignore[union-attr]
              if isinstance(c, Mapping)}  # fmt: skip
    out: list[UnmappedField] = []
    for u in mapping.get("unmapped_setup") or ():  # type: ignore[union-attr]
        if not isinstance(u, Mapping):
            continue
        name = str(u.get("setup_name"))
        if name not in values:
            continue
        value, reason = values[name], str(u.get("reason") or "-")
        chk = checks.get(name)
        if chk is not None:
            cit = chk.get("repo_citation") or {}
            verdict = "consistent" if chk.get("consistent") else "INCONSISTENT"
            repo = f'setup check {verdict}: repo "{cit.get("quote", "")}"'
        else:
            hit = repo_default(name, value, read, files) if read is not None else None
            repo = hit.text if hit is not None else "no repo default found"
        out.append(UnmappedField(name, value, reason, repo))
    return out
