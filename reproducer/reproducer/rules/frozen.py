"""Frozen eval manifest: code enforcement of "never modify metric / eval code" (rulebook).

Pure: ast + hashlib over text the caller passes in (`read(path) -> text | None`,
`sha(path) -> hex | None`); no file, network or subprocess IO. Built once after subtask C
(graph/nodes/frozen.py stores it as frozen_manifest evidence) and checked before any patch is
applied and before every evaluation run.

Seeds: the metric print lines C cites, and (once plans exist) every line the evaluator reads
for a claim (claim_seed_lines: the '#metric_lines' candidates whose parse is exactly the
plan's metric pattern; a two-line metric seeds its value line). A claim seed records which
placeholder(s) the claim reads (SeedRead): only the statement itself and the backward slice
of THOSE values are frozen (read slice, below); a value printed on the same line that no
claim reads (test_loss next to the accuracy) is not followed unless it feeds a read value.
When the read placeholder cannot be mapped to one of the statement's formatted expressions
with confidence (placeholder count != formatted values, an index out of range) the seed is
treated as an ordinary seed (every printed value) and the reason is returned (fallbacks).
Any seed of the two-line form (a label-only print and the bare value print on the next line)
seeds its value line, with or without a plan pattern (seed_value_lines: scanner lines cited as
is, e.g. by the rules-only baseline's subtask C).
Subtask C's cited lines stay ordinary seeds, so the claim manifest freezes at least what
the base froze (manifest_covers also checks every base region line range). A line that only logs
training values (logs_only_training: train_loss / train_acc, nothing test / val / eval) is
never a seed. A seed whose backward slice reaches training code is not located: the file is
frozen whole (unlocated_region) and the caller opens an Unknown scoped to that file's claims.

Classification (inputs: subtask C's train_scripts / eval_scripts / metric_outputs, plus the
plans' entrypoints as train scripts and their claim seeds as metric outputs):
  frozen (whole file, SHA-256 of its bytes)
    eval_script     an eval script that is not a train script
    metric_module   a metric output file that is not a train script; a repo module holding a
                    line that computes the printed metric (metric_resolve: one import hop
                    from the script, e.g. utils/eval.py with accuracy())
    eval_import     a local module only the frozen files import (transitively), not reached
                    from any train script
    unlocated_region  a train script printing the metric whose eval region code could not
                    locate with confidence: frozen whole (an Unknown eval_region is opened)
  shared (SHA-256 recorded, not enforced): a local module reached both from the frozen files
    and from a train script, or a local module a region reads (e.g. a transforms module used
    for the test transform and the train transform)
  regions: a train script that also prints the metric (no separate eval script): only its
    eval REGION is frozen, hashed as the sorted ast.dump of its nodes (line shifts, comments
    and whitespace do not change it):
      - the metric print statement(s) C cites (located again by their text);
      - every function holding a line that computes the printed value (metric_resolve), the
        in-file functions those call; the print's own function too when it does not train;
      - in a scope that trains (calls .backward / .step / .zero_grad, directly or through an
        in-file function), only the statements computing the value, the headers of loops
        binding names they read, and the tests of the ifs around them; a loop over test data
        is frozen whole;
      - the module-level initial value of a global the region reads and declares `global`
        (best_acc = 0 before best_acc = max(test_acc, best_acc));
      - the test data: test / val / eval named names (and the arguments of metric helper calls
        such as batch_stats(output, target)) read by the region, back through every
        assignment / mutating call of them in that scope or the module, transitively (argparse
        results are not followed).
    Read slice (a scope whose seeds are all claim seeds with a mapped read): the scope is NOT
    frozen whole (even when it does not train) and its test-data loop not either; instead:
      - the seed statement, the statements computing the read values (metric_resolve) and,
        flow-insensitively, every statement of the scope binding or mutating (x[...] = ...,
        x.attr = ..., x.method(...)) a name the read expressions read, transitively;
      - the headers of the loops / withs around them and of the loops binding names they
        read, the tests of the ifs / whiles around them, and every break / continue /
        return / raise inside a loop around them (it decides which samples are counted);
      - the rest as above (in-file functions computing a read value frozen whole, globals,
        test data). The region is located again from its seeds at every check, so a new
        statement binding a read name changes its hash.
    Not located with confidence (an unresolved call on the metric's path, a function on it
    that also trains, an unparsable file, a cited line not found): None + the reason.

Patch rule (check_patch_paths / check_file_patch): evaluation code is never changed
without a human:
  frozen file -> needs a human, any source (frozen_eval_file: "touches evaluation code")
  region      -> needs a human (frozen_eval_region) when an edited line falls in the region or
                 its hash changes; REJECTED when the region cannot be located before / after
                 the patch (region_unverifiable), or already differs from the expected state
                 (region_already_changed): nothing to verify
  shared file -> allowed with a paper | repo source (the run is marked, the ledger caps the
                 claim at inferred); any other source needs a human (shared_file_unsourced)
  The caller rejects with the same reason when no human can answer (unattended run).
Integrity (expected_manifest + integrity_mismatches): the expected state is the manifest moved
forward by the human-approved eval diffs only: each frozen file / region file they touch is
the reference text (the clone) with ONLY those diffs applied, in stack order (apply_unified_
diff), re-hashed (bytes SHA-256 / region ast hash). The working copy (clone + the whole patch
stack) must match it exactly; any other change to eval code is a mismatch.
"""

from __future__ import annotations

import ast
import hashlib
import posixpath
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict

from reproducer.domain.evidence import canonical_json
from reproducer.domain.metric_deps import _defs, _stmt_at, _walk_scope
from reproducer.domain.metric_resolve import (
    _module_files,
    format_arg_exprs,
    resolve_metric_value,
)
from reproducer.domain.patching import (
    DiffError,
    apply_unified_diff,
    diff_sha256,
    diff_touched_lines,
)
from reproducer.domain.pyparse import parse_python
from reproducer.domain.run_plan import (
    TWO_LINE_SEP,
    metric_candidates,
    parse_metric_line,
    two_line_parts,
)

Read = Callable[[str], str | None]
Sha = Callable[[str], str | None]

FrozenRole = Literal["eval_script", "metric_module", "eval_import", "unlocated_region", "shared"]
RejectReason = Literal[
    "frozen_eval_file",
    "frozen_eval_region",
    "shared_file_unsourced",
    "region_unverifiable",  # the eval region cannot be located before / after the patch
    "region_already_changed",  # it already differs from the expected state before the patch
]
PatchSource = Literal["paper", "repo", "llm", "rule", "human", "execution"]
SOURCED: frozenset[str] = frozenset({"paper", "repo"})
SHARED_ROLE_TEXT = "used by train and eval"

_TESTISH = re.compile(r"test|val|eval", re.IGNORECASE)
_TRAIN_CALLS = frozenset({"backward", "step", "zero_grad"})
_ARGPARSE_CALLS = frozenset({"parse_args", "parse_known_args", "ArgumentParser"})
_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
MAX_DATA_STEPS = 200


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ManifestFile(_Frozen):
    path: str
    sha256: str
    role: FrozenRole


class SeedRead(_Frozen):
    """The placeholder(s) of a claim seed line the claims read (claim_seed_reads)."""

    text: str  # the stripped seed line
    holes: int  # placeholders the metric line parser found on it
    indices: tuple[int, ...]  # 0-based placeholder indices some claim reads


class EvalRegion(_Frozen):
    path: str
    seed_lines: tuple[str, ...]  # stripped texts of the metric print lines (located by text)
    seed_reads: tuple[SeedRead, ...] = ()  # claim seeds frozen by their read slice only

    def reads(self) -> dict[str, SeedRead]:
        return {r.text: r for r in self.seed_reads}

    functions: tuple[str, ...]  # qualified names frozen whole
    ranges: tuple[tuple[int, int], ...]  # 1-based inclusive line ranges at manifest time
    ast_sha256: str


class FrozenManifest(_Frozen):
    frozen: tuple[ManifestFile, ...] = ()
    shared: tuple[ManifestFile, ...] = ()
    regions: tuple[EvalRegion, ...] = ()

    def frozen_paths(self) -> frozenset[str]:
        return frozenset(f.path for f in self.frozen)

    def shared_paths(self) -> frozenset[str]:
        return frozenset(f.path for f in self.shared)

    def region(self, path: str) -> EvalRegion | None:
        return next((r for r in self.regions if r.path == path), None)

    def unlocated(self) -> tuple[str, ...]:
        return tuple(f.path for f in self.frozen if f.role == "unlocated_region")


# --- ast helpers -----------------------------------------------------------------------------


def _loads(node: ast.AST) -> set[str]:
    """Names read by node, minus names bound by comprehensions inside it."""
    bound = {
        n.id
        for c in ast.walk(node)
        if isinstance(c, ast.comprehension)
        for n in ast.walk(c.target)
        if isinstance(n, ast.Name)
    }
    return {
        n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    } - bound


def _called_names(node: ast.AST) -> set[str]:
    calls = (n for n in ast.walk(node) if isinstance(n, ast.Call))
    return {c.func.id for c in calls if isinstance(c.func, ast.Name)}


def _qualnames(tree: ast.Module) -> dict[int, str]:
    out: dict[int, str] = {}

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (*_FUNCS, ast.ClassDef)):
                q = f"{prefix}{child.name}"
                if isinstance(child, _FUNCS):
                    out[id(child)] = q
                visit(child, q + ".")
            else:
                visit(child, prefix)

    visit(tree, "")
    return out


def _parents(tree: ast.AST) -> dict[int, ast.AST]:
    return {id(c): p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}


def _trains(fn: ast.AST, top: Mapping[str, ast.AST], seen: set[str] | None = None) -> bool:
    """Calls .backward() / .step() / .zero_grad(), directly or via an in-file function."""
    seen = set() if seen is None else seen
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if n.func.attr in _TRAIN_CALLS:
                return True
    for name in _called_names(fn):
        if name in top and name not in seen:
            seen.add(name)
            if _trains(top[name], top, seen):
                return True
    return False


def _is_argparse(value: ast.AST | None) -> bool:
    if not isinstance(value, ast.Call):
        return False
    f = value.func
    name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
    return name in _ARGPARSE_CALLS


def _n_values(stmt: ast.stmt) -> int:
    """How many values the print statement formats (as metric_resolve reads them)."""
    args = format_arg_exprs(stmt)
    if args is None and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        call = stmt.value
        if len(call.args) == 1 and not call.keywords:
            if not isinstance(call.args[0], (ast.Constant, ast.JoinedStr)):
                return 1
    return len(args or ())


def _base_name(node: ast.AST) -> str | None:
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def import_table(tree: ast.Module, path: str, repo_files: Collection[str]) -> dict[str, set[str]]:
    """name bound by an import in this file -> the repo files it may come from."""
    files = frozenset(repo_files)
    here = posixpath.dirname(path)
    out: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                name = a.asname or a.name.split(".")[0]
                target = a.name if a.asname else a.name.split(".")[0]
                out.setdefault(name, set()).update(_module_files(target, 0, here, files))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            base = _module_files(mod, node.level, here, files)
            for a in node.names:
                if a.name == "*":
                    continue
                sub = _module_files(f"{mod}.{a.name}" if mod else a.name, node.level, here, files)
                out.setdefault(a.asname or a.name, set()).update(sub or base)
    return {k: v for k, v in out.items() if v}


def local_imports(path: str, text: str, repo_files: Collection[str]) -> frozenset[str]:
    """Repo files this file imports (any scope; `from pkg import *` included)."""
    try:
        tree, _ = parse_python(text, filename=path)
    except (SyntaxError, ValueError):
        return frozenset()
    files = frozenset(repo_files)
    here = posixpath.dirname(path)
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                out.update(_module_files(a.name, 0, here, files))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            out.update(_module_files(mod, node.level, here, files))
            for a in node.names:
                if a.name != "*":
                    out.update(_module_files(f"{mod}.{a.name}" if mod else a.name, node.level,
                                             here, files))  # fmt: skip
    return frozenset(out - {path})


def import_closure(roots: Iterable[str], read: Read, repo_files: Collection[str]) -> set[str]:
    seen: set[str] = set()
    work = list(roots)
    while work:
        p = work.pop()
        if p in seen:
            continue
        seen.add(p)
        text = read(p)
        if text is not None:
            work.extend(local_imports(p, text, repo_files) - seen)
    return seen


# --- eval region -----------------------------------------------------------------------------


@dataclass(frozen=True)
class LocatedRegion:
    functions: tuple[str, ...]
    ranges: tuple[tuple[int, int], ...]
    ast_sha256: str
    helpers: frozenset[str]  # other repo files holding metric-computing lines
    modules: frozenset[str]  # local modules whose imported names the region reads


@dataclass
class _Builder:
    tree: ast.Module
    parents: dict[int, ast.AST]
    elems: dict[str, tuple[int, int]] = field(default_factory=dict)  # dump key -> range
    fn_names: set[str] = field(default_factory=set)
    loads: set[str] = field(default_factory=set)
    stores: set[str] = field(default_factory=set)  # names the region statements assign

    def add(
        self, key: str, node: ast.AST, start: int, end: int, loads: set[str] | None = None
    ) -> None:
        """loads: the names the element counts as reading (default: all it reads)."""
        if key not in self.elems:
            self.elems[key] = (start, end)
            self.loads |= _loads(node) if loads is None else loads
            if not key.startswith("fn:"):
                self.stores |= {
                    n.id
                    for n in ast.walk(node)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                }

    def stmt(self, s: ast.stmt, loads: set[str] | None = None) -> None:
        self.add("stmt:" + ast.dump(s), s, s.lineno, s.end_lineno or s.lineno, loads)

    def header(self, s: ast.stmt) -> None:
        """A compound statement's header only (loop target + iter, if / while test)."""
        if isinstance(s, (ast.For, ast.AsyncFor)):
            key = "for:" + ast.dump(s.target) + "|" + ast.dump(s.iter)
            self.add(key, s.iter, s.lineno, s.iter.end_lineno or s.lineno)
        elif isinstance(s, (ast.If, ast.While)):
            self.add("test:" + ast.dump(s.test), s.test, s.lineno, s.test.end_lineno or s.lineno)
        elif isinstance(s, (ast.With, ast.AsyncWith)):
            items = "|".join(ast.dump(i) for i in s.items)
            end = max((i.context_expr.end_lineno or s.lineno) for i in s.items)
            self.add("with:" + items, s, s.lineno, end)

    def guards(self, s: ast.AST, scope: ast.AST) -> None:
        """Tests of the ifs / whiles around s inside scope."""
        p = self.parents.get(id(s))
        while p is not None and p is not scope:
            if isinstance(p, (ast.If, ast.While)):
                self.header(p)
            p = self.parents.get(id(p))

    def function(self, fn: ast.AST, qualname: str) -> None:
        start = min([fn.lineno, *(d.lineno for d in fn.decorator_list)])  # type: ignore[attr-defined]
        self.add("fn:" + qualname + ":" + ast.dump(fn), fn, start, fn.end_lineno or start)  # type: ignore[attr-defined]
        self.fn_names.add(qualname)


def _merge(ranges: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    out: list[tuple[int, int]] = []
    for s, e in sorted(ranges):
        if out and s <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return tuple(out)


def region_hash(path: str, keys: Iterable[str]) -> str:
    payload = canonical_json({"path": path, "nodes": sorted(set(keys))})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _joined_calls(tree: ast.Module, text: str) -> dict[str, int]:
    """A call written over several lines, as the metric-line scanner cites it (its source
    segment, lines stripped and joined by one space) -> its first line."""
    out: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and (node.end_lineno or node.lineno) > node.lineno:
            seg = ast.get_source_segment(text, node)
            if seg:
                out.setdefault(" ".join(x.strip() for x in seg.splitlines()), node.lineno)
    return out


def _printed_exprs(stmt: ast.stmt) -> list[ast.expr]:
    """The values the print statement formats, in placeholder order (as _n_values counts)."""
    args = format_arg_exprs(stmt)
    if args is None and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        call = stmt.value
        if len(call.args) == 1 and not call.keywords:
            if not isinstance(call.args[0], (ast.Constant, ast.JoinedStr)):
                return [call.args[0]]
    return list(args or ())


def _binds(s: ast.stmt) -> set[str]:
    """Names the statement binds or mutates: assignment / loop / with targets (the base name
    of x[...] / x.attr targets) and the base of a bare x.method(...) call."""
    targets: list[ast.AST] = []
    if isinstance(s, ast.Assign):
        targets = list(s.targets)
    elif isinstance(s, (ast.AugAssign, ast.AnnAssign)):
        targets = [s.target]
    elif isinstance(s, (ast.For, ast.AsyncFor)):
        targets = [s.target]
    elif isinstance(s, (ast.With, ast.AsyncWith)):
        targets = [i.optional_vars for i in s.items if i.optional_vars is not None]
    elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
        base = _base_name(s.value.func)
        return {base} if base and isinstance(s.value.func, ast.Attribute) else set()
    out: set[str] = set()
    for t in targets:
        for n in ast.walk(t):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                out.add(n.id)
            elif isinstance(n, (ast.Subscript, ast.Attribute)) and isinstance(n.ctx, ast.Store):
                base = _base_name(n)
                if base:
                    out.add(base)
    return out


_COMPOUND = (ast.For, ast.AsyncFor, ast.If, ast.While, ast.With, ast.AsyncWith, ast.Try)
_LOOPS = (ast.For, ast.AsyncFor, ast.While)
_EXITS = (ast.Break, ast.Continue, ast.Return, ast.Raise)


def _unmapped(stmt: ast.stmt, sr: SeedRead) -> str | None:
    """Why the claim's read placeholder(s) cannot be mapped to the statement's formatted
    expressions with confidence (None: they can)."""
    count = _n_values(stmt)
    if sr.holes != count:
        return f"{sr.holes} placeholder(s) but {count} formatted value(s)"
    if not sr.indices or not all(0 <= i < count for i in sr.indices):
        return f"read placeholder(s) {list(sr.indices)} not among the {count} value(s)"
    return None


def read_fallbacks(text: str, reads: Mapping[str, SeedRead]) -> tuple[str, ...]:
    """The claim seeds of `reads` whose read cannot be mapped in `text`, and why (the same
    test locate_region applies; for logging, also when the region is not located)."""
    try:
        tree, _ = parse_python(text)
    except (SyntaxError, ValueError):
        return ()
    joined = _joined_calls(tree, text)
    out: list[str] = []
    for n, ln in [*enumerate(text.splitlines(), start=1), *((v, k) for k, v in joined.items())]:
        sr = reads.get(ln.strip())
        hit = _stmt_at(tree, n) if sr is not None else None
        why = _unmapped(hit[0], sr) if hit is not None and sr is not None else None
        if why is not None:
            out.append(f"line {n}: {why}: the whole statement's slice is frozen")
    return tuple(dict.fromkeys(out))


def _call_targets(s: ast.stmt) -> set[str]:
    """The names a call in the statement (a compound statement: in its header) takes as an
    argument (its base: f(x.data) -> x) or as the object of a method call (x.add_(1))."""
    if isinstance(s, (ast.For, ast.AsyncFor)):
        parts: list[ast.AST] = [s.iter]
    elif isinstance(s, (ast.If, ast.While)):
        parts = [s.test]
    elif isinstance(s, (ast.With, ast.AsyncWith)):
        parts = [i.context_expr for i in s.items]
    elif isinstance(s, _COMPOUND):
        return set()
    else:
        parts = [s]
    out: set[str] = set()
    for part in parts:
        for call in (n for n in ast.walk(part) if isinstance(n, ast.Call)):
            for a in (*call.args, *(k.value for k in call.keywords)):
                base = _base_name(a.value if isinstance(a, ast.Starred) else a)
                if base and not isinstance(a, ast.Call):
                    out.add(base)
            if isinstance(call.func, ast.Attribute):
                base = _base_name(call.func.value)
                if base:
                    out.add(base)
    return out


def _read_slice(
    b: _Builder,
    scope: ast.AST,
    exprs: Sequence[ast.expr],
    top: Mapping[str, ast.AST],
    seeds: Collection[int] = (),
) -> None:
    """Freeze the backward slice, inside `scope`, of the names `exprs` read (module
    docstring: read slice). Training state is not followed: a name a training statement of
    the scope reads (train(loader, model, optimizer), loss.backward()) or an argparse
    result; their bindings are training configuration, not eval code. Side effects: a
    statement (or a compound statement's header) with a call that takes a read name, or an
    alias of one (y = correct), as an argument or as the object of a method call
    (bump(correct), g(y), correct.add_(1)) is in the slice too. Only names the file binds
    count (not imported modules: torch.max(...) is not a call on a read value). seeds: ids
    of the seed statements, frozen already (their unread values are not followed)."""
    stmts = [s for s in _walk_scope(scope) if isinstance(s, ast.stmt)]
    bound: set[str] = set()  # names the scope or the module binds (no imports)
    for s in [*stmts, *b.tree.body]:
        bound |= _binds(s)
    if isinstance(scope, _FUNCS):
        bound |= {a.arg for a in ast.walk(scope.args) if isinstance(a, ast.arg)}
    aliases: set[str] = set()
    stop: set[str] = set()
    for s in stmts:
        if isinstance(s, _COMPOUND):
            continue
        if _trains(s, top):
            stop |= _loads(s)
        if isinstance(s, ast.Assign) and _is_argparse(s.value):
            stop |= _binds(s)
    names: set[str] = set()
    for e in exprs:
        names |= _loads(e) - stop
    taken: set[int] = set(seeds)  # (their loops' headers and exits are frozen below)
    grew = True
    while grew:
        grew = False
        for s in stmts:
            if id(s) in taken:
                continue
            if (isinstance(s, ast.Assign) and isinstance(s.value, ast.Name)
                    and s.value.id in names | aliases
                    and all(isinstance(t, ast.Name) for t in s.targets)):  # fmt: skip
                new = {t.id for t in s.targets} - aliases - names  # type: ignore[attr-defined]
                if new:
                    aliases |= new
                    grew = True
            called = _call_targets(s) & (names | aliases) & bound - stop
            if not (_binds(s) & names) and not called:
                continue
            names |= called  # an alias passed to a call: its binding joins the slice
            taken.add(id(s))
            grew = True
            if isinstance(s, (ast.For, ast.AsyncFor)):
                b.header(s)
                names |= _loads(s.iter) - stop
            elif isinstance(s, (ast.With, ast.AsyncWith)):
                b.header(s)
                names |= {x for i in s.items for x in _loads(i.context_expr)} - stop
            elif isinstance(s, (ast.If, ast.While)):  # a call in its test
                b.header(s)
                names |= _loads(s.test) - stop
            elif not isinstance(s, _COMPOUND):
                b.stmt(s)
                names |= _loads(s) - stop
            b.guards(s, scope)
    sliced = [s for s in stmts if id(s) in taken]
    loops: dict[int, ast.AST] = {}
    for s in sliced:  # the loops around the slice: their headers and every exit in them
        par = b.parents.get(id(s))
        while par is not None and par is not scope:
            if isinstance(par, _LOOPS):
                loops[id(par)] = par
            par = b.parents.get(id(par))
    for loop in loops.values():
        b.header(loop)
        b.guards(loop, scope)
        for x in _walk_scope(loop):
            if isinstance(x, _EXITS):
                b.stmt(x)
                b.guards(x, scope)


def locate_region(
    path: str,
    text: str,
    seed_texts: Sequence[str],
    read: Read,
    repo_files: Collection[str],
    reads: Mapping[str, SeedRead] | None = None,
) -> LocatedRegion | str:
    """The eval region of a train script that prints the metric (module docstring), or the
    reason it cannot be located with confidence. read: other repo files (helper modules).
    reads: seed text -> the placeholders the claims read (a claim seed: its read slice)."""
    try:
        tree, _ = parse_python(text, filename=path)
    except (SyntaxError, ValueError) as e:
        return f"unparsable: {e}"
    seeds = [s.strip() for s in seed_texts if s.strip()]
    if not seeds:
        return "no metric line cited"
    lines = text.splitlines()
    seed_at = {i: ln.strip() for i, ln in enumerate(lines, start=1) if ln.strip() in seeds}
    missing = sorted(set(seeds) - set(seed_at.values()))
    joined = _joined_calls(tree, text) if missing else {}
    seed_at.update({joined[m]: m for m in missing if m in joined})
    seed_nos = sorted(seed_at)
    missing = [m for m in missing if m not in joined]
    if missing:
        return f"metric line not found: {missing[0][:80]!r}"

    def read_here(p: str) -> str | None:
        return text if p == path else read(p)

    files = frozenset(repo_files) | {path}
    feeding: set[int] = set()
    helpers: set[str] = set()
    b = _Builder(tree, _parents(tree))
    print_scopes: list[ast.AST] = []
    precise: dict[int, bool] = {}  # print scope -> all its seeds are claim reads (read slice)
    read_exprs: dict[int, list[ast.expr]] = {}
    seed_ids: set[int] = set()
    for n in seed_nos:
        hit = _stmt_at(tree, n)
        if hit is None:
            return f"no statement at line {n}"
        stmt, scope = hit
        print_scopes.append(scope)
        count = _n_values(stmt)
        if count == 0:
            return f"line {n}: the printed value cannot be read"
        indices: Sequence[int] = range(count)
        sr = (reads or {}).get(seed_at[n])
        why = _unmapped(stmt, sr) if sr is not None else None
        seed_loads: set[str] | None = None  # all it reads
        if sr is not None and why is None:
            indices = sorted(set(sr.indices))
            exprs = _printed_exprs(stmt)
            read_exprs.setdefault(id(scope), []).extend(exprs[i] for i in indices)
            unread: set[str] = set()  # names only the values no claim reads read
            for i, e in enumerate(exprs):
                if i not in indices:
                    unread |= _loads(e)
            seed_loads = (_loads(stmt) - unread) | {x for i in indices
                                                    for x in _loads(exprs[i])}  # fmt: skip
        b.stmt(stmt, seed_loads)  # frozen as written; unread values are not followed
        seed_ids.add(id(stmt))
        b.guards(stmt, scope)
        precise[id(scope)] = precise.get(id(scope), True) and sr is not None and why is None
        for i in indices:
            res = resolve_metric_value(read_here, files, path, n, i)
            if res.unresolved:
                return f"line {n}: unresolved {', '.join(res.unresolved)}"
            feeding |= set(res.lines.get(path, ()))
            helpers |= set(res.lines) - {path}
    if not feeding and not helpers:
        return "the printed value is not computed by repo code that could be traced"

    qn = _qualnames(tree)
    top = {s.name: s for s in tree.body if isinstance(s, _FUNCS)}
    frozen_fns: dict[int, ast.AST] = {}
    for scope in print_scopes:
        if isinstance(scope, _FUNCS) and not _trains(scope, top) and not precise[id(scope)]:
            frozen_fns[id(scope)] = scope
    region_stmts: list[tuple[ast.stmt, ast.AST]] = []
    for n in sorted(feeding):
        hit = _stmt_at(tree, n)
        if hit is None:
            continue
        stmt, scope = hit
        if isinstance(stmt, ast.Assign) and _is_argparse(stmt.value):
            continue  # the parsed arguments are configuration, not eval code
        if scope in print_scopes and id(scope) not in frozen_fns:
            region_stmts.append((stmt, scope))
        elif isinstance(scope, _FUNCS):
            frozen_fns[id(scope)] = scope
    work = list(frozen_fns.values())
    while work:  # in-file functions the frozen ones call
        fn = work.pop()
        for name in _called_names(fn):
            callee = top.get(name)
            if callee is not None and id(callee) not in frozen_fns:
                frozen_fns[id(callee)] = callee
                work.append(callee)
    for fn in frozen_fns.values():
        if _trains(fn, top):
            return f"{qn.get(id(fn), '?')} computes the metric and also trains"
        b.function(fn, qn.get(id(fn), "?"))

    fn_short = {fn.name for fn in frozen_fns.values()}  # type: ignore[attr-defined]
    for scope in print_scopes:  # every call site of a frozen eval function (what it is fed)
        if id(scope) in frozen_fns:
            continue
        for s in _walk_scope(scope):
            if isinstance(s, ast.stmt) and not isinstance(s, (ast.For, ast.AsyncFor, ast.If,
                                                              ast.While, ast.With, ast.AsyncWith,
                                                              ast.Try)):  # fmt: skip
                if _called_names(s) & fn_short:
                    region_stmts.append((s, scope))
    for stmt, scope in region_stmts:
        n_in_header = isinstance(stmt, (ast.For, ast.AsyncFor, ast.If, ast.While, ast.With,
                                        ast.AsyncWith))  # fmt: skip
        if n_in_header:
            b.header(stmt)
        else:
            b.stmt(stmt)
        b.guards(stmt, scope)
    for scope in dict.fromkeys(print_scopes):  # claim seeds: the slice of the read values
        if precise[id(scope)] and id(scope) not in frozen_fns:
            _read_slice(b, scope, read_exprs.get(id(scope), ()), top, seed_ids)

    # the module-level initial value of a global the region reads and a frozen / print scope
    # declares `global` (best_acc = 0, updated by max(test_acc, best_acc)): the reported value
    # starts from it. The statement alone: its value is not followed
    declared = {n for sc in [*print_scopes, *frozen_fns.values()] if isinstance(sc, _FUNCS)
                for g in ast.walk(sc) if isinstance(g, ast.Global) for n in g.names}  # fmt: skip
    for name in sorted(declared & b.loads):
        for d in _defs(tree):
            node = d[3] if isinstance(d[3], ast.stmt) else b.parents.get(id(d[3]))
            if d[0] == name and isinstance(node, ast.stmt) and not _is_argparse(d[4]):
                b.stmt(node)

    # test data: test-named names and metric helper arguments, back through their bindings
    imports = import_table(tree, path, files)
    helper_names = {k for k, v in imports.items() if v & helpers}
    data = {x for x in b.loads - b.stores if _TESTISH.search(x)}  # not the metric values
    for fn in frozen_fns.values():
        local = {d[0] for d in _defs(fn)} | {a.arg for a in ast.walk(fn.args)  # type: ignore[attr-defined]
                                              if isinstance(a, ast.arg)}  # fmt: skip
        data |= {x for x in _loads(fn) - local if _TESTISH.search(x)}
    for stmt, _scope in region_stmts:
        for call in (c for c in ast.walk(stmt) if isinstance(c, ast.Call)):
            if isinstance(call.func, ast.Name) and call.func.id in helper_names:
                for a in (*call.args, *(k.value for k in call.keywords)):
                    data |= _loads(a)
    scopes: list[ast.AST] = list(dict.fromkeys([*print_scopes, tree]))
    seen: set[str] = set()
    steps = 0
    work_names = sorted(data)
    while work_names:
        name = work_names.pop()
        if name in seen:
            continue
        seen.add(name)
        steps += 1
        if steps > MAX_DATA_STEPS:
            return f"test data bindings exceed {MAX_DATA_STEPS} names"
        scope = next((s for s in scopes if any(d[0] == name for d in _defs(s))), None)
        if scope is None:
            continue
        defs = [d for d in _defs(scope) if d[0] == name]
        if any(_is_argparse(d[4]) for s in scopes for d in _defs(s) if d[0] == name):
            continue  # parsed arguments: configuration, not test data
        follow: set[str] = set()
        for _name, _plain, _line, span, value in defs:
            node = span if isinstance(span, ast.stmt) else b.parents.get(id(span))
            if isinstance(node, (ast.For, ast.AsyncFor, ast.With, ast.AsyncWith)):
                b.header(node)
            elif isinstance(node, ast.stmt):
                b.stmt(node)
            if isinstance(node, ast.AST):
                b.guards(node, scope)
            follow |= _loads(value)
        for s in _walk_scope(scope):  # name.x(...) / name.x.y(...) mutating calls
            if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
                if _base_name(s.value.func) == name:
                    b.stmt(s)
                    b.guards(s, scope)
                    follow |= _loads(s.value)
        work_names.extend(sorted(follow - seen))
    for scope in print_scopes:  # a loop over test data in the print scope: frozen whole
        if id(scope) in frozen_fns or precise[id(scope)]:
            continue
        for s in _walk_scope(scope):
            if isinstance(s, (ast.For, ast.AsyncFor)) and _loads(s.iter) & seen:
                if any(_TESTISH.search(x) for x in _loads(s.iter)):
                    b.stmt(s)
                    b.guards(s, scope)

    modules = {f for name in b.loads if name in imports for f in imports[name]}
    return LocatedRegion(
        functions=tuple(sorted(b.fn_names)),
        ranges=_merge(b.elems.values()),
        ast_sha256=region_hash(path, b.elems),
        helpers=frozenset(helpers),
        modules=frozenset(modules - helpers - {path}),
    )


# --- manifest --------------------------------------------------------------------------------


def metric_helpers(
    path: str, text: str, seed_texts: Sequence[str], read: Read, repo_files: Collection[str]
) -> frozenset[str]:
    """Other repo files holding a line that computes a value the cited print line(s) of a
    dedicated eval / metric script print (metric_resolve, one import hop)."""
    try:
        tree, _ = parse_python(text, filename=path)
    except (SyntaxError, ValueError):
        return frozenset()
    seeds = {q.strip() for q in seed_texts if q.strip()}
    files = frozenset(repo_files) | {path}

    def read_here(p: str) -> str | None:
        return text if p == path else read(p)

    out: set[str] = set()
    for n, ln in enumerate(text.splitlines(), start=1):
        hit = _stmt_at(tree, n) if ln.strip() in seeds else None
        if hit is None:
            continue
        for i in range(_n_values(hit[0])):
            out |= set(resolve_metric_value(read_here, files, path, n, i).lines) - {path}
    return frozenset(out)


_TRAINISH = re.compile(r"train", re.IGNORECASE)


def logs_only_training(line: str) -> bool:
    """A metric line whose printed values are all training values: some name / string key
    its call arguments read says train, none says test / val / eval (print(train_loss),
    logger.append([train_loss, train_acc])). Not parsable or nothing named: False."""
    try:
        tree = ast.parse(line.strip())
    except SyntaxError:
        return False
    names: set[str] = set()
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        for a in (*call.args, *(k.value for k in call.keywords)):
            names |= _loads(a)
            names |= {c.value for c in ast.walk(a) if isinstance(c, ast.Constant)
                      and isinstance(c.value, str) and c.value.isidentifier()}  # fmt: skip
    return any(_TRAINISH.search(n) for n in names) and not any(_TESTISH.search(n) for n in names)


def _holes(key: str) -> int:
    """How many placeholders the metric line parser finds on the line."""
    n = 0
    while n <= key.count("%") + key.count("{") + 1:
        try:
            parse_metric_line(key, n)
        except ValueError:
            return n
        n += 1
    return n


def _two_line_value(label: str, value: str) -> str | None:
    try:
        parts = two_line_parts(f"{label}{TWO_LINE_SEP}{value}")
    except ValueError:
        return None
    return parts[1] if parts is not None else None


def seed_value_lines(text: str, quotes: Sequence[str]) -> list[str]:
    """Seeds as the locator reads them: a two-line metric seeds its value line, as
    claim_seed_reads does with a plan pattern (the label prints no value). A quote
    "label\\nvalue" -> its value line; a label-only print whose every occurrence in `text` is
    followed, on the next source line, by a bare value print -> those value line(s). Any other
    quote is kept as is (a label without its value line still fails to locate: whole file)."""
    lines = [ln.strip() for ln in text.splitlines()]
    out: list[str] = []
    for q in quotes:
        s = q.strip()
        if TWO_LINE_SEP in s:
            label, _, value = s.partition(TWO_LINE_SEP)
            v = _two_line_value(label, value)
            out.append(v if v is not None else q)
            continue
        at = [i for i, ln in enumerate(lines) if ln == s]
        values = [_two_line_value(s, lines[i + 1]) if i + 1 < len(lines) else None for i in at]
        if values and all(v is not None for v in values):
            out += [v for v in values if v is not None]
        else:
            out.append(q)
    return list(dict.fromkeys(out))


def claim_seed_reads(
    results: Sequence[Mapping[str, object]], pattern: str
) -> tuple[tuple[str, int | None, SeedRead], ...]:
    """(path, line_no, read) of every metric line a plan's metric source reads: the
    '#metric_lines' candidates (one-line and two-line metrics, run_plan.metric_candidates)
    whose parse at some placeholder index is exactly `pattern`; read: the seed text, its
    placeholder count and the index the pattern reads. A two-line metric seeds its value line
    (print(best_acc): one placeholder, index 0); the label line prints no value."""
    out: list[tuple[str, int | None, SeedRead]] = []
    for key, path, line_no in metric_candidates(results):
        holes = key.count("%") + key.count("{") + 1
        for index in (None, *range(holes)):
            try:
                mp = parse_metric_line(key, index)
            except ValueError:
                continue
            if mp.pattern == pattern:
                parts = two_line_parts(key)
                if parts is not None:
                    sr = SeedRead(text=parts[1].strip(), holes=1, indices=(0,))
                else:
                    sr = SeedRead(text=key.strip(), holes=_holes(key), indices=(index or 0,))
                if all((p, n, r.text) != (path, line_no, sr.text) for p, n, r in out):
                    out.append((path, line_no, sr))
                break
    return tuple(out)


def claim_seed_lines(
    results: Sequence[Mapping[str, object]], pattern: str
) -> tuple[tuple[str, int | None, str], ...]:
    """(path, line_no, seed text) of claim_seed_reads."""
    return tuple((p, n, r.text) for p, n, r in claim_seed_reads(results, pattern))


@dataclass(frozen=True)
class ManifestBuild:
    manifest: FrozenManifest
    unlocated: Mapping[str, str]  # train script frozen whole -> why its region was not found
    fallbacks: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # claim seeds whose
    # read could not be mapped (their whole statement's slice is frozen), per file


def build_manifest(
    *,
    train_scripts: Sequence[str],
    eval_scripts: Sequence[str],
    metric_outputs: Sequence[tuple[str, str]],  # (path, cited quote) from subtask C
    repo_files: Collection[str],
    read: Read,
    sha: Sha,
    force_whole: Mapping[str, str] | None = None,  # path -> why: frozen whole, not located
    seed_reads: Mapping[str, Mapping[str, SeedRead]] | None = None,  # path -> text -> read
) -> ManifestBuild:
    """The manifest (module docstring). force_whole: files a claim relies on whose metric
    line could not be identified; frozen whole as unlocated_region with that reason.
    seed_reads: claim seeds (a text of metric_outputs) frozen by their read slice only; a
    text also cited by subtask C should not be given (it stays an ordinary seed)."""
    train = set(train_scripts)
    roles: dict[str, FrozenRole] = {}
    for p in eval_scripts:
        if p not in train:
            roles.setdefault(p, "eval_script")
    seeds: dict[str, list[str]] = {}
    eval_seeds: dict[str, list[str]] = {}
    for p, quote in metric_outputs:
        if p in train:
            seeds.setdefault(p, []).append(quote)
        else:
            roles.setdefault(p, "metric_module")
            eval_seeds.setdefault(p, []).append(quote)
    for p in sorted(eval_seeds):  # the modules computing what a dedicated eval script prints
        text = read(p)
        for h in sorted(metric_helpers(p, text, eval_seeds[p], read, repo_files) if text else ()):
            roles.setdefault(h, "metric_module")
    for p in eval_scripts:  # an eval script that is also a train script: a mixed file
        if p in train:
            seeds.setdefault(p, [])
    regions: list[EvalRegion] = []
    unlocated: dict[str, str] = {}
    fallbacks: dict[str, tuple[str, ...]] = {}
    region_modules: set[str] = set()
    for p in sorted(force_whole or {}):
        seeds.setdefault(p, [])
        roles.pop(p, None)
    for p in sorted(seeds):
        text = read(p)
        quotes = seed_value_lines(text, seeds[p]) if text is not None else seeds[p]
        texts = tuple(dict.fromkeys(q.strip() for q in quotes))
        reads = {t: r for t, r in ((seed_reads or {}).get(p) or {}).items() if t in texts}
        found = (
            (force_whole or {}).get(p)
            or (locate_region(p, text, quotes, read, repo_files, reads) if text is not None
                else "file not readable")
        )  # fmt: skip
        why_whole = read_fallbacks(text, reads) if reads and text is not None else ()
        if why_whole:
            fallbacks[p] = why_whole
        if isinstance(found, str):
            unlocated[p] = found
            roles[p] = "unlocated_region"
            continue
        regions.append(EvalRegion(
            path=p, seed_lines=texts, seed_reads=tuple(reads[t] for t in sorted(reads)),
            functions=found.functions, ranges=found.ranges, ast_sha256=found.ast_sha256,
        ))  # fmt: skip
        for h in found.helpers:
            roles.setdefault(h, "metric_module")
        region_modules |= found.modules
    mixed = {r.path for r in regions}
    eval_roots = {p for p, r in roles.items() if r != "unlocated_region"}
    eval_reach = import_closure(eval_roots, read, repo_files) - eval_roots
    train_reach = import_closure(train, read, repo_files)
    shared: set[str] = set(region_modules)
    for p in eval_reach:
        if p in train_reach:
            shared.add(p)
        else:
            roles.setdefault(p, "eval_import")
    shared -= set(roles) | mixed

    def entries(paths: Mapping[str, FrozenRole]) -> tuple[ManifestFile, ...]:
        out = []
        for p in sorted(paths):
            h = sha(p)
            if h is not None:
                out.append(ManifestFile(path=p, sha256=h, role=paths[p]))
        return tuple(out)

    return ManifestBuild(
        manifest=FrozenManifest(
            frozen=entries(roles),
            shared=entries({p: "shared" for p in shared}),
            regions=tuple(regions),
        ),
        unlocated=unlocated,
        fallbacks=fallbacks,
    )


def manifest_covers(new: FrozenManifest, base: FrozenManifest) -> str | None:
    """None when `new` freezes at least what `base` does (every frozen file still frozen,
    every region file still a region or frozen whole, every line of a base region inside
    the new region: both were built from the same text), else what it would drop."""
    frozen = new.frozen_paths()
    dropped = sorted(base.frozen_paths() - frozen)
    for r in base.regions:
        n = new.region(r.path)
        if r.path in frozen:
            continue
        if n is None:
            dropped.append(r.path)
            continue
        lost = [ln for a, z in r.ranges for ln in range(a, z + 1)
                if not any(x <= ln <= y for x, y in n.ranges)]  # fmt: skip
        if lost:
            dropped.append(f"{r.path} lines {lost[0]}..{lost[-1]} ({len(lost)} line(s))")
    return f"would no longer freeze {dropped}" if dropped else None


@dataclass(frozen=True)
class RegionConflict:
    """An applied, unapproved smoke patch that edits code only the claim manifest freezes."""

    patch_id: str
    file: str
    lines: tuple[int, ...]  # 1-based, in the file as the patch found it (clone + earlier patches)
    detail: str


def claim_region_conflicts(
    base: FrozenManifest,
    claims: FrozenManifest,
    stack: Sequence[tuple[str, str]],
    approved: Collection[str],
    read_ref: Read,
    repo_files: Collection[str],
) -> tuple[RegionConflict, ...]:
    """The patches of `stack` ((patch id, diff), in order, applied to the reference read by
    read_ref) that change eval code the claim manifest freezes and the base did not: a file
    it newly freezes whole, or a region whose ast hash the patch changes under the claim
    manifest's seeds but not under the base's (the same test as the run-time integrity check).
    Approved diffs are expected changes. Lines: the touched lines inside the region (all
    touched lines for a file frozen whole or a region not located)."""
    texts: dict[str, str | None] = {}

    def read(p: str) -> str | None:
        return texts[p] if p in texts else read_ref(p)

    def change(m: FrozenManifest, f: str, before: str, after: str | None,
               touched: tuple[int, ...]) -> tuple[tuple[int, ...], str] | None:  # fmt: skip
        if f in m.frozen_paths():
            return touched, f"{f} is frozen whole"
        r = m.region(f)
        if r is None:
            return None
        r0 = locate_region(f, before, r.seed_lines, read, repo_files, r.reads())
        if isinstance(r0, str):
            return touched, f"eval region of {f} not located ({r0})"
        r1 = (locate_region(f, after, r.seed_lines, read, repo_files, r.reads())
              if after is not None else "the patch does not apply")  # fmt: skip
        if not isinstance(r1, str) and r1.ast_sha256 == r0.ast_sha256:
            return None
        inside = tuple(n for n in touched if any(a <= n <= z for a, z in r0.ranges))
        return inside or touched, f"changes the eval region of {f}"

    out: list[RegionConflict] = []
    for pid, diff in stack:
        for f in patch_paths(diff):
            before = read(f)
            try:
                after = apply_unified_diff(before, diff, f) if before is not None else None
            except DiffError:
                after = None
            texts[f] = after
            if diff in approved or before is None:
                continue
            touched = diff_touched_lines(diff, f)
            if change(base, f, before, after, touched) is not None:
                continue  # the base froze it too: the critic gate handled it then
            hit = change(claims, f, before, after, touched)
            if hit is not None:
                out.append(RegionConflict(pid, f, hit[0], hit[1]))
    return tuple(out)


# --- patch checks ----------------------------------------------------------------------------


def patch_paths(diff: str) -> tuple[str, ...]:
    """Repo paths a unified diff (a/ b/ prefixes) touches, in order."""
    out: list[str] = []
    for ln in diff.splitlines():
        for prefix in ("--- a/", "+++ b/"):
            if ln.startswith(prefix):
                p = ln[len(prefix) :].split("\t", 1)[0].strip()
                if p and p not in out:
                    out.append(p)
    return tuple(out)


def shared_touched(manifest: FrozenManifest, diffs: Iterable[str]) -> tuple[str, ...]:
    """The shared train/eval files a patch stack edits (sorted): marks the run."""
    touched = {f for d in diffs for f in patch_paths(d)}
    return tuple(sorted(touched & manifest.shared_paths()))


EVAL_LABEL = "touches evaluation code"


@dataclass(frozen=True)
class PatchCheck:
    verdict: Literal["allowed", "rejected", "needs_approval"]
    reason: RejectReason | None = None
    detail: str = ""
    shared: tuple[str, ...] = ()  # shared files touched (an allowed patch caps the claim)
    eval_files: tuple[str, ...] = ()  # frozen files / region files touched (needs a human)

    @property
    def rejected(self) -> bool:
        return self.verdict == "rejected"


def check_patch_paths(
    manifest: FrozenManifest, paths: Iterable[str], source: PatchSource
) -> PatchCheck:
    """Whole-file rules: a frozen file -> needs a human, whatever the source; a shared file
    -> allowed with a paper / repo source, else needs a human; otherwise allowed. Regions:
    check_file_patch."""
    paths = tuple(paths)
    shared = tuple(p for p in paths if p in manifest.shared_paths())
    frozen = tuple(p for p in paths if p in manifest.frozen_paths())
    if frozen:
        roles = {f.path: f.role for f in manifest.frozen}
        what = ", ".join(f"{p} ({roles[p]})" for p in frozen)
        return PatchCheck("needs_approval", "frozen_eval_file",
                          f"{EVAL_LABEL}: frozen eval file(s) {what}", shared=shared,
                          eval_files=frozen)  # fmt: skip
    if not shared:
        return PatchCheck("allowed")
    if source in SOURCED:
        return PatchCheck("allowed", detail=f"shared file(s) {list(shared)} ({source} source)",
                          shared=shared)  # fmt: skip
    return PatchCheck("needs_approval", "shared_file_unsourced",
                      f"shared file(s) {list(shared)} ({SHARED_ROLE_TEXT}), source {source}",
                      shared=shared)  # fmt: skip


def check_file_patch(
    manifest: FrozenManifest,
    path: str,
    before: str,
    after: str,
    edited: Sequence[tuple[int, int]],
    source: PatchSource,
    read: Read,
    repo_files: Collection[str],
    expected: FrozenManifest | None = None,
) -> PatchCheck:
    """check_patch_paths, then the eval region of `path` (if it has one). before / after: the
    file text without / with the patch; edited: the 1-based line ranges of `before` the patch
    replaces. read: the other repo files (for metric helpers). expected: the manifest moved
    forward by the approved eval diffs already on the stack (expected_manifest; None: the
    reference). A region edit needs a human; a region that cannot be verified is rejected."""
    base = check_patch_paths(manifest, (path,), source)
    region = (expected or manifest).region(path)
    if base.rejected or region is None:
        return base
    r0 = locate_region(path, before, region.seed_lines, read, repo_files, region.reads())
    if isinstance(r0, str):
        return PatchCheck("rejected", "region_unverifiable",
                          f"{path}: eval region not located before the patch ({r0})")  # fmt: skip
    if r0.ast_sha256 != region.ast_sha256:
        return PatchCheck("rejected", "region_already_changed",
                          f"{path}: eval region already differs from the manifest and the "
                          "approved patches")  # fmt: skip
    r1 = locate_region(path, after, region.seed_lines, read, repo_files, region.reads())
    if isinstance(r1, str):
        return PatchCheck("rejected", "region_unverifiable",
                          f"{path}: eval region not located after the patch ({r1}); it could "
                          "not be verified")  # fmt: skip
    hits = sorted({n for s, e in edited for n in range(s, e + 1)
                   if any(a <= n <= z for a, z in r0.ranges)})  # fmt: skip
    if hits or r1.ast_sha256 != r0.ast_sha256:
        where = ("lines " + ", ".join(f"L{n}" for n in hits[:10]) if hits
                 else "its ast (a binding it reads)")  # fmt: skip
        return PatchCheck("needs_approval", "frozen_eval_region",
                          f"{EVAL_LABEL}: {path} eval region, {where} "
                          f"(region: {', '.join(r0.functions) or 'statements'})",
                          shared=base.shared, eval_files=(path,))  # fmt: skip
    return base


# --- integrity -------------------------------------------------------------------------------


MismatchReason = Literal[
    "frozen_file_changed",  # bytes differ from the expected SHA-256
    "frozen_file_missing",  # not in the working copy / unreadable
    "region_changed",  # the eval region's ast hash differs
    "region_unverifiable",  # the eval region cannot be located in the working copy
    "approved_diff_not_applicable",  # an approved eval diff does not apply on its own to the
    # reference (+ the approved diffs before it): the expected state cannot be computed
    "approved_region_unverifiable",  # the region is not located after the approved diffs
]


@dataclass(frozen=True)
class Mismatch:
    path: str
    kind: Literal["file", "region"]
    expected: str
    actual: str | None  # None: missing / unreadable / region not located
    reason: MismatchReason | None = None
    patch_id: str | None = None  # approved_diff_not_applicable: the diff that does not apply

    def as_content(self) -> dict[str, str | None]:
        out = {"path": self.path, "kind": self.kind, "expected": self.expected,
               "actual": self.actual, "reason": self.reason}  # fmt: skip
        if self.patch_id:
            out["patch_id"] = self.patch_id
        return out


def _approved_reader(
    read_ref: Read, approved: Sequence[str]
) -> tuple[Read, dict[str, tuple[str, str]]]:
    """read over the reference with ONLY the approved diffs applied (stack order), and the
    paths whose approved diffs do not apply (path -> (why, patch id of the first diff that
    does not apply); read gives None for them)."""
    touched = {p for d in approved for p in patch_paths(d)}
    cache: dict[str, str | None] = {}
    failed: dict[str, tuple[str, str]] = {}

    def read(path: str) -> str | None:
        if path not in touched:
            return read_ref(path)
        if path not in cache:
            text = read_ref(path)
            for d in approved:
                if text is not None and path in patch_paths(d):
                    try:
                        text = apply_unified_diff(text, d, path)
                    except DiffError as e:
                        failed[path], text = (str(e), diff_sha256(d)), None
            cache[path] = text
        return cache[path]

    return read, failed


def expected_manifest(
    manifest: FrozenManifest,
    approved: Sequence[str],
    read_ref: Read,
    repo_files: Collection[str],
) -> tuple[FrozenManifest, tuple[Mismatch, ...]]:
    """The manifest moved forward by the human-approved eval diffs (module docstring), and the
    entries whose expected state cannot be computed (an approved diff does not apply, the
    region is not located in the result): Mismatches with actual None (fail closed; they keep
    the reference hash). read_ref: the reference tree (the clone)."""
    if not approved:
        return manifest, ()
    touched = {p for d in approved for p in patch_paths(d)}
    read, failed = _approved_reader(read_ref, approved)
    errors: list[Mismatch] = []
    files: list[ManifestFile] = []
    for f in manifest.frozen:
        if f.path in touched:
            text = read(f.path)
            if text is None:
                why, pid = failed.get(f.path, ("unreadable", None))
                errors.append(Mismatch(f.path, "file", f"approved diffs: {why}", None,
                                       "approved_diff_not_applicable" if pid
                                       else "frozen_file_missing", pid))  # fmt: skip
            else:
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                f = f.model_copy(update={"sha256": digest})
        files.append(f)
    regions: list[EvalRegion] = []
    for r in manifest.regions:
        if r.path in touched:
            text = read(r.path)
            why, pid = failed.get(r.path, ("unreadable", None))
            found = (locate_region(r.path, text, r.seed_lines, read, repo_files, r.reads())
                     if text is not None else why)  # fmt: skip
            if isinstance(found, str):
                errors.append(Mismatch(r.path, "region", f"approved diffs: {found}", None,
                                       "approved_diff_not_applicable" if pid
                                       else "approved_region_unverifiable", pid))  # fmt: skip
            else:
                r = r.model_copy(update={"ast_sha256": found.ast_sha256, "ranges": found.ranges,
                                         "functions": found.functions})  # fmt: skip
        regions.append(r)
    moved = manifest.model_copy(update={"frozen": tuple(files), "regions": tuple(regions)})
    return moved, tuple(errors)


def integrity_mismatches(
    manifest: FrozenManifest, sha: Sha, read: Read, repo_files: Collection[str]
) -> tuple[Mismatch, ...]:
    """Frozen files whose SHA-256 and regions whose ast hash differ from the manifest (sha /
    read over the tree that is about to be evaluated)."""
    out: list[Mismatch] = []
    for f in manifest.frozen:
        actual = sha(f.path)
        if actual != f.sha256:
            why: MismatchReason = "frozen_file_changed" if actual else "frozen_file_missing"
            out.append(Mismatch(f.path, "file", f.sha256, actual, why))
    for r in manifest.regions:
        text = read(r.path)
        found = (locate_region(r.path, text, r.seed_lines, read, repo_files, r.reads())
                 if text is not None else "unreadable")  # fmt: skip
        actual = None if isinstance(found, str) else found.ast_sha256
        if actual != r.ast_sha256:
            why = "region_changed" if actual else "region_unverifiable"
            out.append(Mismatch(r.path, "region", r.ast_sha256, actual, why))
    return tuple(out)
