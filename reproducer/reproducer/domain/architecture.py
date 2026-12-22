"""Semantic architecture check of a run plan (pure: ast only, files read through a callable).

The claim names a model ("PreAct ResNet-18"); the entrypoint picks one with an architecture
flag (--model / --arch / --net ...). Code checks that the plan's effective value of that flag
(its plan value, else the repo default) builds the claimed model:

1. claim_model: the model name in the claim setting (else quote), normalized (lower case,
   no spaces / hyphens / underscores): "PreAct ResNet-18" -> preactresnet18, with its parts
   (preact / wide prefix, family, depth).
2. arch_flags: the entrypoint options whose dest or option name is model / arch / net /
   network / architecture (...).
3. resolve_factories: every value the flag can take (argparse choices, the names of a repo
   module the entrypoint indexes with it -- models.__dict__[args.model] --, the literals an
   `if args.model == 'x': net = X(...)` dispatch compares it with) resolved to its factory in
   the repo by AST: the function / class it names and what that builds, cited verbatim
   ("ResNet18 -> ResNet(PreActBlock, [2,2,2,2])"). Depth: from a block list and the block
   kind (2 convs per basic / pre-activation block, 3 per bottleneck: [2,2,2,2] -> 18), from a
   depth= literal, or from the flag the call site passes as depth= (its effective value).
4. match: the normalized names are equal, OR the construction carries the claim's
   distinguishing tokens (family; preact / wide when claimed; the depth when it can be
   derived -- if not, the rest is enough and the depth stays an Unknown).

Outcome (check_architecture): accepted; rejected when ANOTHER value the repo offers matches the
claim better (the suggestion names it); not_in_repo when the plan's value resolves to a factory
that names its architecture (a family name in it) and no value the repo offers matches;
unknown when the claim names no model, there is no architecture flag, or the plan's value
cannot be resolved to such a factory (never blocks; the orchestrator records
Unknown(architecture) and caps the claim).
"""

from __future__ import annotations

import ast
import posixpath
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from reproducer.domain.contracts import ArgOption, ResultClaim
from reproducer.domain.metric_resolve import _module_files
from reproducer.domain.namespace_choices import Definition, _key_dest, module_names
from reproducer.domain.pyparse import parse_python

Reader = Callable[[str], "str | None"]
ArchStatus = Literal["accepted", "rejected", "not_in_repo", "unknown"]

ARCH_WORDS = frozenset({"model", "arch", "net", "network", "architecture", "modelname",
                        "modeltype", "netname", "archname", "backbone"})  # fmt: skip
_FAMILIES = ("resnext", "resnet", "densenet", "vgg", "wrn", "mobilenet", "googlenet", "lenet",
             "pyramidnet", "alexnet", "efficientnet", "shakeshake")  # fmt: skip
_MODEL_RE = re.compile(
    r"(?<![a-z0-9])(pre[\s_-]?act(?:ivation)?[\s_-]*|wide[\s_-]*)?"
    rf"({'|'.join(_FAMILIES)})(?:[\s_-]*(\d+))?",
    re.IGNORECASE,
)
_NORM_RE = re.compile(r"[\s_\-]+")


def normalize_model_name(text: str) -> str:
    """Lower case without spaces, hyphens, underscores: "PreAct ResNet-18" -> preactresnet18."""
    return _NORM_RE.sub("", str(text).lower())


@dataclass(frozen=True)
class ClaimModel:
    text: str  # as the claim writes it
    name: str  # normalized
    family: str  # resnet, densenet, ... (wrn for a wide resnet)
    preact: bool
    wide: bool
    depth: int | None


def claim_model(claim: ResultClaim) -> ClaimModel | None:
    """The model the claim names (its setting first, then its quote); None if none."""
    for text in (claim.setting or "", claim.quote or ""):
        m = _MODEL_RE.search(text)
        if m is None:
            continue
        prefix = normalize_model_name(m.group(1) or "")
        family = m.group(2).lower()
        wide = prefix.startswith("wide") or family == "wrn"
        preact = prefix.startswith("pre")
        depth = int(m.group(3)) if m.group(3) else None
        name = ("preact" if preact else "") + ("wide" if wide and family != "wrn" else "")
        name += family + (str(depth) if depth is not None else "")
        return ClaimModel(m.group(0).strip(), name, family, preact, wide, depth)
    return None


def arch_flags(spec: Sequence[ArgOption]) -> list[ArgOption]:
    """Options that pick the architecture (dest or an option name in ARCH_WORDS)."""
    out = []
    for o in spec:
        names = [o.dest or "", *(s.lstrip("-") for s in o.option_strings)]
        if o.takes_value and any(normalize_model_name(n) in ARCH_WORDS for n in names):
            out.append(o)
    return out


@dataclass(frozen=True)
class Factory:
    value: str  # the flag value
    name: str  # the function / class it resolves to
    path: str
    line: int
    construction: str  # what it builds, verbatim source ("ResNet(PreActBlock, [2,2,2,2])")
    tokens: tuple[str, ...]  # lower-case identifiers of the factory and its construction
    depth: int | None
    depth_source: str | None  # "blocks [2,2,2,2] x 2 convs + 2", "depth=20 (--depth)", ...
    via: str  # how the value reaches it: namespace <module> | dispatch <path>:<line>

    @property
    def text(self) -> str:
        head = self.value if self.value == self.name else f"{self.value} -> {self.name}"
        depth = f" [depth {self.depth}: {self.depth_source}]" if self.depth is not None else ""
        return f"{head} -> {self.construction}{depth}"

    def as_content(self) -> dict[str, Any]:
        return {"value": self.value, "name": self.name, "path": self.path, "line": self.line,
                "construction": self.construction, "depth": self.depth,
                "depth_source": self.depth_source, "via": self.via, "text": self.text}  # fmt: skip


def _parse(read: Reader, path: str) -> tuple[ast.Module, str] | None:
    text = read(path)
    if text is None:
        return None
    try:
        return parse_python(text, filename=path)[0], text
    except (SyntaxError, ValueError):
        return None


def _names_in(node: ast.AST) -> list[str]:
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.append(n.id.lower())
        elif isinstance(n, ast.Attribute):
            out.append(n.attr.lower())
    return out


def _block_depth(call: ast.Call, tokens: Sequence[str]) -> tuple[int, str] | None:
    """Depth of a ResNet-style construction: a literal list of block counts and the block
    kind (3 convs per bottleneck, else 2), plus the stem conv and the classifier."""
    for arg in [*call.args, *(k.value for k in call.keywords)]:
        if (
            isinstance(arg, (ast.List, ast.Tuple))
            and 2 <= len(arg.elts) <= 6
            and all(isinstance(e, ast.Constant) and type(e.value) is int for e in arg.elts)
        ):
            counts = [int(e.value) for e in arg.elts]  # type: ignore[attr-defined]
            per = 3 if any("bottleneck" in t for t in tokens) else 2
            depth = per * sum(counts) + 2
            return depth, f"blocks {counts} x {per} convs + 2 = {depth}"
    return None


def _const_depth(call: ast.Call) -> tuple[int, str] | None:
    for k in call.keywords:
        if k.arg == "depth" and isinstance(k.value, ast.Constant) and type(k.value.value) is int:
            return int(k.value.value), f"depth={k.value.value}"
    return None


def _construction(read: Reader, d: Definition) -> tuple[str, tuple[str, ...], ast.Call | None]:
    """(what the definition builds, verbatim; its tokens; the returned call if any)."""
    parsed = _parse(read, d.path)
    if parsed is None:
        return d.quote, (d.name.lower(),), None
    tree, text = parsed
    node = next((n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 and n.name == d.name), None)  # fmt: skip
    if isinstance(node, ast.FunctionDef):
        ret = next((n for n in ast.walk(node) if isinstance(n, ast.Return)
                    and isinstance(n.value, ast.Call)), None)  # fmt: skip
        if ret is not None and isinstance(ret.value, ast.Call):
            src = ast.get_source_segment(text, ret.value) or ast.unparse(ret.value)
            toks = (d.name.lower(), *_names_in(ret.value))
            return " ".join(src.split()), toks, ret.value
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(b) for b in node.bases)
        return f"class {d.name}({bases})", (d.name.lower(),), None
    return d.quote, (d.name.lower(),), None


@dataclass
class _Sites:
    """How the entrypoint turns the flag value into a model."""

    namespace: dict[str, Definition] = field(default_factory=dict)
    namespace_module: str = ""
    dispatch: dict[str, tuple[Definition, int]] = field(default_factory=dict)
    call_depth: list[str] = field(default_factory=list)  # dests passed as depth=args.<dest>


def _entry_definitions(read: Reader, files: frozenset[str], entrypoint: str,
                       tree: ast.Module, text: str) -> dict[str, Definition]:  # fmt: skip
    """Names the entrypoint defines or imports from repo modules -> their definitions."""
    here = posixpath.dirname(entrypoint)
    lines = text.splitlines()
    out: dict[str, Definition] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out[node.name] = Definition(node.name, entrypoint, node.lineno,
                                        lines[node.lineno - 1].strip())  # fmt: skip
        elif isinstance(node, ast.ImportFrom):
            found = _module_files(node.module or "", node.level, here, files)
            if not found:
                continue
            names = module_names(read, files, found[0])
            for alias in node.names:
                if alias.name in names:
                    out[alias.asname or alias.name] = names[alias.name]
    return out


def _is_flag(node: ast.AST, dest: str) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == dest


def _compared_literals(test: ast.AST, dest: str) -> list[str]:
    """'x' of `args.dest == 'x'` / `'x' == args.dest` / `args.dest in ('x', 'y')`."""
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return []
    left, right = test.left, test.comparators[0]
    if isinstance(test.ops[0], ast.Eq):
        for a, b in ((left, right), (right, left)):
            if _is_flag(a, dest) and isinstance(b, ast.Constant) and isinstance(b.value, str):
                return [b.value]
    if isinstance(test.ops[0], ast.In) and _is_flag(left, dest):
        if isinstance(right, (ast.Tuple, ast.List, ast.Set)):
            return [e.value for e in right.elts
                    if isinstance(e, ast.Constant) and isinstance(e.value, str)]  # fmt: skip
    return []


def _sites(read: Reader, files: frozenset[str], entrypoint: str, dest: str) -> _Sites:
    sites = _Sites()
    parsed = _parse(read, entrypoint)
    if parsed is None:
        return sites
    tree, text = parsed
    here = posixpath.dirname(entrypoint)
    modules: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found = _module_files(alias.name, 0, here, files)
                if found:
                    modules[alias.asname or alias.name.split(".")[0]] = found[0]
    defs = _entry_definitions(read, files, entrypoint, tree, text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            key = next((m for a, m in modules.items() if _key_dest(node.func, a) == dest), None)
            if key is not None:
                if not sites.namespace:
                    sites.namespace = module_names(read, files, key)
                    sites.namespace_module = key
                for k in node.keywords:
                    if k.arg == "depth" and isinstance(k.value, ast.Attribute):
                        sites.call_depth.append(k.value.attr)
        if isinstance(node, ast.If):
            for lit in _compared_literals(node.test, dest):
                call = next((n for stmt in node.body for n in ast.walk(stmt)
                             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                             and n.func.id in defs), None)  # fmt: skip
                if call is not None and lit not in sites.dispatch:
                    sites.dispatch[lit] = (defs[call.func.id], node.lineno)  # type: ignore[attr-defined]
                    for k in call.keywords:
                        if k.arg == "depth" and isinstance(k.value, ast.Attribute):
                            sites.call_depth.append(k.value.attr)
    return sites


def resolve_factories(
    read: Reader,
    repo_files: Sequence[str] | frozenset[str],
    entrypoint: str,
    flag: ArgOption,
    values: Sequence[str],
    arg_values: Mapping[str, Any],
) -> tuple[dict[str, Factory | None], list[str]]:
    """(value -> its factory, None if it cannot be resolved; every value the repo offers for
    the flag: choices, namespace names, dispatch literals, then `values`). arg_values: dest ->
    the effective value of each flag (for a depth= passed from another flag)."""
    files = frozenset(repo_files)
    dest = str(flag.dest)
    sites = _sites(read, files, entrypoint, dest)
    offered = [str(c) for c in flag.choices or ()]
    offered += [n for n in sites.namespace if n not in offered]
    offered += [v for v in sites.dispatch if v not in offered]
    out: dict[str, Factory | None] = {}
    for value in dict.fromkeys([*offered, *values]):
        if value in sites.dispatch:
            d, line = sites.dispatch[value]
            via = f"dispatch {entrypoint}:{line}"
        elif value in sites.namespace:
            d, via = sites.namespace[value], f"namespace {sites.namespace_module}"
        else:
            out[value] = None
            continue
        construction, tokens, call = _construction(read, d)
        found = None
        if call is not None:
            found = _block_depth(call, tokens) or _const_depth(call)
        if found is None:
            for dep in sites.call_depth:
                v = arg_values.get(dep)
                if isinstance(v, int) or (isinstance(v, str) and v.isdigit()):
                    found = (int(v), f"depth={int(v)} (--{dep} at the call site)")
                    break
        out[value] = Factory(value=value, name=d.name, path=d.path, line=d.line,
                             construction=construction, tokens=tuple(tokens),
                             depth=found[0] if found else None,
                             depth_source=found[1] if found else None, via=via)  # fmt: skip
    return out, list(dict.fromkeys(offered))


def match_score(cm: ClaimModel, value: str, f: Factory | None) -> tuple[int, bool]:
    """(score, depth unknown): 4 equal names; 3 the construction has the claim's tokens and
    depth; 2 the same with a pre-activation the claim does not name; 1 tokens, the depth not
    derivable; 0 no match."""
    if normalize_model_name(value) == cm.name:
        return 4, False
    if f is None:
        return 0, False
    toks = [normalize_model_name(t) for t in (*f.tokens, value)]
    fam = "resnet" if cm.family == "wrn" else cm.family
    if not any(fam in t for t in toks):
        return 0, False
    is_wide = any("wide" in t or "wrn" in t for t in toks)
    if cm.wide != is_wide:  # a wide resnet is another architecture than a plain one
        return 0, False
    has_preact = any("preact" in t for t in toks)
    if cm.preact and not has_preact:
        return 0, False
    if cm.depth is not None and f.depth is None:
        return 1, True
    if cm.depth is not None and f.depth != cm.depth:
        return 0, False
    return (2 if has_preact and not cm.preact else 3), False


@dataclass(frozen=True)
class ArchCheck:
    status: ArchStatus
    reason: str
    claim_model: ClaimModel | None = None
    flag: str | None = None
    value: str | None = None
    factory: Factory | None = None
    suggestion: str | None = None  # rejected: the better value
    suggestion_factory: Factory | None = None
    depth_unknown: bool = False

    def as_content(self) -> dict[str, Any]:
        cm = self.claim_model
        return {
            "status": self.status, "reason": self.reason, "flag": self.flag, "value": self.value,
            "claim_model": None if cm is None else {"text": cm.text, "name": cm.name},
            "factory": None if self.factory is None else self.factory.as_content(),
            "suggestion": self.suggestion,
            "suggestion_factory": (None if self.suggestion_factory is None
                                   else self.suggestion_factory.as_content()),
            "depth_unknown": self.depth_unknown,
        }  # fmt: skip


def effective_values(
    spec: Sequence[ArgOption], args: Sequence[tuple[str, str | None]]
) -> dict[str, Any]:
    """dest -> the plan's value of each flag, else the argparse default."""
    out: dict[str, Any] = {str(o.dest): o.default for o in spec if o.dest}
    for flag, value in args:
        o = next((x for x in spec if flag in x.option_strings), None)
        if o is not None and o.dest and value is not None:
            out[str(o.dest)] = value
    return out


def check_architecture(
    claim: ResultClaim,
    spec: Sequence[ArgOption],
    args: Sequence[tuple[str, str | None]],
    read: Reader,
    repo_files: Sequence[str] | frozenset[str],
    entrypoint: str,
) -> ArchCheck:
    """The architecture check of one plan (module docstring). args: the plan's (flag, value)."""
    cm = claim_model(claim)
    if cm is None:
        return ArchCheck("unknown", "no model named in the claim setting or quote")
    flags = arch_flags(spec)
    if not flags:
        return ArchCheck("unknown", "the entrypoint has no architecture flag", cm)
    eff = effective_values(spec, args)
    best: ArchCheck | None = None
    for opt in flags:
        value = eff.get(str(opt.dest))
        if value is None:
            continue
        value = str(value)
        factories, offered = resolve_factories(read, repo_files, entrypoint, opt, [value], eff)
        own, own_unk = match_score(cm, value, factories.get(value))
        scored = sorted(((match_score(cm, v, f), v) for v, f in factories.items()),
                        key=lambda s: (-s[0][0], s[1] != value, s[1]))  # fmt: skip
        (top, _), top_v = scored[0]
        flag = opt.option_strings[0]
        f_own = factories.get(value)
        if top > own and top_v != value:
            check = ArchCheck(
                "rejected",
                f"{flag} {value} builds {f_own.construction if f_own else 'an unresolved model'}"
                f"; the repo's {flag} {top_v} matches {cm.text!r} better"
                + (f" ({factories[top_v].text})" if factories[top_v] else ""),
                cm, flag, value, f_own, top_v, factories[top_v])  # fmt: skip
        elif own > 0:
            how = "the same name" if own == 4 else "its construction has the claim's tokens"
            extra = "; depth not derivable: Unknown(depth)" if own_unk else ""
            check = ArchCheck("accepted", f"{flag} {value} matches {cm.text!r} ({how}){extra}",
                              cm, flag, value, f_own, depth_unknown=own_unk)  # fmt: skip
        elif f_own is not None and _informative(f_own):
            check = ArchCheck(
                "not_in_repo",
                f"no value of {flag} builds {cm.text!r} (offered: {', '.join(offered)})",
                cm, flag, value, f_own)  # fmt: skip
        else:
            check = ArchCheck(
                "unknown",
                f"{flag} {value} could not be resolved to a model that matches or not",
                cm, flag, value, f_own)  # fmt: skip
        if best is None or _rank(check) > _rank(best):
            best = check
    if best is None:
        return ArchCheck("unknown", "no effective value for the architecture flag", cm)
    return best


def _informative(f: Factory) -> bool:
    """The factory says which architecture it builds (a family name in it): only then can it
    rule the claimed model out. `build() -> make()` cannot."""
    return any(fam in normalize_model_name(t) for t in (*f.tokens, f.value) for fam in _FAMILIES)


def _rank(c: ArchCheck) -> int:
    return {"accepted": 3, "rejected": 2, "not_in_repo": 1, "unknown": 0}[c.status]
