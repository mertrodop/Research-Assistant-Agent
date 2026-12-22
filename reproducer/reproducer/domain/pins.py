"""Package pins by code: the repo's requirement files decide the versions, not the LLM.

Pure: reads the '<path>#parsed' repo_file evidence (requirements*.txt, pyproject.toml
[project] dependencies, setup.cfg / setup.py install_requires) that subtasks.extract_repo_facts
wrote, and merges it into subtask A's EnvSpec before the env plan:

  - a package a file lists takes the file's spec: an exact pin (`==X`) -> version X; one other
    clause (`>=X`) -> that clause; no spec or several clauses -> unpinned. Subtask A's version
    for it is dropped; when it differs (not equal to the pin / does not satisfy the clause /
    any version against an unpinned listing) a PinConflict is returned (pin_conflict evidence).
  - a package only A states is kept as A stated it (A may only ADD packages).
  - every listed package is in the plan, also when A left it out.

Files: requirements*.txt at the repo root first, then pyproject.toml, setup.cfg, setup.py,
then other requirements files (deeper paths); dev / test / docs / lint requirement files are
not runtime and are skipped. The first file that lists a package decides it. Entries with an
environment marker (`; python_version < "3.8"`) are skipped (not evaluated here).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath
from typing import Any

from pydantic import BaseModel, ConfigDict

from reproducer.domain.contracts import EnvSpec, PackageFact
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.import_scan import normalize_pip_name

# bump when the rules of this module change: subtask A records made under another version are
# stale (graph/nodes/subtasks.subtask_code_version)
PIN_RULES_VERSION = "1"
_PARSERS = ("requirements_txt", "pyproject", "setup_cfg", "setup_py")
_NOT_RUNTIME = re.compile(r"(^|[-_.])(dev|test|tests|testing|docs?|lint|ci)([-_.]|$)", re.I)
_REQ_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*"
    r"(?P<spec>[^;]*?)\s*(?:;\s*(?P<marker>.*\S))?\s*$"
)
_CLAUSE_RE = re.compile(r"^(===|==|~=|!=|<=|>=|<|>)\s*([A-Za-z0-9.*+!_-]+)$")


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FilePin(_Frozen):
    package: str  # as written in the file
    spec: str | None  # "==2.13.1", ">=1.0", None (listed without a version)
    version: str | None  # what the env plan uses: "2.13.1", ">=1.0" or None
    path: str
    line_no: int | None
    raw: str
    evidence_id: str  # the '#parsed' evidence

    @property
    def exact(self) -> bool:
        return self.spec is not None and self.spec.startswith("==") and "," not in self.spec


class PinConflict(_Frozen):
    package: str
    file_spec: str | None
    file_path: str
    line_no: int | None
    llm_version: str
    used: str | None
    file_evidence_id: str


def canonical(name: str) -> str:
    return normalize_pip_name(name)


def _file_rank(path: str, parser: str) -> tuple[int, int, str]:
    depth = path.count("/")
    order = {"requirements_txt": 0, "pyproject": 1, "setup_cfg": 2, "setup_py": 3}[parser]
    if parser == "requirements_txt" and depth > 0:
        order = 4
    return (order, depth, path)


def _version_of(spec: str | None) -> str | None:
    if not spec or "," in spec:
        return None
    m = _CLAUSE_RE.match(spec)
    if m is None:
        return None
    return m.group(2) if m.group(1) in ("==", "===") else f"{m.group(1)}{m.group(2)}"


def _entries(ev: Evidence) -> list[tuple[str, str | None, str | None, int | None, str]]:
    """(name, spec, marker, line_no, raw) of one '#parsed' requirement evidence."""
    parser = ev.content.get("parser")
    res: Any = ev.content.get("result") or {}
    out: list[tuple[str, str | None, str | None, int | None, str]] = []
    if parser == "requirements_txt":
        for r in res.get("requirements") or ():
            if isinstance(r, Mapping) and isinstance(r.get("name"), str):
                out.append((r["name"], r.get("spec") or None, r.get("marker"),
                            r.get("line_no"), str(r.get("raw", r["name"]))))  # fmt: skip
        return out
    key = "dependencies" if parser == "pyproject" else "install_requires"
    for raw in res.get(key) or ():
        m = _REQ_RE.match(str(raw))
        if m is None:
            continue
        spec = re.sub(r"[\s()]", "", m.group("spec")) or None
        out.append((m.group("name"), spec, m.group("marker"), None, str(raw)))
    return out


def file_pins(evidence: Iterable[Evidence], source: str) -> dict[str, FilePin]:
    """canonical name -> FilePin, from the runtime requirement files of `source` (see module
    docstring for the file order; the first file listing a package decides it)."""
    parsed = []
    for ev in evidence:
        parser = ev.content.get("parser")
        if (ev.kind != "repo_file" or ev.source != source or parser not in _PARSERS
                or not ev.locator.endswith("#parsed")):  # fmt: skip
            continue
        path = ev.locator[: -len("#parsed")]
        if parser == "requirements_txt" and _NOT_RUNTIME.search(PurePosixPath(path).stem[12:]):
            continue
        parsed.append((_file_rank(path, str(parser)), path, ev))
    out: dict[str, FilePin] = {}
    for _, path, ev in sorted(parsed, key=lambda t: t[0]):
        for name, spec, marker, line_no, raw in _entries(ev):
            key = canonical(name)
            if marker or key in out:
                continue
            out[key] = FilePin(package=name, spec=spec, version=_version_of(spec), path=path,
                               line_no=line_no, raw=raw, evidence_id=ev.evidence_id)  # fmt: skip
    return out


def _vkey(v: str) -> tuple[int, ...]:
    return tuple(int(p) if p.isdigit() else 0 for p in re.split(r"[.+!-]", v.lstrip("v")) if p)


def satisfies(version: str, spec: str) -> bool:
    """`version` (a plain version or ==version) against ONE clause (`>=1.0`, `==2.*`)."""
    v = version.lstrip("=")
    m = _CLAUSE_RE.match(spec)
    if m is None or not re.match(r"^v?[0-9]", v):
        return False
    op, target = m.groups()
    if target.endswith(".*"):
        prefix = _vkey(target[:-2])
        hit = _vkey(v)[: len(prefix)] == prefix
        return hit if op in ("==", "===") else (not hit if op == "!=" else False)
    a, b = _vkey(v), _vkey(target)
    n = max(len(a), len(b))
    a, b = a + (0,) * (n - len(a)), b + (0,) * (n - len(b))
    if op == "~=":
        head = _vkey(target)[:-1] or _vkey(target)
        return a >= b and _vkey(v)[: len(head)] == head
    return {"==": a == b, "===": v == target, "!=": a != b, ">=": a >= b, "<=": a <= b,
            ">": a > b, "<": a < b}[op]  # fmt: skip


def merge_pins(
    env: EnvSpec, pins: Mapping[str, FilePin]
) -> tuple[EnvSpec, tuple[PinConflict, ...]]:
    """EnvSpec with the file pins applied (see module docstring) and the LLM-vs-file conflicts.
    A's entries for listed packages are replaced in place; listed packages A left out are
    appended in file order."""
    conflicts: list[PinConflict] = []
    packages: list[PackageFact] = []
    done: set[str] = set()
    for fact in env.packages:
        key = canonical(fact.name)
        pin = pins.get(key)
        if pin is None:
            packages.append(fact)
            continue
        if key in done:
            continue
        done.add(key)
        llm = fact.version
        if llm is not None:
            same = (pin.exact and satisfies(llm, str(pin.spec))) or (
                pin.spec is not None and not pin.exact and "," not in pin.spec
                and satisfies(llm, pin.spec))  # fmt: skip
            if not same:
                conflicts.append(PinConflict(
                    package=fact.name, file_spec=pin.spec, file_path=pin.path,
                    line_no=pin.line_no, llm_version=llm, used=pin.version,
                    file_evidence_id=pin.evidence_id))  # fmt: skip
        packages.append(fact.model_copy(update={"version": pin.version, "source": "repo_file"}))
    for key, pin in pins.items():
        if key not in done:
            fact = PackageFact.model_construct(
                name=pin.package, version=pin.version, citation=None, source="repo_file"
            )
            packages.append(fact)
    return env.model_copy(update={"packages": tuple(packages)}), tuple(conflicts)


def pin_conflict_evidence(c: PinConflict, *, source: str, spec_evidence_id: str) -> Evidence:
    return make_evidence(
        kind="pin_conflict",
        source=source,
        locator=f"{c.file_path}#pin:{canonical(c.package)}",
        content={"package": c.package, "file_spec": c.file_spec, "file_path": c.file_path,
                 "line_no": c.line_no, "llm_version": c.llm_version, "used": c.used},
        confidence="derived",
        authority="rule",
        links=(c.file_evidence_id, spec_evidence_id),
    )  # fmt: skip


def rules_digest(*texts: str) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode())
        h.update(b"\0")
    return h.hexdigest()[:16]
