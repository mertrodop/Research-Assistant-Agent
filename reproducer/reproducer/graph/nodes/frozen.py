"""Frozen eval manifest IO (rules/frozen.py holds the logic): build it once after subtask C,
read it back, hash a per-run working copy, and write the evidence of every decision.

  ensure_manifest      the source's base frozen_manifest (locator frozen_manifest), else
                       built now from subtask C's workflow evidence and the clone (file bytes
                       hashed here) and stored. Only the FIRST base counts: a later rebuild
                       from a modified clone could never pass as the reference.
  ensure_claim_manifest  once plans exist: the manifest rebuilt with every line the evaluator
                       reads for a claim as a seed (rules/frozen.claim_seed_reads; lines that
                       only log training values are not seeds; a claim seed freezes only the
                       slice of the placeholder(s) the claims read, a read that cannot be
                       mapped falls back to the whole statement and is logged + stored as
                       whole_slice) and each plan's entrypoint as a
                       train script; stored as frozen_manifest:claims:<digest> linking the
                       base. Built only when the clone still matches the base and the result
                       freezes at least what the base does. A file frozen whole because its
                       region could not be located opens one Unknown per claim whose metric
                       source lies in it (eval_region:<path>:<claim_id>, claim_ids=(claim,)):
                       other claims of the repo are not blocked.
                       When it is built, every applied smoke patch (the critic stack) that
                       edits code only it freezes (rules/frozen.claim_region_conflicts) gets
                       an eval_integrity_fail, reason smoke_patch_in_claim_region (patch id,
                       file, lines, claims): the conflict is visible at once, not as a
                       generic integrity failure of a later run.
  stored_manifest      the newest claim manifest built on the base, else the base
  workdir_mismatches   frozen file / region hashes of a working copy against the expected
                       state: the manifest moved forward by the approved eval diffs only
                       (rules/frozen.expected_manifest, reference texts read from the clone)
  approved_eval_diffs  the critic diffs a human approved that touch eval code (patch_approved
                       records): the only eval-code changes prepare_workdir / the integrity
                       check accept
  *_evidence           patch_rejected, patch_approved, eval_integrity_fail records
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reproducer.domain.evidence import Evidence, canonical_json, make_evidence
from reproducer.domain.unknowns import UnknownOpened, unknown_id_for
from reproducer.providers.git import UnsafePathError, list_files, read_text
from reproducer.providers.store import RunStore
from reproducer.rules.frozen import (
    FrozenManifest,
    Mismatch,
    RejectReason,
    SeedRead,
    build_manifest,
    claim_region_conflicts,
    claim_seed_reads,
    expected_manifest,
    integrity_mismatches,
    logs_only_training,
    manifest_covers,
)

MANIFEST_LOCATOR = "frozen_manifest"
CLAIM_LOCATOR = "frozen_manifest:claims"
EVAL_REGION_UNKNOWN = "eval_region"
MAX_READ_BYTES = 2_000_000


def _base(evidence: Mapping[str, Evidence], source: str) -> Evidence | None:
    return next((ev for ev in evidence.values() if ev.kind == "frozen_manifest"
                 and ev.source == source and ev.locator == MANIFEST_LOCATOR), None)  # fmt: skip


def stored_manifest(
    evidence: Mapping[str, Evidence], source: str
) -> tuple[Evidence, FrozenManifest] | None:
    """The newest claim-seeded manifest built on the source's base manifest (file order),
    else the base (the first one stored)."""
    base = _base(evidence, source)
    if base is None:
        return None
    found = base
    for ev in evidence.values():
        if (
            ev.kind == "frozen_manifest"
            and ev.source == source
            and ev.locator.startswith(CLAIM_LOCATOR)
            and ev.links[:1] == (base.evidence_id,)
        ):
            found = ev  # fmt: skip
    return found, FrozenManifest.model_validate(found.content["manifest"])


def eval_region_unknown(path: str, claim_id: str) -> str:
    """The name of the Unknown for one claim whose metric source lies in a file frozen
    whole because its eval region was not located."""
    return f"{EVAL_REGION_UNKNOWN}:{path}:{claim_id}"


@dataclass(frozen=True)
class ClaimMetric:
    """What a claim's plan reads: its entrypoint and its metric source."""

    claim_id: str
    entrypoint: str
    metric_line_evidence_id: str
    pattern: str


@dataclass(frozen=True)
class ClaimSeeds:
    seeds: dict[str, dict[str, list[str]]]  # path -> seed text -> claim ids
    force_whole: dict[str, str]  # path -> why (a claim whose metric line was not identified)
    scope: dict[str, list[str]]  # path -> the claims whose metric source lies in it
    skipped: list[dict[str, Any]]  # lines not seeded (only training values) and why
    reads: dict[str, dict[str, SeedRead | None]] = field(default_factory=dict)  # path -> text
    # -> the placeholders the claims read (None: claims disagree on the line's placeholders)


def claim_seeds(plans: Sequence[ClaimMetric], evidence: Mapping[str, Evidence]) -> ClaimSeeds:
    """The seed lines of every plan's metric source and the placeholders each claim reads
    on them (rules/frozen.claim_seed_reads)."""
    seeds: dict[str, dict[str, list[str]]] = {}
    force: dict[str, str] = {}
    scope: dict[str, list[str]] = {}
    skipped: list[dict[str, Any]] = []
    reads: dict[str, dict[str, SeedRead | None]] = {}
    for pl in plans:
        mev = evidence.get(pl.metric_line_evidence_id)
        results = (mev.content.get("result") or []) if mev is not None else []
        lines = claim_seed_reads([r for r in results if isinstance(r, Mapping)], pl.pattern)
        kept = 0
        for path, line_no, sr in lines:
            text = sr.text
            if logs_only_training(text):
                skipped.append({"claim_id": pl.claim_id, "path": path, "line_no": line_no,
                                "line": text, "why": "logs only training values"})  # fmt: skip
                continue
            have = reads.setdefault(path, {})
            prev = have.get(text, sr)
            have[text] = (None if prev is None or prev.holes != sr.holes else
                          prev.model_copy(update={"indices": tuple(sorted(
                              {*prev.indices, *sr.indices}))}))  # fmt: skip
            cids = seeds.setdefault(path, {}).setdefault(text, [])
            if pl.claim_id not in cids:
                cids.append(pl.claim_id)
            scope.setdefault(path, [])
            if pl.claim_id not in scope[path]:
                scope[path].append(pl.claim_id)
            kept += 1
        if not lines:  # no line builds the plan's pattern: freeze the whole entrypoint
            force.setdefault(pl.entrypoint, f"claim {pl.claim_id}: no metric line builds its "
                                             "metric pattern")  # fmt: skip
            scope.setdefault(pl.entrypoint, [])
            if pl.claim_id not in scope[pl.entrypoint]:
                scope[pl.entrypoint].append(pl.claim_id)
        elif not kept:
            skipped[-1]["why"] += " (the claim reads only training values: nothing seeded)"
    return ClaimSeeds(seeds, force, scope, skipped, reads)


def _reader(root: Path) -> Any:
    def read(path: str) -> str | None:
        try:
            text, truncated = read_text(root, path, max_bytes=MAX_READ_BYTES)
        except (OSError, ValueError, UnsafePathError):
            return None
        return None if truncated else text

    return read


def _hasher(root: Path) -> Any:
    def sha(path: str) -> str | None:
        p = root / path
        if p.is_symlink() or not p.is_file():
            return None
        try:
            return hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            return None

    return sha


def repo_paths(root: Path) -> frozenset[str]:
    return frozenset(f.path for f in list_files(root) if not f.is_symlink)


def manifest_evidence(
    manifest: FrozenManifest, unlocated: Mapping[str, str], *, source: str, workflow_id: str
) -> Evidence:
    return make_evidence(
        kind="frozen_manifest",
        source=source,
        locator=MANIFEST_LOCATOR,
        content={"manifest": manifest.model_dump(mode="json"), "unlocated": dict(unlocated)},
        confidence="derived",
        authority="rule",
        links=(workflow_id,),
    )


def ensure_manifest(out: Path, store: RunStore) -> tuple[Evidence, FrozenManifest] | None:
    """The stored manifest of the latest source, else build + store it (module docstring).
    None when there is nothing to build from yet (no inventory, no subtask C, no clone)."""
    evidence = store.load_evidence()
    invs = [ev for ev in evidence.values() if ev.kind == "repo_file" and ev.locator == "inventory"]
    if not invs:
        return None
    source = invs[-1].source
    found = stored_manifest(evidence, source)
    if found is not None:
        return found
    wf = _workflow(evidence, source)
    repo_dir = Path(out) / "repo"
    if wf is None or not repo_dir.is_dir():
        return None
    train, evals, outputs = _c_inputs(wf)
    built = build_manifest(
        train_scripts=train,
        eval_scripts=evals,
        metric_outputs=outputs,
        repo_files=repo_paths(repo_dir),
        read=_reader(repo_dir),
        sha=_hasher(repo_dir),
    )
    ev = manifest_evidence(built.manifest, built.unlocated, source=source,
                           workflow_id=wf.evidence_id)  # fmt: skip
    store.append_evidence(ev)  # no claim is mapped yet: Unknowns open with the claim manifest
    return ev, built.manifest


def _workflow(evidence: Mapping[str, Evidence], source: str) -> Evidence | None:
    wfs = [ev for ev in evidence.values() if ev.kind == "workflow" and ev.source == source]
    return wfs[-1] if wfs else None


def _c_inputs(wf: Evidence) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    """subtask C's train scripts, eval scripts and (path, cited metric line) outputs."""
    c = wf.content
    outputs = [
        (str(m.get("path")), str((m.get("citation") or {}).get("quote", "")))
        for m in c.get("metric_outputs", ())
        if isinstance(m, Mapping)
    ]
    return ([str(p) for p in c.get("train_scripts", ())],
            [str(p) for p in c.get("eval_scripts", ())], outputs)  # fmt: skip


def ensure_claim_manifest(
    out: Path,
    store: RunStore,
    plans: Sequence[ClaimMetric],
    log: Callable[[str], None] = lambda s: None,
) -> tuple[Evidence, FrozenManifest] | None:
    """The claim-seeded manifest for these plans (module docstring): stored once per input
    digest; the stored manifest (base) when it cannot be built safely (logged)."""
    found = ensure_manifest(out, store)
    evidence = store.load_evidence()
    if found is None or not plans:
        return found
    source = found[0].source
    base_ev = _base(evidence, source)
    wf = _workflow(evidence, source)
    if base_ev is None or wf is None:
        return found
    cs = claim_seeds(plans, evidence)
    entrypoints = sorted({pl.entrypoint for pl in plans})
    digest = hashlib.sha256(canonical_json({
        "base": base_ev.evidence_id, "workflow": wf.evidence_id, "seeds": cs.seeds,
        "force_whole": cs.force_whole, "entrypoints": entrypoints,
        "reads": {p: {t: (r.model_dump(mode="json") if r else None) for t, r in v.items()}
                  for p, v in cs.reads.items()},
    }).encode("utf-8")).hexdigest()  # fmt: skip
    locator = f"{CLAIM_LOCATOR}:{digest[:16]}"
    stored = next((ev for ev in evidence.values() if ev.kind == "frozen_manifest"
                   and ev.source == source and ev.locator == locator), None)  # fmt: skip
    if stored is not None:
        _open_region_unknowns(store, stored)
        return stored_manifest(store.load_evidence(), source)
    base = FrozenManifest.model_validate(base_ev.content["manifest"])
    repo_dir = Path(out) / "repo"
    read, sha, files = _reader(repo_dir), _hasher(repo_dir), repo_paths(repo_dir)
    mism = integrity_mismatches(base, sha, read, files)
    if mism:
        log(f"frozen manifest: the clone no longer matches the reference manifest "
            f"({', '.join(m.path for m in mism)}); claim seeds not added")  # fmt: skip
        return found
    train, evals, outputs = _c_inputs(wf)
    cited = {(p, q.strip()) for p, q in outputs}  # subtask C's lines stay ordinary seeds
    seed_reads: dict[str, dict[str, SeedRead]] = {}
    for p, by_text in cs.reads.items():
        for t, sr in by_text.items():
            if sr is None:
                log(f"frozen manifest: {p}: claims read {t[:60]!r} with different placeholder "
                    "counts: the whole statement's slice is frozen")  # fmt: skip
            elif (p, t) not in cited:
                seed_reads.setdefault(p, {})[t] = sr
    built = build_manifest(
        train_scripts=[*train, *entrypoints],
        eval_scripts=evals,
        metric_outputs=[*outputs, *((p, t) for p in sorted(cs.seeds) for t in cs.seeds[p])],
        repo_files=files,
        read=read,
        sha=sha,
        force_whole=cs.force_whole,
        seed_reads=seed_reads,
    )
    dropped = manifest_covers(built.manifest, base)
    if dropped:
        log(f"frozen manifest: the claim-seeded manifest {dropped}; keeping the base")
        return found
    links = (base_ev.evidence_id, *sorted({pl.metric_line_evidence_id for pl in plans
                                           if pl.metric_line_evidence_id in evidence}))  # fmt: skip
    ev = make_evidence(
        kind="frozen_manifest",
        source=source,
        locator=locator,
        content={
            "manifest": built.manifest.model_dump(mode="json"),
            "unlocated": dict(built.unlocated),
            "seeds": cs.seeds,
            "scope": cs.scope,
            "skipped": cs.skipped,
            "whole_slice": {p: list(w) for p, w in sorted(built.fallbacks.items())},
        },
        confidence="derived",
        authority="rule",
        links=links,
    )
    store.append_evidence(ev)
    for item in cs.skipped:
        log(f"frozen manifest: not a seed ({item['claim_id']}): {item['path']}:"
            f"{item['line_no']} {item['line']} ({item['why']})")  # fmt: skip
    for path, whys in sorted(built.fallbacks.items()):
        for why in whys:
            log(f"frozen manifest: {path} {why} (the claim's read placeholder could not be "
                "mapped to an expression with confidence)")  # fmt: skip
    for path, why in sorted(built.unlocated.items()):
        claims = cs.scope.get(path) or []
        log(f"frozen manifest: {path} frozen whole ({why}); Unknown eval_region for "
            f"{claims or 'no claim (none reads a metric from it)'}")  # fmt: skip
    _open_region_unknowns(store, ev)
    _record_smoke_conflicts(store, ev, base, built.manifest, read, files, log)
    return ev, built.manifest


SMOKE_CONFLICT = "smoke_patch_in_claim_region"


def _record_smoke_conflicts(
    store: RunStore,
    manifest_ev: Evidence,
    base: FrozenManifest,
    claims: FrozenManifest,
    read: Callable[[str], str | None],
    files: Collection[str],
    log: Callable[[str], None],
) -> None:
    from reproducer.graph.nodes.critic import fold_critic_state  # critic imports this module

    evidence = store.load_evidence()
    stack = [(p.patch_id, p.diff) for p in fold_critic_state(evidence.values()).stack]
    if not stack:
        return
    approved = approved_eval_diffs(evidence, manifest_ev.source)
    scope = manifest_ev.content.get("scope") or {}
    for c in claim_region_conflicts(base, claims, stack, approved, read, files):
        store.append_evidence(make_evidence(
            kind="eval_integrity_fail",
            source=manifest_ev.source,
            locator=f"eval_integrity_fail:{SMOKE_CONFLICT}:{c.patch_id[:12]}:"
                    f"{manifest_ev.evidence_id[:12]}",
            content={"reason": SMOKE_CONFLICT, "patch_id": c.patch_id, "file": c.file,
                     "lines": list(c.lines), "detail": c.detail,
                     "claim_ids": list(scope.get(c.file) or ())},
            confidence="derived",
            authority="rule",
            links=(manifest_ev.evidence_id,),
        ))  # fmt: skip
        log(f"frozen manifest: smoke patch {c.patch_id[:12]} edits {c.file} lines "
            f"{list(c.lines)}, frozen only by the claim manifest ({c.detail}): "
            f"eval_integrity_fail {SMOKE_CONFLICT}; runs with it will not start")  # fmt: skip


def _open_region_unknowns(store: RunStore, ev: Evidence) -> None:
    """One Unknown per (file frozen whole, claim whose metric source lies in it)."""
    scope = ev.content.get("scope") or {}
    opened = {e.unknown_id for e in store.load_events() if isinstance(e, UnknownOpened)}
    for path in sorted(ev.content.get("unlocated") or {}):
        for cid in scope.get(path) or ():
            name = eval_region_unknown(path, str(cid))
            uid = unknown_id_for(name)
            if uid not in opened:
                store.append_event(UnknownOpened(unknown_id=uid, name=name, claim_ids=(str(cid),),
                                                 evidence_id=ev.evidence_id))  # fmt: skip
                opened.add(uid)


def workdir_mismatches(
    manifest: FrozenManifest,
    work: Path,
    *,
    approved: Sequence[str] = (),
    clone_dir: Path | None = None,
) -> tuple[Mismatch, ...]:
    """integrity_mismatches of a per-run working copy (clone + patches) against the expected
    state: the manifest + ONLY the approved eval diffs applied to the clone's texts."""
    work = Path(work)
    errors: tuple[Mismatch, ...] = ()
    if approved:
        if clone_dir is None:
            raise ValueError("approved eval diffs need the clone to compute the expected state")
        clone = Path(clone_dir)
        manifest, errors = expected_manifest(manifest, approved, _reader(clone), repo_paths(clone))
    mism = integrity_mismatches(manifest, _hasher(work), _reader(work), repo_paths(work))
    failed = {(m.path, m.kind) for m in errors}
    return (*errors, *(m for m in mism if (m.path, m.kind) not in failed))


def approved_eval_diffs(
    evidence: Mapping[str, Evidence], source: str
) -> dict[str, tuple[str, ...]]:
    """diff -> the eval files it touches, for every critic diff a human approved that edits
    evaluation code (patch_approved with eval_code)."""
    out: dict[str, tuple[str, ...]] = {}
    for ev in evidence.values():
        if ev.kind != "patch_approved" or ev.source != source:
            continue
        files = (ev.content.get("eval_code") or {}).get("files") or ()
        if files and ev.content.get("diff"):
            out[str(ev.content["diff"])] = tuple(str(f) for f in files)
    return out


def clone_reader(clone_dir: Path) -> Any:
    return _reader(Path(clone_dir))


# --- evidence ------------------------------------------------------------------------------


def patch_rejected_evidence(
    *,
    source: str,
    file: str,
    reason: RejectReason,
    detail: str,
    diff: str,
    origin: str,
    links: Sequence[str],
) -> Evidence:
    """A patch refused in code; nothing of it was applied. origin: critic | approval."""
    return make_evidence(
        kind="patch_rejected",
        source=source,
        locator=f"patch_rejected:{hashlib.sha256(diff.encode('utf-8')).hexdigest()[:12]}",
        content={
            "file": file,
            "reason": reason,
            "detail": detail,
            "diff": diff,
            "origin": origin,
        },  # fmt: skip
        confidence="derived",
        authority="rule",
        links=tuple(links),
    )


def patch_approved_evidence(
    *,
    request: Evidence,
    decision: Evidence,
    shared: Collection[str],
    claim_ids: Sequence[str],
    eval_code: Mapping[str, Any] | None = None,
) -> Evidence:
    """A human approved a critic patch to a shared file and / or evaluation code. eval_code:
    {files, reason, label, region} (region: {path, functions, ranges} of a region patch); the
    diff is kept so prepare_workdir / the integrity check accept exactly this change."""
    d = request.content.get("detail") or {}
    content: dict[str, Any] = {
        "file": d.get("file"),
        "shared": sorted(shared),
        "approver": decision.source,
        "decision_id": decision.evidence_id,
        "claim_ids": list(claim_ids),
        "diff": d.get("diff"),
    }
    if eval_code:
        content["eval_code"] = {k: v for k, v in eval_code.items() if k != "traceback"}
    return make_evidence(
        kind="patch_approved",
        source=request.source,
        locator=f"patch_approved:{request.evidence_id[:12]}",
        content=content,
        confidence="derived",
        authority="rule",
        links=(request.evidence_id, decision.evidence_id),
    )


def integrity_reason(mismatches: Sequence[Mismatch]) -> str:
    """The run's reason code: approved_diff_not_applicable when an approved eval diff does not
    apply (nothing else can be checked), else the first mismatch's."""
    reasons = [m.reason for m in mismatches if m.reason]
    if "approved_diff_not_applicable" in reasons:
        return "approved_diff_not_applicable"
    return reasons[0] if reasons else "eval_code_changed"


def eval_integrity_fail_evidence(
    *,
    source: str,
    claim_id: str,
    run_id: str,
    run_digest: str,
    mismatches: Sequence[Mismatch],
    links: Sequence[str],
) -> Evidence:
    pids = [m.patch_id for m in mismatches if m.patch_id]
    return make_evidence(
        kind="eval_integrity_fail",
        source=source,
        locator=f"eval_integrity_fail:{run_id}",
        content={
            "claim_id": claim_id,
            "run_id": run_id,
            "run_digest": run_digest,
            "reason": integrity_reason(mismatches),
            **({"patch_id": pids[0]} if pids else {}),
            "mismatches": [m.as_content() for m in mismatches],
        },
        confidence="observed",
        authority="execution",
        links=tuple(links),
    )
