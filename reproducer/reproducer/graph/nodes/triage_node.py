"""triage node (D59): the code-only triage after configure, before env / data / smoke.

Writes, per current spec (records stamped with its digest):
  api_model_required  a claim's own setting/metric names a closed API model and the repo
                      declares no local LM package (a setup field naming one: paper reason)
  repo_mismatch       per claim: subtask B/C evidence misses its metric / defined method
  compute_estimate    per claim: params x min bytes lower bound, then the regime's need,
                      against nvidia-smi's GPU memory (deps["gpu_query"]); out of reach ->
                      a compute_out_of_reach triage record
When every claim is blocked the paper outcome becomes blocked and the graph ends here
(setup_status triaged): nothing of the repo is built or run. No LLM call.

A repo_mismatch a person lifted (`answer <claim_id> --note "<path:line> implements <m>"`) is
re-checked here against the clone at its commit: the cited file must be a regular file of the
inventory and the line within it. The verdict is a triage_lift record; a valid one makes the
finding stop counting (it stays in the log). A lift that unblocks the last blocked claim of
a blocked paper writes a runnable outcome (same spec digest, superseding the blocked one).
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from reproducer.domain.contracts import SetupField
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.inventory import RepoInventory
from reproducer.domain.ledger import (
    default_tolerance_from_env,
    stored_tolerance_evidence,
    tolerance_evidence,
)
from reproducer.domain.triage import (
    LIFTABLE,
    SEARCHED_KINDS,
    ComputeEstimate,
    api_findings,
    compute_check,
    compute_finding,
    compute_inputs,
    current_spec_digest,
    finding_evidence,
    is_human_lift,
    latest_outcome,
    ordered,
    outcome_evidence,
    repo_mismatch,
    stored_claim_triage,
    stored_findings,
)
from reproducer.graph.nodes.orchestrator import (
    paper_claims,
    paper_setup_evidence,
    repo_evidence,
)
from reproducer.providers.git import read_text

TRIAGE_NODE = "triage"
_RESULT = "result"


def repo_packages(repo: Mapping[str, Evidence]) -> set[str]:
    """Package names the repo declares: subtask A's env_spec packages + README versions."""
    names: set[str] = set()
    for ev in repo.values():
        if ev.kind == "env_spec" and ev.locator.startswith("subtask:"):
            names |= {str(p["name"]) for p in ev.content.get("packages") or ()
                      if isinstance(p, Mapping) and p.get("name")}  # fmt: skip
        elif ev.content.get("parser") == "versions":
            names |= {str(r["package"]) for r in ev.content.get(_RESULT) or ()
                      if isinstance(r, Mapping) and r.get("package")}  # fmt: skip
    return names


def searched_evidence(repo: Mapping[str, Evidence]) -> list[tuple[str, Mapping[str, Any]]]:
    """What repo_mismatch searches: subtask B (entrypoints) / C (workflow) evidence and the
    metric-line scans they cite."""
    return [(ev.evidence_id, ev.content) for ev in repo.values()
            if ev.kind in SEARCHED_KINDS or ev.content.get("parser") == "metric_lines"]  # fmt: skip


_BNB_IMPORT = re.compile(r"^\s*(?:import|from)\s+bitsandbytes\b", re.M)


def repo_quantization(
    packages: set[str], inv: RepoInventory, read: Callable[[str], str | None]
) -> tuple[int | None, str]:
    """(4 | 8 | None, where): the repo declares bitsandbytes (package or import) and a Python
    file passes load_in_4bit / load_in_8bit."""
    texts = {p: t for p in inv.python_files if (t := read(p)) is not None}
    bnb = "bitsandbytes" in {p.lower() for p in packages} or any(
        _BNB_IMPORT.search(t) for t in texts.values())  # fmt: skip
    if not bnb:
        return None, ""
    for bits in (4, 8):
        hit = next((p for p, t in texts.items() if f"load_in_{bits}bit" in t), None)
        if hit is not None:
            return bits, f"{hit}: load_in_{bits}bit"
    return None, ""


def code_view(inv: RepoInventory, repo_dir: Path) -> dict[str, str]:
    """path -> text of every .py file and notebook (its code view, domain/notebook.py) the
    inventory lists, read from the clone; unreadable files are left out."""
    out: dict[str, str] = {}
    for f in inv.files:
        if f.path.endswith((".py", ".ipynb")):
            try:
                out[f.path] = read_text(repo_dir, f.path)[0]
            except (ValueError, OSError):
                continue
    return out


def _reader(repo_dir: Path) -> Callable[[str], str | None]:
    def read(rel: str) -> str | None:
        try:
            return (repo_dir / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    return read


def compute_estimate_evidence(
    est: ComputeEstimate, source: str, claim_ev: Evidence, spec_digest: str | None
) -> Evidence:
    return make_evidence(kind="compute_estimate", source=source,
                         locator=f"compute:{est.claim_id}",
                         content={**est.model_dump(mode="json"), "spec_digest": spec_digest},
                         confidence="derived", authority="rule",
                         links=(claim_ev.evidence_id,))  # fmt: skip


def post_configure_triage(
    evidence: Mapping[str, Evidence], repo_dir: Path, gpu_memory_mb: int | None
) -> list[Evidence]:
    """The records of the triage after configure (pure but for reading repo files; raises
    ValueError without an inventory)."""
    source, inv, repo = repo_evidence(evidence)
    digest = current_spec_digest(evidence.values())
    claims = paper_claims(evidence)
    setup = [SetupField(name=str(ev.content["name"]), value=ev.content.get("value"),
                        location=ev.locator, quote=str(ev.content.get("quote") or ""))
             for ev in paper_setup_evidence(evidence).values()]  # fmt: skip
    packages = repo_packages(repo)
    ids = {cid: ev.evidence_id for cid, (_, ev) in claims.items()}
    findings = api_findings([c for c, _ in claims.values()], setup, packages)
    searched = searched_evidence(repo)
    code = code_view(inv, repo_dir)
    findings += [f for c, _ in claims.values()
                 if (f := repo_mismatch(c, searched, code)) is not None]  # fmt: skip
    out = [finding_evidence(f, source, ids, digest) for f in findings]
    quant, where = repo_quantization(packages, inv, _reader(repo_dir))
    for claim, claim_ev in claims.values():
        params, bpp, regime = compute_inputs(claim, setup)
        est = compute_check(claim.claim_id, params, bpp, regime, gpu_memory_mb,
                            quantization=quant)  # fmt: skip
        if quant is not None:
            est = est.model_copy(update={"min_precision_source":
                                         f"{est.min_precision_source}; {where}"})  # fmt: skip
        est_ev = compute_estimate_evidence(est, source, claim_ev, digest)
        out.append(est_ev)
        if (f := compute_finding(est, est_ev.evidence_id)) is not None:
            out.append(finding_evidence(f, source, ids, digest))
    return out


def check_lifts(evidence: Mapping[str, Evidence], repo_dir: Path) -> list[Evidence]:
    """triage_lift verdicts for the human lifts of current repo_mismatch findings: valid iff the
    cited path is a regular (non-symlink) inventory file at the clone's commit, inside the
    clone, and 1 <= line <= its line count. Automated answers are never considered."""
    try:
        _, inv, _ = repo_evidence(evidence)
    except ValueError:
        return []
    recs = list(evidence.values())
    current = {f.claim_ids[0]: fid for fid, f in stored_findings(recs, include_lifted=True)
               if f.reason in LIFTABLE and f.claim_ids}  # fmt: skip
    files = {f.path for f in inv.files if not f.is_symlink}
    gone = {str(ev.content.get("retracts")) for ev in recs if ev.kind == "answer_retracted"}
    root = repo_dir.resolve()
    out = []
    for ans in recs:
        if not is_human_lift(ans) or ans.evidence_id in gone:
            continue
        c = ans.content
        cid, path, line = str(c.get("claim_id")), str(c.get("path")), c.get("line")
        fid = current.get(cid)
        if fid is None or fid not in ans.links:
            continue  # lifts another spec's finding: not this one
        target = (root / path).resolve()
        if path not in files:
            ok, why = False, f"{path} is not a file of the repo at commit {inv.commit[:12]}"
        elif root not in target.parents or not target.is_file():
            ok, why = False, f"{path} is not a regular file in the clone"
        else:
            with open(target, "rb") as fh:
                n = sum(1 for _ in fh)
            ok = isinstance(line, int) and 1 <= line <= n
            why = (f"{path}:{line} is within the file ({n} lines)" if ok
                   else f"line {line} is out of range ({path} has {n} lines)")  # fmt: skip
        out.append(make_evidence(
            kind="triage_lift", source=ans.source, locator=f"lift:{cid}",
            content={"claim_id": cid, "finding_id": fid, "answer_id": ans.evidence_id,
                     "path": path, "line": line, "commit": inv.commit, "valid": ok,
                     "reason": why, "method": c.get("method")},
            confidence="derived", authority="rule", links=(fid, ans.evidence_id),
        ))  # fmt: skip
    return out


def unblocked_outcome(evidence: Mapping[str, Evidence], source: str) -> Evidence | None:
    """A runnable outcome when the latest outcome of the current spec says blocked but some
    claim no longer is (a valid lift); None otherwise."""
    records = list(evidence.values())
    last = latest_outcome(records)
    claims = paper_claims(evidence)
    if last is None or last.content.get("outcome") != "blocked" or not claims:
        return None
    if all(stored_claim_triage(records, cid)[0] for cid in claims):
        return None
    lifts = [ev.evidence_id for ev in records
             if ev.kind == "triage_lift" and ev.content.get("valid") is True]  # fmt: skip
    return outcome_evidence("runnable", (), "a human lifted a triage finding (triage_lift)",
                            source, current_spec_digest(records), lifts,
                            last.evidence_id)  # fmt: skip


def blocked_outcome(evidence: Mapping[str, Evidence], source: str) -> Evidence | None:
    """A paper outcome 'blocked' with every current reason, when every claim is blocked and the
    latest outcome does not already say so; None otherwise."""
    claims = paper_claims(evidence)
    records = list(evidence.values())
    if not claims or not all(stored_claim_triage(records, cid)[0] for cid in claims):
        return None
    found = stored_findings(records)
    reasons = ordered(f.reason for _, f in found)
    last = latest_outcome(records)
    if last is not None and (last.content.get("outcome"), tuple(last.content.get("reasons", ()))
                             ) == ("blocked", reasons):  # fmt: skip
        return None
    text = f"every claim blocked by triage ({', '.join(reasons)})"
    return outcome_evidence("blocked", reasons, text, source,
                            current_spec_digest(records), [i for i, _ in found],
                            None if last is None else last.evidence_id)  # fmt: skip


def triage_node(state: Mapping[str, Any], deps: Mapping[str, Any]) -> dict[str, Any]:
    """Graph node (see the module docstring). deps: store, gpu_query (optional: without it the
    GPU memory is unknown and compute never blocks)."""
    store = deps["store"]
    evidence = store.load_evidence()
    default_abs = default_tolerance_from_env(deps.get("env", os.environ))
    for claim, claim_ev in paper_claims(evidence).values():  # pre-registered before anything
        if stored_tolerance_evidence(evidence, claim) is None:  # (as the orchestrator does)
            store.append_evidence(tolerance_evidence(claim, claim_evidence_id=claim_ev.evidence_id,
                                                     source=claim_ev.source,
                                                     default_abs=default_abs))  # fmt: skip
    evidence = store.load_evidence()
    gpu = deps["gpu_query"]() if deps.get("gpu_query") is not None else None
    try:
        records = post_configure_triage(evidence, Path(state["out_dir"]) / "repo",
                                        gpu.memory_mb if gpu is not None else None)  # fmt: skip
    except ValueError:  # no inventory: nothing to triage against
        return {}
    for ev in records:
        store.append_evidence(ev)
    evidence = store.load_evidence()
    for ev in check_lifts(evidence, Path(state["out_dir"]) / "repo"):
        store.append_evidence(ev)
    evidence = store.load_evidence()
    source = repo_evidence(evidence)[0]
    claims, recs = paper_claims(evidence), list(evidence.values())
    if not claims or not all(stored_claim_triage(recs, cid)[0] for cid in claims):
        if (up := unblocked_outcome(evidence, source)) is not None:
            store.append_evidence(up)
        return {}  # some claim may still run: env / data / smoke go on
    outcome = blocked_outcome(evidence, source)
    if outcome is not None:
        store.append_evidence(outcome)
    reasons = ordered(f.reason for _, f in stored_findings(recs))
    return {"setup_status": "triaged", "stop_reason": "triaged",
            "stop_detail": f"every claim blocked by triage ({', '.join(reasons)})"}  # fmt: skip
