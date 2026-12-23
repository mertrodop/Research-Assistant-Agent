"""Shared runs and output selectors (D65): what our notebook runs produced, checked by code.

A notebook that computes a whole results table runs once for all its claims. Per notebook the
newest of our runs (smoke or full run) with outputs is the "real run" an LLM-proposed selector
is checked against (domain/output_selector.py); the check is stored as output_selector
evidence (rule, derived). An eval-only notebook (subtask C names no train script) whose smoke
executed every code cell without an error is reused as the claims' run (smoke_reused_as_run).
Only reads stored evidence and our own run directories; never executes anything."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reproducer.domain.contracts import OutputSelector, ResultClaim
from reproducer.domain.evidence import Evidence, make_evidence, without_system
from reproducer.domain.notebook import cell_error
from reproducer.domain.output_selector import (
    RunOutputs,
    SelectorTerms,
    check_selector,
    matching_selectors,
    notebook_computes,
    prompt_lines,
    run_outputs,
    selector_terms,
)

NOTEBOOK_METRICS = "notebook_metrics.txt"  # written by smoke.run_smoke next to run.log
SELECTOR_UNKNOWN = "output_selector_{claim_id}"
AMBIGUOUS_UNKNOWN = "ambiguous_selector_{claim_id}"
NOTEBOOK_INCOMPLETE = "notebook_incomplete"  # a claim no output of a partial run names
NOTEBOOK_RUN_KIND = "notebook_run"  # the whole notebook run once before plan (execution)
RUN_KINDS = ("smoke_result", NOTEBOOK_RUN_KIND)


@dataclass(frozen=True)
class NotebookRun:
    notebook: str
    evidence: Evidence  # the smoke_result (or run_result) of that execution
    run_id: str
    run_dir: Path
    metric_text: str
    outputs: RunOutputs
    passed: bool
    whole: bool  # exit 0, not timed out, every code cell executed, no error output
    # blind selection: the selector NAMES the prompt may list (values never leave `outputs`)
    selector_names: tuple[str, ...] = ()
    terms: SelectorTerms | None = None  # D72: the claim terms the names were built with

    @property
    def full_run(self) -> bool:
        """The whole notebook ran once before plan (notebook_run evidence)."""
        return self.evidence.kind == NOTEBOOK_RUN_KIND

    @property
    def partial(self) -> bool:
        """A whole-notebook run that did not finish (non-zero exit, timeout, or a code cell
        not executed): its outputs are offered, a value read from them is partial_run."""
        return self.full_run and not self.whole

    def ended(self) -> str:
        c = self.evidence.content
        if c.get("timed_out"):
            return f"timed out after {float(c.get('duration_s') or 0):.0f} s"
        return f"exit {c.get('exit_code')}"


def executed_notebook(run_dir: Path) -> Mapping[str, Any] | None:
    """The executed notebook papermill wrote for one of our runs (None: absent/unreadable)."""
    return _read_json(run_dir / "out" / "executed.ipynb")


def whole_notebook_executed(executed: Mapping[str, Any] | None) -> bool:
    """Every code cell of the executed notebook ran (execution_count set) and none failed."""
    if executed is None or cell_error(executed) is not None:
        return False
    cells = [c for c in executed.get("cells") or () if c.get("cell_type") == "code"
             and "".join(c.get("source") or "").strip()]  # fmt: skip
    return bool(cells) and all(c.get("execution_count") is not None for c in cells)


def _read_json(path: Path) -> Mapping[str, Any] | None:
    try:
        data = json.loads(path.read_text(errors="replace"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, Mapping) else None


def stored_claims(evidence: Mapping[str, Evidence]) -> list[ResultClaim]:
    """Every paper claim of the store (first record per claim_id), for selector terms."""
    out: dict[str, ResultClaim] = {}
    for ev in evidence.values():
        if ev.kind == "paper_claim":
            c = ResultClaim.model_validate({**without_system(ev.content), "location": ev.locator})
            out.setdefault(c.claim_id, c)
    return list(out.values())


def store_terms(evidence: Mapping[str, Evidence]) -> SelectorTerms | None:
    """D72 selector terms of the store's claims (None without claims: plain labels)."""
    claims = stored_claims(evidence)
    return selector_terms(claims) if claims else None


def notebook_run_of(ev: Evidence, root: Path, terms: SelectorTerms | None = None
                    ) -> NotebookRun | None:  # fmt: skip
    """The notebook run a smoke_result (or a pre-plan notebook_run) records, None when it is
    not a notebook run or its outputs are gone."""
    c = ev.content
    nb = c.get("notebook")
    if ev.kind not in RUN_KINDS or not isinstance(nb, Mapping) or not c.get("log_ref"):
        return None
    run_dir = (root / str(c["log_ref"])).parent
    try:
        text = (run_dir / NOTEBOOK_METRICS).read_text(errors="replace")
    except OSError:
        return None
    ok = c.get("exit_code") == 0 and not c.get("timed_out")
    executed = _read_json(run_dir / "out" / "executed.ipynb")
    outputs = run_outputs(text, executed=executed, terms=terms)  # D72 structure names
    return NotebookRun(
        notebook=str(nb.get("path")),
        evidence=ev,
        run_id=run_dir.name,
        run_dir=run_dir,
        metric_text=text,
        outputs=outputs,
        passed=bool(c.get("passed")) and ok,
        whole=ok and whole_notebook_executed(executed),
        selector_names=outputs.selector_names(),
        terms=terms,
    )


def notebook_runs(evidence: Mapping[str, Evidence], root: Path) -> dict[str, NotebookRun]:
    """notebook path -> the newest of our runs of it with outputs (a pre-plan whole-notebook
    run first, then a passed one)."""
    best: dict[str, NotebookRun] = {}
    terms = store_terms(evidence)
    for ev in evidence.values():  # evidence order = append order: later wins
        run = notebook_run_of(ev, root, terms)
        if run is None:
            continue
        prev = best.get(run.notebook)
        if prev is None or (run.full_run, run.passed) >= (prev.full_run, prev.passed):
            best[run.notebook] = run
    return best


def selectors_prompt(runs: Mapping[str, NotebookRun]) -> str:
    """The prompt section listing every selector our runs can answer."""
    if not runs:
        return ""
    lines = [
        "\n\n## Notebook run outputs (from our own runs; output selectors)",
        "A claim that no flag selects (a notebook computing a whole table in one run) gets",
        '"claim_args": [] and "output_selector": {"notebook": "<notebook path>", "selector":',
        '"<one selector below, copied exactly without the backticks and value>", "conversion":',
        '"identity" or another allowed',
        'conversion}, and NO "metric". Pick the selector whose key names the claim\'s dataset,',
        "model and metric. Only names are listed (no values): code checks the selector against",
        "the run by these terms; a claim two selectors match is not planned.",
    ]
    for nb, run in runs.items():
        lines.append(f"### {nb} (run {run.run_id}, {'complete' if run.whole else 'partial'})")
        lines += prompt_lines(nb, run.selector_names)
    return "\n".join(lines)


SELECTOR_CONFLICT = "selector_conflict_{claim_id}"  # D72: label vs heading / code datasets
Guard = tuple[str, str]  # (incomplete | ambiguous | other, reason)


def producing(run: NotebookRun | None, claim: ResultClaim, claims: Sequence[ResultClaim]) -> bool:
    """The run has an output naming the claim by terms (a conflicted name does not count)."""
    return run is not None and any(
        m not in run.outputs.conflicts for m in matching_selectors(claim, claims, run.outputs)
    )


def protocol_guard(
    claim: ResultClaim, claims: Sequence[ResultClaim], notebook: str,
    runs: Mapping[str, NotebookRun], views: Mapping[str, str],
) -> Guard | None:  # fmt: skip
    """D72 protocol guard. The notebooks whose code computes the claim's metric on its
    dataset (output_selector.notebook_computes) are the only ones the claim's value may come
    from: one of them without an output naming the claim -> the claim waits (incomplete),
    never taking another notebook's value; two of them with such outputs -> ambiguous; a
    selector into another notebook -> other. None: no such notebook, or the selector's
    notebook is the one."""
    protocol = [nb for nb, view in views.items() if notebook_computes(view, claim)]
    if not protocol:
        return None
    have = [nb for nb in protocol if producing(runs.get(nb), claim, claims)]
    waiting = [nb for nb in protocol if nb not in have]
    if waiting:
        state = ", ".join(f"{nb}: " + ("no run" if runs.get(nb) is None
                                       else "partial run" if runs[nb].partial else "run")
                          for nb in waiting)  # fmt: skip
        return ("incomplete", f"{NOTEBOOK_INCOMPLETE}: {state} computes {claim.metric} on "
                f"{claim.dataset} and has no output naming the claim yet; the claim waits "
                "for it and never takes another notebook's value")  # fmt: skip
    if len(have) > 1:
        return ("ambiguous", f"ambiguous: {have} each produce an output naming the claim")
    if notebook not in protocol:
        return ("other", f"protocol: {notebook} does not compute {claim.metric} on "
                f"{claim.dataset}; the value must come from {protocol}")  # fmt: skip
    return None


def selector_evidence(
    sel: OutputSelector,
    claim: ResultClaim,
    claims: Sequence[ResultClaim],
    run: NotebookRun | None,
    *,
    source: str,
    links: Sequence[str],
    resolved_cell: int | None = None,
    guard: Guard | None = None,
) -> Evidence:
    """output_selector evidence: code's check of the selector against the notebook's run.
    resolved_cell: the cell a valid human answer to selector_conflict_<claim_id> cites (D72);
    guard: protocol_guard's verdict (it overrides the check)."""
    ambiguous: bool = False
    conflict = False
    candidates: tuple[str, ...] = ()
    incomplete = False
    if run is None:
        ok, value, reason = False, None, f"no run of {sel.notebook} has outputs yet"
    else:
        chk = check_selector(sel.selector, claim, claims, run.outputs, resolved_cell)
        ok, value, reason = chk.ok, chk.value, chk.reason
        ambiguous, candidates, conflict = chk.ambiguous, chk.candidates, chk.conflict
        if not ok and run.partial and not matching_selectors(claim, claims, run.outputs):
            # the run stopped before any output naming the claim (by terms): not a bad
            # selector, a missing value
            incomplete = True
            reason = (f"{NOTEBOOK_INCOMPLETE}: run {run.run_id} {run.ended()} before an "
                      f"output naming the claim ({reason})")  # fmt: skip
    if guard is not None:  # D72 protocol guard
        ok, value, conflict = False, None, False
        incomplete, ambiguous = guard[0] == "incomplete", guard[0] == "ambiguous"
        reason = guard[1]
    return make_evidence(
        kind="output_selector",
        source=source,
        locator=f"output_selector:{claim.claim_id}",
        content={
            "claim_id": claim.claim_id,
            "notebook": sel.notebook,
            "selector": sel.selector,
            "conversion": sel.conversion,
            "ok": ok,
            "value": value,
            "reason": reason,
            "ambiguous": ambiguous,
            "candidates": list(candidates),
            "run_evidence_id": None if run is None else run.evidence.evidence_id,
            "run_id": None if run is None else run.run_id,
            # additive: a value from a whole-notebook run that did not finish
            **({"partial_run": True} if ok and run is not None and run.partial else {}),
            **({NOTEBOOK_INCOMPLETE: True} if incomplete else {}),
            **({"conflict": True} if conflict else {}),
            **({"resolved_cell": resolved_cell} if resolved_cell is not None else {}),
        },
        confidence="derived",
        authority="rule",
        links=[*links, *([run.evidence.evidence_id] if run is not None else [])],
    )


CONFLICT_LIFT = "selector_conflict"
# unknown kinds a human answers by citing a cell (D72; group answers): kind -> name format
SELECTOR_ANSWER_KINDS = {"selector_conflict": SELECTOR_CONFLICT,
                         "ambiguous_selector": AMBIGUOUS_UNKNOWN}  # fmt: skip
CONFLICT_NOTE_RE = re.compile(r"^\s*(?P<path>[^\s:]+):(?P<line>\d+)\b")
HUMAN_CLI = "human:cli"


def selector_answer_evidence(
    kind: str, claim_ids: Sequence[str], path: str, line: int, note: str,
    claims_glob: str | None = None,
) -> Evidence:  # fmt: skip
    """ONE human_input answering the open <kind>_<claim_id> Unknowns of claim_ids (kind:
    selector_conflict | ambiguous_selector) by citing a code-view line `<nb>:<line>` of the
    cell that computes them. It counts per claim only after code checked the citation
    (selector_answer_checks)."""
    if kind not in SELECTOR_ANSWER_KINDS:
        raise ValueError(f"unknown kind {kind!r}: expected one of {sorted(SELECTOR_ANSWER_KINDS)}")
    ids = sorted(dict.fromkeys(claim_ids))
    single = SELECTOR_ANSWER_KINDS[kind].format(claim_id=ids[0]) if len(ids) == 1 else None
    return make_evidence(
        kind="human_input", source=HUMAN_CLI,
        locator=f"lift:{single or f'{kind}:{claims_glob}'}",
        content={"unknown": single or kind, "value": f"{path}:{line}", "note": note,
                 "lift": kind, "unknown_kind": kind, "claim_ids": ids, "path": path,
                 "line": line, **({"claims": claims_glob} if claims_glob else {})},
        confidence="observed", authority="human",
    )  # fmt: skip


def conflict_answer_evidence(claim_id: str, path: str, line: int, note: str) -> Evidence:
    """`answer selector_conflict_<claim_id> --note "<nb>:<line> ..."` (one claim)."""
    return selector_answer_evidence(CONFLICT_LIFT, [claim_id], path, line, note)


def selector_answer_checks(
    evidence: Mapping[str, Evidence], views: Mapping[str, str],
    runs: Mapping[str, NotebookRun], claims: Sequence[ResultClaim],
) -> tuple[dict[str, tuple[str, int]], list[Evidence]]:  # fmt: skip
    """Code's check of each human answer citing a cell (validated like the repo_mismatch
    lift), claim by claim: valid iff the cited path is a notebook entrypoint (its code view
    is known), the line is a code-view line inside one of its cells, and that cell's output
    in the notebook's newest run holds a selector naming the claim by terms. Returns claim_id
    -> (notebook, cell) of the newest valid answer, and one selector_conflict_lift record per
    (answer, claim). Automated answers (not human:cli) and retracted ones never count."""
    from reproducer.domain.notebook import cell_of_line

    by_id = {c.claim_id: c for c in claims}
    recs = list(evidence.values())
    gone = {str(ev.content.get("retracts")) for ev in recs if ev.kind == "answer_retracted"}
    cells: dict[str, tuple[str, int]] = {}
    checks: list[Evidence] = []
    for ans in recs:
        c = ans.content
        kind = c.get("unknown_kind", c.get("lift"))
        if (ans.kind != "human_input" or ans.authority != "human" or ans.source != HUMAN_CLI
                or kind not in SELECTOR_ANSWER_KINDS or ans.evidence_id in gone):  # fmt: skip
            continue
        path, line = str(c.get("path")), c.get("line")
        ids = c.get("claim_ids") or ([c["claim_id"]] if c.get("claim_id") else [])
        view = views.get(path)
        run = runs.get(path)
        for cid in ids:
            claim = by_id.get(str(cid))
            cell = None
            ok = False
            if claim is None:
                why = f"{cid} is not a claim of the store"
            elif view is None:
                why = f"{path} is not a notebook entrypoint of the repo"
            elif not isinstance(line, int) or not 1 <= line <= len(view.splitlines()):
                why = (f"line {line} is out of range ({path} code view has "
                       f"{len(view.splitlines())})")  # fmt: skip
            elif (cell := cell_of_line(view, line)) is None:
                why = f"{path}:{line} is a cell header, not a line of a cell"
            elif run is None:
                why = f"no run of {path} has outputs yet"
            else:
                held = [m for m in matching_selectors(claim, claims, run.outputs)
                        if run.outputs.cells.get(m) == cell]  # fmt: skip
                ok = bool(held)
                why = (f"{path}:{line} is in cell {cell}, whose output holds {held}" if ok
                       else f"{path}:{line} is in cell {cell}, whose output in run "
                            f"{run.run_id} holds no selector naming {cid}")  # fmt: skip
            if ok:
                cells[str(cid)] = (path, int(cell))  # type: ignore[arg-type]
            checks.append(make_evidence(
                kind="selector_conflict_lift", source=ans.source, locator=f"lift:{cid}",
                content={"claim_id": cid, "unknown_kind": kind, "answer_id": ans.evidence_id,
                         "notebook": path, "line": line, "cell": cell, "valid": ok,
                         "reason": why},
                confidence="derived", authority="rule", links=(ans.evidence_id,),
            ))  # fmt: skip
    return cells, checks


def selector_observed_evidence(check: Evidence) -> Evidence:
    """What our run produced for a validated selector (execution, observed): the selector is
    one numeric output of that run; links the output_selector check and the run. It resolves
    the claim's output_selector_ / ambiguous_selector_ Unknown."""
    c = check.content
    return make_evidence(
        kind="selector_observed", source=check.source,
        locator=f"selector_observed:{c['claim_id']}",
        content={"claim_id": c["claim_id"], "notebook": c["notebook"],
                 "selector": c["selector"], "run_evidence_id": c["run_evidence_id"],
                 "run_id": c["run_id"], "output_selector_evidence_id": check.evidence_id},
        confidence="observed", authority="execution",
        links=[check.evidence_id, *([c["run_evidence_id"]] if c.get("run_evidence_id") else [])],
    )  # fmt: skip


def eval_only(evidence: Mapping[str, Evidence], source: str, notebook: str) -> bool:
    """Subtask C's workflow names no train script (or not this notebook as one)."""
    wf = [ev for ev in evidence.values() if ev.kind == "workflow" and ev.source == source]
    if not wf:
        return False
    train = wf[-1].content.get("train_scripts") or []
    return notebook not in train and not train


def claims_without_candidates(
    runs: Mapping[str, NotebookRun], claims: Sequence[ResultClaim]
) -> list[str]:
    """Claims no selector of any stored notebook run matches by terms (dataset, model terms,
    metric): a whole-notebook run before plan is needed for them."""
    return [
        c.claim_id for c in claims
        if not any(matching_selectors(c, claims, r.outputs) for r in runs.values())
    ]  # fmt: skip


def prerun_targets(evidence: Mapping[str, Evidence], source: str,
                   notebooks: Sequence[str]) -> list[str]:  # fmt: skip
    """The notebook entrypoints subtask C names as eval or train scripts (C's order): the
    notebooks that compute results (others, e.g. table / plot notebooks reading the repo's
    shipped results, never run before plan)."""
    wf = [ev for ev in evidence.values() if ev.kind == "workflow" and ev.source == source]
    if not wf:
        return []
    c = wf[-1].content
    named = [*(c.get("eval_scripts") or []), *(c.get("train_scripts") or [])]
    return [nb for nb in dict.fromkeys(named) if nb in notebooks]
