"""Orchestrator node (M3-S1b): one gated LLM call maps the paper's claims onto the repo, code
validates the mapping and builds one RunPlan per claim.

Order of work (every step but the LLM call is deterministic code):
  1. tolerance evidence for every claim (pre-registration: before the mapping and any run)
  2. target: entrypoint, its argparse spec and its verified commands, picked by code (the
     train script of subtask B's verified example, else the first entrypoint with a verified
     command; it must have metric lines). Per claim, code picks the verified command sharing
     the most claim_args (ties: the first; B's example first)
  3. '<entrypoint>#train_config' evidence: optimizer / scheduler / lr lines of the entrypoint
     and the local modules it imports (domain/train_config.py)
  4. input digest (paper claims + setup, repo source, ids of the evidence used). A stored
     claim_mapping with the same digest is reused (re-validated, no LLM call) unless replan.
     Otherwise gated_call(ClaimMapping): the LLM names claim flags, setup fields, the metric
     line and a conversion, and checks the non-flag setup fields against cited repo lines. It
     never writes a hyperparameter value: build_run_plan copies them from paper evidence.
  4b. plan digest = the input digest when no unknown is resolved and no lesson is applied,
     else sha256(input digest + the resolved unknowns' values and resolving evidence ids +
     the ids of the applied Reflexion lessons (lesson_applied evidence)). Applied arg /
     eval_protocol changes are folded into the plans by build_run_plan (LessonOverride).
     A human answer (or any other resolution) or an applied lesson therefore yields new run
     plans (build_run_plan uses the resolved value instead of the assumption) WITHOUT a new
     LLM call: the mapping digest is unchanged.
     run_plan evidence carries the plan digest; the current plan = newest for it.
  5. claim_mapping evidence (authority llm), then per claim: build_run_plan -> run_plan
     evidence (authority rule) with the rendered command, notes and Deviations (inconsistent
     setup checks; fidelity inferred), then Assumption events for the open unknowns the plan
     depends on (skipped if resolved or already recorded).
Repo code is only read (ast / text), never imported or executed.
"""

from __future__ import annotations

import ast
import hashlib
import math
import os
import posixpath
import re
import shlex
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reproducer.domain.architecture import ArchCheck, check_architecture
from reproducer.domain.contracts import (
    ArgOption,
    ClaimMap,
    ClaimMapping,
    ResultClaim,
    RunPlan,
    appears_in,
    command_values,
    find_option,
    metric_line_of,
    parse_arg_value,
)
from reproducer.domain.data_plan import KNOWN_DATASETS, normalize_dataset_name
from reproducer.domain.data_scan import load_dataset_calls
from reproducer.domain.env_rules import Deviation
from reproducer.domain.evidence import Evidence, canonical_json, make_evidence, without_system
from reproducer.domain.grounding import CITATION_MAX_QUOTE_CHARS
from reproducer.domain.import_scan import local_import_modules
from reproducer.domain.inventory import RepoInventory
from reproducer.domain.ledger import (
    NOT_PLANNED,
    default_tolerance_from_env,
    stored_tolerance_evidence,
)
from reproducer.domain.metric_resolve import resolve_metric_value
from reproducer.domain.namespace_choices import namespace_uses
from reproducer.domain.run_plan import (
    ClaimArg,
    LessonOverride,
    PlanNote,
    SetupArg,
    build_run_plan,
    command_flags,
    metric_candidates,
    metric_value_index,
    parse_metric_line,
    placeholder_count,
    render_command,
    strip_env_prefix,
)
from reproducer.domain.run_plan import ClaimMapping as PlanMapping
from reproducer.domain.run_plan import metric_conversions as build_metric_conversions
from reproducer.domain.setup_value import UNPARSEABLE
from reproducer.domain.train_config import train_config_evidence
from reproducer.domain.unknowns import (
    Assumption,
    UnknownOpened,
    UnknownResolved,
    fold_unknowns,
    resolve,
    unknown_id_for,
)
from reproducer.graph.eviction import call_with_eviction, markdown_sections, shrink_prompt
from reproducer.graph.nodes.shared_runs import (
    AMBIGUOUS_UNKNOWN,
    NOTEBOOK_INCOMPLETE,
    SELECTOR_ANSWER_KINDS,
    SELECTOR_CONFLICT,
    SELECTOR_UNKNOWN,
    notebook_runs,
    protocol_guard,
    selector_answer_checks,
    selector_evidence,
    selector_observed_evidence,
    selectors_prompt,
)
from reproducer.graph.nodes.subtasks import load_repo_facts
from reproducer.graph.tolerances import register_tolerances
from reproducer.providers.git import read_text
from reproducer.providers.llm import LLM
from reproducer.providers.store import RunStore

ORCHESTRATOR_NODE = "orchestrator"
BASELINE_MAPPING = "baseline_mapping"  # evidence kind of the rules-only baseline's mapping
DEFAULT_MAX_TOKENS = 6_000  # a full Cutout mapping is ~2.1-2.5k output tokens; thinking
# models count their reasoning against this limit too
CODE_PROMPT_CHARS = 12_000
_TRAIN_CONFIG_ONLY = (
    "optimizer",
    "momentum",
    "nesterov",
    "weight_decay",
    "lr_schedule",
    "data_augmentation",
    "normalization",
)


# --------------------------------------------------------------------------- target


@dataclass(frozen=True)
class PlanTarget:
    """What code picked before the LLM runs: the script, its flags and verified commands."""

    source: str  # repo@commit
    entrypoint: str
    argparse_spec: tuple[ArgOption, ...]
    commands: tuple[tuple[str, str], ...]  # ('#commands' evidence id, line); B's example first
    repo_files: frozenset[str]
    used_ids: tuple[str, ...] = ()  # evidence code read to pick this (inventory, #parsed, ...)


def _result(ev: Evidence) -> list[Mapping[str, Any]]:
    r = ev.content.get("result")
    return [x for x in r if isinstance(x, Mapping)] if isinstance(r, list) else []


def repo_evidence(evidence: Mapping[str, Evidence]) -> tuple[str, RepoInventory, dict]:
    """(source, inventory, evidence of that source) for the most recently stored inventory."""
    invs = [ev for ev in evidence.values() if ev.kind == "repo_file" and ev.locator == "inventory"]
    if not invs:
        raise ValueError("no inventory evidence: run `configure` first")
    inv_ev = invs[-1]
    repo = {k: ev for k, ev in evidence.items() if ev.source == inv_ev.source}
    return inv_ev.source, RepoInventory.model_validate(without_system(inv_ev.content)), repo


def _command_lines(repo: Mapping[str, Evidence], path: str) -> list[tuple[str, str]]:
    """(evidence_id, line) of every verified command running `path`, in evidence order."""
    return [
        (ev.evidence_id, str(r["line"]))
        for ev in repo.values()
        if ev.locator.endswith("#commands") and ev.content.get("parser") == "commands"
        for r in _result(ev)
        if r.get("path") == path and isinstance(r.get("line"), str)
    ]


def metric_lines_evidence(repo: Mapping[str, Evidence], path: str) -> Evidence | None:
    return next(
        (
            ev
            for ev in repo.values()
            if ev.locator == f"{path}#metric_lines" and ev.content.get("parser") == "metric_lines"
            and _result(ev)
        ),
        None,
    )  # fmt: skip


def plan_target(evidence: Mapping[str, Evidence]) -> PlanTarget:
    """Pick the entrypoint and base command (see the module docstring). Raises ValueError if
    no entrypoint has both a verified command and metric lines."""
    source, inv, repo = repo_evidence(evidence)
    facts, scan = load_repo_facts(repo)
    candidates = {c.path: c for c in scan.candidates}
    picks: list[tuple[str, tuple[str, str] | None]] = []  # (path, B's example)
    b = [ev for ev in repo.values() if ev.kind == "entrypoints"]
    b_ids: list[str] = []
    if b:
        b_ids.append(b[-1].evidence_id)
        for e in b[-1].content.get("entrypoints", []):
            ex = e.get("example") if isinstance(e, Mapping) else None
            if e.get("kind") != "train" or not isinstance(ex, Mapping):
                continue
            ev_id, quote = str(ex.get("evidence_id")), strip_env_prefix(str(ex.get("quote")))
            pair = next(
                (
                    (i, line)
                    for i, line in _command_lines(repo, str(e["path"]))
                    if i == ev_id and strip_env_prefix(line) == quote
                ),
                None,
            )  # an env prefix (VAR=value ...) on either side is ignored; the line is kept
            if pair is not None:
                picks.append((str(e["path"]), pair))
    picks += [(path, None) for path in sorted(candidates) if _command_lines(repo, path)]
    inv_id = next(i for i, ev in repo.items() if ev.locator == "inventory")
    for path, example in picks:
        if path in candidates and metric_lines_evidence(repo, path) is not None:
            spec = tuple(
                ArgOption.model_validate(a.model_dump()) for a in candidates[path].arguments
            )
            lines = _command_lines(repo, path)
            commands = tuple(dict.fromkeys([*([example] if example else []), *lines]))
            parsed = [ev.evidence_id for ev in facts if ev.locator == f"{path}#parsed"]
            return PlanTarget(
                source=source,
                entrypoint=path,
                argparse_spec=spec,
                commands=commands,
                repo_files=frozenset(f.path for f in inv.files),
                used_ids=tuple(sorted({inv_id, *parsed, *b_ids, *(i for i, _ in commands)})),
            )
    raise ValueError("no entrypoint with a verified command and verified metric lines")


# --------------------------------------------------------------------------- train config


def _observed_code(repo: Mapping[str, Evidence], path: str) -> Evidence | None:
    return next(
        (
            ev
            for ev in repo.values()
            if ev.kind == "repo_file" and ev.confidence == "observed" and ev.locator == path
            and isinstance(ev.content.get("head"), str)
        ),
        None,
    )  # fmt: skip


def local_module_paths(entrypoint: str, text: str, repo_files: frozenset[str]) -> list[str]:
    """Repo files of the local modules the entrypoint imports (one level, ast only)."""
    here = posixpath.dirname(entrypoint)
    out: list[str] = []
    for module in local_import_modules(entrypoint, text, set(repo_files)):
        base = module.replace(".", "/")
        for root in dict.fromkeys(("", here)):
            prefix = f"{root}/" if root else ""
            for cand in (f"{prefix}{base}.py", f"{prefix}{base}/__init__.py"):
                if cand in repo_files and cand != entrypoint and cand not in out:
                    out.append(cand)
    return out


def train_config_for(
    evidence: Mapping[str, Evidence], target: PlanTarget, repo_dir: Path | None
) -> Evidence:
    """'#train_config' evidence over the entrypoint (stored head) and its local modules (read
    from the clone when present, else their stored heads)."""
    repo = {k: ev for k, ev in evidence.items() if ev.source == target.source}
    entry_ev = _observed_code(repo, target.entrypoint)
    if entry_ev is None:
        raise ValueError(f"no stored code text for {target.entrypoint}")
    texts = {target.entrypoint: str(entry_ev.content["head"])}
    links = [entry_ev.evidence_id]
    for path in local_module_paths(target.entrypoint, texts[target.entrypoint], target.repo_files):
        stored = _observed_code(repo, path)
        if stored is not None:
            links.append(stored.evidence_id)
        if repo_dir is not None and repo_dir.is_dir():
            try:
                texts[path] = read_text(repo_dir, path)[0]
                continue
            except (ValueError, OSError):
                pass
        if stored is not None:
            texts[path] = str(stored.content["head"])
    return train_config_evidence(target.entrypoint, texts, source=target.source, links=links)


# --------------------------------------------------------------------------- context


def paper_claims(evidence: Mapping[str, Evidence]) -> dict[str, tuple[ResultClaim, Evidence]]:
    out: dict[str, tuple[ResultClaim, Evidence]] = {}
    for ev in evidence.values():
        if ev.kind == "paper_claim":
            claim = ResultClaim.model_validate(
                {**without_system(ev.content), "location": ev.locator}
            )
            out.setdefault(claim.claim_id, (claim, ev))
    return out


def paper_setup_evidence(evidence: Mapping[str, Evidence]) -> dict[str, Evidence]:
    out: dict[str, Evidence] = {}
    for ev in evidence.values():
        if ev.kind == "paper_setup":
            out.setdefault(str(ev.content.get("name")), ev)
    return out


_CIT = '{"evidence_id": "E1", "quote": "<text copied exactly from that source>"}'
SYSTEM = f"""You map a paper's result claims onto a Python research repo so code can run them.
Return ONLY JSON:
{{"claims": [{{"claim_id": "...",
   "claim_args": [{{"flag": "--dataset", "value": "<a choice, or a verified command's value>"}}],
   "setup_mappings": [{{"setup_name": "<paper setup field>", "flag": "--epochs"}}],
   "metric": {{"metric_line_ref": "<alias of the verified metric lines>",
              "metric_line_quote": Citation of the one metric line printing the value,
              "conversion": "<one of the allowed conversions listed for that line>",
              "scale_citation": Citation}}}}],
 "unmapped_setup": [{{"setup_name": "...", "reason": "<= 200 chars"}}],
 "setup_checks": [{{"setup_name": "...", "repo_citation": Citation, "consistent": true,
                   "note": "<= 200 chars"}}]}}
Citation = {_CIT}; use the alias in [brackets] as evidence_id; quotes max 300 chars.
Rules:
- Every claim_id exactly once. claim_args: the flags selecting what the claim itself names
  (dataset, model, depth, ...); each value must be named in the claim's setting, dataset or
  quote, and be one of the flag's choices or, for a flag without choices, exactly the value
  a verified command passes to it. Code runs the verified command sharing the most claim_args.
- setup_mappings: paper setup fields that a listed flag sets for that claim (e.g. a cutout
  size stated for CIFAR-10 maps only on the CIFAR-10 claim). Never write values: code copies
  them from the paper. Only listed flags, and only fields whose paper value is ONE value of
  the flag's type (a compound field like "p=0.5, sl=0.02" goes to unmapped_setup).
- metric.scale_citation: quote the script code that computes the printed value, showing its
  scale (e.g. "correct / total" is a fraction, "100. * correct / total" a percent).
- setup_checks: for stated setup fields that no flag sets ({", ".join(_TRAIN_CONFIG_ONLY)}),
  cite the repo line (prefer the training config lines alias) and say whether it is
  consistent with the paper value; explain any difference in note.
- unmapped_setup: other setup fields that are neither mapped nor checked, with the reason.
- Each setup field at most once in setup_checks and in unmapped_setup."""

ORCHESTRATOR_EXAMPLES: dict[str, str] = {
    "scale_citation": _CIT,
    "repo_citation": _CIT,
    "claim_args": '{"flag": "--dataset", "value": "cifar10"}',
    "metric_line_quote": '{"evidence_id": "E2", "quote": "<the whole metric line>"}',
    "setup_mappings": '{"setup_name": "epochs", "flag": "--epochs"}',
    "unmapped_setup": '{"setup_name": "num_runs", "reason": "no flag; runs are repeated"}',
    "setup_checks": f'{{"setup_name": "weight_decay", "repo_citation": {_CIT}, '
    '"consistent": true, "note": "5e-4 in the optimizer call"}',
}


def _fmt_option(a: ArgOption) -> str:
    parts = [f"type {a.type}"] if a.type else []
    if a.action:
        parts.append(f"action {a.action}")
    parts.append(f"default {a.default!r}")
    if a.choices is not None:
        parts.append(f"choices {list(a.choices)}")
    return f"- {'/'.join(a.option_strings)}: {', '.join(parts)}"


def claim_line(c: ResultClaim) -> str:
    """One claim of the prompt's "Paper claims" section."""
    return (f"- {c.claim_id}: {c.metric} = {c.value}{' ' + c.unit if c.unit else ''} on "
            f"{c.dataset} ({c.split or '-'}); setting: {c.setting or '-'}")  # fmt: skip


def build_orchestrator_context(
    evidence: Mapping[str, Evidence],
    target: PlanTarget,
    *,
    train_config: Evidence | None = None,
    code_chars: int = CODE_PROMPT_CHARS,
) -> tuple[dict[str, Any], str]:
    """Validation context + prompt (pure). Citable texts, with aliases: the entrypoint's code
    (E1), its verified metric lines, its training config lines."""
    claims = {cid: c for cid, (c, _) in paper_claims(evidence).items()}
    setup = paper_setup_evidence(evidence)
    repo = {k: ev for k, ev in evidence.items() if ev.source == target.source}
    code_ev = _observed_code(repo, target.entrypoint)
    metric_ev = metric_lines_evidence(repo, target.entrypoint)
    if code_ev is None or metric_ev is None:
        raise ValueError(f"{target.entrypoint}: needs stored code and metric lines")
    code = str(code_ev.content["head"])
    texts: dict[str, str] = {code_ev.evidence_id: code}
    aliases = {"E1": code_ev.evidence_id}
    texts[metric_ev.evidence_id] = "\n".join(str(r["line"]) for r in _result(metric_ev))
    aliases["E2"] = metric_ev.evidence_id
    tc_ids: set[str] = set()
    tc_lines = _result(train_config) if train_config is not None else []
    if train_config is not None and tc_lines:
        texts[train_config.evidence_id] = "\n".join(str(r["line"]) for r in tc_lines)
        aliases["E3"] = train_config.evidence_id
        tc_ids.add(train_config.evidence_id)
    conversions = build_metric_conversions([metric_ev], claims.values())

    claim_lines = [claim_line(c) for c in claims.values()]
    setup_lines = [
        f"- {name} = {ev.content.get('value')!s}"
        if ev.content.get("value") is not None
        else f"- {name} = UNKNOWN (not stated by the paper)"
        for name, ev in setup.items()
    ]
    metric_lines = []
    where = enclosing_functions(code)
    for r in _result(metric_ev):
        per = conversions[metric_ev.evidence_id].get(str(r["line"]), {})
        allowed = "; ".join(f"{cid}: {sorted(v) or 'none'}" for cid, v in per.items())
        fn = where.get(r.get("line_no")) if r.get("path") == target.entrypoint else None
        metric_lines.append(
            f'- {r.get("path")}:{r.get("line_no")}{f" in {fn}()" if fn else ""} "{r["line"]}"'
            "\n  allowed conversions: "
            + (allowed or "none (no pattern can be built from this line)")
        )
    tc_text = [
        f"- {r['path']}:{r['line_no']} {r['kind']} {r['name']}: "
        f'"{str(r["line"])[:CITATION_MAX_QUOTE_CHARS]}"'
        for r in tc_lines
    ] or ["(none found)"]
    shown_code = code[:code_chars] + (
        f"\n[... {len(code) - code_chars} more chars]" if len(code) > code_chars else ""
    )
    prompt = "\n\n".join(
        [
            "## Paper claims (claim_id: metric = value on dataset (split); setting)",
            "\n".join(claim_lines),
            "## Paper setup (name = value)",
            "\n".join(setup_lines),
            f"## Entrypoint {target.entrypoint}: argparse options",
            "\n".join(_fmt_option(a) for a in target.argparse_spec if a.option_strings[0][:1]),
            "## Verified commands (code runs the one sharing the most claim_args)",
            "\n".join(line for _, line in target.commands),
            "## Verified metric output lines [E2] (found by code)",
            "\n".join(metric_lines),
            "## Training config lines [E3] (found by code)" if tc_ids else "## Training config",
            "\n".join(tc_text),
            f"## Script code {target.entrypoint} [E1]",
            shown_code,
            "Return the JSON now.",
        ]
    )
    context: dict[str, Any] = {
        "claims": claims,
        "paper_setup": {n: ev.content.get("value") for n, ev in setup.items()},
        "argparse_spec": target.argparse_spec,
        "metric_conversions": conversions,
        "code_evidence_ids": frozenset({code_ev.evidence_id}),
        "train_config_ids": frozenset(tc_ids),
        "texts": texts,
        "aliases": aliases,
        "evidence_ids": frozenset(texts),
        "repo_files": target.repo_files,
        # grounds claim_args of options without choices (not citable texts: the input digest
        # covers their evidence ids through target.used_ids)
        "verified_commands": target.commands,
    }
    return context, prompt


_PROMPT_TAIL = "Return the JSON now."
# eviction priority by section title prefix (lowest is dropped first; default 70)
_SECTION_PRIORITY = (
    ("Paper claims", 100),
    ("Entrypoint ", 95),
    ("Verified metric output lines", 92),
    ("Paper setup", 90),
    ("Verified commands", 80),
    ("Training config", 60),
    ("Script code", 50),
)


def _section_priority(_: int, title: str) -> int:
    return next((p for prefix, p in _SECTION_PRIORITY if title.startswith(prefix)), 70)


def orchestrator_prompt_builder(prompt: str) -> Callable[[int | None], tuple[str, str, tuple]]:
    """Eviction builder: the prompt unchanged when it fits the budget (None: always); else
    its sections packed by _SECTION_PRIORITY (script code goes first, then the config)."""
    body = prompt.removesuffix(_PROMPT_TAIL).rstrip("\n")
    sections = markdown_sections(body, _section_priority)

    def build(budget: int | None) -> tuple[str, str, tuple]:
        text, evicted = shrink_prompt(prompt, sections, budget, tail=_PROMPT_TAIL)
        return SYSTEM, text, evicted

    return build


# --------------------------------------------------------------------------- cost guard

# rejections no answer can fix: what the repo / code offers is missing, not the mapping
CODE_LIMITATION_ERRORS = (
    "no metric pattern can be built",
    "has no argparse choices and no verified command sets it",
    "metric scale ambiguous",
)
_DERIVED_ERRORS = ("Tuple should have at least 1 item",)  # follows from per-claim errors


def rejection_errors(summary: str) -> list[str]:
    """The single errors of one gate rejection summary ('loc: msg' lines, '; '-joined
    ClaimMap errors); example lines and errors derived from others are left out."""
    out: list[str] = []
    for line in summary.splitlines():
        if not line.strip() or line.startswith("  e.g."):
            continue
        msg = line.split(": ", 1)[1] if ": " in line else line
        msg = msg.removeprefix("Value error, ")
        if any(d in msg for d in _DERIVED_ERRORS):
            continue
        out += [p.strip() for p in msg.split("; ") if p.strip()]
    return out


def orchestrator_give_up(errors: Sequence[str]) -> str | None:
    """Stop retrying (no further LLM call) when the last rejection's errors are all code
    limitations, or are identical to the previous rejection's."""
    last = rejection_errors(errors[-1])
    if last and all(any(m in e for m in CODE_LIMITATION_ERRORS) for e in last):
        return "every error is a code limitation a new answer cannot fix"
    if len(errors) > 1 and errors[-1] == errors[-2]:
        return "same errors as the previous attempt"
    return None


# --------------------------------------------------------------------------- plans


def pick_base_command(
    cm: ClaimMap, target: PlanTarget, paper_setup: Mapping[str, Any] | None = None
) -> tuple[str, str]:
    """The verified command sharing the most claim_args (same argparse dest and parsed value);
    ties -> the one passing more flags consistent with the paper's setup values (setup_mappings
    of the claim; the paper value parsed with the flag's type), then the first in
    target.commands. Commands code cannot parse are skipped."""
    spec = target.argparse_spec
    wanted: dict[str | None, Any] = {}
    for ca in cm.claim_args:
        opt = next((a for a in spec if ca.flag in a.option_strings), None)
        if opt is not None:
            wanted[opt.dest] = parse_arg_value(opt, ca.value)
    paper: dict[str | None, Any] = {}
    for m in cm.setup_mappings:
        opt = find_option(spec, m.flag)
        value = (paper_setup or {}).get(m.setup_name)
        if opt is None or not opt.takes_value or value is None:
            continue
        try:
            paper[opt.dest] = parse_arg_value(opt, str(value))
        except ValueError:
            continue  # a compound or unparsable paper value is no evidence either way
    best: tuple[tuple[int, int], tuple[str, str]] | None = None
    for ev_id, line in target.commands:
        try:
            pairs = command_flags(line, target.entrypoint, spec)
        except ValueError:
            continue
        have: dict[str | None, Any] = {}
        for flag, value in pairs:
            opt = next(a for a in spec if flag in a.option_strings)
            if value is not None and opt.takes_value:
                try:
                    have[opt.dest] = parse_arg_value(opt, value)
                except ValueError:
                    continue
        score = (
            sum(1 for d, v in wanted.items() if d in have and have[d] == v),
            sum(1 for d, v in paper.items() if d in have and have[d] == v),
        )
        if best is None or score > best[0]:
            best = (score, (ev_id, line))
    if best is None:
        raise ValueError(f"no verified command of {target.entrypoint} can be parsed")
    return best[1]


def to_plan_mapping(cm: ClaimMap, target: PlanTarget, context: Mapping[str, Any]) -> PlanMapping:
    """The validated LLM mapping of one claim as build_run_plan's input: the base command
    picked by code (pick_base_command), the metric line the mapping quotes."""
    ref = cm.metric.metric_line_ref
    ev_id, line = pick_base_command(cm, target, context.get("paper_setup"))
    metric_line = metric_line_of(context["texts"][ref], cm.metric.metric_line_quote.quote)
    claim = context["claims"][cm.claim_id]
    return PlanMapping(
        claim_id=cm.claim_id,
        entrypoint=target.entrypoint,
        base_command_evidence_id=ev_id,
        base_command=line,
        claim_args=tuple(ClaimArg(flag=a.flag, value=a.value) for a in cm.claim_args),
        setup_args=tuple(SetupArg(setup=m.setup_name, flag=m.flag) for m in cm.setup_mappings),
        metric_line_evidence_id=ref,
        metric_line=metric_line,
        # several placeholders: the one whose value has a conversion to the claim (else None)
        metric_index=metric_value_index(metric_line, claim.metric, claim.unit),
        running_best=context.get("running_best", {}).get(metric_line),
        conversion=cm.metric.conversion,
    )


SELECTOR_NAMING = "D72"  # how selector names are built (heading path + code ids + label)


def input_digest(
    evidence: Mapping[str, Evidence], target: PlanTarget, context: Mapping[str, Any]
) -> str:
    """sha256 over the paper claims + setup, the repo source and the sorted ids of the evidence
    the orchestrator used (inventory, #parsed, B, #commands, code, #metric_lines,
    #train_config). Same digest -> same inputs -> the stored mapping can be reused."""
    paper = sorted(
        canonical_json({"kind": ev.kind, "locator": ev.locator, "content": ev.content})
        for ev in evidence.values()
        if ev.kind in ("paper_claim", "paper_setup")
    )
    facts = {f["evidence_id"] for per in context.get("scale_facts", {}).values()
             for f in per.values()}  # fmt: skip
    ns = {context["namespace_evidence_id"]} if context.get("namespace_evidence_id") else set()
    runs = set(context.get("selector_run_ids", ()))  # D65: the runs selectors are checked on
    used = sorted({*target.used_ids, *context["texts"], *facts, *ns, *runs})
    naming = {"selector_naming": SELECTOR_NAMING} if runs else {}  # names changed: new mapping
    payload = canonical_json({"paper": paper, "source": target.source, "evidence_ids": used,
                              **naming})  # fmt: skip
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


Answers = Mapping[str, tuple[str, str]]  # setup name -> (resolved value, resolving evidence id)


def resolved_answers(
    events: Sequence[Any], evidence: Mapping[str, Evidence]
) -> dict[str, tuple[str, str]]:
    """setup name -> (value, evidence id) of every RESOLVED unknown that is a paper setup
    field without a value (the only unknowns a plan can use; others, e.g. dataset_source,
    never change the plans)."""
    fields = {n for n, ev in paper_setup_evidence(evidence).items()
              if ev.content.get("value") is None}  # fmt: skip
    out: dict[str, tuple[str, str]] = {}
    for st in fold_unknowns(events, evidence).values():
        if st.name in fields and st.status == "resolved" and st.value is not None:
            if st.resolved_by:
                out[st.name] = (st.value, st.resolved_by)
    return dict(sorted(out.items()))


# lesson_applied outcomes that change a plan (stopped_no_change changes nothing)
PLAN_CHANGING_OUTCOMES = frozenset({"applied", "resolved", "reeval"})


def applied_lessons(evidence: Mapping[str, Evidence]) -> list[Evidence]:
    """lesson_applied evidence that changed a plan, in store order."""
    return [ev for ev in evidence.values() if ev.kind == "lesson_applied"
            and ev.content.get("outcome") in PLAN_CHANGING_OUTCOMES]  # fmt: skip


def metric_protocol_label(content: Mapping[str, Any]) -> str | None:
    """How a lesson_applied metric-protocol change was allowed (its content metric_protocol:
    {authorized_by: support | human, support_evidence_id | request_id}); None for a change that
    is not one (an eval_protocol change stored before the gate gets a default label in
    build_run_plan)."""
    mp = content.get("metric_protocol")
    if not isinstance(mp, Mapping):
        return None
    if mp.get("authorized_by") == "human":
        return f"human approval {str(mp.get('request_id'))[:12]}"
    return f"supported by {mp.get('support_kind')} {str(mp.get('support_evidence_id'))[:12]}"


def lessons_used_evidence(p: PlannedClaim, evidence: Mapping[str, Evidence]) -> Evidence:
    """Which lessons a run plan was given, for the trial it is built for (the claim's
    run_results so far + 1): the claim's own plan-changing applied lessons, in store order
    (none on trial 1). Lessons of other claims never enter a plan (only reflect's labelled
    hints, hints_used)."""
    cid = p.claim.claim_id
    trial = 1 + sum(1 for ev in evidence.values()
                    if ev.kind == "run_result" and ev.content.get("claim_id") == cid)  # fmt: skip
    ids = list(dict.fromkeys(str(ev.content.get("lesson_id")) for ev in applied_lessons(evidence)
                             if ev.content.get("claim_id") == cid))  # fmt: skip
    return make_evidence(
        kind="lessons_used", source=p.evidence.source, locator=f"lessons_used:{cid}:trial{trial}",
        content={"claim_id": cid, "trial": trial, "lesson_ids": ids,
                 "run_plan_evidence_id": p.evidence.evidence_id},
        confidence="derived", authority="rule", links=(p.evidence.evidence_id, *ids),
    )  # fmt: skip


def lesson_overrides(evidence: Mapping[str, Evidence]) -> dict[str, tuple[LessonOverride, ...]]:
    """claim_id -> the applied arg / eval_protocol changes, in store order (an assumption
    change acts through its resolved unknown instead)."""
    out: dict[str, list[LessonOverride]] = {}
    for ev in applied_lessons(evidence):
        c = ev.content
        if c.get("kind") == "arg":
            eid = str(c.get("support_evidence_id"))
        elif c.get("kind") == "eval_protocol":
            eid = str(c.get("lesson_id"))
        else:
            continue
        out.setdefault(str(c.get("claim_id")), []).append(
            LessonOverride(
                lesson_id=str(c.get("lesson_id")),
                kind=c["kind"],
                target=str(c.get("target")),
                new_value=c.get("new_value"),
                evidence_id=eid,
                metric_protocol=metric_protocol_label(c),
            )  # fmt: skip
        )
    return {k: tuple(v) for k, v in out.items()}


def plan_digest(mapping_digest: str, answers: Answers, lesson_ids: Sequence[str] = ()) -> str:
    """The mapping digest when nothing is resolved and no lesson applied (such stores keep
    their run plans), else sha256 over it, the resolved values + evidence ids and the sorted
    ids of the applied lessons."""
    if not answers and not lesson_ids:
        return mapping_digest
    body: dict[str, Any] = {
        "input_digest": mapping_digest,
        "resolved": {k: list(v) for k, v in sorted(answers.items())},
    }
    if lesson_ids:
        body["lessons"] = sorted(lesson_ids)
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def applied_lesson_ids(evidence: Mapping[str, Evidence]) -> list[str]:
    return [str(ev.content.get("lesson_id")) for ev in applied_lessons(evidence)]


def stored_mapping(
    evidence: Mapping[str, Evidence], digest: str, kind: str = "claim_mapping"
) -> Evidence | None:
    """The newest claim_mapping (or, kind="baseline_mapping", rules-only baseline mapping)
    evidence for this input digest."""
    hits = [
        ev
        for ev in evidence.values()
        if ev.kind == kind and ev.content.get("input_digest") == digest
    ]
    return hits[-1] if hits else None


# a rules-only mapper (reproduce --baseline rules, graph/nodes/baseline.py): (evidence incl.
# tolerances + train config, target, validation context, repo_dir) -> (ClaimMapping over the
# claims it maps or None when it maps none, claim_id -> why it maps it not, extra content of
# the baseline_mapping evidence, e.g. setup_rules)
RuleMapper = Callable[
    [Mapping[str, Evidence], "PlanTarget", Mapping[str, Any], "Path | None"],
    tuple["ClaimMapping | None", dict[str, str], dict[str, Any]],
]


def baseline_unplanned(evidence: Mapping[str, Evidence]) -> dict[str, str]:
    """claim_id -> reason of the newest baseline_mapping (store order); {} without one (an agent
    store). For the ledger when no current plan can be loaded, e.g. the rules mapped no claim
    (that baseline_mapping has mapping null)."""
    maps = [ev for ev in evidence.values() if ev.kind == BASELINE_MAPPING]
    return unplanned_of(maps[-1]) if maps else {}


def unplanned_of(mapping_ev: Evidence) -> dict[str, str]:
    """claim_id -> reason of the claims a baseline mapping leaves unmapped ({} otherwise)."""
    u = mapping_ev.content.get("unplanned")
    return {str(k): str(v) for k, v in u.items()} if isinstance(u, Mapping) else {}


def mapping_context(context: Mapping[str, Any], mapping_ev: Evidence) -> dict[str, Any]:
    """The validation context of a stored mapping: a baseline mapping covers only the claims
    it maps (the others are listed as unplanned)."""
    skip = unplanned_of(mapping_ev)
    if not skip:
        return dict(context)
    return {**context, "claims": {c: v for c, v in context["claims"].items() if c not in skip}}


def current_plans(evidence: Mapping[str, Evidence], digest: str) -> dict[str, Evidence]:
    """claim_id -> the newest run_plan evidence for this input digest (store order)."""
    out: dict[str, Evidence] = {}
    for ev in evidence.values():
        if ev.kind == "run_plan" and ev.content.get("input_digest") == digest:
            out[str(ev.content["claim_id"])] = ev
    return out


def setup_check_notes(
    mapping: ClaimMapping, paper_setup: Mapping[str, Any], mapping_evidence_id: str
) -> tuple[tuple[PlanNote, ...], tuple[Deviation, ...]]:
    """Plan notes for setup checks and unmapped fields; a Deviation per inconsistent check."""
    notes: list[PlanNote] = []
    devs: list[Deviation] = []
    for chk in mapping.setup_checks:
        quote = chk.repo_citation.quote
        if chk.consistent:
            notes.append(
                PlanNote(field=chk.setup_name, status="consistent", detail=f"{chk.note} [{quote}]")
            )
            continue
        notes.append(
            PlanNote(field=chk.setup_name, status="deviation", detail=f"{chk.note} [{quote}]")
        )
        devs.append(
            Deviation(
                field=chk.setup_name,
                stated=str(paper_setup.get(chk.setup_name)),
                chosen=quote,
                reason=chk.note,
                rule_source=("setup_check", f"claim_mapping:{mapping_evidence_id[:12]}"),
            )
        )
    for u in mapping.unmapped_setup:
        notes.append(PlanNote(field=u.setup_name, status="open", detail=f"unmapped: {u.reason}"))
    return tuple(notes), tuple(devs)


def _cited_ids(mapping: ClaimMapping, context: Mapping[str, Any] | None = None) -> list[str]:
    ms = [c.metric for c in mapping.claims if c.metric is not None]  # D65: selector claims
    ids = {m.metric_line_ref for m in ms}
    if any(c.output_selector is not None for c in mapping.claims):  # the runs selectors read
        ids |= set((context or {}).get("selector_run_ids", ()))
    ids |= {m.metric_line_quote.evidence_id for m in ms}
    ids |= {m.scale_citation.evidence_id for m in ms}
    ids |= {s.repo_citation.evidence_id for s in mapping.setup_checks}
    return sorted(ids)


@dataclass(frozen=True)
class PlannedClaim:
    claim: ResultClaim
    plan: RunPlan
    argv: tuple[str, ...]
    notes: tuple[PlanNote, ...]
    deviations: tuple[Deviation, ...]
    assumptions: tuple[Assumption, ...]  # values the plan assumes (source evidence ids)
    tolerance: Evidence
    evidence: Evidence  # run_plan
    fidelity: str  # "spec_faithful" | "inferred"
    architecture: Evidence | None = None  # architecture_check (domain/architecture.py)

    @property
    def command(self) -> str:
        return shlex.join(self.argv)


@dataclass(frozen=True)
class OrchestratorOutcome:
    ok: bool
    target: PlanTarget | None
    mapping: ClaimMapping | None
    mapping_evidence: Evidence | None
    train_config: Evidence | None
    tolerances: tuple[Evidence, ...]
    plans: tuple[PlannedClaim, ...]
    events_written: tuple[Assumption, ...]
    skipped_assumptions: tuple[str, ...]  # "<unknown_id>: <why>"
    errors: tuple[str, ...]
    attempts: int  # LLM attempts (0 when the stored mapping was reused)
    input_digest: str = ""  # the mapping digest
    reused: bool = False  # the stored claim_mapping for this digest was reused (no LLM call)
    plan_digest: str = ""  # stored on the run plans (input digest + resolved unknowns)


DATASET_NOT_IN_REPO = "dataset_not_in_repo"
ARCHITECTURE_NOT_IN_REPO = "architecture_not_in_repo"
ARCHITECTURE_MISMATCH = "architecture_mismatch"
ARCH_UNKNOWN = "architecture"  # Unknown(architecture): the claim's model cannot be checked
ARCH_DEPTH_UNKNOWN = "architecture_depth"  # Unknown(depth): matched, depth not derivable


def architecture_check_evidence(cid: str, check: ArchCheck, source: str,
                                claim_ev: Evidence) -> Evidence:  # fmt: skip
    """The architecture check of one plan, with the factory it resolved (the evidence)."""
    return make_evidence(
        kind="architecture_check", source=source, locator=f"architecture:{cid}",
        content={"claim_id": cid, **check.as_content()},
        confidence="derived", authority="rule", links=(claim_ev.evidence_id,),
    )  # fmt: skip


def arch_unknown_evidence(name: str) -> Evidence:
    """The record an architecture Unknown is opened on (one per name, the same every time,
    so re-opening it never conflicts)."""
    return make_evidence(
        kind="architecture_check", source="rule:architecture", locator=f"unknown:{name}",
        content={"unknown": name, "reason": "the claim's model (or its depth) is not "
                 "established by the repo code; see the claims' architecture_check records"},
        confidence="derived", authority="rule",
    )  # fmt: skip


def arch_unknowns(check: ArchCheck) -> tuple[str, ...]:
    """Unknowns an architecture check leaves: architecture when the claim names a model the
    repo side cannot be resolved against; architecture_depth when it matched without a
    derivable depth. A claim naming no model leaves none (nothing claimed to check)."""
    if check.status == "unknown" and check.claim_model is not None:
        return (ARCH_UNKNOWN,)
    if check.status == "accepted" and check.depth_unknown:
        return (ARCH_DEPTH_UNKNOWN,)
    return ()


def unparseable_setup(notes: Sequence[PlanNote]) -> tuple[str, ...]:
    """Setup fields whose paper value had no single value (build_run_plan notes)."""
    return tuple(dict.fromkeys(n.field for n in notes if n.detail.startswith(UNPARSEABLE)))


def dataset_unreachable(
    claim: ResultClaim, cm: ClaimMap, evidence: Mapping[str, Evidence], source: str
) -> str | None:
    """Why the claim's dataset cannot be what the planned run loads, else None: a registry
    dataset that no claim_args value selects (none names it) and that no scanned dataset call
    of the repo loads (e.g. a CIFAR-100 claim on a script that only builds CIFAR10). No
    registry entry or no scan: nothing to check against (None). The reason starts with
    "not_planned: dataset_not_in_repo (<dataset>)" (the repo has no loader for it: not a
    planning failure; the ledger shows it as is)."""
    entry = KNOWN_DATASETS.get(normalize_dataset_name(claim.dataset))
    if entry is None or any(appears_in(ca.value, claim.dataset) for ca in cm.claim_args):
        return None
    scan = load_dataset_calls(evidence, source)
    if scan is None or not scan.calls or any(c.cls == entry.cls for c in scan.calls):
        return None
    loaded = sorted({f"{c.cls} ({c.path}:{c.line})" for c in scan.calls})
    return (
        f"{NOT_PLANNED}: {DATASET_NOT_IN_REPO} ({claim.dataset}): {entry.cls} is not loaded by "
        f"the repo: no claim flag selects it and the scanned dataset calls load only "
        f"{', '.join(loaded)}"
    )


def namespace_notes(
    cm: ClaimMap, target: PlanTarget, context: Mapping[str, Any]
) -> tuple[PlanNote, ...]:
    """A note per claim arg grounded by code-derived namespace choices, citing the definition."""
    choices = context.get("namespace_choices", {})
    out = []
    for ca in cm.claim_args:
        opt = find_option(target.argparse_spec, ca.flag)
        names = choices.get(opt.dest) if opt is not None else None
        if names and ca.value in names:
            out.append(PlanNote(
                field=f"grounding:{ca.flag}", status="consistent",
                detail=f"{ca.value} is defined at {names[ca.value]} (a name of the module "
                f"{target.entrypoint} indexes with {ca.flag})",
            ))  # fmt: skip
    return tuple(out)


def notebook_entrypoints(evidence: Mapping[str, Evidence]) -> list[str]:
    """Notebook entrypoints with a code-made papermill command (D63)."""
    _, _, repo = repo_evidence(evidence)
    _, scan = load_repo_facts(repo)
    return [c.path for c in scan.candidates
            if c.path.endswith(".ipynb") and _command_lines(repo, c.path)]  # fmt: skip


def entry_spec(evidence: Mapping[str, Evidence], path: str) -> tuple[ArgOption, ...]:
    """The argparse spec of an entrypoint (a notebook: its parameters cell as options)."""
    _, _, repo = repo_evidence(evidence)
    _, scan = load_repo_facts(repo)
    for c in scan.candidates:
        if c.path == path:
            return tuple(ArgOption.model_validate(a.model_dump()) for a in c.arguments)
    raise ValueError(f"{path} is not an entrypoint candidate")


def plan_selector_claim(
    cm: ClaimMap,
    claim: ResultClaim,
    claim_ev: Evidence,
    mapping_evidence: Evidence,
    evidence: Mapping[str, Evidence],
    target: PlanTarget,
    context: Mapping[str, Any],
    all_claims: Sequence[ResultClaim],
    paper_setup: Iterable[Evidence],
    answers: Answers | None,
    lessons: Sequence[LessonOverride],
) -> tuple[Evidence, tuple[Any, ...] | None, str]:
    """D65: (output_selector evidence, (plan, assumptions, notes, argv) or None, why not).
    Code checks the selector against the newest of our runs of its notebook (exists,
    numeric, key names the claim's dataset, model terms and metric); a failed check is
    "not_planned: output_selector (...)" and opens Unknown output_selector_<claim_id>
    (run_orchestrator). The plan runs the notebook's papermill command (D63)."""
    sel = cm.output_selector
    assert sel is not None
    runs = context.get("notebook_runs", {})
    run = runs.get(sel.notebook)
    links = (mapping_evidence.evidence_id, claim_ev.evidence_id)
    lift = context.get("conflict_cells", {}).get(claim.claim_id)
    resolved = lift[1] if lift is not None and lift[0] == sel.notebook else None
    guard = protocol_guard(claim, all_claims, sel.notebook, runs,
                           context.get("notebook_views", {}))  # D72  # fmt: skip
    if guard is not None and resolved is not None and guard[0] in ("ambiguous", "other"):
        guard = None  # a valid human answer cites the cell of this notebook (never incomplete)
    sel_ev = selector_evidence(sel, claim, all_claims, run, source=target.source, links=links,
                               resolved_cell=resolved, guard=guard)  # fmt: skip
    if not sel_ev.content["ok"]:
        if sel_ev.content.get(NOTEBOOK_INCOMPLETE):  # the run stopped before its value
            return sel_ev, None, f"{NOT_PLANNED}: {sel_ev.content['reason']}"
        return sel_ev, None, f"{NOT_PLANNED}: output_selector ({sel_ev.content['reason']})"
    _, _, repo = repo_evidence(evidence)
    lines = _command_lines(repo, sel.notebook)
    if not lines:
        return sel_ev, None, f"{NOT_PLANNED}: output_selector ({sel.notebook} has no command)"
    try:
        spec = entry_spec(evidence, sel.notebook)
        pm = PlanMapping(
            claim_id=cm.claim_id, entrypoint=sel.notebook,
            base_command_evidence_id=lines[0][0], base_command=lines[0][1],
            claim_args=tuple(ClaimArg(flag=a.flag, value=a.value) for a in cm.claim_args),
            setup_args=tuple(SetupArg(setup=m.setup_name, flag=m.flag)
                             for m in cm.setup_mappings),
            metric_line_evidence_id=sel_ev.evidence_id, metric_line=sel.selector,
            conversion=sel.conversion, output_selector=sel.selector,
        )  # fmt: skip
        plan, assumptions, notes = build_run_plan(
            claim, pm, {**evidence, sel_ev.evidence_id: sel_ev}, spec, paper_setup,
            repo_files=target.repo_files, answers=answers, lessons=lessons,
        )  # fmt: skip
        argv = tuple(render_command(plan, spec))
    except ValueError as e:
        return sel_ev, None, str(e)
    return sel_ev, (plan, assumptions, notes, argv), "ok"


def plan_claims(
    mapping: ClaimMapping,
    mapping_evidence: Evidence,
    evidence: Mapping[str, Evidence],
    target: PlanTarget,
    context: Mapping[str, Any],
    tolerances: Mapping[str, Evidence],
    digest: str,
    answers: Answers | None = None,
    lessons: Mapping[str, Sequence[LessonOverride]] | None = None,
    read: Callable[[str], str | None] | None = None,
) -> tuple[list[PlannedClaim], list[str], list[Evidence]]:
    """Per claim (in mapping order): RunPlan via build_run_plan + run_plan evidence (pure).
    digest: the plan digest stored on each run_plan; answers: resolved unknowns; lessons:
    claim_id -> applied lesson changes. read (repo file text): the semantic architecture
    check runs on each plan (domain/architecture.py): rejected -> a plan failure
    "architecture_mismatch: ... use <flag> <value>"; not_in_repo -> "not_planned:
    architecture_not_in_repo (<model>)"; an Unknown -> assumed (the plan depends on it, so the
    claim is capped at inferred). Returns (plans, errors, architecture_check evidence)."""
    claims = paper_claims(evidence)
    setup = paper_setup_evidence(evidence)
    paper_values = {n: ev.content.get("value") for n, ev in setup.items()}
    check_notes, devs = setup_check_notes(mapping, paper_values, mapping_evidence.evidence_id)
    planned: list[PlannedClaim] = []
    errors: list[str] = []
    checks: list[Evidence] = []

    def emit(
        cm: ClaimMap,
        claim: ResultClaim,
        claim_ev: Evidence,
        plan: RunPlan,
        assumptions: Sequence[Assumption],
        notes: Sequence[PlanNote],
        argv: tuple[str, ...],
        arch_ev: Evidence | None,
        extra_links: Sequence[str] = (),
    ) -> None:
        """run_plan evidence + PlannedClaim for one built plan."""
        noted = {n.field for n in notes}
        grounding = namespace_notes(cm, target, context)
        all_notes = (*notes, *(n for n in check_notes if n.field not in noted), *grounding)
        inferred = (
            bool(devs)
            or bool(plan.depends_on_unknowns)
            or any(a.source == "assumption" for a in plan.args)
        )
        fidelity = "inferred" if inferred else "spec_faithful"
        tol = tolerances[cm.claim_id]
        ev = make_evidence(
            kind="run_plan",
            source=target.source,
            locator=f"run_plan:{cm.claim_id}",
            content={
                "claim_id": cm.claim_id,
                "input_digest": digest,
                "plan": plan.model_dump(mode="json"),
                "command": shlex.join(argv),
                "argv": list(argv),
                "notes": [n.model_dump(mode="json") for n in all_notes],
                "deviations": [d.model_dump(mode="json") for d in devs],
                "assumptions": [a.model_dump(mode="json") for a in assumptions],
                "fidelity": fidelity,
            },
            confidence="derived",
            authority="rule",
            links=(
                mapping_evidence.evidence_id, claim_ev.evidence_id, tol.evidence_id,
                *([context["namespace_evidence_id"]] if grounding else []), *extra_links,
            ),
        )  # fmt: skip
        planned.append(
            PlannedClaim(
                claim=claim,
                plan=plan,
                argv=argv,
                notes=tuple(all_notes),
                deviations=devs,
                assumptions=assumptions,
                tolerance=tol,
                evidence=ev,
                fidelity=fidelity,
                architecture=arch_ev,
            )
        )

    for cm in mapping.claims:
        if cm.claim_id not in tolerances:  # D70: none registered before outputs existed
            errors.append(f"{cm.claim_id}: {NOT_PLANNED}: {TOLERANCE_NOT_PREREGISTERED}")
            continue
        claim, claim_ev = claims[cm.claim_id]
        if cm.output_selector is not None:  # D65: a value of a shared notebook run
            sel_ev, built, why = plan_selector_claim(
                cm, claim, claim_ev, mapping_evidence, evidence, target, context,
                [c for c, _ in claims.values()], setup.values(), answers,
                (lessons or {}).get(cm.claim_id, ()),
            )  # fmt: skip
            checks.append(sel_ev)
            if built is None:
                errors.append(f"{cm.claim_id}: {why}")
                continue
            emit(cm, claim, claim_ev, *built, None, (sel_ev.evidence_id,))
            continue
        unreachable = dataset_unreachable(claim, cm, evidence, target.source)
        if unreachable is not None:
            errors.append(f"{cm.claim_id}: {unreachable}")
            continue
        arch_ev: Evidence | None = None

        def build(extra: Sequence[Assumption] = ()) -> Any:
            return build_run_plan(
                claim,  # noqa: B023
                to_plan_mapping(cm, target, context),  # noqa: B023
                evidence,
                target.argparse_spec,
                setup.values(),
                repo_files=target.repo_files,
                answers=answers,
                lessons=(lessons or {}).get(cm.claim_id, ()),  # noqa: B023
                extra_assumptions=extra,
            )

        try:
            plan, assumptions, notes = build()
            if read is not None:
                check = check_architecture(
                    claim, target.argparse_spec, [(a.flag, a.value) for a in plan.args], read,
                    target.repo_files, target.entrypoint,
                )  # fmt: skip
                arch_ev = architecture_check_evidence(cm.claim_id, check, target.source,
                                                      claim_ev)  # fmt: skip
                checks.append(arch_ev)
                if check.status == "rejected":
                    errors.append(f"{cm.claim_id}: {ARCHITECTURE_MISMATCH}: {check.reason}; use "
                                  f"{check.flag} {check.suggestion}")  # fmt: skip
                    continue
                if check.status == "not_in_repo":
                    model = check.claim_model.text if check.claim_model else "?"
                    errors.append(f"{cm.claim_id}: {NOT_PLANNED}: {ARCHITECTURE_NOT_IN_REPO} "
                                  f"({model}): {check.reason}")  # fmt: skip
                    continue
                extra = [Assumption(unknown_id=unknown_id_for(n), value=str(check.value or "-"),
                                    evidence_id=arch_ev.evidence_id)
                         for n in arch_unknowns(check)]  # fmt: skip
                if extra:  # capped: the plan depends on the Unknown (an accepted check is
                    # recorded in architecture_check only, so stored plans stay current)
                    plan, assumptions, notes = build(extra)
                    notes = (*notes, PlanNote(field="architecture", status="assumption",
                                              detail=check.reason))  # fmt: skip
            argv = tuple(render_command(plan, target.argparse_spec))
        except ValueError as e:  # includes pydantic ValidationError
            errors.append(f"{cm.claim_id}: {e}")
            continue
        emit(cm, claim, claim_ev, plan, assumptions, notes, argv, arch_ev)
    return planned, errors, checks


def _prepare(
    evidence: Mapping[str, Evidence],
    tolerances: Mapping[str, Evidence],
    repo_dir: Path | None,
    run_dir: Path | None = None,
) -> tuple[PlanTarget, Evidence, dict[str, Evidence], dict[str, Any], str, str]:
    """(target, train_config, evidence incl. tolerances + train_config + scale facts, context,
    prompt, input digest): steps 2-4 before the LLM call (pure but for reading the clone and
    the passed smoke log)."""
    target = plan_target(evidence)
    tc = train_config_for(evidence, target, repo_dir)
    evidence = {**evidence, **tolerances, tc.evidence_id: tc}
    context, prompt = build_orchestrator_context(evidence, target, train_config=tc)
    facts = scale_facts(evidence, target, context["claims"], repo_dir, run_dir)
    if facts:
        new = {f.evidence_id: f for per in facts.values() for f in per.values()}
        evidence = {**evidence, **new}
        context["scale_facts"] = {
            line: {cid: {"evidence_id": f.evidence_id, "locator": f.locator,
                         "quote": f.content["quote"], "method": f.content["method"]}
                   for cid, f in per.items()}
            for line, per in facts.items()
        }  # fmt: skip
        prompt += scale_facts_prompt(context["scale_facts"])
    ns_ev = namespace_evidence(evidence, target, repo_dir)
    if ns_ev is not None:
        evidence = {**evidence, ns_ev.evidence_id: ns_ev}
        context["namespace_evidence_id"] = ns_ev.evidence_id
        context["namespace_choices"] = {
            u["dest"]: {d["name"]: f"{d['path']}:{d['line']} {d['quote']}" for d in u["names"]}
            for u in _result(ns_ev)
        }
        prompt += namespace_prompt(ns_ev, target)
    notebooks = notebook_entrypoints(evidence)
    if notebooks:  # D65: output selectors, checked against our own runs of these notebooks
        runs = notebook_runs(evidence, run_dir) if run_dir is not None else {}
        runs = {nb: r for nb, r in runs.items() if nb in notebooks}
        context["notebook_entrypoints"] = frozenset(notebooks)
        context["notebook_runs"] = runs
        context["selector_run_ids"] = tuple(sorted(r.evidence.evidence_id for r in runs.values()))
        read = _code_reader(repo_evidence(evidence)[2], repo_dir)
        views = {nb: v for nb in notebooks if (v := read(nb))}
        context["notebook_views"] = views  # D72 protocol guard + conflict answers
        claims_now = [c for c, _ in paper_claims(evidence).values()]
        cells, lift_checks = selector_answer_checks(evidence, views, runs, claims_now)
        context["conflict_cells"] = cells
        context["conflict_lift_checks"] = tuple(lift_checks)
        prompt += selectors_prompt(runs)
    claims = context["claims"]
    context["running_best"] = running_bests(evidence, target, claims, repo_dir)
    printed = smoke_printed(evidence, target, claims, run_dir)
    if printed is not None:
        context["smoke_printed"] = printed
    prompt += metric_lines_prompt(printed)
    return target, tc, evidence, context, prompt, input_digest(evidence, target, context)


# --------------------------------------------------------------------------- metric scale


def _code_reader(
    repo: Mapping[str, Evidence], repo_dir: Path | None
) -> Callable[[str], str | None]:
    """Repo file text: the clone when present, else the stored observed head."""

    def read(path: str) -> str | None:
        if repo_dir is not None and repo_dir.is_dir():
            try:
                return read_text(repo_dir, path)[0]
            except (ValueError, OSError):
                pass
        ev = _observed_code(repo, path)
        return None if ev is None else str(ev.content["head"])

    return read


def passed_smoke(evidence: Mapping[str, Evidence], source: str, entrypoint: str) -> Evidence | None:
    """The newest passed smoke_result of `source` whose command runs `entrypoint`."""
    for ev in reversed(list(evidence.values())):
        c = ev.content
        if (ev.kind != "smoke_result" or c.get("passed") is not True or ev.source != source
                or not isinstance(c.get("log_ref"), str)):  # fmt: skip
            continue
        try:
            tokens = shlex.split(str(c.get("command", "")))
        except ValueError:
            continue
        if entrypoint in tokens or f"./{entrypoint}" in tokens:
            return ev
    return None


def _smoke_log(
    evidence: Mapping[str, Evidence], target: PlanTarget, run_dir: Path | None
) -> tuple[Evidence, str] | None:
    smoke = passed_smoke(evidence, target.source, target.entrypoint)
    if smoke is None or run_dir is None:
        return None
    try:
        return smoke, (run_dir / str(smoke.content["log_ref"])).read_text(errors="replace")
    except OSError:
        return None


def _claim_metric_lines(
    lines_ev: Evidence, target: PlanTarget, claims: Mapping[str, ResultClaim]
) -> list[tuple[str, int, str, int, int | None]]:
    """(metric line key, line_no of the printed value, claim_id, value index for the resolver,
    index for parse_metric_line) for every entrypoint metric line (two-line metrics included)
    code can read the claim's value from."""
    out = []
    for key, path, line_no in metric_candidates(_result(lines_ev)):
        if path != target.entrypoint or line_no is None:
            continue
        try:
            n = placeholder_count(key)
        except ValueError:
            continue
        for cid, claim in claims.items():
            idx = 0 if n == 1 else metric_value_index(key, claim.metric, claim.unit)
            if n == 0 or idx is None:
                continue
            out.append((key, line_no, cid, idx, idx if n > 1 else None))
    return out


def scale_facts(
    evidence: Mapping[str, Evidence],
    target: PlanTarget,
    claims: Mapping[str, ResultClaim],
    repo_dir: Path | None,
    run_dir: Path | None,
) -> dict[str, dict[str, Evidence]]:
    """metric line -> claim_id -> metric_scale evidence (not stored here) for every entrypoint
    metric line code can read a value of: the resolved code multiplies the value by 100
    (authority rule, derived), else the passed smoke log printed it > 1 (authority execution,
    observed). Neither -> no fact (values <= 1 or no log: the scale stays ambiguous)."""
    _, _, repo = repo_evidence(evidence)
    lines_ev = metric_lines_evidence(repo, target.entrypoint)
    if lines_ev is None:
        return {}
    read = _code_reader(repo, repo_dir)
    smoke: tuple[Evidence, str] | None | bool = False  # read once, when first needed
    out: dict[str, dict[str, Evidence]] = {}
    for line, line_no, cid, idx, pidx in _claim_metric_lines(lines_ev, target, claims):
        try:
            mp = parse_metric_line(line, pidx)
        except ValueError:  # no pattern can be built from it (as in the prompt): no fact
            continue
        res = resolve_metric_value(read, target.repo_files, target.entrypoint, line_no, idx)
        base = {"metric_line": line, "value_name": mp.name, "scale": "percent"}
        if res.scale is not None:
            s = res.scale
            links = [lines_ev.evidence_id] + [
                ev.evidence_id for p in sorted(res.lines)
                if (ev := _observed_code(repo, p)) is not None
            ]  # fmt: skip
            fact = make_evidence(
                kind="metric_scale", source=target.source, locator=f"{s.path}:{s.line}",
                content={**base, "method": "code", "quote": s.quote,
                         "path": s.path, "line": s.line,
                         "chain": {p: sorted(ls) for p, ls in sorted(res.lines.items())}},
                confidence="derived", authority="rule", links=links,
            )  # fmt: skip
        else:
            if smoke is False:
                smoke = _smoke_log(evidence, target, run_dir)
            if not smoke:
                continue
            smoke_ev, log = smoke  # type: ignore[misc]
            hit = _percent_log_line(log, mp.pattern)
            if hit is None:
                continue
            k, value, quote = hit
            fact = make_evidence(
                kind="metric_scale", source=target.source,
                locator=f"{smoke_ev.content['log_ref']}:{k}",
                content={**base, "method": "smoke_log", "quote": quote, "value": value},
                confidence="observed", authority="execution",
                links=[smoke_ev.evidence_id, lines_ev.evidence_id],
            )  # fmt: skip
        out.setdefault(line, {})[cid] = fact
    return out


def _percent_log_line(log: str, pattern: str) -> tuple[int, float, str] | None:
    """(1-based line of the value, value, the matched log text) of the last match of the
    metric pattern reading a finite value > 1 (a fraction cannot exceed 1), else None."""
    found: tuple[int, float, str] | None = None
    for m in re.finditer(pattern, log):
        try:
            v = float(m.group("value"))
        except ValueError:
            continue
        if math.isfinite(v) and v > 1.0:
            k = log.count("\n", 0, m.start("value")) + 1
            found = (k, v, " / ".join(x.strip() for x in m.group(0).splitlines() if x.strip()))
    return found


def smoke_printed(
    evidence: Mapping[str, Evidence],
    target: PlanTarget,
    claims: Mapping[str, ResultClaim],
    run_dir: Path | None,
) -> dict[str, Any] | None:
    """{"log_ref", "smoke_evidence_id", "lines": metric line -> claim_id -> whether its pattern
    matches at least once in the passed smoke log of the entrypoint}; None without a passed
    smoke log (nothing to check against)."""
    smoke = _smoke_log(evidence, target, run_dir)
    _, _, repo = repo_evidence(evidence)
    lines_ev = metric_lines_evidence(repo, target.entrypoint)
    if smoke is None or lines_ev is None:
        return None
    smoke_ev, log = smoke
    lines: dict[str, dict[str, bool]] = {}
    for line, _, cid, _, pidx in _claim_metric_lines(lines_ev, target, claims):
        try:
            pattern = parse_metric_line(line, pidx).pattern
        except ValueError:
            continue
        lines.setdefault(line, {})[cid] = re.search(pattern, log) is not None
    return {"log_ref": smoke_ev.content["log_ref"], "smoke_evidence_id": smoke_ev.evidence_id,
            "lines": lines}  # fmt: skip


def running_bests(
    evidence: Mapping[str, Evidence],
    target: PlanTarget,
    claims: Mapping[str, ResultClaim],
    repo_dir: Path | None,
) -> dict[str, str]:
    """metric line -> "path:line: code" of the running-best binding of its printed value
    (metric_resolve), for the lines whose value is one."""
    _, _, repo = repo_evidence(evidence)
    lines_ev = metric_lines_evidence(repo, target.entrypoint)
    if lines_ev is None:
        return {}
    read = _code_reader(repo, repo_dir)
    out: dict[str, str] = {}
    for line, line_no, _, idx, _ in _claim_metric_lines(lines_ev, target, claims):
        if line in out:
            continue
        b = resolve_metric_value(read, target.repo_files, target.entrypoint, line_no,
                                 idx).running_best  # fmt: skip
        if b is not None:
            out[line] = f"{b.path}:{b.line}: {b.quote}"
    return out


def metric_lines_prompt(printed: Mapping[str, Any] | None) -> str:
    out = ["\n\n## Metric lines: printed by a training run?",
           "- A label line followed by the line printing the value (print('Best acc:') then "
           "print(best_acc)) is ONE metric: quote both lines, joined by a newline."]  # fmt: skip
    if printed is None:
        out.append("- No passed smoke run to check against.")
    else:
        for line, per in printed["lines"].items():
            seen = "printed" if any(per.values()) else "NEVER printed"
            out.append(f"- {seen} in the smoke run ({printed['log_ref']}): {line!r}")
    return "\n".join(out)


def enclosing_functions(code: str) -> dict[int, str]:
    """line -> name of the innermost def containing it (entrypoint code)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    best: dict[int, tuple[int, str]] = {}  # line -> (def line, name): the latest-starting def
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for k in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                if k not in best or node.lineno >= best[k][0]:
                    best[k] = (node.lineno, node.name)
    return {k: name for k, (_, name) in best.items()}


def namespace_flags(target: PlanTarget) -> list[str]:
    """dests of the value-taking options with no argparse choices that no verified command
    passes: the only flags namespace choices may ground (choices and verified commands come
    first)."""
    out = []
    for opt in target.argparse_spec:
        if not opt.option_strings[0].startswith("-") or not opt.takes_value or opt.dest is None:
            continue
        if opt.choices is not None:
            continue
        if any(command_values(line, opt) for _, line in target.commands):
            continue
        out.append(opt.dest)
    return out


def namespace_evidence(
    evidence: Mapping[str, Evidence], target: PlanTarget, repo_dir: Path | None
) -> Evidence | None:
    """Derived '<entrypoint>#namespace_choices' evidence (domain/namespace_choices.py) for the
    namespace_flags the entrypoint uses as a key into a repo module; None if there are none
    (nothing stored, the input digest unchanged)."""
    dests = namespace_flags(target)
    if not dests:
        return None
    _, _, repo = repo_evidence(evidence)
    uses = namespace_uses(_code_reader(repo, repo_dir), target.repo_files, target.entrypoint,
                          dests)  # fmt: skip
    uses = [u for u in uses if u.names]
    if not uses:
        return None
    flag_of = {o.dest: o.option_strings[0] for o in target.argparse_spec}
    result = [
        {"dest": u.dest, "flag": flag_of.get(u.dest), "module": u.module,
         "use": {"path": target.entrypoint, "line": u.line, "quote": u.quote},
         "names": [{"name": d.name, "path": d.path, "line": d.line, "quote": d.quote}
                   for d in u.names]}
        for u in uses
    ]  # fmt: skip
    code_ev = _observed_code(repo, target.entrypoint)
    return make_evidence(
        kind="repo_file",
        source=target.source,
        locator=f"{target.entrypoint}#namespace_choices",
        content={"parser": "namespace_choices", "result": result},
        confidence="derived",
        authority="repo",
        links=(code_ev.evidence_id,) if code_ev is not None else (),
    )


def namespace_prompt(ns_ev: Evidence, target: PlanTarget) -> str:
    out = ["\n\n## Code-derived choices (a flag value used as a key into a repo module)"]
    for u in _result(ns_ev):
        names = ", ".join(d["name"] for d in u["names"])
        out.append(
            f"- {u['flag']}: {target.entrypoint}:{u['use']['line']} {u['use']['quote']!r} looks "
            f"the value up in {u['module']}; its names: {names}. A claim_args value for "
            f"{u['flag']} must be EXACTLY one of these names and named by the claim (the most "
            "specific one the claim names); check its definition in that module."
        )
    return "\n".join(out)


def scale_facts_prompt(facts: Mapping[str, Mapping[str, Mapping[str, str]]]) -> str:
    out = ["\n\n## Metric scale established by code (no citation needed)"]
    for line, per in facts.items():
        f = next(iter(per.values()))
        how = "the code computing it" if f["method"] == "code" else "the passed smoke log"
        out.append(f"- {line!r} prints a PERCENT ({how}: {f['locator']}: {f['quote']!r}) for "
                   f"{', '.join(per)}: use a percent conversion; scale_citation may cite the "
                   "script line that produces the value.")  # fmt: skip
    return "\n".join(out)


def plan_failures(
    claim_ids: Sequence[str], planned: Sequence[str], errors: Sequence[str]
) -> dict[str, str]:
    """claim_id -> why it has no plan, for every claim not in `planned` (claim order): its
    plan_claims error ("<claim_id>: <why>"), else "not in the claim mapping"."""
    out: dict[str, str] = {}
    for cid in claim_ids:
        if cid in planned:
            continue
        why = next((e[len(cid) + 2 :] for e in errors if e.startswith(f"{cid}: ")), None)
        out[cid] = why or "not in the claim mapping"
    return out


@dataclass(frozen=True)
class CurrentPlans:
    target: PlanTarget
    input_digest: str  # the plan digest (= the mapping digest when nothing is resolved)
    plans: tuple[PlannedClaim, ...]  # mapping order; each one's run_plan evidence is stored
    failed: Mapping[str, str] = field(default_factory=dict)  # claim_id -> why (partial only)


def load_current_plans(
    store: RunStore, *, repo_dir: Path | None = None, partial: bool = False
) -> CurrentPlans:
    """The current plan per claim, read-only (no LLM call, nothing written): the stored
    claim_mapping for the current input digest, re-validated and re-planned by code. Each
    plan's run_plan evidence must be the newest stored one for that digest (same inputs ->
    same evidence id). Raises ValueError when `plan` has not been run for these inputs.
    partial: a claim that does not plan is listed in `failed` instead of raising (ValueError
    only when no claim plans)."""
    evidence = store.load_evidence()
    claims = paper_claims(evidence)
    if not claims:
        raise ValueError(f"no paper_claim evidence in {store.root}: configure with --spec first")
    stored = {cid: stored_tolerance_evidence(evidence, c) for cid, (c, _) in claims.items()}
    missing = sorted(cid for cid, t in stored.items() if t is None)
    tolerances = {cid: t for cid, t in stored.items() if t is not None}
    if missing:
        raise ValueError(f"no pre-registered tolerance for {missing}: run `plan` first")
    target, _, evidence, context, _, mdigest = _prepare(evidence, tolerances, repo_dir,
                                                        store.root)  # fmt: skip
    mapping_ev = stored_mapping(evidence, mdigest) or stored_mapping(
        evidence, mdigest, BASELINE_MAPPING
    )
    if mapping_ev is None:
        raise ValueError(f"no claim_mapping for the current inputs ({mdigest[:12]}): run `plan`")
    mapping = ClaimMapping.model_validate(
        mapping_ev.content["mapping"], context=mapping_context(context, mapping_ev)
    )
    answers = resolved_answers(store.load_events(), evidence)
    digest = plan_digest(mdigest, answers, applied_lesson_ids(evidence))
    _, _, repo = repo_evidence(evidence)
    planned, errors, _ = plan_claims(
        mapping, mapping_ev, evidence, target, context, tolerances, digest, answers,
        lesson_overrides(evidence), read=_code_reader(repo, repo_dir),
    )  # fmt: skip
    if errors and not partial:
        raise ValueError(f"stored mapping no longer plans: {errors}")
    errors += [f"{cid}: {why}" for cid, why in unplanned_of(mapping_ev).items()]
    stored = current_plans(evidence, digest)
    ok: list[PlannedClaim] = []
    for p in planned:
        cur = stored.get(p.claim.claim_id)
        if cur is None or cur.evidence_id != p.evidence.evidence_id:
            msg = "stored run_plan is not current: run `plan`"
            if not partial:
                raise ValueError(f"{p.claim.claim_id}: {msg}")
            errors.append(f"{p.claim.claim_id}: {msg}")
            continue
        ok.append(p)
    failed = plan_failures(list(claims), [p.claim.claim_id for p in ok], errors)
    if partial and not ok:
        raise ValueError(f"no claim plans: {failed}")
    return CurrentPlans(target=target, input_digest=digest, plans=tuple(ok), failed=failed)


TOLERANCE_NOT_PREREGISTERED = (
    "tolerance_not_preregistered (no tolerance was stored before the first run output; one "
    "written now would be chosen after outputs exist)"
)
MAX_CLAIMS_PER_CALL = 8  # claims mapped per LLM call (a 32-claim answer was truncated)


def claim_batches(claim_ids: Sequence[str], size: int = MAX_CLAIMS_PER_CALL
                  ) -> list[tuple[str, ...]]:  # fmt: skip
    """The claims in prompt order, in chunks of at most `size`."""
    ids = list(claim_ids)
    return [tuple(ids[i : i + size]) for i in range(0, len(ids), size)]


def batch_prompt(prompt: str, claims: Mapping[str, ResultClaim], batch: Sequence[str],
                 index: int, total: int) -> str:  # fmt: skip
    """The prompt with its "Paper claims" section cut to this batch's claims, and told so
    (the other sections are unchanged: they may name claims of other batches)."""
    full = "\n".join(claim_line(c) for c in claims.values())
    if prompt.count(full) != 1:
        raise ValueError("batch_prompt: the prompt's claim section was not found")
    part = "\n".join(claim_line(claims[cid]) for cid in batch)
    note = (f"\n(batch {index + 1} of {total}: map exactly these {len(batch)} claims in this "
            "answer, no other claim_id; claims named in later sections belong to other "
            "batches)")  # fmt: skip
    return prompt.replace(full, part + note)


def merge_batches(parts: Sequence[ClaimMapping], context: Mapping[str, Any]) -> ClaimMapping:
    """One ClaimMapping from the batches' answers, validated against every claim: claims in
    batch order; setup_checks / unmapped_setup once per field (first answer wins), a field a
    claim maps to a flag is never unmapped. Raises ValueError when the merge is invalid."""
    claims = [c for m in parts for c in m.claims]
    mapped = {s.setup_name for c in claims for s in c.setup_mappings}
    unmapped: dict[str, Any] = {}
    checks: dict[str, Any] = {}
    for m in parts:
        for u in m.unmapped_setup:
            if u.setup_name not in mapped:
                unmapped.setdefault(u.setup_name, u)
        for sc in m.setup_checks:
            checks.setdefault(sc.setup_name, sc)
    data = {
        "claims": [c.model_dump(mode="json") for c in claims],
        "unmapped_setup": [u.model_dump(mode="json") for u in unmapped.values()],
        "setup_checks": [sc.model_dump(mode="json") for sc in checks.values()],
    }
    return ClaimMapping.model_validate(data, context=context)


@dataclass(frozen=True)
class MappingCall:
    mapping: ClaimMapping | None
    attempts: int
    notes: tuple[str, ...]
    evicted: tuple[str, ...] = ()
    batches: tuple[dict[str, Any], ...] = ()  # more than one batch: [{claim_ids, attempts}]


def map_claims(
    llm: LLM, prompt: str, context: Mapping[str, Any], *, max_tokens: int, max_retries: int,
    batch_size: int = MAX_CLAIMS_PER_CALL,
) -> MappingCall:  # fmt: skip
    """The gated ClaimMapping call, in batches of at most batch_size claims: each batch is its
    own gated call validated as one mapping (context cut to its claims), so a truncated or
    invalid answer retries that batch only; the answers are merged and validated against all
    claims (merge_batches). A batch that still fails stops (no later batch is asked; nothing
    is stored). Up to batch_size claims: one call with the prompt unchanged."""
    ids = list(context["claims"])
    batches = claim_batches(ids, batch_size)
    attempts = 0
    notes: list[str] = []
    evicted: list[str] = []
    parts: list[ClaimMapping] = []
    info: list[dict[str, Any]] = []
    for i, batch in enumerate(batches):
        one = len(batches) == 1
        text = prompt if one else batch_prompt(prompt, context["claims"], batch, i, len(batches))
        ctx = context if one else {**context, "claims": {c: context["claims"][c] for c in batch}}
        call = call_with_eviction(
            llm, orchestrator_prompt_builder(text), schema=ClaimMapping, context=ctx,
            max_tokens=max_tokens, max_retries=max_retries,
            required_context=("evidence_ids", "repo_files"), examples=ORCHESTRATOR_EXAMPLES,
            give_up=orchestrator_give_up,
        )  # fmt: skip
        r = call.result
        tag = "" if one else f"batch {i + 1}/{len(batches)}: "
        attempts += r.attempts
        notes += [f"{tag}{e}" for e in r.errors]
        evicted += [e for e in call.evicted if e not in evicted]
        if r.stopped:
            notes.append(f"{tag}stopped retrying: {r.stopped}")
        if not r.ok or r.value is None:
            if not one:
                notes.append(f"{tag}claims {list(batch)} not mapped after {r.attempts} "
                             "attempt(s); later batches not asked")  # fmt: skip
            return MappingCall(None, attempts, tuple(notes), tuple(evicted))
        parts.append(r.value)
        info.append({"claim_ids": list(batch), "gate_attempts": r.attempts})
    if len(parts) == 1:
        return MappingCall(parts[0], attempts, tuple(notes), tuple(evicted))
    try:
        merged = merge_batches(parts, context)
    except ValueError as e:
        notes.append(f"merged batches rejected: {e}")
        return MappingCall(None, attempts, tuple(notes), tuple(evicted))
    return MappingCall(merged, attempts, tuple(notes), tuple(evicted), tuple(info))


def run_orchestrator(
    store: RunStore,
    llm: LLM | None = None,
    *,
    llm_factory: Callable[[], LLM] | None = None,
    repo_dir: Path | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_retries: int = 2,
    replan: bool = False,
    rule_mapper: RuleMapper | None = None,
) -> OrchestratorOutcome:
    """The whole node on a configured store (see the module docstring). Writes, in order:
    tolerance, train_config, claim_mapping, run_plan evidence, Assumption events. A stored
    claim_mapping with the same input digest is reused without an LLM call unless `replan`;
    re-running then writes nothing new (same evidence ids, events deduplicated). The LLM is
    `llm`, else made by `llm_factory` only when a call is needed (a reused mapping needs no
    LLM config). rule_mapper (reproduce --baseline rules): the mapping comes from these
    rules instead of the LLM (baseline_mapping evidence, authority rule; never an LLM call);
    the claims it leaves unmapped are plan failures ("<claim_id>: <reason>"). Raises
    ValueError when the store has no claims or no plannable entrypoint; BudgetExceeded /
    LLMError propagate (tolerances are already written then)."""
    evidence = store.load_evidence()
    claims = paper_claims(evidence)
    if not claims:
        raise ValueError(f"no paper_claim evidence in {store.root}: configure with --spec first")

    # 1. pre-registration (D70: only before any run output; a claim without one is not
    # planned, plan_claims)
    tolerances = register_tolerances(store, claims.values(), default_tolerance_from_env(os.environ))
    evidence = store.load_evidence()

    target, tc, evidence, context, prompt, digest = _prepare(evidence, tolerances, repo_dir,
                                                             store.root)  # fmt: skip
    store.append_evidence(tc)
    if context.get("namespace_evidence_id"):
        store.append_evidence(evidence[context["namespace_evidence_id"]])
    facts = [ev for ev in evidence.values() if ev.kind == "metric_scale"]
    for fact in facts:  # code-derived / execution-observed scale, before any mapping
        store.append_evidence(fact)

    notes: list[str] = []
    mapping: ClaimMapping | None = None
    kind = "claim_mapping" if rule_mapper is None else BASELINE_MAPPING
    mapping_ev = None if replan else stored_mapping(evidence, digest, kind)
    if mapping_ev is not None and mapping_ev.content.get("mapping") is None:
        mapping_ev = None  # a baseline that mapped no claim: the rules run again (no LLM)
    attempts = 0
    if mapping_ev is not None:
        try:
            mapping = ClaimMapping.model_validate(
                mapping_ev.content["mapping"], context=mapping_context(context, mapping_ev)
            )
        except ValueError as e:  # should not happen for the same inputs; ask the LLM again
            notes.append(f"stored mapping {mapping_ev.evidence_id[:12]} rejected: {e}")
            mapping_ev = None
    reused = mapping is not None
    if mapping is None and rule_mapper is not None:  # rules-only baseline: no LLM
        mapping, unplanned, extra = rule_mapper(evidence, target, context, repo_dir)
        if mapping is None:  # stored too: the ledger shows each claim's reason (open)
            store.append_evidence(make_evidence(
                kind=BASELINE_MAPPING, source=target.source, locator="baseline:claim_mapping",
                content={"input_digest": digest, "mapping": None, "unplanned": unplanned},
                confidence="derived", authority="rule",
                links=[t.evidence_id for t in tolerances.values()],
            ))  # fmt: skip
            return OrchestratorOutcome(
                ok=False, target=target, mapping=None, mapping_evidence=None, train_config=tc,
                tolerances=tuple(tolerances.values()), plans=(), events_written=(),
                skipped_assumptions=(), errors=tuple(f"{c}: {w}" for c, w in unplanned.items()),
                attempts=0, input_digest=digest,
            )  # fmt: skip
        mapping_ev = make_evidence(
            kind=BASELINE_MAPPING,
            source=target.source,
            locator="baseline:claim_mapping",
            content={
                "input_digest": digest,
                "mapping": mapping.model_dump(mode="json"),
                "unplanned": unplanned,
                **extra,
            },  # fmt: skip
            confidence="derived",
            authority="rule",
            links=[*_cited_ids(mapping, context), *(f.evidence_id for f in facts)],
        )
        store.append_evidence(mapping_ev)
    if mapping is None:
        if llm is None:
            if llm_factory is None:
                raise ValueError("run_orchestrator: an LLM call is needed: pass llm or llm_factory")
            llm = llm_factory()
        call = map_claims(llm, prompt, context, max_tokens=max_tokens,
                          max_retries=max_retries)  # fmt: skip
        attempts = call.attempts
        notes += call.notes
        if call.mapping is None:
            return OrchestratorOutcome(
                ok=False, target=target, mapping=None, mapping_evidence=None, train_config=tc,
                tolerances=tuple(tolerances.values()), plans=(), events_written=(),
                skipped_assumptions=(), errors=tuple(notes), attempts=attempts,
                input_digest=digest,
            )  # fmt: skip
        mapping = call.mapping
        mapping_ev = make_evidence(
            kind="claim_mapping",
            source=target.source,
            locator=f"{ORCHESTRATOR_NODE}:claim_mapping",
            content={
                "input_digest": digest,
                "mapping": mapping.model_dump(mode="json"),
                **({"evicted": list(call.evicted)} if call.evicted else {}),
                "gate_attempts": call.attempts,  # additive: tries of the gate that answered
                **({"batches": list(call.batches)} if call.batches else {}),  # additive
            },
            confidence="derived",
            authority="llm",
            links=[*_cited_ids(mapping, context), *(f.evidence_id for f in facts)],
        )
        store.append_evidence(mapping_ev)
    assert mapping_ev is not None
    evidence = {**evidence, mapping_ev.evidence_id: mapping_ev}

    events = store.load_events()
    answers = resolved_answers(events, evidence)
    pdigest = plan_digest(digest, answers, applied_lesson_ids(evidence))
    _, _, repo = repo_evidence(evidence)
    read = _code_reader(repo, repo_dir)
    planned, errors, checks = plan_claims(
        mapping, mapping_ev, evidence, target, context, tolerances, pdigest, answers,
        lesson_overrides(evidence), read=read,
    )  # fmt: skip
    mismatch = [e for e in errors if f": {ARCHITECTURE_MISMATCH}: " in e]
    if mismatch and rule_mapper is None and (llm is not None or llm_factory is not None):
        # back to the orchestrator once, with the fix as feedback
        for ev in checks:
            store.append_evidence(ev)
        feedback = ("\n\n## Architecture check (code) rejected your mapping; fix it\n"
                    + "\n".join(f"- {e}" for e in mismatch))  # fmt: skip
        notes += [f"architecture check: {e}" for e in mismatch]
        llm = llm or llm_factory()  # type: ignore[misc]
        retry = map_claims(llm, prompt + feedback, context, max_tokens=max_tokens,
                           max_retries=max_retries)  # fmt: skip
        attempts += retry.attempts
        notes += retry.notes
        if retry.mapping is not None:
            mapping = retry.mapping
            mapping_ev = make_evidence(
                kind="claim_mapping", source=target.source,
                locator=f"{ORCHESTRATOR_NODE}:claim_mapping",
                content={"input_digest": digest, "mapping": mapping.model_dump(mode="json"),
                         "gate_attempts": retry.attempts,
                         **({"batches": list(retry.batches)} if retry.batches else {}),
                         "architecture_feedback": mismatch},
                confidence="derived", authority="llm",
                links=[*_cited_ids(mapping, context), *(f.evidence_id for f in facts)],
            )  # fmt: skip
            store.append_evidence(mapping_ev)
            evidence = {**evidence, mapping_ev.evidence_id: mapping_ev}
            reused = False
            planned, errors, checks = plan_claims(
                mapping, mapping_ev, evidence, target, context, tolerances, pdigest, answers,
                lesson_overrides(evidence), read=read,
            )  # fmt: skip
    errors += [f"{cid}: {why}" for cid, why in unplanned_of(mapping_ev).items()]
    for ev in checks:
        store.append_evidence(ev)
    opened = _open_plan_unknowns(store, events, planned, paper_setup_evidence(evidence))
    opened += open_selector_unknowns(store, (*events, *opened), checks)
    events = (*events, *opened)
    events = (*events, *resolve_selector_unknowns(store, events, checks))
    events = (
        *events,
        *resolve_conflict_unknowns(
            store, events, evidence, context.get("conflict_lift_checks", ())
        ),
    )
    for p in planned:
        store.append_evidence(p.evidence)
        store.append_evidence(lessons_used_evidence(p, evidence))

    # Assumption events: open unknowns each plan depends on; none for resolved ones, none twice
    stored = {**evidence, **{p.evidence.evidence_id: p.evidence for p in planned}}
    stored.update({ev.evidence_id: ev for ev in store.load_evidence().values()})
    states = fold_unknowns(events, stored)
    have = {(e.unknown_id, e.value, e.evidence_id) for e in events if isinstance(e, Assumption)}
    written: list[Assumption] = []
    skipped: list[str] = []
    for p in planned:
        for a in p.assumptions:
            state = states.get(a.unknown_id)
            if state is None:
                skipped.append(f"{a.unknown_id}: never opened")
                continue
            if state.status == "resolved":
                skipped.append(f"{a.unknown_id}: resolved")
                continue
            ev = Assumption(
                unknown_id=a.unknown_id, value=a.value, evidence_id=p.evidence.evidence_id
            )
            if (ev.unknown_id, ev.value, ev.evidence_id) in have:
                continue
            store.append_event(ev)
            have.add((ev.unknown_id, ev.value, ev.evidence_id))
            written.append(ev)
    return OrchestratorOutcome(
        ok=not errors,
        target=target,
        mapping=mapping,
        mapping_evidence=mapping_ev,
        train_config=tc,
        tolerances=tuple(tolerances.values()),
        plans=tuple(planned),
        events_written=tuple(written),
        skipped_assumptions=tuple(dict.fromkeys(skipped)),
        errors=(*notes, *errors),  # rejected attempts, then plan failures
        attempts=attempts,
        input_digest=digest,
        reused=reused,
        plan_digest=pdigest,
    )


def open_selector_unknowns(
    store: RunStore, events: Sequence[Any], checks: Sequence[Evidence]
) -> tuple[UnknownOpened, ...]:
    """D65: Unknown output_selector_<claim_id> for each failed selector check (once);
    ambiguous_selector_<claim_id> when more than one selector matched the claim's terms;
    D72 selector_conflict_<claim_id> when a matching name's label and context disagree.
    None for notebook_incomplete (the run stopped before the value: a missing run, not a
    missing setup detail)."""
    have = {e.unknown_id for e in events if isinstance(e, UnknownOpened)}
    out: list[UnknownOpened] = []
    for ev in checks:
        if (ev.kind != "output_selector" or ev.content.get("ok")
                or ev.content.get(NOTEBOOK_INCOMPLETE)):  # fmt: skip
            continue
        fmt = (
            SELECTOR_CONFLICT
            if ev.content.get("conflict")
            else AMBIGUOUS_UNKNOWN
            if ev.content.get("ambiguous")
            else SELECTOR_UNKNOWN
        )
        name = fmt.format(claim_id=ev.content["claim_id"])
        uid = unknown_id_for(name)
        if uid in have:
            continue
        e = UnknownOpened(unknown_id=uid, name=name, claim_ids=(str(ev.content["claim_id"]),),
                          evidence_id=ev.evidence_id)  # fmt: skip
        store.append_event(e)
        have.add(uid)
        out.append(e)
    return tuple(out)


def resolve_selector_unknowns(
    store: RunStore, events: Sequence[Any], checks: Sequence[Evidence]
) -> tuple[UnknownResolved, ...]:
    """A selector that validates resolves the claim's open output_selector_<claim_id> and
    ambiguous_selector_<claim_id> (once; value = the selector). The resolving record is
    selector_observed (execution, observed: the run produced exactly this output), linked
    to the output_selector check: rule evidence never resolves an Unknown by itself."""
    opened = {e.unknown_id: e for e in events if isinstance(e, UnknownOpened)}
    done = {e.unknown_id for e in events if isinstance(e, UnknownResolved)}
    out: list[UnknownResolved] = []
    for ev in checks:
        if ev.kind != "output_selector" or not ev.content.get("ok"):
            continue
        cid = str(ev.content["claim_id"])
        uids = [unknown_id_for(f.format(claim_id=cid)) for f in (SELECTOR_UNKNOWN,
                                                                  AMBIGUOUS_UNKNOWN)]  # fmt: skip
        todo = [u for u in uids if u in opened and u not in done]
        if not todo:
            continue
        obs = selector_observed_evidence(ev)
        store.append_evidence(obs)
        for uid in todo:
            r = resolve(opened[uid], obs, str(ev.content["selector"]))
            store.append_event(r)
            done.add(uid)
            out.append(r)
    return tuple(out)


def resolve_conflict_unknowns(
    store: RunStore, events: Sequence[Any], evidence: Mapping[str, Evidence],
    lift_checks: Sequence[Evidence],
) -> tuple[UnknownResolved, ...]:  # fmt: skip
    """D72: store code's checks of the human answers to selector_conflict_<claim_id>; a valid
    one resolves the open Unknown (value '<notebook>:<line>', by the human_input itself)."""
    opened = {e.unknown_id: e for e in events if isinstance(e, UnknownOpened)}
    done = {e.unknown_id for e in events if isinstance(e, UnknownResolved)}
    out: list[UnknownResolved] = []
    for chk in lift_checks:
        store.append_evidence(chk)
        if not chk.content.get("valid"):
            continue
        fmt = SELECTOR_ANSWER_KINDS.get(str(chk.content.get("unknown_kind")), SELECTOR_CONFLICT)
        uid = unknown_id_for(fmt.format(claim_id=chk.content["claim_id"]))
        ans = evidence.get(str(chk.content["answer_id"]))
        if uid not in opened or uid in done or ans is None:
            continue
        r = resolve(opened[uid], ans, str(ans.content.get("value")))
        store.append_event(r)
        done.add(uid)
        out.append(r)
    return tuple(out)


def _open_plan_unknowns(
    store: RunStore,
    events: Sequence[Any],
    planned: Sequence[PlannedClaim],
    setup: Mapping[str, Evidence],
) -> list[UnknownOpened]:
    """Open the Unknowns plans found (once each): architecture / architecture_depth (on their
    stable opener record) and setup fields whose paper value had no single value
    (unparseable_value, on the paper_setup evidence, like the spec's own Unknowns)."""
    have = {e.unknown_id for e in events if isinstance(e, UnknownOpened)}
    out: list[UnknownOpened] = []
    for p in planned:
        names = [(n, arch_unknown_evidence(n)) for n in (ARCH_UNKNOWN, ARCH_DEPTH_UNKNOWN)
                 if unknown_id_for(n) in p.plan.depends_on_unknowns]  # fmt: skip
        names += [(n, setup[n]) for n in unparseable_setup(p.notes) if n in setup]
        for name, opener in names:
            uid = unknown_id_for(name)
            if uid in have:
                continue
            if opener.kind == "architecture_check":
                store.append_evidence(opener)
            ev = UnknownOpened(unknown_id=uid, name=name, evidence_id=opener.evidence_id)
            store.append_event(ev)
            have.add(uid)
            out.append(ev)
    return out


def tolerance_summary(tolerance: Evidence) -> str:
    """The stored (pre-registered) tolerance as text."""
    c = tolerance.content
    return f"abs={c.get('abs'):g} ({c.get('reason', '')})"
