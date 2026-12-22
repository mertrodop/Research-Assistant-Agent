"""Rules-only baseline (`reproduce --baseline rules`): every LLM node replaced by rules, every
code node shared with the agent path (env, data, smoke + known fixes, claim workers, evaluator,
ledger, frozen gate, approval gates, budgets).

  A (environment)  packages from requirements*.txt, setup.py install_requires and README
                   `pip install` lines (first stated wins); the torch table rule is the env
                   node's own (plan_environment). No unknowns proposed.
  B (entrypoints)  the entrypoint candidates a README / shell-script python command runs
                   (the '#commands' scan); example = its first command naming a claim dataset,
                   else its first command; kind train iff it has '#metric_lines'.
  C (workflow)     train scripts = B's train entrypoints; metric outputs = the scanner's metric
                   lines of each that a claim's metric can be read from (claim_metric_lines:
                   a value with an allowed conversion to the claim's metric and unit; a
                   two-line metric is cited by its value line); none -> every scanner line of
                   the script (the frozen manifest then fails closed). Nothing else.
  plan (mapping)   per claim: the first README / script command of the planned entrypoint
                   whose arguments name the claim's dataset (case / punctuation insensitive,
                   per token, path components and flag=value split); its dataset flag is the
                   one claim arg. Setup fields: an override (source=paper) where the entrypoint
                   has a flag for the field (exact --<name>, else - / _ swapped, else an alias
                   of SETUP_FLAG_ALIASES; the rule is stored as setup_rules) and the paper
                   states a value that parses with it; others keep the repo default.
                   Metric: the first scanned metric line + conversion + scale citation
                   (from metric_resolve's value path) that the shared ClaimMap gate accepts.
                   No matching command -> unplanned "not_planned: baseline_no_command" (the
                   ledger: open with that reason).
The mapping is stored as baseline_mapping evidence (authority rule) and goes through the same
gate (ClaimMapping validation), plan_claims and build_run_plan as the LLM's. Smoke: known
fixes only (routing.decide_smoke rules_only); no Reflexion (one attempt per claim).

compare_plans / dry_report: --baseline-dry's field-level diff of the baseline RunPlan against
the agent store's newest stored run_plan per claim."""

from __future__ import annotations

import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, get_args

from pydantic import BaseModel

from reproducer.domain.contracts import (
    ArgOption,
    ClaimMap,
    ClaimMapping,
    Conversion,
    EntrypointList,
    EnvSpec,
    MetricOutput,
    WorkflowAnalysis,
    find_option,
    normalize_token,
    parse_arg_value,
)
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.ledger import NOT_PLANNED, not_planned_reason
from reproducer.domain.metric_resolve import resolve_metric_value
from reproducer.domain.patching import repo_relative
from reproducer.domain.run_plan import (
    allowed_conversions,
    command_flags,
    metric_candidates,
    metric_value_index,
    parse_metric_line,
    placeholder_count,
    two_line_parts,
)
from reproducer.graph.nodes.orchestrator import (
    BASELINE_MAPPING,
    PlanTarget,
    _claim_metric_lines,
    _code_reader,
    _observed_code,
    _result,
    metric_lines_evidence,
    unplanned_of,
)
from reproducer.graph.nodes.subtasks import (
    _SUBTASKS,
    Requirement,
    _cited_ids,
    _parse_requirement,
    load_repo_facts,
    parse_requirements_txt,
    parse_setup_py,
    subtask_code_version,
    subtask_sections,
    unparsable_command_targets,
)
from reproducer.graph.state import SubtaskSummary
from reproducer.providers.store import RunStore

BASELINE_NO_COMMAND = "baseline_no_command"
BASELINE_OTHER_ENTRYPOINT = "baseline_other_entrypoint"
BASELINE_NO_CLAIM_FLAG = "baseline_no_claim_flag"
BASELINE_NO_METRIC = "baseline_no_metric_line"
_TOKEN_SPLIT_RE = re.compile(r"[=/:,]")
_PIP_RE = re.compile(r"\bpip3?\s+install\s+(?P<args>.+)$")


# --------------------------------------------------------------------------- commands


@dataclass(frozen=True)
class Command:
    evidence_id: str  # the '<source>#commands' evidence
    path: str  # the entrypoint it runs
    line: str


def repo_commands(evidence: Mapping[str, Evidence]) -> list[Command]:
    """Every verified README / shell-script python command, in evidence (scan) order."""
    return [
        Command(ev.evidence_id, str(r["path"]), str(r["line"]))
        for ev in evidence.values()
        if ev.locator.endswith("#commands") and ev.content.get("parser") == "commands"
        for r in _result(ev)
        if isinstance(r.get("path"), str) and isinstance(r.get("line"), str)
    ]


def _arg_tokens(line: str) -> list[str]:
    try:
        tokens = shlex.split(line, comments=True)
    except ValueError:
        tokens = line.split()
    return tokens


def mentions_dataset(line: str, dataset: str) -> bool:
    """The command names the dataset: some token, or a part of it split at = / : , (flag=value,
    paths), equals the dataset name with case and punctuation ignored ("--dataset cifar10" and
    "data/CIFAR-10" name "CIFAR-10"; "cifar100" does not)."""
    want = normalize_token(dataset)
    if not want:
        return False
    return any(
        normalize_token(part) == want
        for tok in _arg_tokens(line)
        for part in [tok, *_TOKEN_SPLIT_RE.split(tok)]
    )


def _claim_datasets(state: Mapping[str, Any]) -> list[str]:
    spec = state.get("spec")
    return [c.dataset for c in spec.claims] if spec is not None else []


def _claims(state: Mapping[str, Any]) -> list[Any]:
    spec = state.get("spec")
    return list(spec.claims) if spec is not None else []


def _ordered_entrypoints(
    commands: Sequence[Command], candidates: set[str], datasets: Sequence[str]
) -> list[tuple[str, Command]]:
    """(path, example) per candidate a command runs: the paths with a dataset-naming command
    first (in command order), then the others; example = the first dataset-naming command of
    the path, else its first command."""
    runs = [c for c in commands if c.path in candidates]
    naming = [c for c in runs if any(mentions_dataset(c.line, d) for d in datasets)]
    out: dict[str, Command] = {}
    for c in [*naming, *runs]:
        out.setdefault(c.path, c)
    return list(out.items())


# --------------------------------------------------------------------------- subtasks A / B / C


def _cite(evidence_id: str, quote: str) -> dict[str, str]:
    return {"evidence_id": evidence_id, "quote": quote}


def _package(req: Requirement, evidence_id: str, quote: str) -> dict[str, Any]:
    spec = req.spec or ""
    version = spec[2:] if spec.startswith("==") and "," not in spec else None
    return {"name": req.name, "version": version, "citation": _cite(evidence_id, quote)}


def rule_env_spec(evidence: Mapping[str, Evidence], context: Mapping[str, Any]) -> EnvSpec:
    """A: requirements*.txt, setup.py install_requires, README pip lines (first per name)."""
    texts: Mapping[str, str] = context["texts"]
    found: dict[str, dict[str, Any]] = {}

    def add(req: Requirement | Any, evidence_id: str, quote: str) -> None:
        if isinstance(req, Requirement):
            found.setdefault(normalize_token(req.name), _package(req, evidence_id, quote))

    groups: list[list[tuple[Requirement | Any, str, str]]] = [[], [], []]
    for ev_id, text in texts.items():
        ev = evidence[ev_id]
        name = str(ev.content.get("path", ev.locator)).rsplit("/", 1)[-1].lower()
        if ev.kind == "repo_file" and name.startswith("requirements") and name.endswith(".txt"):
            groups[0] += [(r, ev_id, r.raw) for r in parse_requirements_txt(text).requirements]
        elif ev.kind == "repo_file" and name == "setup.py":
            for raw in parse_setup_py(text).install_requires or ():
                groups[1].append((_parse_requirement(raw, 0), ev_id, raw))
        elif ev.kind == "readme":
            for line in text.splitlines():
                m = _PIP_RE.search(line)
                if m is None:
                    continue
                for tok in _arg_tokens(m["args"]):
                    if tok.startswith("-") or tok in (".", "..") or "/" in tok:
                        continue
                    groups[2].append((_parse_requirement(tok, 0), ev_id, line.strip()))
    for group in groups:
        for req, ev_id, quote in group:
            add(req, ev_id, quote)
    ctx = {**context, "allowed_unknowns": frozenset()}
    packages = []
    for p in found.values():  # a fact the gate rejects (e.g. a quote it cannot snap) is left out
        try:
            EnvSpec.model_validate({"packages": [p]}, context=ctx)
        except ValueError:
            continue
        packages.append(p)
    return EnvSpec.model_validate({"packages": packages}, context=ctx)


def rule_entrypoints(
    evidence: Mapping[str, Evidence], context: Mapping[str, Any], datasets: Sequence[str]
) -> EntrypointList:
    """B: every candidate a README / shell-script command runs (see _ordered_entrypoints)."""
    metric = context["metric_line_evidence"]
    items = [
        {"path": path, "kind": "train" if path in metric else "other",
         "example": _cite(c.evidence_id, c.line)}
        for path, c in _ordered_entrypoints(
            repo_commands(evidence), set(context["entrypoint_args"]), datasets)
    ]  # fmt: skip
    if not items:
        raise ValueError("baseline_rules: no README / shell-script command runs an entrypoint")
    return EntrypointList.model_validate({"entrypoints": items}, context=context)


def claim_metric_lines(
    results: Sequence[Mapping[str, Any]], claims: Sequence[Any]
) -> list[tuple[str, str]]:
    """(scanner line to cite, metric name) for every metric line (two-line metrics included,
    run_plan.metric_candidates) whose printed value some claim's metric can be read from: the
    claim's value index (the one placeholder, or metric_value_index) names a value with an
    allowed conversion to the claim's metric and unit. A two-line metric is cited by its
    value line (the label prints no value). Scanner order, no duplicates."""
    out: dict[str, str] = {}
    for key, _path, _no in metric_candidates(results):
        try:
            n = placeholder_count(key)
            parts = two_line_parts(key)
        except ValueError:
            continue
        for c in claims:
            idx = 0 if n == 1 else metric_value_index(key, c.metric, c.unit)
            if n == 0 or idx is None:
                continue
            try:
                name = parse_metric_line(key, idx if n > 1 else None).name or ""
            except ValueError:
                continue
            if name and allowed_conversions(name, c.metric, c.unit):
                out.setdefault(parts[1] if parts is not None else key, name)
                break
    return list(out.items())


def rule_workflow(
    evidence: Mapping[str, Evidence],
    context: Mapping[str, Any],
    datasets: Sequence[str],
    claims: Sequence[Any] = (),
) -> WorkflowAnalysis:
    """C: B's train entrypoints and the scanner's claim metric lines of each (module
    docstring); a script with none cites every scanner line."""
    metric: Mapping[str, str] = context["metric_line_evidence"]
    train = [p for p, _ in _ordered_entrypoints(repo_commands(evidence),
                                                 set(context["entrypoint_args"]), datasets)
             if p in metric]  # fmt: skip
    outputs: list[dict[str, Any]] = []
    for path in train:
        results = _result(evidence[metric[path]])
        cited = claim_metric_lines(results, claims)
        if not cited:  # nothing a claim reads: every line (fails closed in the manifest)
            cited = []
            for r in results:
                try:
                    name = parse_metric_line(str(r["line"])).name or "metric"
                except ValueError:
                    name = "metric"
                cited.append((str(r["line"]), name))
        for line, name in cited:
            try:
                item = {"path": path, "metric": name,
                        "citation": _cite(metric[path], line)}  # fmt: skip
                MetricOutput.model_validate(item, context=context)
            except ValueError:
                continue
            outputs.append(item)
    data = {"train_scripts": train, "metric_outputs": outputs}
    return WorkflowAnalysis.model_validate(data, context=context)


def rule_subtask_node(
    kind: str, state: Mapping[str, Any], deps: Mapping[str, Any]
) -> dict[str, Any]:
    """The baseline's subtask A / B / C: the same inputs and output evidence (kind, locator) as
    subtasks._subtask_node, made by rules (authority rule, zero LLM calls)."""
    evidence = {ev.evidence_id: ev for ev in state["evidence"]}
    facts, scan = load_repo_facts(evidence)

    def failed(why: str) -> dict[str, Any]:
        summary = SubtaskSummary(kind=kind, ok=False, attempts=0, tokens=0, latency_s=0.0,
                                 errors=(why,))  # type: ignore[arg-type]  # fmt: skip
        return {"evidence": [], "events": [], "outcomes": [summary]}

    if kind == "B" and (blocked := unparsable_command_targets(evidence, scan)):
        return failed("; ".join(f"unparsable entrypoint {p}: {w}" for p, w in blocked.items()))
    context, _ = subtask_sections(evidence, facts, scan)
    datasets = _claim_datasets(state)
    try:
        value: BaseModel
        if kind == "A":
            value = rule_env_spec(evidence, context)
        elif kind == "B":
            value = rule_entrypoints(evidence, context, datasets)
        else:
            value = rule_workflow(evidence, context, datasets, _claims(state))
    except ValueError as e:
        return failed(f"baseline_rules: {e}")
    ev = make_evidence(
        kind=_SUBTASKS[kind][2],
        source=state["source"],
        locator=f"subtask:{kind}",
        # code_version: stale when the code it depends on changes (subtask_code_version)
        content={**value.model_dump(mode="json"), "code_version": subtask_code_version(kind)},
        confidence="derived",
        authority="rule",
        links=sorted(_cited_ids(value)),
    )
    summary = SubtaskSummary(kind=kind, ok=True, attempts=0, tokens=0,
                             latency_s=0.0)  # type: ignore[arg-type]  # fmt: skip
    return {"evidence": [ev], "events": [], "outcomes": [summary]}


# --------------------------------------------------------------------------- plan (mapping)


# Setup field -> flag aliases (fixed; a group lists equivalent names, matching is symmetric).
# Order of the rules, first hit wins: "exact" (--<field>), "separator" (--<field> with - and _
# swapped), "alias" (--<other name of the field's group>, - or _, group order). An alias is
# used only when no exact / separator flag exists; a flag that exists but does not parse the
# paper value is not replaced by an alias (the field keeps the repo default).
SETUP_FLAG_ALIASES: tuple[tuple[str, ...], ...] = (
    ("learning_rate", "lr"),
    ("batch_size", "bs"),
    ("epochs", "num_epochs", "n_epochs"),
    ("weight_decay", "wd"),
    ("momentum",),
    ("seed",),
)


def _sep(name: str) -> str:
    return name.lower().replace("-", "_")


def setup_flag_candidates(name: str) -> list[tuple[str, str]]:
    """(flag, rule) in matching order for a setup field name (see SETUP_FLAG_ALIASES)."""
    out = [(f"--{name}", "exact")]
    for variant in (name.replace("_", "-"), name.replace("-", "_")):
        if variant != name:
            out.append((f"--{variant}", "separator"))
    group = next((g for g in SETUP_FLAG_ALIASES if _sep(name) in g), ())
    for alias in group:
        if alias != _sep(name):
            out += [(f"--{alias}", f"alias:{alias}"), (f"--{alias.replace('_', '-')}",
                                                         f"alias:{alias}")]  # fmt: skip
    return list(dict.fromkeys(out))


def match_setup_flag(spec: Sequence[ArgOption], name: str) -> tuple[ArgOption, str, str] | None:
    """(option, flag as written, rule) of the first candidate flag the entrypoint defines."""
    for flag, rule in setup_flag_candidates(name):
        opt = find_option(tuple(spec), flag)
        if opt is not None:
            return opt, flag, rule
    return None


def _setup_mappings(target: PlanTarget, paper_setup: Mapping[str, Any],
                    skip_dests: set[str | None]) -> tuple[list[dict[str, str]],
                                                          dict[str, dict[str, str]]]:  # fmt: skip
    """(setup mappings, setup name -> {flag, rule}): a setup field the entrypoint has a flag
    for (match_setup_flag), with a stated paper value that parses with it."""
    out, rules = [], {}
    for name, value in paper_setup.items():
        hit = match_setup_flag(target.argparse_spec, name)
        if value is None or hit is None:
            continue
        opt, flag, rule = hit
        if not opt.takes_value or opt.dest in skip_dests:
            continue
        try:
            parse_arg_value(opt, str(value))
        except ValueError:
            continue
        out.append({"setup_name": name, "flag": flag})
        rules[name] = {"flag": flag, "rule": rule}
    return out, rules


def _metric_maps(
    cid: str, evidence: Mapping[str, Evidence], target: PlanTarget,
    context: Mapping[str, Any], repo_dir: Path | None,
) -> list[dict[str, Any]]:  # fmt: skip
    """Metric map candidates in scanner order: line, then conversion (Conversion order), then
    a scale citation of the entrypoint code on the value's resolved path (the x100 site, the
    path's lines, the print line)."""
    repo = {k: ev for k, ev in evidence.items() if ev.source == target.source}
    lines_ev = metric_lines_evidence(repo, target.entrypoint)
    code_ev = _observed_code(repo, target.entrypoint)
    if lines_ev is None or code_ev is None:
        return []
    code = str(code_ev.content["head"]).splitlines()
    allowed_all = context["metric_conversions"].get(lines_ev.evidence_id, {})
    read = _code_reader(repo, repo_dir)
    out = []
    claim = {cid: context["claims"][cid]}
    for key, line_no, _, idx, _ in _claim_metric_lines(lines_ev, target, claim):
        allowed = allowed_all.get(key, {}).get(cid, frozenset())
        if not allowed:
            continue
        res = resolve_metric_value(read, target.repo_files, target.entrypoint, line_no, idx)
        nos = [res.scale.line] if res.scale and res.scale.path == target.entrypoint else []
        nos += sorted(res.lines.get(target.entrypoint, ())) + [line_no]
        quotes = list(dict.fromkeys(code[n - 1].strip() for n in nos
                                    if 0 < n <= len(code) and code[n - 1].strip()))  # fmt: skip
        for conv in get_args(Conversion):
            if conv in allowed:
                out += [{"metric_line_ref": lines_ev.evidence_id,
                         "metric_line_quote": _cite(lines_ev.evidence_id, key),
                         "conversion": conv, "scale_citation": _cite(code_ev.evidence_id, q)}
                        for q in quotes]  # fmt: skip
    return out


def map_claim(
    cid: str, evidence: Mapping[str, Evidence], target: PlanTarget,
    context: Mapping[str, Any], repo_dir: Path | None,
) -> ClaimMap | str:  # fmt: skip
    """The rule ClaimMap of one claim (gate-validated), else the unplanned reason."""
    claim = context["claims"][cid]
    repo = {k: ev for k, ev in evidence.items() if ev.source == target.source}
    naming = [c for c in repo_commands(repo) if mentions_dataset(c.line, claim.dataset)]
    if not naming:
        return BASELINE_NO_COMMAND
    on_target = [c for c in naming if c.path == target.entrypoint]
    if not on_target:
        return (f"{BASELINE_OTHER_ENTRYPOINT}: {naming[0].path} names {claim.dataset!r}, the "
                f"planned entrypoint is {target.entrypoint}")  # fmt: skip
    pick = on_target[0]
    try:
        pairs = command_flags(pick.line, target.entrypoint, target.argparse_spec)
    except ValueError as e:
        return f"{BASELINE_NO_CLAIM_FLAG}: {e}"
    flag = next(((f, v) for f, v in pairs if v is not None and mentions_dataset(v, claim.dataset)),
                None)  # fmt: skip
    if flag is None:
        return (f"{BASELINE_NO_CLAIM_FLAG}: {pick.line!r} names {claim.dataset!r} but not as a "
                "flag value")  # fmt: skip
    opt = find_option(target.argparse_spec, flag[0])
    setup, _ = _setup_mappings(target, context["paper_setup"], {opt.dest if opt else None})
    errors: list[str] = []
    for metric in _metric_maps(cid, evidence, target, context, repo_dir):
        data = {"claim_id": cid, "claim_args": [{"flag": flag[0], "value": flag[1]}],
                "setup_mappings": setup, "metric": metric}  # fmt: skip
        try:
            return ClaimMap.model_validate(data, context=context)
        except ValueError as e:
            errors.append(str(e).splitlines()[0])
    return f"{BASELINE_NO_METRIC}" + (f": {errors[0][:200]}" if errors else "")


def baseline_rule_mapping(
    evidence: Mapping[str, Evidence], target: PlanTarget, context: Mapping[str, Any],
    repo_dir: Path | None,
) -> tuple[ClaimMapping | None, dict[str, str], dict[str, Any]]:  # fmt: skip
    """orchestrator.RuleMapper: (the gate-validated ClaimMapping of the claims the rules map,
    claim_id -> reason for the others, extra evidence content: setup_rules = setup name ->
    {flag, rule} of each mapped field). Setup fields no claim maps are listed unmapped."""
    maps: list[ClaimMap] = []
    unplanned: dict[str, str] = {}
    for cid in context["claims"]:
        got = map_claim(cid, evidence, target, context, repo_dir)
        if isinstance(got, str):
            unplanned[cid] = f"{NOT_PLANNED}: {got}"  # the ledger shows it as is (open)
        else:
            maps.append(got)
    if not maps:
        return None, unplanned, {}
    mapped = {m.setup_name for c in maps for m in c.setup_mappings}
    _, rules = _setup_mappings(target, context["paper_setup"], set())
    unmapped = [
        {"setup_name": n, "reason": "baseline_rules: not stated by the paper (repo default)"
         if v is None else (f"baseline_rules: no argparse flag for {n} (exact, - / _ or alias)"
                            " that parses the paper value (repo default)")[:200]}
        for n, v in context["paper_setup"].items() if n not in mapped
    ]  # fmt: skip
    ctx = {**context, "claims": {c: v for c, v in context["claims"].items() if c not in unplanned}}
    data = {"claims": [m.model_dump(mode="json") for m in maps], "unmapped_setup": unmapped}
    # which rule matched each mapped setup field (stored with the mapping evidence)
    setup_rules = {n: r for n, r in rules.items() if n in mapped}
    return ClaimMapping.model_validate(data, context=ctx), unplanned, {"setup_rules": setup_rules}


# --------------------------------------------------------------------------- --baseline-dry


# the RunPlan fields --baseline-dry compares (evidence ids differ between stores: left out)
COMPARED_FIELDS = ("entrypoint", "config", "args", "config_overrides", "dataset", "metric")


@dataclass(frozen=True)
class PlanComparison:
    """Main result: the baseline plan against the agent's FIRST stored plan (pre-lesson).
    after_lessons: the same comparison against the agent's newest plan, only when that differs
    from the first (it was re-planned: Reflexion lessons, or a resolved unknown)."""

    claim_id: str
    # identical | same_values (every value equal, only arg / override sources differ) |
    # different | baseline_not_planned | agent_not_planned
    status: str
    diffs: tuple[str, ...] = ()  # "<field>: agent <x> | baseline <y>"
    detail: str = ""
    after_lessons: PlanComparison | None = None


def _keyed(items: Any, key: str, sources: bool = True) -> dict[str, str]:
    """args / config_overrides -> {flag or key: "value (source)"} (sources False: "value")."""
    out: dict[str, str] = {}
    for it in items or ():
        if isinstance(it, Mapping):
            v = it.get("value")
            text = "(flag)" if v is None else str(v)
            out[str(it.get(key))] = f"{text} ({it.get('source')})" if sources else text
    return out


SAME_VALUES = "same_values"
STATUS_TEXT = {SAME_VALUES: "same values (provenance differs)"}


def compare_plans(
    claim_id: str,
    agent: Mapping[str, Any] | None,
    baseline: Mapping[str, Any] | None,
    baseline_reason: str = "",
    agent_reason: str = "no run_plan in the agent store",
) -> PlanComparison:
    """Field-level diff of two stored RunPlans (run_plan content["plan"]) over COMPARED_FIELDS;
    args and overrides per flag / key with their sources. Status identical (no diff),
    same_values (every diff is a source only: the same flags / keys with the same values), else
    different. A side without a plan: status baseline_not_planned / agent_not_planned with
    that side's reason (baseline first)."""
    if baseline is None:
        return PlanComparison(claim_id, "baseline_not_planned", detail=baseline_reason or "-")
    if agent is None:
        return PlanComparison(claim_id, "agent_not_planned", detail=agent_reason)
    diffs: list[str] = []
    values_differ = False
    for f in COMPARED_FIELDS:
        if f in ("args", "config_overrides"):
            key = "flag" if f == "args" else "key"
            a, b = _keyed(agent.get(f), key), _keyed(baseline.get(f), key)
            va = _keyed(agent.get(f), key, sources=False)
            vb = _keyed(baseline.get(f), key, sources=False)
            for k in sorted(set(a) | set(b)):
                if a.get(k) != b.get(k):
                    diffs.append(f"{f} {k}: agent {a.get(k, '-')} | baseline {b.get(k, '-')}")
                    values_differ |= k not in va or k not in vb or va[k] != vb[k]
        elif agent.get(f) != baseline.get(f):
            diffs.append(f"{f}: agent {agent.get(f)!r} | baseline {baseline.get(f)!r}")
            values_differ = True
    status = "identical" if not diffs else ("different" if values_differ else SAME_VALUES)
    return PlanComparison(claim_id, status, tuple(diffs))


def newest_plans(evidence: Mapping[str, Evidence]) -> dict[str, Mapping[str, Any]]:
    """claim_id -> the plan of the newest stored run_plan (store order)."""
    out: dict[str, Mapping[str, Any]] = {}
    for ev in evidence.values():
        if ev.kind == "run_plan" and isinstance(ev.content.get("plan"), Mapping):
            out[str(ev.content["claim_id"])] = ev.content["plan"]
    return out


def first_plans(evidence: Mapping[str, Evidence]) -> dict[str, Mapping[str, Any]]:
    """claim_id -> the plan of the first stored run_plan (store order): the agent's plan before
    any Reflexion lesson changed it."""
    out: dict[str, Mapping[str, Any]] = {}
    for ev in evidence.values():
        if ev.kind == "run_plan" and isinstance(ev.content.get("plan"), Mapping):
            out.setdefault(str(ev.content["claim_id"]), ev.content["plan"])
    return out


def _same_plan(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    return compare_plans("", a, b).status == "identical"


def setup_stop_reason(records: Sequence[Evidence]) -> str:
    """Why a store that never planned has no plan, with the failure when its newest stage is a
    capped smoke: "not_planned: <stop_reason>: <exc_type>: <message> at <file>:<line>" (the
    stored traceback's repo frame); otherwise ledger.not_planned_reason."""
    stages = ("smoke_result", "data_stage_failed")
    last = next((ev for ev in reversed(records) if ev.kind in stages), None)
    c = last.content if last is not None and last.kind == "smoke_result" else {}
    stop, tb = c.get("stop_reason"), c.get("traceback")
    if not (c.get("capped") and not c.get("passed") and stop and isinstance(tb, Mapping)):
        return not_planned_reason(records)
    msg = " ".join(str(tb.get("message") or "").strip().split("\n", 1)[0].split())
    what = f"{tb.get('exc_type') or 'error'}: {msg}"
    what = what if len(what) <= 160 else what[:157] + "..."
    frame = tb.get("repo_frame") or {}
    where = (f" at {repo_relative(str(frame.get('file'))) or frame.get('file')}:"
             f"{frame.get('line')}" if frame.get("file") else "")  # fmt: skip
    return f"{NOT_PLANNED}: {stop}: {what}{where}"


def dry_report(
    baseline: RunStore, agent: RunStore, claim_ids: Sequence[str],
    failures: Mapping[str, str] | None = None,
) -> list[PlanComparison]:  # fmt: skip
    """One comparison per claim (claim_ids order): the baseline store's newest plan against the
    agent store's first plan (pre-lesson), plus, when the agent's newest plan differs from its
    first, the comparison against that one (after_lessons). failures: claim_id -> why the
    baseline did not plan it (the plan node's; default: the stored baseline_mapping's
    unplanned reasons; a store that never planned: setup_stop_reason)."""
    b_ev = baseline.load_evidence()
    reasons = dict(failures or {})
    for ev in b_ev.values():
        if ev.kind == BASELINE_MAPPING:
            for c, why in unplanned_of(ev).items():
                reasons.setdefault(c, why)
    if not any(ev.kind == BASELINE_MAPPING for ev in b_ev.values()):
        # setup stopped before planning (smoke cap, data failure, ...): its stop reason
        why = setup_stop_reason(list(b_ev.values()))
        for c in claim_ids:
            reasons.setdefault(c, why)
    a_ev = agent.load_evidence()
    b, a, a_new = newest_plans(b_ev), first_plans(a_ev), newest_plans(a_ev)
    # an agent store that never planned: why (its newest stage outcome, as its ledger says)
    a_why = "no run_plan for this claim in the agent store" if a else (
        f"agent store: {not_planned_reason(list(a_ev.values()))}")  # fmt: skip
    rows = []
    for c in claim_ids:
        row = compare_plans(c, a.get(c), b.get(c), reasons.get(c, ""), a_why)
        first, newest = a.get(c), a_new.get(c)
        if first is not None and newest is not None and not _same_plan(first, newest):
            row = replace(row, after_lessons=compare_plans(c, newest, b.get(c),
                                                           reasons.get(c, "")))  # fmt: skip
        rows.append(row)
    return rows


def format_dry_report(rows: Sequence[PlanComparison]) -> list[str]:
    """Main column: vs the agent's first plan; the after-lessons column follows, indented."""
    out = []
    for r in rows:
        mark = " [vs agent's first plan]" if r.after_lessons is not None else ""
        status = STATUS_TEXT.get(r.status, r.status)
        out.append(f"{r.claim_id}: {status}" + (f" ({r.detail})" if r.detail else "") + mark)
        out += [f"  {d}" for d in r.diffs]
        if (x := r.after_lessons) is not None:
            out.append("  after Reflexion lessons (agent's newest plan): "
                       f"{STATUS_TEXT.get(x.status, x.status)}")  # fmt: skip
            out += [f"    {d}" for d in x.diffs]
    out.append(f"{_counts(rows)} of {len(rows)} claim(s) (vs the agent's first plans)")
    later = [r.after_lessons for r in rows if r.after_lessons is not None]
    if later:
        out.append(f"after Reflexion lessons: {len(later)} claim(s) re-planned: {_counts(later)}")
    return out


def _counts(rows: Sequence[PlanComparison]) -> str:
    """identical n / same values (provenance differs) n / different n (+ not planned n)."""
    n = {s: sum(r.status == s for r in rows) for s in ("identical", SAME_VALUES, "different")}
    other = len(rows) - sum(n.values())
    text = (f"identical {n['identical']} / {STATUS_TEXT[SAME_VALUES]} {n[SAME_VALUES]} / "
            f"different {n['different']}")  # fmt: skip
    return text + (f" / not planned {other}" if other else "")


def comparison_json(r: PlanComparison) -> dict[str, Any]:
    out: dict[str, Any] = {"claim_id": r.claim_id, "status": r.status, "diffs": list(r.diffs),
                           "detail": r.detail}  # fmt: skip
    if r.after_lessons is not None:
        out["after_lessons"] = {"status": r.after_lessons.status,
                                "diffs": list(r.after_lessons.diffs)}  # fmt: skip
    return out
