"""Output selectors (D65): a key into what a notebook run produced, for claims no flag selects.

A notebook that computes every number of a table in one execution has no per-claim flag: the
claim's value is one of many outputs of the same run. The orchestrator LLM proposes a selector
per claim; code checks it against a real run's outputs (never the repo's shipped files) and
reads the value through it.

Selector forms (string):
  output:<label>                 a line the executed notebook printed, "<label> <number>" (the
                                 label is the line's text before its last number, stripped of
                                 a leading "- " and trailing ":" / "=" / whitespace); with the
                                 executed notebook, prefixed by its section context: the
                                 nearest preceding header line(s) of the same cell's output
                                 ("MNLI > xsmall accuracy"; printed_outputs)
  file:<relpath>#<k1>.<k2>...    a numeric leaf of a JSON file the run wrote (fresh: written
                                 during the run, bytes differ from the repo's), dotted key path
                                 (list items by index)

Blind selection: the LLM is shown selector names only (never a value), and code accepts a
selector by terms only (dataset, model terms, metric), never by closeness to the paper's
value; a claim more than one selector matches by terms is ambiguous (not planned).

The text a run's outputs are read from is the smoke/run metric text (domain/notebook.py
metric_text): the executed notebook's outputs, then "[file <rel>]" sections. When the executed
notebook is at hand, printed labels are read from it cell by cell instead (section context),
both when the selector is checked and when the value is read.

Pure: no IO."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from reproducer.domain.contracts import ResultClaim, appears_in, normalize_token

OUTPUT_PREFIX = "output:"
FILE_PREFIX = "file:"
_NUM = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"
_LAST_NUM_RE = re.compile(rf"({_NUM})\s*%?\s*[)\]]?\s*$")
_FILE_HEADER_RE = re.compile(r"^\[file (?P<rel>[^\]]+)\]$")
MAX_PROMPT_SELECTORS = 400
SECTION_SEP = " > "  # section context > printed label
MAX_HEADER_LINES = 2  # nearest preceding header lines kept per printed label
MAX_HEADER_CHARS = 80  # a longer line without a number is text, not a header


def selector_error(selector: str) -> str | None:
    """None if `selector` is well formed, else why not (syntax only)."""
    if selector.startswith(OUTPUT_PREFIX):
        return None if selector[len(OUTPUT_PREFIX) :].strip() else "output: needs a label"
    if selector.startswith(FILE_PREFIX):
        rel, sep, path = selector[len(FILE_PREFIX) :].partition("#")
        if not sep or not rel.strip() or not path.strip():
            return "file: selector needs '<relpath>#<key path>'"
        if rel.startswith("/") or ".." in rel.split("/"):
            return "file: path must be relative to the repo, without '..'"
        return None
    return f"selector must start with {OUTPUT_PREFIX!r} or {FILE_PREFIX!r}"


def selector_key(selector: str) -> str:
    """The text the term check reads: the label, or '<relpath>#<key path>'."""
    if selector.startswith(OUTPUT_PREFIX):
        return selector[len(OUTPUT_PREFIX) :].strip()
    return selector[len(FILE_PREFIX) :]


def selector_pattern(selector: str) -> str:
    """The code-built pattern recorded on the plan's MetricSource: for output: selectors the
    regex of the printed line (label, then the number), for file: selectors the escaped
    selector (the value is read through the JSON path, not a regex)."""
    if selector.startswith(OUTPUT_PREFIX):  # the printed line's own label (no section)
        label = re.escape(selector_key(selector).rsplit(SECTION_SEP, 1)[-1])
        return rf"^\s*(?:-\s*)?{label}\s*[:=]?\s*\(?({_NUM})"
    return re.escape(selector)


def printed_label(line: str) -> tuple[str, float] | None:
    """(label, value) of a printed "<label> <number>" line, None without either."""
    m = _LAST_NUM_RE.search(line)
    if m is None:
        return None
    label = line[: m.start()].strip()
    if label.startswith("- "):
        label = label[2:].strip()
    label = label.rstrip(":=( \t").strip()
    if not label or not any(c.isalpha() for c in label):
        return None
    try:
        value = float(m.group(1))
    except ValueError:
        return None
    return (label, value) if math.isfinite(value) else None


def _leaves(obj: Any, prefix: str, out: dict[str, float], limit: int) -> None:
    if len(out) >= limit:
        return
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if math.isfinite(float(obj)):
            out[prefix] = float(obj)
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _leaves(v, f"{prefix}.{k}" if prefix else str(k), out, limit)
    elif isinstance(obj, list) and len(obj) <= 50:  # long lists are data (predictions), skip
        for i, v in enumerate(obj):
            _leaves(v, f"{prefix}.{i}" if prefix else str(i), out, limit)


@dataclass(frozen=True)
class RunOutputs:
    """What one run produced: printed label -> every value printed under it (in order), and
    per fresh JSON file its numeric leaves (dotted path -> value)."""

    printed: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    files: Mapping[str, Mapping[str, float]] = field(default_factory=dict)

    def selectors(self) -> dict[str, float | None]:
        """Every selector this run can answer: selector -> value (None: printed several
        times with different values, ambiguous)."""
        out: dict[str, float | None] = {}
        for label, values in self.printed.items():
            out[OUTPUT_PREFIX + label] = values[0] if len(set(values)) == 1 else None
        for rel, leaves in self.files.items():
            for path, v in leaves.items():
                out[f"{FILE_PREFIX}{rel}#{path}"] = v
        return out

    def selector_names(self) -> tuple[str, ...]:
        """The selectors with one numeric value, NAMES ONLY (blind selection: what the LLM is
        shown never carries a value)."""
        return tuple(s for s, v in self.selectors().items() if v is not None)


def _header(line: str) -> str | None:
    """A section header line of a cell's output: short text with letters and no trailing
    number (e.g. "MNLI", "=== e-SNLI results ===", "model: xsmall"), stripped of
    decoration; None for anything else."""
    text = line.strip().strip("=#*-_~:|> \t").strip()
    if not text or len(text) > MAX_HEADER_CHARS or not any(c.isalpha() for c in text):
        return None
    return None if printed_label(line) is not None else text


def _cell_stdout(cell: Mapping[str, Any]) -> list[str]:
    """The lines a code cell printed to stdout or returned (stderr is warnings, never a
    header)."""
    lines: list[str] = []
    for o in cell.get("outputs") or ():
        if not isinstance(o, Mapping):
            continue
        t: Any = None
        if o.get("output_type") == "stream" and o.get("name", "stdout") == "stdout":
            t = o.get("text", "")
        elif o.get("output_type") in ("execute_result", "display_data"):
            t = (o.get("data") or {}).get("text/plain")
        if t is not None:
            lines += ("".join(t) if isinstance(t, list) else str(t)).splitlines()
    return lines


def printed_outputs(executed: Mapping[str, Any]) -> dict[str, tuple[float, ...]]:
    """Printed label -> values, read cell by cell from an executed notebook, each label with
    its section context: the nearest preceding header line(s) (_header, at most
    MAX_HEADER_LINES) in the same cell's output, "<header> > <label>". Consecutive printed
    lines share the headers above them; a header after a printed line starts a new section.
    A label with no header in its cell stays as printed. Built from the output structure
    only (never the cell source or markdown)."""
    printed: dict[str, list[float]] = {}
    for cell in executed.get("cells") or ():
        if not isinstance(cell, Mapping) or cell.get("cell_type") != "code":
            continue
        headers: list[str] = []
        after_value = False
        for line in _cell_stdout(cell):
            got = printed_label(line)
            if got is None:
                h = _header(line)
                if h is not None:
                    headers = [h] if after_value else [*headers, h]
                    after_value = False
                continue
            after_value = True
            ctx = headers[-MAX_HEADER_LINES:]
            label = SECTION_SEP.join([*ctx, got[0]])
            printed.setdefault(label, []).append(got[1])
    return {k: tuple(v) for k, v in printed.items()}


def run_outputs(
    metric_text: str, *, executed: Mapping[str, Any] | None = None, leaf_limit: int = 5000
) -> RunOutputs:
    """Parse a run's metric text (notebook outputs, then "[file <rel>]" sections). With the
    executed notebook, printed labels come from it with their section context
    (printed_outputs); the metric text then gives the fresh files only."""
    printed: dict[str, list[float]] = {}
    files: dict[str, dict[str, float]] = {}
    current: str | None = None
    chunks: dict[str, list[str]] = {}
    for line in metric_text.splitlines():
        m = _FILE_HEADER_RE.match(line.strip())
        if m is not None:
            current = m.group("rel")
            chunks[current] = []
            continue
        if current is not None:
            chunks[current].append(line)
            continue
        got = printed_label(line)
        if got is not None:
            printed.setdefault(got[0], []).append(got[1])
    for rel, lines in chunks.items():
        if not rel.lower().endswith(".json"):
            continue
        try:
            data = json.loads("\n".join(lines))
        except ValueError:
            continue
        leaves: dict[str, float] = {}
        _leaves(data, "", leaves, leaf_limit)
        if leaves:
            files[rel] = leaves
    if executed is not None:
        return RunOutputs(printed=printed_outputs(executed), files=files)
    return RunOutputs(printed={k: tuple(v) for k, v in printed.items()}, files=files)


_TERM_SPLIT_RE = re.compile(r"[\s,;/()+]+|-(?=[A-Za-z])")


def setting_terms(claim: ResultClaim) -> list[str]:
    """The claim setting's terms ("DeBERTaV3-xsmall, LIME" -> DeBERTaV3, xsmall, LIME)."""
    return [t for t in _TERM_SPLIT_RE.split(claim.setting or "") if normalize_token(t)]


def model_terms(claim: ResultClaim, claims: Sequence[ResultClaim]) -> list[str]:
    """The setting terms that tell this claim apart from the other claims on the same dataset
    and metric (e.g. the model size); all its terms when no sibling differs."""
    terms = setting_terms(claim)
    siblings = [
        c for c in claims
        if c.claim_id != claim.claim_id and c.metric == claim.metric
        and normalize_token(c.dataset) == normalize_token(claim.dataset)
    ]  # fmt: skip
    if not siblings:
        return terms
    shared = {
        normalize_token(t) for t in terms
        if all(normalize_token(t) in {normalize_token(x) for x in setting_terms(s)}
               for s in siblings)
    }  # fmt: skip
    return [t for t in terms if normalize_token(t) not in shared] or terms


def _key_tokens(key: str) -> list[str]:
    return [normalize_token(t) for t in re.split(r"[^A-Za-z0-9]+", key) if t]


@dataclass(frozen=True)
class SelectorCheck:
    ok: bool
    value: float | None
    reason: str
    ambiguous: bool = False  # more than one selector of the run matches the claim's terms
    candidates: tuple[str, ...] = ()  # the selectors that match (ambiguous: all of them)


def term_mismatch(selector: str, claim: ResultClaim, claims: Sequence[ResultClaim]) -> str | None:
    """Why the selector's key does not match the claim BY TERMS (None: it matches): it must
    contain the claim's dataset and the setting terms that tell the claim apart from its
    siblings (a key naming a sibling's term instead is rejected) and name the claim's metric
    (selector_conversions not empty). Never looks at a value."""
    key = selector_key(selector)
    if not appears_in(claim.dataset, key):
        return f"key {key!r} does not name the dataset {claim.dataset!r}"
    terms = model_terms(claim, claims)
    if not any(_token_hit(t, key) for t in terms):
        return f"key {key!r} names none of the claim's model terms {terms}"
    others = {
        normalize_token(t)
        for c in claims
        if c.claim_id != claim.claim_id
        for t in model_terms(c, claims)
    } - {normalize_token(t) for t in terms}
    wrong = sorted(o for o in others if _token_hit(o, key))
    if wrong:
        return f"key {key!r} names another claim's term(s) {wrong}"
    if not selector_conversions(selector, claim):
        return f"key {key!r} does not name the claim's metric {claim.metric!r}"
    return None


def matching_selectors(
    claim: ResultClaim, claims: Sequence[ResultClaim], outputs: RunOutputs
) -> tuple[str, ...]:
    """Every selector of the run (one numeric value) whose key matches the claim by terms."""
    return tuple(s for s in outputs.selector_names() if term_mismatch(s, claim, claims) is None)


def check_selector(
    selector: str, claim: ResultClaim, claims: Sequence[ResultClaim], outputs: RunOutputs
) -> SelectorCheck:
    """By terms only, never by closeness to the paper value: the selector must name an output
    of this run, be numeric (one value), match the claim's terms (term_mismatch), and be the
    ONLY selector of the run that does (two or more -> ambiguous, not ok)."""
    err = selector_error(selector)
    if err is not None:
        return SelectorCheck(False, None, err)
    available = outputs.selectors()
    if selector not in available:
        return SelectorCheck(False, None, f"{selector!r} is not an output of the run")
    value = available[selector]
    if value is None:
        return SelectorCheck(False, None, f"{selector!r} was printed with different values")
    why = term_mismatch(selector, claim, claims)
    if why is not None:
        return SelectorCheck(False, value, why)
    matches = matching_selectors(claim, claims, outputs)
    if len(matches) > 1:
        return SelectorCheck(False, None, f"ambiguous: {len(matches)} selectors of the run "
                             f"match the claim's terms: {list(matches)}", ambiguous=True,
                             candidates=matches)  # fmt: skip
    return SelectorCheck(True, value, "ok", candidates=matches)


def _token_hit(term: str, key: str) -> bool:
    """term is one of the key's tokens (split at non-alphanumerics: "xsmall_nli" -> xsmall,
    nli), never a part of a longer token ("small" is not in "xsmall")."""
    t = normalize_token(term)
    return bool(t) and t in _key_tokens(key)


def read_selector(
    selector: str, metric_text: str, executed: Mapping[str, Any] | None = None
) -> float | None:
    """The value the selector names in a run's outputs (None: absent or ambiguous), read
    the same way it was checked (run_outputs with the executed notebook when given)."""
    return run_outputs(metric_text, executed=executed).selectors().get(selector)


def prompt_lines(
    notebook: str, names: Sequence[str], limit: int = MAX_PROMPT_SELECTORS
) -> list[str]:
    """The selector NAMES of one run, for the orchestrator prompt (blind: it is given names
    only, RunOutputs.selector_names, so no value can reach the prompt)."""
    lines = [f"- {notebook} :: `{s}`" for s in names[:limit]]
    if len(names) > limit:
        lines.append(f"[... {len(names) - limit} more]")
    return lines


def selector_conversions(selector: str, claim: ResultClaim) -> frozenset[str]:
    """Conversions allowed from the selected value to the claim: the run_plan rules on the
    key's metric name (an accuracy key -> accuracy claim ...); a claim metric of no known kind
    (e.g. iou, comprehensiveness_agg) needs a key naming one of its terms (>= 3 letters) ->
    identity (+ fraction_to_percent for a % claim)."""
    from reproducer.domain.run_plan import allowed_conversions, metric_kind

    key = selector_key(selector)
    if metric_kind(claim.metric) != "other":
        return frozenset(allowed_conversions(key, claim.metric, claim.unit))
    terms = [t for t in re.split(r"[^A-Za-z0-9]+", claim.metric) if len(t) >= 3]
    if not any(_token_hit(t, key) for t in terms):
        return frozenset()
    return frozenset({"identity", "fraction_to_percent"} if claim.unit == "%" else {"identity"})
