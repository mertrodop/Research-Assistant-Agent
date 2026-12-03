"""Pydantic gate: LLM output must pass schema + code-level grounding, else retry with feedback.

Deterministic: the only feedback is the real ValidationError (or JSON error) text plus the
previous answer. No LLM self-critique. BudgetExceeded / LLMError propagate immediately.
A retry whose prompt is byte-identical to the previous attempt's (same answer, same error)
is not sent: the gate fails with the last error. Each rejected answer's error is written
into that call's telemetry record (CallRecord.gate_error) when the LLM is metered.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from reproducer.providers.llm import LLM, prompt_sha256

T = TypeVar("T", bound=BaseModel)

MAX_ERROR_CHARS = 1000
MAX_PREVIOUS_CHARS = 2000
_FENCE_RE = re.compile(r"^```[ \t]*(?:json)?[ \t]*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class GateResult(Generic[T]):
    ok: bool
    value: T | None
    attempts: int
    errors: tuple[str, ...]  # one per failed attempt, each <= MAX_ERROR_CHARS
    repeated_prompt: bool = False  # stopped early: the retry prompt was identical
    stopped: str | None = None  # stopped early by give_up (its reason): no further retry


def strip_fence(text: str) -> str:
    """Remove one surrounding ``` / ```json fence and outer whitespace."""
    s = text.strip()
    m = _FENCE_RE.match(s)
    return m.group(1).strip() if m else s


def summarize_errors(exc: ValidationError, examples: Mapping[str, str] | None = None) -> str:
    """One 'loc: msg' line per error (loc dotted; '(root)' for model-level errors).

    `examples` maps a field name to a short correct-shape example. For each error, the
    innermost field name in its loc that has an example adds one "  e.g. <example>" line
    (each example at most once per summary, to keep the feedback brief).
    """
    lines = []
    shown: set[str] = set()
    for err in exc.errors(include_url=False):
        loc = ".".join(str(p) for p in err["loc"]) or "(root)"
        lines.append(f"{loc}: {err['msg']}")
        if examples:
            key = next(
                (p for p in reversed(err["loc"]) if isinstance(p, str) and p in examples), None
            )
            if key is not None and key not in shown:
                shown.add(key)
                lines.append(f"  e.g. {key}: {examples[key]}")
    return "\n".join(lines)


def _feedback_prompt(prompt: str, error: str, previous: str) -> str:
    return (
        f"{prompt}\n\nYour previous answer was rejected:\n{error}\n"
        f"{previous[:MAX_PREVIOUS_CHARS]}\nReturn ONLY corrected JSON matching the schema."
    )


def gated_call(
    llm: LLM,
    *,
    system: str,
    prompt: str,
    schema: type[T],
    context: Mapping[str, Any],
    max_tokens: int,
    max_retries: int = 2,
    required_context: Iterable[str] = ("repo_files",),
    examples: Mapping[str, str] | None = None,
    give_up: Callable[[Sequence[str]], str | None] | None = None,
) -> GateResult[T]:
    """Call llm until its JSON validates as `schema` under `context` (1 + max_retries tries;
    fewer when a retry prompt would repeat the previous one byte for byte).

    Missing `required_context` keys are a programming error: ValueError before any LLM call.
    `examples` (field name -> short example) is appended to the retry feedback.
    `give_up(errors)`: called after each rejection that would be retried, with every
    rejection's full (untruncated) error summary so far; a reason -> stop now (no further
    call), the result carries it in `stopped`.
    """
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")
    required = sorted(set(required_context))
    missing = [k for k in required if k not in context]
    if missing:
        raise ValueError(f"gated_call: validation context is missing required key(s) {missing}")
    not_sets = [k for k in required if not isinstance(context[k], (set, frozenset))]
    if not_sets:
        raise ValueError(f"gated_call: validation context key(s) {not_sets} must be set/frozenset")
    json_schema = schema.model_json_schema()
    errors: list[str] = []
    full_errors: list[str] = []
    current = prompt
    previous_sha: str | None = None
    holds = callable(getattr(llm, "hold_next_record", None))
    for attempt in range(1, max_retries + 2):
        sha = prompt_sha256(system, current)
        if sha == previous_sha:  # same prompt again: a deterministic model answers the same
            return GateResult(
                ok=False, value=None, attempts=attempt - 1, errors=tuple(errors),
                repeated_prompt=True,
            )  # fmt: skip
        previous_sha = sha
        error: str | None = None
        if holds:
            llm.hold_next_record()  # type: ignore[attr-defined]
        try:
            resp = llm.complete(system, current, max_tokens=max_tokens, json_schema=json_schema)
            try:
                value = schema.model_validate_json(strip_fence(resp.text), context=dict(context))
            except ValidationError as e:  # covers invalid JSON (json_invalid) and grounding
                full_errors.append(summarize_errors(e, examples))
                error = full_errors[-1][:MAX_ERROR_CHARS]
        finally:
            if holds:
                llm.release_record(gate_error=error)  # type: ignore[attr-defined]
        if error is not None:
            errors.append(error)
            if give_up is not None and attempt <= max_retries:
                reason = give_up(tuple(full_errors))
                if reason:
                    return GateResult(
                        ok=False, value=None, attempts=attempt, errors=tuple(errors),
                        stopped=reason,
                    )  # fmt: skip
            current = _feedback_prompt(prompt, error, resp.text)
            continue
        return GateResult(ok=True, value=value, attempts=attempt, errors=tuple(errors))
    return GateResult(ok=False, value=None, attempts=max_retries + 1, errors=tuple(errors))
