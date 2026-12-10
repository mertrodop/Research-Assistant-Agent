"""Grounded critic: one minimal patch for a `critic` failure, from the REAL traceback.

Never intrinsic self-critique: the only inputs are the parsed traceback of the last smoke run
(verbatim), the failing file as it is now (clone + patch stack, read from the host clone,
never executed), a numbered window of +-WINDOW lines around the repo frame line, and the
command. The LLM proposes a CriticPatch; gated_call validates it in code (contracts.py:
failing file only, `original` verbatim, <= 20 changed lines, no metric line, no numeric
literal change, patched file parses) and retries with the real validation error.

Signature gating: the critic runs only if the error signature (exc_type + normalized message
+ repo frame) differs from the last critic input for this repo, or if a patch for this very
signature was just found ineffective (failed_patches): otherwise there is no new evidence and
it is skipped (no LLM call).

Ineffective patch: when the re-smoke after a patch shows the SAME traceback signature
(rules/signature.py), the loop records critic_revert evidence (authority rule, derived; links:
the critic_patch and the new smoke), drops the patch from the stack and calls the critic again
with "previous patch <diff> did not change the error" in the prompt (failed_patches). A
second ineffective patch in a row ends the loop (repeated_failure, loop_detected evidence;
graph/nodes/smoke.py). The failed attempt stays counted (cap MAX_CRITIC_ATTEMPTS).

Patches are rendered to a unified diff in code and stored as critic_patch evidence (authority
llm, confidence inferred). They are applied only to per-run copies (prepare_workdir), never
to the clone. Failed critic attempts are stored too (ok=False), so a later invocation does
not ask again for the same signature and the attempt cap holds across invocations.

Human approval (make_critic_fn with an ApprovalPolicy; domain/approval.py): a patch that
passed code validation is NOT stored or applied when the policy gates it. It goes into an
approval_request (the proposed diff + edits live in the request, not on the stack) and the
outcome is awaiting_approval (the loop stops, nothing is pushed). The request's input digest
is over the critic inputs (signature, command, patch stack, reverted patches, rejections), so
a re-run finds the same request without an LLM call: approved -> the stored patch is used
(then applied and stored as critic_patch as usual); rejected -> a failed critic attempt
(critic_patch ok=False, rejected_by_human, authority rule; links request + decision) and the
next critic call sees "human rejected this patch: <note>" with the diff (same cap).

Metric-computation flag: a validated patch that edits a line computing what a metric line
prints (domain/metric_deps.py) is NOT rejected but flagged: metric_lines_touched {lines,
replaces_source} goes on the request detail and the critic_patch content, the queue warns,
and the approval policy gates it in every mode (also REPRODUCER_APPROVAL=off).

Frozen eval code (rules/frozen.py, the manifest built after subtask C): a validated patch to
a frozen eval file or into a train script's eval region, or to a shared train/eval file,
always goes to a human (request detail eval_code {files, reason, label "touches evaluation
code", region, traceback} / shared_files {files, role, traceback}; the diff is in the detail
too). Approved -> applied + patch_approved evidence (with the diff, the region / file and the
claim ids; the runs using it cap at inferred, and the integrity check accepts exactly this
diff). Rejected by the human, or no approver (unattended / CI run) -> patch_rejected (reason
frozen_eval_file | frozen_eval_region | shared_file_unsourced) + a failed attempt recorded
like a human rejection, so the next critic call sees why with the diff (same cap). A region
patch that cannot be verified is rejected in code (region_unverifiable: the region is not
located before / after it; region_already_changed: it already differs before it).

No approver (unattended): a patch that needs a human and cannot get one (the approval gate,
the frozen-eval / shared-file check, a stored request without a human decision) is rejected
fail-closed with approval_auto_rejected (reason no_approver) next to the gate's own record
(patch_rejected frozen_eval_region, shared_file_unsourced, ...), and the outcome carries
needs_human: the smoke loop stops at once (needs_human_unattended), no further critic call.

Rule patches (known fix async_kwarg, rules/known_fixes.py): rule_patch makes the patch in
code (zero tokens) and sends it through the same frozen-eval / shared-file check and, when it
then needs a human, the same approval request; the optional critic-patch gate does not apply
(it is a rule, not an LLM guess). Its critic_patch record has authority rule and origin rule
and it is not a critic attempt (fold_critic_state does not count it).

Mode (REPRODUCER_CRITIC_MODE=react|single, default react): react runs the bounded ReAct loop
(critic_react.py) with read-only tools on a virtual repo view (critic_tools.py: clone +
patch stack, never written) and the same grounded first message; its submit_patch is
validated by the same CriticPatch code. When the loop ends without a valid patch (no tool
support, protocol / context error, step / token / wall-clock cap, loop detection) the
single-shot critic runs once and the reason is recorded. The trajectory is stored as
critic_trace evidence (authority llm, derived; links the smoke evidence). Signature gating,
approval gate, the attempt cap and reverts are the same in both modes.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from reproducer.domain.approval import (
    AUTOMATED_KIND,
    EVAL_KEY,
    SHARED_KEY,
    ApprovalPolicy,
    GateResult,
    approval_request_evidence,
    automated_answers,
    file_request,
    find_request,
    gate,
    human_decision_for,
    policy_from_env,
    request_digest,
    requires_human,
    unattended_rejection_evidence,
)
from reproducer.domain.contracts import CRITIC_MAX_CHANGED_LINES, CriticPatch, LineEdit
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.metric_deps import TOUCH_KEY, metric_touch
from reproducer.domain.patching import (
    apply_line_edits,
    diff_changed_lines,
    diff_sha256,
    error_signature,
    repo_relative,
    split_lines,
    unified_diff,
)
from reproducer.domain.telemetry import CallRecord
from reproducer.domain.traceback_parse import ParsedTraceback
from reproducer.graph.eviction import ContextEvictionFailed, call_with_eviction, shrink_prompt
from reproducer.graph.nodes.critic_react import (
    CriticTrace,
    ReactLimits,
    run_react,
    with_fallback,
)
from reproducer.graph.nodes.critic_tools import view_for
from reproducer.graph.nodes.frozen import (
    approved_eval_diffs,
    clone_reader,
    patch_approved_evidence,
    patch_rejected_evidence,
    stored_manifest,
)
from reproducer.graph.nodes.subtasks import ContextSection
from reproducer.providers.git import UnsafePathError, read_text
from reproducer.providers.llm import LLM, BudgetExceeded, LLMError, MeteredLLM
from reproducer.providers.store import RunStore
from reproducer.rules.frozen import (
    SHARED_ROLE_TEXT,
    PatchCheck,
    PatchSource,
    check_file_patch,
    expected_manifest,
)
from reproducer.rules.signature import traceback_signature

CRITIC_NODE = "critic"
WINDOW = 40
MAX_CRITIC_ATTEMPTS = 3
MAX_FILE_BYTES = 1_000_000
CRITIC_MAX_TOKENS = 4000  # thinking models count reasoning against the limit

_RULES = (
    "You fix a crash in a research code repository with ONE minimal patch. You see the real "
    "traceback and the failing file. Rules (checked by code; violations are rejected):\n"
    "- patch only the failing file named in the task;\n"
    f"- at most 3 edits and at most {CRITIC_MAX_CHANGED_LINES} changed lines (removed + "
    "added);\n"
    "- each edit replaces lines start_line..end_line; `original` must be EXACTLY those lines "
    "of the file (without the line-number prefix), `replacement` the new lines with the same "
    "indentation;\n"
    "- never touch metric/evaluation-reporting lines (marked [METRIC]);\n"
    "- never change any numeric value (learning rate, epochs, sizes, constants): the "
    "multiset of number literals must stay the same (exempt: subscript indices like x[0] and "
    "integer dim=/axis= values or .view/.reshape/... args);"
    "\n- no tuning toward a target number, no new features, no refactors: fix the crash only;\n"
    "- the patched file must be valid Python.\n"
)
SYSTEM = _RULES + (
    "Answer with JSON only: "
    '{"file": str, "rationale": str (<= 300 chars), "edits": [{"start_line": int, '
    '"end_line": int, "original": str, "replacement": str}]}'
)

REACT_SYSTEM = _RULES + (
    "Work in steps: think briefly, then call a tool. read_file / grep / list_dir inspect a "
    "READ-ONLY view of the repository (pinned commit + patches already applied); use them "
    "only when the window you are shown is not enough (e.g. a function defined elsewhere). "
    "Finish by calling submit_patch with the patch to the failing file; if code rejects it, "
    "the error comes back as the result: fix the patch and call submit_patch again. At most "
    "5 tool calls in total; an identical repeated call is rejected. Line numbers refer to the "
    "failing file as shown to you."
)
REACT_TAIL = "Investigate only if needed, then call submit_patch with that patch."

CriticMode = Literal["react", "single"]
CRITIC_MODES: tuple[CriticMode, ...] = ("react", "single")
CRITIC_MODE_ENV = "REPRODUCER_CRITIC_MODE"


def critic_mode_from_env(env: Mapping[str, str]) -> CriticMode:
    value = (env.get(CRITIC_MODE_ENV) or "react").strip()
    if value not in CRITIC_MODES:
        raise ValueError(f"{CRITIC_MODE_ENV} must be react|single, got {value!r}")
    return value  # type: ignore[return-value]


CriticStatus = Literal[
    "patched", "invalid", "skipped", "no_target",
    "awaiting_approval",  # a validated patch waits in an approval_request (not applied)
    "rejected",  # a human rejected the patch: a failed attempt (stored by the critic fn)
]  # fmt: skip


@dataclass(frozen=True)
class AppliedPatch:
    """A validated critic patch in the stack (applied to per-run copies in order)."""

    file: str
    diff: str
    edits: tuple[LineEdit, ...]
    rationale: str
    error_signature: str
    # metric_deps.metric_touch of the edits against the file before the patch ({}: none)
    metric_touch: Mapping[str, list[int]] = field(default_factory=dict)
    # shared train/eval files the patch edits (frozen manifest): needs a human, caps claims
    shared: Mapping[str, Any] = field(default_factory=dict)
    # frozen eval file / eval region the patch edits: needs a human, caps claims at inferred
    eval_code: Mapping[str, Any] = field(default_factory=dict)
    origin: str = "llm"  # llm (the critic) | rule (a known-fix rule patch: not an attempt)
    # | revert (undoes a human-approved patch; only a human can approve it)
    # the approval_request a HUMAN approved for this patch: never reverted by a rule
    request_id: str | None = None

    @property
    def flagged(self) -> bool:
        """Edits a metric-feeding line: never applied without a human decision."""
        return bool(self.metric_touch.get("lines"))

    @property
    def patch_id(self) -> str:
        return diff_sha256(self.diff)


@dataclass(frozen=True)
class CriticOutcome:
    status: CriticStatus
    signature: str
    reason: str
    patch: AppliedPatch | None = None
    gate_attempts: int = 0  # LLM calls made (0 when skipped / no target)
    errors: tuple[str, ...] = ()  # gate validation errors, one per rejected answer
    file: str | None = None
    request_id: str | None = None  # the approval_request (awaiting_approval / rejected)
    evicted: tuple[str, ...] = ()  # prompt sections dropped by context eviction
    trace: CriticTrace | None = None  # the ReAct trajectory (react mode only)
    # rejected because it needs a human and no approver can answer: the loop stops
    needs_human: bool = False
    rule: str | None = None  # the known-fix rule of a rule patch (rule_patch); None: the critic

    @property
    def label(self) -> str:
        """Who made the patch, for output: "known_fix: <rule>" or "critic"."""
        return f"known_fix: {self.rule}" if self.rule else "critic"

    @property
    def counts_as_attempt(self) -> bool:
        """An LLM critic attempt (towards MAX_CRITIC_ATTEMPTS)."""
        return self.status in ("patched", "invalid")


# --- pure helpers --------------------------------------------------------------------------


def fold_text(clone_text: str, file: str, stack: Iterable[AppliedPatch]) -> str:
    """The file text after the patch stack (edits replayed in order)."""
    text = clone_text
    for p in stack:
        if p.file == file:
            text = apply_line_edits(text, p.edits)
    return text


def protected_lines(text: str, metric_line_texts: Iterable[str]) -> frozenset[int]:
    """1-based line numbers of `text` whose stripped content is a known metric line (by text,
    so line shifts from earlier patches do not matter)."""
    wanted = {t.strip() for t in metric_line_texts if t.strip()}
    return frozenset(i for i, ln in enumerate(split_lines(text), start=1) if ln.strip() in wanted)


def numbered_window(
    text: str, center: int, radius: int = WINDOW, marked: Set[int] = frozenset()
) -> str:
    lines = split_lines(text)
    lo, hi = max(1, center - radius), min(len(lines), center + radius)
    width = len(str(hi))
    out = []
    for n in range(lo, hi + 1):
        tag = ">>" if n == center else ("[METRIC]" if n in marked else "")
        body = lines[n - 1].rstrip("\n").rstrip("\r")
        out.append(f"{tag:>8} {n:>{width}}| {body}")
    return "\n".join(out)


def critic_prompt(
    tb: ParsedTraceback,
    command: str,
    file: str,
    text: str,
    line: int,
    marked: Set[int],
    failed: Sequence[AppliedPatch] = (),
    rejected: Sequence[tuple[str, str]] = (),
) -> str:
    n = len(split_lines(text))
    return (
        f"Command (run from the repo root):\n{command}\n\n"
        f"Traceback (verbatim):\n{tb.raw}\n\n"
        f"Failing file: {file} ({n} lines). The innermost repo frame is line {line} (marked "
        f">>). Lines {max(1, line - WINDOW)}-{min(n, line + WINDOW)} of the CURRENT file, as "
        "'<line number>| <code>':\n"
        f"{numbered_window(text, line, WINDOW, marked)}\n\n"
        f"{_failed_section(failed)}"
        f"{_rejected_section(rejected)}"
        f"Return the minimal patch to {file} that fixes this error."
    )


def critic_prompt_builder(
    tb: ParsedTraceback,
    command: str,
    file: str,
    text: str,
    line: int,
    marked: Set[int],
    failed: Sequence[AppliedPatch] = (),
    rejected: Sequence[tuple[str, str]] = (),
) -> Callable[[int | None], tuple[str, str, tuple[str, ...]]]:
    """Eviction builder: critic_prompt unchanged when it fits the budget (None: always); else
    the parts packed by priority (window > traceback > command > rejected > failed)."""
    full = critic_prompt(tb, command, file, text, line, marked, failed, rejected)
    n = len(split_lines(text))
    sections = [
        ContextSection(title="Command (run from the repo root)", text=command, priority=90),
        ContextSection(title="Traceback (verbatim)", text=tb.raw, priority=95),
        ContextSection(
            title=f"Failing file {file} ({n} lines), innermost repo frame line {line} (>>)",
            text=numbered_window(text, line, WINDOW, marked),
            priority=100,
        ),
        ContextSection(title="Human-rejected patches", text=_rejected_section(rejected),
                       priority=50),
        ContextSection(title="Reverted patches", text=_failed_section(failed), priority=40),
    ]  # fmt: skip
    sections = [s for s in sections if s.text]
    tail = f"Return the minimal patch to {file} that fixes this error."

    def build(budget: int | None) -> tuple[str, str, tuple[str, ...]]:
        prompt, evicted = shrink_prompt(full, sections, budget, tail=tail)
        return SYSTEM, prompt, evicted

    return build


def _failed_section(failed: Sequence[AppliedPatch]) -> str:
    if not failed:
        return ""
    parts = [
        f"Previous patch {i} (reverted; the file above is WITHOUT it):\n{p.diff.rstrip()}\n"
        f"did not change the error: the re-run failed with the same traceback.\n"
        for i, p in enumerate(failed, start=1)
    ]
    return "".join(parts) + "Do not repeat these changes; find the actual cause.\n\n"


def _rejected_section(rejected: Sequence[tuple[str, str]]) -> str:
    """(diff, note) of patches a human (or the frozen-eval check in code) rejected; they were
    never applied."""
    if not rejected:
        return ""
    parts = [
        f"Proposed patch {i} (NOT applied; the file above is WITHOUT it):\n{diff.rstrip()}\n"
        + (
            f"{note}\n"
            if note.startswith(CODE_REJECTED)
            else f"human rejected this patch: {note or '(no note)'}\n"
        )
        for i, (diff, note) in enumerate(rejected, start=1)
    ]
    return "".join(parts) + "Do not propose these changes again; respect the human's note.\n\n"


def _failing_file(tb: ParsedTraceback, repo_files: Set[str]) -> tuple[str, int] | None:
    rf = tb.repo_frame
    if rf is None:
        return None
    rel = repo_relative(rf.file)
    if rel is None or rel not in repo_files:
        return None
    return rel, rf.line


# --- node ----------------------------------------------------------------------------------


def run_critic(
    llm: LLM,
    *,
    traceback: ParsedTraceback,
    command: str,
    clone_dir: Path,
    repo_files: Set[str],
    stack: Sequence[AppliedPatch] = (),
    metric_line_texts: Mapping[str, Sequence[str]] | None = None,
    feeding_texts: Mapping[str, Sequence[str]] | None = None,
    last_signature: str | None = None,
    failed_patches: Sequence[AppliedPatch] = (),
    rejected: Sequence[tuple[str, str]] = (),
    max_retries: int = 2,
    max_tokens: int = CRITIC_MAX_TOKENS,
    mode: CriticMode = "react",
    react_limits: ReactLimits | None = None,
) -> CriticOutcome:
    """One critic attempt for a `critic` classification (see module docstring).
    failed_patches: reverted patches for this signature, passed only right after a revert
    (that revert is the new evidence); their diffs are shown in the prompt. rejected: (diff,
    note) of human-rejected patches for this signature, shown in the prompt.
    mode react: the ReAct loop first; without a valid patch, the single-shot critic once.
    gate_attempts / errors then sum both (ReAct submits + single-shot answers)."""
    if mode not in CRITIC_MODES:
        raise ValueError(f"critic mode must be react|single, got {mode!r}")
    sig = error_signature(traceback.model_dump(mode="json"))
    if last_signature is not None and sig == last_signature and not failed_patches:
        return CriticOutcome(
            status="skipped",
            signature=sig,
            reason="same error signature as the last critic input: no new evidence",
        )
    target = _failing_file(traceback, repo_files)
    if target is None:
        return CriticOutcome(
            status="no_target", signature=sig, reason="no repo frame in a repo file to patch"
        )
    file, line = target
    try:
        clone_text, truncated = read_text(clone_dir, file, max_bytes=MAX_FILE_BYTES)
    except (OSError, UnsafePathError) as e:
        return CriticOutcome(status="no_target", signature=sig, reason=f"cannot read {file}: {e}")
    if truncated:
        return CriticOutcome(
            status="no_target", signature=sig, reason=f"{file} is larger than {MAX_FILE_BYTES} B"
        )
    text = fold_text(clone_text, file, stack)
    texts = (metric_line_texts or {}).get(file, ())
    marked = protected_lines(text, texts)
    # lines computing the printed metric found across modules (metric_resolve): flagged too
    feeding = protected_lines(text, (feeding_texts or {}).get(file, ())) - marked
    context: dict[str, Any] = {
        "repo_files": frozenset(repo_files),
        "failing_file": file,
        "file_text": text,
        "metric_lines": {file: marked},
    }
    trace: CriticTrace | None = None
    pre_attempts, pre_errors = 0, ()
    if mode == "react":
        res = run_react(
            llm,
            system=REACT_SYSTEM,
            prompt=critic_prompt(traceback, command, file, text, line, marked, failed_patches,
                                 rejected) + "\n" + REACT_TAIL,
            view=view_for(clone_dir, repo_files, stack, metric_line_texts),
            context=context,
            max_tokens=max_tokens,
            limits=react_limits,
        )  # fmt: skip
        if res.patch is not None:
            return _patched(res.patch, sig, file, text, res.submits, res.errors, (), res.trace,
                            marked, feeding)  # fmt: skip
        trace, pre_attempts, pre_errors = res.trace, res.submits, res.errors
    out = _single_shot(llm, traceback, command, file, text, line, marked, failed_patches,
                       rejected, sig, context, max_tokens, max_retries, feeding)  # fmt: skip
    if trace is None:
        return out
    return replace(out, gate_attempts=pre_attempts + out.gate_attempts,
                   errors=(*pre_errors, *out.errors),
                   trace=with_fallback(trace, out.status))  # fmt: skip


def _patched(
    patch: CriticPatch,
    sig: str,
    file: str,
    text: str,
    attempts: int,
    errors: tuple[str, ...],
    evicted: tuple[str, ...],
    trace: CriticTrace | None = None,
    marked: Set[int] = frozenset(),
    feeding: Set[int] = frozenset(),
) -> CriticOutcome:
    """marked: the protected metric print lines; the patch is flagged when it edits a line
    that computes what they print (metric_deps.metric_touch), in this file or, via `feeding`,
    found across modules (metric_resolve)."""
    diff = unified_diff(file, text, apply_line_edits(text, patch.edits))
    applied = AppliedPatch(
        file=file, diff=diff, edits=patch.edits, rationale=patch.rationale, error_signature=sig,
        metric_touch=metric_touch(text, patch.edits, marked, feeding),
    )  # fmt: skip
    return CriticOutcome(status="patched", signature=sig, reason=patch.rationale, patch=applied,
                         gate_attempts=attempts, errors=errors, file=file, evicted=evicted,
                         trace=trace)  # fmt: skip


def _single_shot(
    llm: LLM,
    traceback: ParsedTraceback,
    command: str,
    file: str,
    text: str,
    line: int,
    marked: frozenset[int],
    failed_patches: Sequence[AppliedPatch],
    rejected: Sequence[tuple[str, str]],
    sig: str,
    context: Mapping[str, Any],
    max_tokens: int,
    max_retries: int,
    feeding: frozenset[int] = frozenset(),
) -> CriticOutcome:
    """The single-shot gated critic call (with context eviction), as before ReAct."""
    try:
        call = call_with_eviction(
            llm,
            critic_prompt_builder(
                traceback, command, file, text, line, marked, failed_patches, rejected
            ),
            schema=CriticPatch,
            context=context,
            max_tokens=max_tokens,
            max_retries=max_retries,
            examples={
                "edits": '[{"start_line": 12, "end_line": 12, "original": "    print(x.data[0])", '
                '"replacement": "    print(x.item())"}]'
            },
        )
    except ContextEvictionFailed as e:  # clean fallback stop: counts as a failed attempt
        return CriticOutcome(
            status="invalid", signature=sig, reason=str(e), errors=(str(e),), file=file
        )
    gate = call.result
    if not gate.ok or gate.value is None:
        return CriticOutcome(
            status="invalid",
            signature=sig,
            reason=f"no valid patch after {gate.attempts} answer(s)",
            gate_attempts=gate.attempts,
            errors=gate.errors,
            file=file,
            evicted=call.evicted,
        )
    return _patched(
        gate.value,
        sig,
        file,
        text,
        gate.attempts,
        gate.errors,
        call.evicted,
        marked=marked,
        feeding=feeding,
    )


# --- evidence ------------------------------------------------------------------------------


def critic_patch_evidence(
    outcome: CriticOutcome, *, source: str, smoke_evidence_id: str
) -> Evidence:
    """critic_patch evidence (authority llm, confidence inferred), linked to the smoke
    evidence whose traceback it answers. ok=False records a failed attempt (no diff)."""
    if not outcome.counts_as_attempt:
        raise ValueError(f"no critic_patch evidence for a {outcome.status!r} outcome")
    p = outcome.patch
    content: dict[str, Any] = {
        "ok": p is not None,
        "file": outcome.file,
        "error_signature": outcome.signature,
        "gate_attempts": outcome.gate_attempts,
        "gate_errors": list(outcome.errors),
        "rationale": p.rationale if p else None,
        "diff": p.diff if p else None,
        "patch_id": p.patch_id if p else None,
        "edits": [e.model_dump(mode="json") for e in p.edits] if p else [],
    }
    if outcome.evicted:
        content["evicted"] = list(outcome.evicted)
    if p is not None and p.flagged:
        content[TOUCH_KEY] = dict(p.metric_touch)
    if p is not None and p.shared:
        content[SHARED_KEY] = dict(p.shared)
    if p is not None and p.eval_code:
        content[EVAL_KEY] = dict(p.eval_code)
    rule = p is not None and p.origin in ("rule", "revert")  # made by code, not the LLM
    if p is not None and p.origin != "llm":
        content["origin"] = p.origin
    if p is not None and p.request_id:
        content["request_id"] = p.request_id  # human-approved: never reverted by a rule
    return make_evidence(
        kind="critic_patch",
        source=source,
        locator=f"critic_patch:{smoke_evidence_id[:12]}",
        content=content,
        confidence="derived" if rule else "inferred",
        authority="rule" if rule else "llm",
        links=(smoke_evidence_id,),
    )


def critic_revert_evidence(
    patch: AppliedPatch, *, source: str, patch_evidence_id: str, smoke_evidence_id: str
) -> Evidence:
    """critic_revert evidence: the re-smoke after `patch` failed with the same error signature,
    so the patch is dropped from the stack. A code decision (authority rule, derived), linked
    to the critic_patch evidence and the new smoke evidence."""
    return make_evidence(
        kind="critic_revert",
        source=source,
        locator=f"critic_revert:{smoke_evidence_id[:12]}",
        content={
            "patch_id": patch.patch_id,
            "file": patch.file,
            "diff": patch.diff,
            "error_signature": patch.error_signature,
            "reason": "re-smoke after the patch failed with the same error signature",
        },
        confidence="derived",
        authority="rule",
        links=(patch_evidence_id, smoke_evidence_id),
    )


def critic_trace_evidence(
    outcome: CriticOutcome, *, source: str, smoke_evidence_id: str
) -> Evidence:
    """critic_trace evidence: the ReAct trajectory of one critic call (steps: tool, args,
    result size / truncated; outcome; fallback reason). Authority llm (the model chose the
    actions), confidence derived; linked to the smoke evidence whose traceback it answers."""
    t = outcome.trace
    if t is None:
        raise ValueError(f"no critic_trace evidence for a {outcome.status!r} outcome without trace")
    content = {"file": outcome.file, "error_signature": outcome.signature,
               "status": outcome.status, **t.as_json()}  # fmt: skip
    return make_evidence(
        kind="critic_trace",
        source=source,
        locator=f"critic_trace:{smoke_evidence_id[:12]}",
        content=content,
        confidence="derived",
        authority="llm",
        links=(smoke_evidence_id,),
    )


# --- human approval of a patch ----------------------------------------------------------------


FAILURE_KEY = "failure_signature"


def critic_request_digest(
    signature: str,
    command: str,
    stack: Sequence[AppliedPatch],
    failed: Sequence[AppliedPatch],
    rejections: Sequence[Evidence],
) -> str:
    """Everything the critic call depends on: the same inputs -> the same request."""
    return request_digest("critic_patch", {
        "signature": signature,
        "command": command,
        "stack": [p.patch_id for p in stack],
        "failed": [p.patch_id for p in failed],
        "rejected": [str(r.content.get("request_id")) for r in rejections],
    })  # fmt: skip


def critic_request_evidence(
    patch: AppliedPatch,
    *,
    digest: str,
    source: str,
    links: Sequence[str],
    reason: str,
    failure_signature: str | None = None,
) -> Evidence:
    """The proposed patch, kept in the request (not on the stack) until a human decides.
    A flagged patch carries metric_lines_touched in the detail (the queue warns, and the
    policy gates it even when approvals are off)."""
    detail: dict[str, Any] = {
        "file": patch.file,
        "diff": patch.diff,
        "edits": [e.model_dump(mode="json") for e in patch.edits],
        "rationale": patch.rationale,
        "error_signature": patch.error_signature,
    }
    if failure_signature:  # rules/signature.traceback_signature of the failure it answers
        detail[FAILURE_KEY] = failure_signature
    if patch.flagged:
        detail[TOUCH_KEY] = dict(patch.metric_touch)
    if patch.shared:
        detail[SHARED_KEY] = dict(patch.shared)
    if patch.eval_code:
        detail[EVAL_KEY] = dict(patch.eval_code)
    if patch.origin != "llm":
        detail["origin"] = patch.origin
    return approval_request_evidence(
        action="critic_patch",
        subject=patch.file,
        cost={"changed_lines": diff_changed_lines(patch.diff)},
        detail=detail,
        input_digest=digest,
        source=source,
        links=links,
        reason=reason,
    )


def patch_from_request(request: Evidence) -> AppliedPatch:
    d = request.content["detail"]
    return AppliedPatch(
        file=str(d["file"]),
        diff=str(d["diff"]),
        edits=tuple(LineEdit.model_validate(e) for e in d["edits"]),
        rationale=str(d["rationale"]),
        error_signature=str(d["error_signature"]),
        metric_touch=dict(d.get(TOUCH_KEY) or {}),
        shared=dict(d.get(SHARED_KEY) or {}),
        eval_code=dict(d.get(EVAL_KEY) or {}),
        origin=str(d.get("origin", "llm")),
    )


def critic_rejection_evidence(request: Evidence, decision: Evidence) -> Evidence:
    """A human-rejected patch as a FAILED critic attempt (critic_patch ok=False, so the
    attempt cap counts it); a code record of the human decision (authority rule, derived),
    linked to the request and the decision. An automated approver's answer (approval_automated:
    a refused approval, or its own rejection) is recorded as a code rejection instead."""
    d = request.content["detail"]
    by: dict[str, Any] = {"rejected_by_human": True, "note": decision.content.get("note", "")}
    if decision.kind == AUTOMATED_KIND:
        why = str(decision.content.get("reason") or "automated_approver")
        by = {"rejected_by_code": why,
              "note": f"{CODE_REJECTED} {why}: {decision.content.get('note', '')}"}  # fmt: skip
    return make_evidence(
        kind="critic_patch",
        source=request.source,
        locator=f"critic_patch:rejected:{request.evidence_id[:12]}",
        content={
            "ok": False,
            "file": d.get("file"),
            "error_signature": d.get("error_signature"),
            "gate_attempts": 0,
            "gate_errors": [],
            "rationale": d.get("rationale"),
            "diff": None,
            "patch_id": None,
            "edits": [],
            "request_id": request.evidence_id,
            "rejected_diff": d.get("diff"),
            **by,
        },
        confidence="derived",
        authority="rule",
        links=(request.evidence_id, decision.evidence_id),
    )


def recorded_rejections(evidence: Mapping[str, Evidence], signature: str) -> list[Evidence]:
    """Human and code (frozen eval) rejections of patches for this signature."""
    return [ev for ev in evidence.values() if ev.kind == "critic_patch"
            and (ev.content.get("rejected_by_human") or ev.content.get("rejected_by_code"))
            and ev.content.get("error_signature") == signature]  # fmt: skip


CODE_REJECTED = "rejected in code (fail-closed):"


def code_rejection_evidence(patch: AppliedPatch, rejected: Evidence, digest: str = "") -> Evidence:
    """A patch the frozen-eval check refused, as a FAILED critic attempt (critic_patch
    ok=False; the cap counts it and the next critic call sees why), linked to the
    patch_rejected evidence."""
    c = rejected.content
    return make_evidence(
        kind="critic_patch",
        source=rejected.source,
        # digest: the critic's input digest (it includes earlier rejections), so the same
        # patch proposed again is a NEW failed attempt, not a deduplicated record
        locator=f"critic_patch:code_rejected:{rejected.evidence_id[:12]}:{digest[:12]}",
        content={
            "ok": False,
            "file": patch.file,
            "error_signature": patch.error_signature,
            "gate_attempts": 0,
            "gate_errors": [],
            "rationale": patch.rationale,
            "diff": None,
            "patch_id": None,
            "edits": [],
            "rejected_by_code": c["reason"],
            "input_digest": digest,
            "request_id": rejected.evidence_id,
            "rejected_diff": patch.diff,
            "note": f"{CODE_REJECTED} {c['reason']}: {c['detail']}",
            **({"origin": patch.origin} if patch.origin != "llm" else {}),
        },
        confidence="derived",
        authority="rule",
        links=(rejected.evidence_id,),
    )


def rejection_is_newest(evidence: Mapping[str, Evidence], signature: str) -> bool:
    """The newest critic attempt for this signature is a human rejection: new evidence for
    the critic (signature gating must not skip it)."""
    last = next((ev for ev in reversed(list(evidence.values())) if ev.kind == "critic_patch"
                 and ev.content.get("error_signature") == signature), None)  # fmt: skip
    return last is not None and bool(
        last.content.get("rejected_by_human") or last.content.get("rejected_by_code")
    )


@dataclass(frozen=True)
class CriticState:
    """Folded from stored critic_patch / critic_revert evidence of one repo (file order).
    pending: the last patch if it is the newest critic event (its effect is not judged yet);
    failed: reverted patches, in order."""

    stack: tuple[AppliedPatch, ...] = ()
    last_signature: str | None = None
    attempts: int = 0
    pending: AppliedPatch | None = None
    failed: tuple[AppliedPatch, ...] = ()

    def __post_init__(self) -> None:  # a checkpointer may give the sequences back as lists
        object.__setattr__(self, "stack", tuple(self.stack))
        object.__setattr__(self, "failed", tuple(self.failed))

    def push(self, outcome: CriticOutcome, count: bool = True) -> CriticState:
        """State after a critic attempt (patched or invalid). count False: a rule patch (not
        a critic attempt; it does not change the critic's last signature either)."""
        p = outcome.patch
        return replace(
            self,
            stack=self.stack + ((p,) if p is not None else ()),
            last_signature=outcome.signature if count else self.last_signature,
            attempts=self.attempts + (1 if count else 0),
            pending=p,
        )

    def revert(self, patch_id: str) -> tuple[CriticState, AppliedPatch | None]:
        """Drop the newest stack entry with patch_id; (new state, the dropped patch)."""
        idx = next((i for i in range(len(self.stack) - 1, -1, -1)
                    if self.stack[i].patch_id == patch_id), None)  # fmt: skip
        if idx is None:
            return replace(self, pending=None), None
        p = self.stack[idx]
        stack = self.stack[:idx] + self.stack[idx + 1 :]
        return replace(self, stack=stack, pending=None, failed=(*self.failed, p)), p

    def failed_for(self, signature: str) -> tuple[AppliedPatch, ...]:
        return tuple(p for p in self.failed if p.error_signature == signature)


def _approved_patches(evidence: Iterable[Evidence]) -> dict[str, str]:
    """patch_id -> the critic_patch approval_request whose FIRST human decision approved it
    (file order: a request precedes its decision)."""
    requests: dict[str, str] = {}  # request id -> patch id
    decided: set[str] = set()
    out: dict[str, str] = {}
    for ev in evidence:
        c = ev.content
        if ev.kind == "approval_request" and c.get("action") == "critic_patch":
            diff = (c.get("detail") or {}).get("diff")
            if diff:
                requests[ev.evidence_id] = diff_sha256(str(diff))
        elif ev.kind == "approval_decision" and ev.authority == "human":
            rid = str(c.get("request_id"))
            if rid in decided:
                continue  # only the first human decision counts
            decided.add(rid)
            if c.get("decision") == "approved" and rid in requests:
                out.setdefault(requests[rid], rid)
    return out


def fold_critic_state(evidence: Iterable[Evidence]) -> CriticState:
    """The patch stack from stored evidence (file order). pending: the newest patch while no
    smoke ran after it (a later smoke_result judged it already). A critic_revert of a
    human-approved patch is ignored: a rule never reverts an approved patch (resume_approved
    records why); patches carry the request a human approved (request_id)."""
    state = CriticState()
    evs = list(evidence)
    approved = _approved_patches(evs)
    for ev in evs:
        c = ev.content
        if ev.kind == "smoke_result":
            if state.pending is not None:  # this run had the pending patch: it is judged
                state = replace(state, pending=None)
        elif ev.kind == "critic_revert":
            if str(c["patch_id"]) in approved:
                continue  # never a rule's call (critic_revert_ignored records it)
            state, _ = state.revert(str(c["patch_id"]))
        elif ev.kind == "critic_patch":
            sig = str(c["error_signature"])
            patch = None
            if c.get("ok"):
                patch = AppliedPatch(
                    file=str(c["file"]),
                    diff=str(c["diff"]),
                    edits=tuple(LineEdit.model_validate(e) for e in c["edits"]),
                    rationale=str(c["rationale"]),
                    error_signature=sig,
                    metric_touch=dict(c.get(TOUCH_KEY) or {}),
                    shared=dict(c.get(SHARED_KEY) or {}),
                    eval_code=dict(c.get(EVAL_KEY) or {}),
                    origin=str(c.get("origin", "llm")),
                    request_id=(str(c["request_id"]) if c.get("request_id")
                                else approved.get(str(c.get("patch_id")))),
                )  # fmt: skip
            state = state.push(
                CriticOutcome(
                    status="patched" if patch else "invalid", signature=sig, reason="",
                    patch=patch,
                ), count=c.get("origin", "llm") == "llm",
            )  # fmt: skip
    return state


# --- approved patches across invocations (resume) --------------------------------------------

REVERT_IGNORED = "critic_revert_ignored"
NOT_APPLICABLE = "approved_patch_not_applicable"


def _norm_diff(diff: str) -> tuple[str, ...]:
    """A diff's changed lines (+ / -, headers and context dropped, trailing space stripped)."""
    return tuple(ln.rstrip() for ln in diff.splitlines()
                 if ln[:1] in "+-" and not ln.startswith(("+++", "---")))  # fmt: skip


def _undecided_or_approved(evidence: Mapping[str, Evidence], request: Evidence) -> bool:
    """Approved by a human, or not answered at all: no human decision, no automated answer
    and no fail-closed rejection (approval_auto_rejected) of its input digest."""
    dec = human_decision_for(evidence, request.evidence_id)
    if dec is not None:
        return dec.content.get("decision") == "approved"
    if automated_answers(evidence, request.evidence_id):
        return False
    digest = request.content.get("input_digest")
    return not any(ev.kind == "approval_auto_rejected" and ev.content.get("input_digest") == digest
                   for ev in evidence.values())  # fmt: skip


def _patch_requests(evidence: Mapping[str, Evidence]) -> list[Evidence]:
    return [ev for ev in evidence.values() if ev.kind == "approval_request"
            and ev.content.get("action") == "critic_patch"
            and (ev.content.get("detail") or {}).get("diff")]  # fmt: skip


def duplicate_request(evidence: Mapping[str, Evidence], patch: AppliedPatch) -> Evidence | None:
    """The first pending or human-approved critic_patch request for the same file whose diff
    is the same change (normalized: changed lines only): it is reused, never filed again."""
    want = _norm_diff(patch.diff)
    for req in _patch_requests(evidence):
        d = req.content["detail"]
        if (d.get("file") == patch.file and _norm_diff(str(d["diff"])) == want
                and _undecided_or_approved(evidence, req)):  # fmt: skip
            return req
    return None


def _not_applicable(
    clone_dir: Path, patch: AppliedPatch, stack: Sequence[AppliedPatch]
) -> str | None:
    """Why the patch does not apply on top of the stack (None: every edit's `original` is
    what the file holds after the stack)."""
    try:
        clone_text, truncated = read_text(clone_dir, patch.file, max_bytes=MAX_FILE_BYTES)
    except (OSError, UnsafePathError) as e:
        return f"cannot read {patch.file}: {e}"
    if truncated:
        return f"{patch.file} is larger than {MAX_FILE_BYTES} bytes"
    lines = split_lines(fold_text(clone_text, patch.file, stack))
    for e in patch.edits:
        if e.end_line > len(lines):
            return f"lines {e.start_line}-{e.end_line} are past the end ({len(lines)} lines)"
        have = "".join(lines[e.start_line - 1 : e.end_line])
        if have.rstrip("\r\n") != e.original.rstrip("\r\n"):
            return (f"lines {e.start_line}-{e.end_line} no longer hold the patch's original "
                    f"text (now {have.strip()[:80]!r})")  # fmt: skip
    return None


def request_for_failure(
    evidence: Mapping[str, Evidence],
    failure: str,
    stack: Sequence[AppliedPatch],
    clone_dir: Path,
) -> Evidence | None:
    """A pending or human-approved critic_patch request made for this failure (the same
    rules/signature.traceback_signature, file:func:line included), whose patch is not on the
    stack and still applies to it: answering it needs no new LLM call."""
    on = {p.patch_id for p in stack}
    for req in _patch_requests(evidence):
        d = req.content["detail"]
        if d.get(FAILURE_KEY) != failure or not _undecided_or_approved(evidence, req):
            continue
        patch = patch_from_request(req)
        if patch.patch_id not in on and _not_applicable(clone_dir, patch, stack) is None:
            return req
    return None


def resume_approved(
    store: RunStore, cstate: CriticState, *, source: str, clone_dir: Path
) -> tuple[CriticState, list[str]]:
    """Before a smoke run: every critic_patch request a human approved whose patch is not on
    the stack goes on it now, in request order (recorded as critic_patch, linked to the
    request; eval-code / shared-file approvals recorded as by _stored_outcome). A rule revert
    of a human-approved patch is ignored (the fold skips it); one critic_revert_ignored
    record says why. Idempotent. A request whose patch no longer applies is left out and
    recorded (approved_patch_not_applicable: request, file, reason, the stack checked).
    Returns (state, log lines)."""
    evidence = store.load_evidence()
    approved = _approved_patches(evidence.values())
    log: list[str] = []
    seen = {str(ev.links[0]) for ev in evidence.values() if ev.kind == REVERT_IGNORED and ev.links}
    for ev in evidence.values():
        pid = str(ev.content.get("patch_id"))
        if ev.kind == "critic_revert" and ev.source == source and pid in approved:
            if ev.evidence_id in seen:
                continue
            store.append_evidence(make_evidence(
                kind=REVERT_IGNORED, source=source,
                locator=f"{REVERT_IGNORED}:{ev.evidence_id[:12]}",
                content={"patch_id": pid, "request_id": approved[pid],
                         "reason": "a human approved this patch (approval request "
                                   f"{approved[pid][:12]}); a rule never reverts an approved "
                                   "patch: the revert is ignored and the patch stays on the stack"},
                confidence="derived", authority="rule", links=(ev.evidence_id, approved[pid]),
            ))  # fmt: skip
            log.append(f"critic: rule revert {ev.evidence_id[:12]} of human-approved patch "
                       f"{pid[:12]} ignored (patch kept)")  # fmt: skip
    on = {p.patch_id for p in cstate.stack}
    for req in _patch_requests(evidence):
        if req.source != source:
            continue
        dec = human_decision_for(evidence, req.evidence_id)
        if dec is None or dec.content.get("decision") != "approved":
            continue
        patch = patch_from_request(req)
        if patch.patch_id in on:
            continue
        why = _not_applicable(clone_dir, patch, cstate.stack)
        if why is not None:  # recorded (once per stack state); the run goes on without it
            store.append_evidence(make_evidence(
                kind=NOT_APPLICABLE, source=source,
                locator=f"{NOT_APPLICABLE}:{req.evidence_id[:12]}",
                content={"request_id": req.evidence_id, "patch_id": patch.patch_id,
                         "file": patch.file, "reason": why,
                         "stack": [p.patch_id for p in cstate.stack]},
                confidence="derived", authority="rule", links=(req.evidence_id,),
            ))  # fmt: skip
            log.append(f"critic: approved patch {patch.patch_id[:12]} (request "
                       f"{req.evidence_id[:12]}) does not apply to the current stack ({why}): "
                       "left out")  # fmt: skip
            continue
        out = _stored_outcome(store, store.load_evidence(), req, patch.error_signature)
        assert out.status == "patched" and out.patch is not None
        store.append_evidence(critic_patch_evidence(out, source=source,
                                                    smoke_evidence_id=req.evidence_id))  # fmt: skip
        cstate = cstate.push(out, count=out.patch.origin == "llm")
        on.add(patch.patch_id)
        log.append(f"critic: approved patch {patch.patch_id[:12]} to {patch.file} applied on "
                   f"resume (request {req.evidence_id[:12]})")  # fmt: skip
    return cstate, log


def span_edit(before: str, after: str) -> LineEdit | None:
    """One LineEdit turning `before` into `after`: the lines between their common prefix and
    suffix (widened by one line when that span is empty: an insertion). None: equal texts."""
    a, b = split_lines(before), split_lines(after)
    if a == b:
        return None
    p = 0
    while p < min(len(a), len(b)) and a[p] == b[p]:
        p += 1
    q = 0
    while q < min(len(a), len(b)) - p and a[len(a) - 1 - q] == b[len(b) - 1 - q]:
        q += 1
    lo, hi = p, len(a) - q  # a[lo:hi] -> b[p:len(b) - q]
    if lo == hi:  # pure insertion: take the line before (or after) along
        if lo > 0:
            lo -= 1
        else:
            hi += 1
    blo, bhi = lo, len(b) - (len(a) - hi)
    return LineEdit(start_line=lo + 1, end_line=hi, original="".join(a[lo:hi]),
                    replacement="".join(b[blo:bhi]))  # fmt: skip


def revert_request(
    store: RunStore, patch: AppliedPatch, *, source: str, clone_dir: Path,
    failure: str | None, links: Sequence[str],
) -> Evidence | None:  # fmt: skip
    """A human-approved patch looks ineffective (its failure is unchanged after it): a rule
    never reverts it; a request to revert it is filed for a human instead (origin revert: the
    diff undoing it on top of the stored stack, which must end with it). An approved revert
    goes on the stack at the next resume; a rejection keeps the patch. None: not fileable
    (the stack does not end with the patch, the file cannot be read) or filed already."""
    evidence = store.load_evidence()
    stack = fold_critic_state(evidence.values()).stack
    if not stack or stack[-1].patch_id != patch.patch_id:
        return None
    try:
        clone_text, truncated = read_text(clone_dir, patch.file, max_bytes=MAX_FILE_BYTES)
    except (OSError, UnsafePathError):
        return None
    if truncated:
        return None
    now = fold_text(clone_text, patch.file, stack)
    back = fold_text(clone_text, patch.file, stack[:-1])
    edit = span_edit(now, back)
    if edit is None:
        return None
    rev = AppliedPatch(
        file=patch.file, diff=unified_diff(patch.file, now, back), edits=(edit,),
        rationale=(f"revert human-approved patch {patch.patch_id[:12]} (request "
                   f"{(patch.request_id or '-')[:12]}): the failure it was approved for is "
                   "unchanged after it; a rule never reverts an approved patch"),
        error_signature=patch.error_signature, eval_code=dict(patch.eval_code),
        shared=dict(patch.shared), origin="revert",
    )  # fmt: skip
    digest = request_digest("critic_patch", {"revert": patch.patch_id, "failure": failure})
    if find_request(evidence, digest) is not None:
        return None
    req = critic_request_evidence(rev, digest=digest, source=source, links=links,
                                  reason="revert of a human-approved patch: only a human "
                                         "decides", failure_signature=failure)  # fmt: skip
    store.append_evidence(req)
    return req


# --- critic function for the smoke loop / graph ----------------------------------------------


def make_critic_fn(
    llm_factory: Callable[[], MeteredLLM],
    store: RunStore,
    *,
    clone_dir: Path,
    repo_files: Set[str],
    metric_texts: Mapping[str, Sequence[str]],
    feeding_texts: Mapping[str, Sequence[str]] | None = None,
    on_calls: Callable[[Sequence[CallRecord]], None] | None = None,
    approval: ApprovalPolicy | None = None,
    source: str = "critic",
    trigger_ids: Sequence[str] = (),
    mode: CriticMode | None = None,
) -> Callable[..., CriticOutcome]:
    """The smoke loop's critic: the LLM is created only when the critic is actually needed
    (its calls are recorded in the store); on_calls gets the call records of each attempt.
    approval: gate validated patches (module docstring); None = gate only flagged patches
    (metric_lines_touched non-empty), like REPRODUCER_APPROVAL=off: a flagged patch is never
    applied without a human decision. trigger_ids: what an approval_request links to (the
    smoke's entrypoint evidence); always required. mode: react | single (None:
    REPRODUCER_CRITIC_MODE from the environment, default react)."""
    critic_mode = critic_mode_from_env(os.environ) if mode is None else mode
    box: list[MeteredLLM] = []
    policy = approval if approval is not None else ApprovalPolicy(mode="off")
    if not trigger_ids:
        raise ValueError("the critic needs trigger_ids for its approval requests")

    def critic_fn(
        tb: ParsedTraceback,
        command: str,
        stack: tuple[AppliedPatch, ...],
        last: str | None,
        failed: tuple[AppliedPatch, ...],
    ) -> CriticOutcome:
        sig = error_signature(tb.model_dump(mode="json"))
        evidence = store.load_evidence()
        rejections = recorded_rejections(evidence, sig)
        digest = critic_request_digest(sig, command, stack, failed, rejections)
        stored = find_request(evidence, digest)
        if stored is not None:  # same inputs as an earlier call: no LLM call
            return _stored_outcome(store, evidence, stored, sig, policy)
        same = request_for_failure(evidence, traceback_signature(tb), stack, clone_dir)
        if same is not None:  # a request made for this very failure: no LLM call
            return _stored_outcome(store, evidence, same, sig, policy)
        if rejection_is_newest(evidence, sig):
            last = None  # the rejection is new evidence
        rejected = [(str(r.content.get("rejected_diff") or ""), str(r.content.get("note", "")))
                    for r in rejections]  # fmt: skip
        if not box:
            box.append(llm_factory())
            box[0].on_record = store.append_call_record
        llm = box[0]
        n0 = len(llm.records())
        out = run_critic(
            llm,
            traceback=tb,
            command=command,
            clone_dir=clone_dir,
            repo_files=repo_files,
            stack=stack,
            metric_line_texts=metric_texts,
            feeding_texts=feeding_texts,
            last_signature=last,
            failed_patches=failed,
            rejected=rejected,
            mode=critic_mode,
        )
        calls = llm.records()[n0:]
        if calls and on_calls is not None:
            on_calls(calls)
        if out.status != "patched" or out.patch is None:
            return out
        return _check_and_gate(store, evidence, out, tb, stack, policy, digest=digest,
                               source=source, trigger_ids=trigger_ids, clone_dir=clone_dir,
                               repo_files=repo_files)  # fmt: skip

    return critic_fn


def _check_and_gate(
    store: RunStore,
    evidence: Mapping[str, Evidence],
    out: CriticOutcome,
    tb: ParsedTraceback,
    stack: Sequence[AppliedPatch],
    policy: ApprovalPolicy,
    *,
    digest: str,
    source: str,
    trigger_ids: Sequence[str],
    clone_dir: Path,
    repo_files: Set[str],
) -> CriticOutcome:
    """A made patch (critic or rule): the frozen-eval check, then the approval gate. A rule
    patch skips the optional gate: only a patch that requires a human is gated."""
    assert out.patch is not None
    sig = out.signature
    dup = duplicate_request(evidence, out.patch)
    if dup is not None:  # the same change was filed before: its request, no new one
        return replace(_stored_outcome(store, evidence, dup, sig, policy), rule=out.rule)
    found = stored_manifest(evidence, source)
    if found is not None:  # frozen eval code: checked in code before anything else
        out = frozen_gate(store, found, out, tb, stack, policy, source=source,
                          clone_dir=clone_dir, repo_files=repo_files, digest=digest,
                          trigger_ids=trigger_ids)  # fmt: skip
        if out.patch is None:
            return out
    fsig = traceback_signature(tb)
    request = critic_request_evidence(
        out.patch, digest=digest, source=source, links=trigger_ids, reason="",
        failure_signature=fsig,
    )  # fmt: skip
    if out.patch.origin == "rule" and requires_human(request.content) is None:
        return out  # a rule patch is not an LLM guess: no optional gate
    g = gate(evidence, request, policy, diff_changed_lines(out.patch.diff))
    if g.status is None:  # the policy does not gate it: applied as before
        return out
    if g.unattended:  # no approver: rejected in code, a failed attempt (fail-closed)
        auto = unattended_rejection_evidence(g)
        store.append_evidence(auto)
        store.append_evidence(code_rejection_evidence(out.patch, auto, digest))
        return replace(out, status="rejected", patch=None, needs_human=True,
                       reason=f"patch to {out.patch.file}: {g.reason}")  # fmt: skip
    request = critic_request_evidence(
        out.patch, digest=digest, source=source, links=trigger_ids, reason=g.reason,
        failure_signature=fsig,
    )  # fmt: skip
    g = file_request(store.append_evidence, g, request, policy)
    if g.decision is not None:  # a registered handler answered at once
        return _stored_outcome(store, store.load_evidence(), request, sig, policy,
                               answer=g.decision)  # fmt: skip
    return replace(out, status="awaiting_approval", patch=None, request_id=request.evidence_id,
                   reason=f"patch to {out.patch.file} awaits approval "
                          f"(request {request.evidence_id[:12]}: {g.reason})")  # fmt: skip


def rule_patch(
    store: RunStore,
    action: Mapping[str, Any],
    tb: ParsedTraceback,
    command: str,
    stack: Sequence[AppliedPatch],
    policy: ApprovalPolicy,
    *,
    source: str,
    trigger_ids: Sequence[str],
    clone_dir: Path,
    repo_files: Set[str],
    metric_texts: Mapping[str, Sequence[str]] | None = None,
    feeding_texts: Mapping[str, Sequence[str]] | None = None,
) -> CriticOutcome:
    """A known-fix rule patch (FixAction rule_patch params: rule, file, line, old, new): the
    line edit made in code (zero tokens) on the file as it runs (clone + stack), then the same
    checks and gate as a critic patch (_check_and_gate). Outcome patched (push it with
    count=False), rejected (needs_human when no approver can answer), awaiting_approval, or
    no_target (the line is not what the traceback showed). Every outcome carries rule (the
    known-fix rule's name): it is labelled known_fix, never critic."""
    out = _rule_patch(store, action, tb, command, stack, policy, source=source,
                      trigger_ids=trigger_ids, clone_dir=clone_dir, repo_files=repo_files,
                      metric_texts=metric_texts, feeding_texts=feeding_texts)  # fmt: skip
    return replace(out, rule=str(action["rule"]))


def _rule_patch(
    store: RunStore,
    action: Mapping[str, Any],
    tb: ParsedTraceback,
    command: str,
    stack: Sequence[AppliedPatch],
    policy: ApprovalPolicy,
    *,
    source: str,
    trigger_ids: Sequence[str],
    clone_dir: Path,
    repo_files: Set[str],
    metric_texts: Mapping[str, Sequence[str]] | None,
    feeding_texts: Mapping[str, Sequence[str]] | None,
) -> CriticOutcome:
    sig = error_signature(tb.model_dump(mode="json"))
    file, line = str(action["file"]), int(action["line"])
    evidence = store.load_evidence()
    digest = request_digest("critic_patch", {
        "rule": str(action["rule"]), "signature": sig, "command": command,
        "stack": [p.patch_id for p in stack], "file": file, "line": line,
    })  # fmt: skip
    stored = find_request(evidence, digest)
    if stored is not None:  # the same rule patch was filed before: its decision counts
        return _stored_outcome(store, evidence, stored, sig, policy)
    try:
        clone_text, truncated = read_text(clone_dir, file, max_bytes=MAX_FILE_BYTES)
    except (OSError, UnsafePathError) as e:
        return CriticOutcome(status="no_target", signature=sig, reason=f"cannot read {file}: {e}")
    text = "" if truncated else fold_text(clone_text, file, stack)
    lines = split_lines(text)
    have = lines[line - 1].rstrip("\r\n") if 0 < line <= len(lines) else None
    if have is None or have.strip() != str(action["old"]).strip():
        return CriticOutcome(
            status="no_target", signature=sig, file=file,
            reason=f"{file}:{line} is not the line the traceback shows",
        )  # fmt: skip
    new = have[: len(have) - len(have.lstrip())] + str(action["new"]).strip()
    edits = (LineEdit(start_line=line, end_line=line, original=have, replacement=new),)
    marked = protected_lines(text, (metric_texts or {}).get(file, ()))
    feeding = protected_lines(text, (feeding_texts or {}).get(file, ())) - marked
    why = f"known fix {action['rule']}: {action['old'].strip()} -> {action['new'].strip()}"
    patch = AppliedPatch(
        file=file, diff=unified_diff(file, text, apply_line_edits(text, edits)), edits=edits,
        rationale=why, error_signature=sig,
        metric_touch=metric_touch(text, edits, marked, feeding), origin="rule",
    )  # fmt: skip
    out = CriticOutcome(status="patched", signature=sig, reason=why, patch=patch, file=file)
    return _check_and_gate(store, evidence, out, tb, stack, policy, digest=digest, source=source,
                           trigger_ids=trigger_ids, clone_dir=clone_dir,
                           repo_files=repo_files)  # fmt: skip


def _stored_outcome(
    store: RunStore,
    evidence: Mapping[str, Evidence],
    request: Evidence,
    sig: str,
    policy: ApprovalPolicy | None = None,
    answer: Evidence | None = None,
) -> CriticOutcome:
    """The outcome for a stored request: pending -> awaiting_approval (unattended: rejected
    fail-closed, a failed attempt); approved -> the stored patch (applied as today);
    rejected -> record the failed attempt, outcome rejected. answer: the approver's answer
    given in this call; else only a human decision counts (an automated answer never stands)
    and a registered handler is asked again."""
    patch = patch_from_request(request)
    rid = request.evidence_id
    dec = answer if answer is not None else human_decision_for(evidence, rid)
    if dec is None and policy is not None and not policy.unattended and policy.handler:
        g = file_request(store.append_evidence, GateResult(
            "pending", "awaiting a human decision", request, None,
            asks=len(automated_answers(evidence, rid))), request, policy)  # fmt: skip
        dec = g.decision
    if dec is None and policy is not None and policy.unattended:
        why = policy.unattended_reason or "unattended run"
        g = GateResult("rejected", f"awaiting a human decision; {why}: rejected (fail-closed)",
                       request, None, unattended=True)  # fmt: skip
        auto = unattended_rejection_evidence(g)
        store.append_evidence(auto)
        digest = str(request.content["input_digest"])
        store.append_evidence(code_rejection_evidence(patch, auto, digest))
        return CriticOutcome(status="rejected", signature=sig, file=patch.file, request_id=rid,
                             reason=f"patch to {patch.file}: {g.reason}",
                             needs_human=True)  # fmt: skip
    if dec is None:
        return CriticOutcome(status="awaiting_approval", signature=sig, file=patch.file,
                             request_id=rid,
                             reason=f"patch to {patch.file} awaits approval (request "
                                    f"{rid[:12]})")  # fmt: skip
    if dec.content["decision"] == "approved":
        if dec.authority == "human":
            patch = replace(patch, request_id=rid)
        if patch.shared or patch.eval_code:
            # every claim of the run: all of them are scored by this repo's eval code
            claim_ids = [str(ev.content.get("claim_id")) for ev in evidence.values()
                         if ev.kind == "paper_claim"]  # fmt: skip
            store.append_evidence(patch_approved_evidence(
                request=request, decision=dec, shared=patch.shared.get("files") or (),
                claim_ids=list(dict.fromkeys(claim_ids)), eval_code=patch.eval_code,
            ))  # fmt: skip
        return CriticOutcome(status="patched", signature=sig, reason=patch.rationale,
                             patch=patch, file=patch.file, request_id=rid)  # fmt: skip
    who = "human" if dec.kind != AUTOMATED_KIND else str(dec.content.get("approver", "code"))
    if patch.shared or patch.eval_code:
        what = "eval-code" if patch.eval_code else "shared-file"
        store.append_evidence(patch_rejected_evidence(
            source=request.source, file=patch.file,
            reason=patch.eval_code.get("reason") or "shared_file_unsourced",
            detail=f"{who} rejected the {what} patch: {dec.content.get('note', '')}",
            diff=patch.diff, origin="approval", links=(rid, dec.evidence_id),
        ))  # fmt: skip
    store.append_evidence(critic_rejection_evidence(request, dec))
    note = str(dec.content.get("note", "")) or "(no note)"
    return CriticOutcome(status="rejected", signature=sig, file=patch.file, request_id=rid,
                         reason=f"{who} rejected patch {patch.patch_id[:12]} to {patch.file}: "
                                f"{note}")  # fmt: skip


def frozen_gate(
    store: RunStore,
    found: tuple[Evidence, Any],
    out: CriticOutcome,
    tb: ParsedTraceback,
    stack: Sequence[AppliedPatch],
    policy: ApprovalPolicy,
    *,
    source: str,
    clone_dir: Path,
    repo_files: Set[str],
    digest: str = "",
    trigger_ids: Sequence[str] = (),
) -> CriticOutcome:
    """The frozen-eval check of a validated critic patch (module docstring). Rejected ->
    patch_rejected + a failed attempt recorded, outcome `rejected` (patch None, nothing
    applied); eval code / a shared file -> the patch carries `eval_code` / `shared` (the
    approval gate always asks a human), or is rejected when no approver is available; else
    unchanged. Regions are compared with the expected state: the manifest + the approved eval
    diffs already on the stack."""
    manifest_ev, manifest = found
    p = out.patch
    assert p is not None
    origin: PatchSource = "rule" if p.origin == "rule" else "llm"
    read = clone_reader(clone_dir)
    clone_text = read(p.file)
    approved = approved_eval_diffs(store.load_evidence(), source)
    expected, _ = expected_manifest(manifest, [q.diff for q in stack if q.diff in approved],
                                    read, repo_files)  # fmt: skip
    if clone_text is None:
        chk = (
            PatchCheck("rejected", "region_unverifiable", f"{p.file}: unreadable")
            if manifest.region(p.file) is not None
            else check_file_patch(manifest, p.file, "", "", (), origin, read, repo_files)
        )
    else:
        before = fold_text(clone_text, p.file, stack)
        chk = check_file_patch(manifest, p.file, before, apply_line_edits(before, p.edits),
                               [(e.start_line, e.end_line) for e in p.edits], origin, read,
                               repo_files, expected)  # fmt: skip
    no_approver = chk.verdict == "needs_approval" and policy.unattended
    if no_approver:
        why = policy.unattended_reason or "unattended run"
        chk = replace(chk, verdict="rejected",
                      detail=f"{chk.detail}; no approver available ({why})")  # fmt: skip
        # the uniform no-approver record, next to the check's own patch_rejected
        request = critic_request_evidence(p, digest=digest, source=source,
                                          links=trigger_ids or (manifest_ev.evidence_id,),
                                          reason=chk.detail)  # fmt: skip
        store.append_evidence(unattended_rejection_evidence(GateResult(
            "rejected", f"{chk.detail}: rejected (fail-closed)", request,
            unattended=True)))  # fmt: skip
    if chk.rejected:
        assert chk.reason is not None
        rej = patch_rejected_evidence(source=source, file=p.file, reason=chk.reason,
                                      detail=chk.detail, diff=p.diff, origin="critic",
                                      links=(manifest_ev.evidence_id,))  # fmt: skip
        store.append_evidence(rej)
        store.append_evidence(code_rejection_evidence(p, rej, digest))
        return replace(
            out,
            status="rejected",
            patch=None,
            needs_human=no_approver,
            reason=f"patch to {p.file} rejected in code: {chk.reason}: {chk.detail}",
        )
    tb_json = tb.model_dump(mode="json")
    if chk.shared:
        p = replace(p, shared={"files": list(chk.shared), "role": SHARED_ROLE_TEXT,
                               "traceback": tb_json})  # fmt: skip
    if chk.eval_files:
        r = expected.region(p.file)
        region = ({"path": r.path, "functions": list(r.functions),
                   "ranges": [list(x) for x in r.ranges]} if r is not None else None)  # fmt: skip
        p = replace(p, eval_code={"files": list(chk.eval_files), "reason": chk.reason,
                                  "label": chk.detail, "region": region,
                                  "traceback": tb_json})  # fmt: skip
    return replace(out, patch=p)


def _critic_stop(
    state: Mapping[str, Any],
    deps: Mapping[str, Any],
    *,
    capped: bool,
    status: str,
    reason: str,
    e: Exception,
) -> dict[str, Any]:
    """The critic could not run: record the pending iteration (capped as given) and stop."""
    from reproducer.graph.nodes.smoke import record_iteration, summarize_iteration

    step, setup = state["pending"], state["smoke_setup"]
    it = replace(step.iteration, capped=capped, stop_reason=reason if capped else None)
    rec = record_iteration(deps["store"], Path(state["out_dir"]), setup, it)
    return {
        "pending": None,
        "last_critic_status": "error",
        "smoke_log": [summarize_iteration(state["smoke_iterations"], it, rec)],
        "setup_status": status,
        "stop_reason": reason,
        "stop_detail": f"critic error: {type(e).__name__}: {e}",
    }


def critic_node(state: Mapping[str, Any], deps: Mapping[str, Any]) -> dict[str, Any]:
    """Graph node: one critic attempt for the pending `critic` smoke iteration, then record
    that iteration (smoke_result + critic_revert + critic_patch). patched -> re-smoke; skipped,
    no target, invalid -> capped; BudgetExceeded -> capped (stop_reason budget); LLM backend /
    config error -> llm_unavailable, NOT capped (retryable: the claims stay open).
    deps: store, llm_for."""
    from reproducer.graph.nodes.smoke import (  # smoke imports this module
        critic_step,
        record_iteration,
        summarize_iteration,
    )

    attempts = state.get("critic_attempts", 0)
    if attempts >= MAX_CRITIC_ATTEMPTS:  # route_smoke never sends us here at the cap
        raise RuntimeError(f"critic cap {MAX_CRITIC_ATTEMPTS} reached ({attempts} attempts)")
    step, setup = state["pending"], state["smoke_setup"]
    out, store = Path(state["out_dir"]), deps["store"]
    fn = make_critic_fn(
        lambda: deps["llm_for"](CRITIC_NODE),
        store,
        clone_dir=setup.repo_dir,
        repo_files=setup.repo_paths,
        metric_texts=setup.metric_texts,
        feeding_texts=setup.feeding_texts,
        approval=policy_from_env(deps.get("env", os.environ)),
        source=setup.source,
        trigger_ids=(setup.entry_evidence.evidence_id,),
        mode=critic_mode_from_env(deps.get("env", os.environ)),
    )
    try:
        cs = critic_step(step.iteration, state["critic_state"], fn, step.failed, used=attempts,
                         counted=frozenset(state.get("critic_counted") or ()))  # fmt: skip
    except BudgetExceeded as e:  # a cap: the claims stay open (not_planned)
        return _critic_stop(state, deps, capped=True, status="capped", reason="budget", e=e)
    except (LLMError, ValueError) as e:  # backend down / not configured: retryable, stays open
        return _critic_stop(
            state, deps, capped=False, status="llm_unavailable", reason="llm_unavailable", e=e
        )
    rec = record_iteration(store, out, setup, cs.iteration)
    summary = summarize_iteration(state["smoke_iterations"], cs.iteration, rec)
    outcome = cs.iteration.critic
    update: dict[str, Any] = {
        "pending": None,
        "critic_state": cs.critic_state,
        # the cap's authority: +1 per attempt made (bounded), whatever the store kept
        "critic_attempts": min(MAX_CRITIC_ATTEMPTS, attempts + cs.attempts),
        "critic_counted": sorted(cs.counted),
        "last_critic_status": "patched"
        if cs.stop is None
        else (outcome.status if outcome is not None else "error"),
        "smoke_log": [summary],
    }
    if cs.stop == "awaiting_approval":
        update.update(last_critic_status="awaiting_approval", setup_status="awaiting_approval",
                      stop_reason="awaiting_approval", stop_detail=cs.reason)  # fmt: skip
    elif cs.stop is not None:
        update.update(setup_status="capped", stop_reason=cs.stop, stop_detail=cs.reason)
    return update
