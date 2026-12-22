"""Human-in-the-loop approvals and the escalation queue (pure: no file, network or subprocess IO).

A gated action (full_run, critic_patch, shared_vault_write) that the policy says needs a
human is stored as `approval_request` evidence (authority rule, confidence derived, links the
evidence that triggered it); the graph stops with awaiting_approval. A human answers with
`approval_decision` evidence (authority human, confidence observed). Both are append-only:
nothing is ever rewritten, and the LLM can never approve (a decision must be human evidence).

Identity: every request carries an input digest over what the action would do (the run
digest, the critic inputs; for a shared vault write only the vault path). The same digest
means the same request, so a re-run never files a duplicate: it finds the stored request and
its decision.

Standing approval (shared_vault_write): one request per vault path. Approving it once allows
every later write to that path (content changes file no new request); a later reject revokes
it (and a later approve restores it): the NEWEST human decision counts. Every other action
is decided once (the first decision counts; another one is refused).

Policy (env REPRODUCER_APPROVAL):
  strict   every gated action
  default  full_run when estimate_h >= REPRODUCER_APPROVE_GPU_HOURS (default 1.0); every
           critic_patch; shared_vault_write only when the vault is REPRODUCER_SHARED_VAULT
  off      only the optional gates are off (policy_warning says so); the human-only gates
           (requires_human: a critic patch touching metric lines, a shared train/eval file or
           eval code; a write to the shared vault; a full run at or above the GPU-hour
           threshold) hold in every mode: needs_approval checks them first

Approver (unattended by default): a request can only be answered when an approver is
configured EXPLICITLY: REPRODUCER_APPROVER=cli (a human answers with `approve` / `reject`),
or a handler registered in code (register_approval_handler; REPRODUCER_APPROVER=<name>
picks one when several are registered). It is asked as soon as the request is filed and its
decision is stored. A handler registered with relays_human=True stands for a human: its
answers are approval_decision evidence (authority human, source handler:<name>). Any other
handler is code (automated): its answer is NEVER an approval_decision but an
approval_automated record (authority rule) holding the effective decision; on a request
that requires a human (requires_human: a critic patch touching metric lines, a shared
train/eval file or evaluation code; a write to the shared vault; a full run whose estimate
exceeds the GPU-hour threshold, REPRODUCER_APPROVE_GPU_HOURS) its approval counts as
REJECTED (approval_auto_rejected, reason non_human_approver). A full run below the
threshold (filed in strict mode) may be approved by code; the full-run threshold is one rule
everywhere (over_gpu_threshold: estimate >= threshold). A human decision always takes
precedence over an automated one, and ONLY a human decision stands for later gate calls: an
automated answer applies to the gate call that asked for it. When the same request is gated
again it is asked again (the handler, or fail-closed when no approver can answer), each
answer its own record (content ask: how many automated answers came before).
With no approver, or with REPRODUCER_UNATTENDED /
CI set (these force unattended even with an approver), every gated action that needs a human
resolves as REJECTED (fail-closed): nothing is filed, an approval_auto_rejected record says
why. A decision already stored is still honoured.

Shared-file flag: a critic_patch whose request detail carries shared_files (it edits a file
the frozen manifest lists as used by both train and eval, rules/frozen.py) ALWAYS needs a
human, in every mode including off. Unattended, it is never filed: the critic rejects it in
code (fail-closed).
Eval-code flag: the same for a critic_patch whose detail carries eval_code (it edits a frozen
eval file or a train script's eval region): a human always decides ("touches evaluation
code"); approving it caps the claims at inferred, unattended it is rejected in code.

Metric-protocol change (metric_protocol): a Reflexion lesson that changes how the metric is
read (metric_source.which / conversion, an eval-split flag) and cites no paper / repo quote
supporting it (graph/nodes/apply_lesson.py). It ALWAYS needs a human, in every mode including
off; unattended it is rejected in code and the lesson is recorded as rejected. Approving it
applies the change as a plan deviation: the claim is capped at inferred.

Metric-computation flag: a critic_patch whose request detail carries metric_lines_touched
(it edits a line that computes the reported metric, domain/metric_deps.py) ALWAYS needs a
human, in every mode including off: it is never auto-applied. The queue shows it as
"WARNING: edits lines that compute the reported metric: L<n>, ..." (plus "WARNING: replaces
the metric source: ..." when the edit drops the original helper call / variable).

Human answers to unknowns: `human_input` evidence (authority human, confidence observed)
resolves an OPEN unknown through unknowns.resolve(); a conflicting answer raises.
"""

from __future__ import annotations

import hashlib
import math
import posixpath
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from reproducer.domain.evidence import Evidence, canonical_json, make_evidence
from reproducer.domain.metric_deps import TOUCH_KEY, metric_warnings
from reproducer.domain.unknowns import (
    Assumption,
    UnknownOpened,
    UnknownResolved,
    UnknownState,
    fold_unknowns,
    resolve,
    unknown_id_for,
)

Action = Literal["full_run", "critic_patch", "shared_vault_write", "metric_protocol"]
DecisionValue = Literal["approved", "rejected"]
Status = Literal["approved", "rejected", "pending"]
Mode = Literal["strict", "default", "off"]

ACTIONS: tuple[Action, ...] = ("full_run", "critic_patch", "shared_vault_write", "metric_protocol")
APPROVAL_ENV = "REPRODUCER_APPROVAL"
GPU_HOURS_ENV = "REPRODUCER_APPROVE_GPU_HOURS"
SHARED_VAULT_ENV = "REPRODUCER_SHARED_VAULT"
UNATTENDED_ENVS = ("REPRODUCER_UNATTENDED", "CI")  # set (not 0/false/no): no human approver
APPROVER_ENV = "REPRODUCER_APPROVER"  # cli | the name of a registered handler
CLI_APPROVER = "cli"
NO_APPROVER = (f"no approver configured (set {APPROVER_ENV}=cli or register an approval "
               "handler)")  # fmt: skip
SHARED_KEY = "shared_files"  # critic_patch request detail: {files, role, traceback}
EVAL_KEY = "eval_code"  # critic_patch request detail: {files, reason, label, region, traceback}
DEFAULT_GPU_HOURS = 1.0
HUMAN_SOURCE = "human:cli"
REJECTED_PREFIX = "rejected_by_human"


# --- policy ----------------------------------------------------------------------------------


Handler = Callable[[Evidence], tuple[DecisionValue, str]]  # filed request -> (decision, note)
_HANDLERS: dict[str, tuple[Handler, bool]] = {}  # name -> (handler, relays_human)
AUTOMATED_KIND = "approval_automated"
NON_HUMAN = "non_human_approver"


def register_approval_handler(name: str, handler: Handler, *, relays_human: bool = False) -> None:
    """Register an approver (an explicit, in-process configuration). It answers every request
    filed while it is the policy's approver. relays_human: it relays a human's answer (e.g. a
    review UI), so its decisions are human evidence; else it is code and can never approve
    a request that requires a human (module docstring)."""
    if not name or name == CLI_APPROVER:
        raise ValueError(f"approval handler name {name!r} is reserved or empty")
    _HANDLERS[name] = (handler, relays_human)


def unregister_approval_handler(name: str) -> None:
    _HANDLERS.pop(name, None)


@dataclass(frozen=True)
class ApprovalPolicy:
    mode: Mode = "default"
    gpu_hours: float = DEFAULT_GPU_HOURS
    shared_vault: str | None = None  # compared as a normalized path string
    # fail-closed by default, however the policy is built: attended only when said so
    unattended: bool = True  # no human can answer: requests that need one are rejected
    approver: str | None = None  # human:cli | handler:<name> (policy_from_env)
    handler: Handler | None = field(default=None, compare=False, repr=False)
    unattended_reason: str = NO_APPROVER  # why it is unattended (logged with each rejection)
    relays_human: bool = False  # the approver's decisions are human (cli, or a relaying handler)


def _approver(env: Mapping[str, str]) -> tuple[str | None, Handler | None, bool]:
    """(approver, handler, relays_human)."""
    raw = env.get(APPROVER_ENV, "").strip()
    if raw == CLI_APPROVER:
        return HUMAN_SOURCE, None, True
    if raw:
        if raw not in _HANDLERS:
            raise ValueError(f"{APPROVER_ENV}={raw!r}: expected {CLI_APPROVER} or a registered "
                             f"handler ({sorted(_HANDLERS) or 'none registered'})")  # fmt: skip
        return f"handler:{raw}", *_HANDLERS[raw]
    if len(_HANDLERS) > 1:
        raise ValueError(f"several approval handlers registered ({sorted(_HANDLERS)}): pick one "
                         f"with {APPROVER_ENV}")  # fmt: skip
    if _HANDLERS:
        ((name, (handler, relays)),) = _HANDLERS.items()
        return f"handler:{name}", handler, relays
    return None, None, False


def policy_from_env(env: Mapping[str, str]) -> ApprovalPolicy:
    """Raises ValueError on an unknown mode / approver or a bad GPU-hour threshold.
    Unattended unless an approver is configured (module docstring)."""
    raw = env.get(APPROVAL_ENV, "").strip().lower() or "default"
    if raw not in ("strict", "default", "off"):
        raise ValueError(f"{APPROVAL_ENV}={raw!r}: expected strict, default or off")
    hours_raw = env.get(GPU_HOURS_ENV, "").strip()
    hours = DEFAULT_GPU_HOURS
    if hours_raw:
        try:
            hours = float(hours_raw)
        except ValueError:
            raise ValueError(
                f"{GPU_HOURS_ENV}={hours_raw!r} is not a number of GPU hours"
            ) from None
        if not math.isfinite(hours) or hours < 0:
            raise ValueError(f"{GPU_HOURS_ENV}={hours_raw!r} must be finite and >= 0")
    shared = env.get(SHARED_VAULT_ENV, "").strip() or None
    approver, handler, relays = _approver(env)
    forced = [k for k in UNATTENDED_ENVS
              if env.get(k, "").strip().lower() not in ("", "0", "false", "no")]  # fmt: skip
    why = (f"{forced[0]} is set: unattended run" if forced
           else "" if approver is not None else NO_APPROVER)  # fmt: skip
    return ApprovalPolicy(mode=raw, gpu_hours=hours, shared_vault=shared,  # type: ignore[arg-type]
                          unattended=bool(why), approver=approver, handler=handler,
                          unattended_reason=why, relays_human=relays)  # fmt: skip


def policy_warning(policy: ApprovalPolicy) -> str | None:
    if policy.unattended:
        return (f"warning: {policy.unattended_reason or 'unattended run'}: every action that "
                "needs a human approval is REJECTED (fail-closed)")  # fmt: skip
    if policy.mode == "off":
        return (
            f"warning: {APPROVAL_ENV}=off: optional gates are off (critic patches, full runs "
            f"below {policy.gpu_hours:g} GPU h); human-only gates still hold (patches to "
            "metric lines, shared train/eval files or eval code; shared vault writes; full "
            "runs at or above the threshold)"
        )
    return None


def _same_path(a: str, b: str) -> bool:
    return posixpath.normpath(a) == posixpath.normpath(b)


def over_gpu_threshold(estimate_h: float, threshold_h: float) -> bool:
    """The one full-run threshold rule (the default gate and requires_human): an estimate at
    or above the threshold; NaN counts as above."""
    return not estimate_h < threshold_h


def needs_approval(
    action: Action,
    cost: float,
    policy: ApprovalPolicy,
    *,
    subject: str = "",
    metric_lines: Sequence[int] = (),
    shared_files: Sequence[str] = (),
    eval_files: Sequence[str] = (),
) -> tuple[bool, str]:
    """(needs a human, why). cost: estimate_h (full_run), changed lines (critic_patch), note
    count (shared_vault_write). subject: the vault path for shared_vault_write. metric_lines:
    the metric-computation lines a critic_patch edits; non-empty -> a human, in every mode.
    shared_files: the shared train/eval files a critic_patch edits; non-empty -> a human.
    eval_files: the frozen eval files / eval-region files it edits; non-empty -> a human.
    The human-only gates (requires_human) are checked FIRST and hold in every mode; off
    disables only the optional ones."""
    if action not in ACTIONS:
        raise ValueError(f"unknown gated action {action!r}")
    if action == "metric_protocol":
        return True, ("lesson changes how the metric is read without a supporting paper / repo "
                      "quote: always needs approval")  # fmt: skip
    if action == "critic_patch" and eval_files:
        return True, (f"patch touches evaluation code ({', '.join(eval_files)}): "
                      "always needs approval")  # fmt: skip
    if action == "critic_patch" and shared_files:
        return True, (f"patch edits shared train/eval file(s) {', '.join(shared_files)}: "
                      "always needs approval")  # fmt: skip
    if action == "critic_patch" and metric_lines:
        lines = ", ".join(f"L{n}" for n in metric_lines)
        return True, f"patch edits metric computation lines ({lines}): always needs approval"
    vault = bool(policy.shared_vault) and _same_path(subject, policy.shared_vault or "")
    if (action == "full_run" or vault) and requires_human(
        {"action": action, "cost": {"gpu_h": cost}}, policy.gpu_hours
    ):  # the request this would file needs a human: in every mode
        if vault:
            return True, f"{subject} is the shared vault ({SHARED_VAULT_ENV})"
        return True, f"estimate {cost:.2f} h >= {policy.gpu_hours:g} h approval threshold"
    if policy.mode == "off":
        return False, f"{APPROVAL_ENV}=off"
    if policy.mode == "strict":
        return True, f"{APPROVAL_ENV}=strict: every {action} needs approval"
    if action == "full_run":
        if over_gpu_threshold(cost, policy.gpu_hours):
            return True, f"estimate {cost:.2f} h >= {policy.gpu_hours:g} h approval threshold"
        return False, f"estimate {cost:.2f} h < {policy.gpu_hours:g} h approval threshold"
    if action == "critic_patch":
        return True, f"every critic patch needs approval ({int(cost)} changed line(s))"
    if policy.shared_vault and _same_path(subject, policy.shared_vault):
        return True, f"{subject} is the shared vault ({SHARED_VAULT_ENV})"
    return False, "not the shared vault"


# --- requests + decisions --------------------------------------------------------------------


def request_digest(action: Action, parts: Mapping[str, Any]) -> str:
    """sha256 over the action and what it would do (canonical JSON)."""
    payload = {"action": action, **parts}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def approval_request_evidence(
    *,
    action: Action,
    subject: str,
    cost: Mapping[str, Any],
    detail: Mapping[str, Any],
    input_digest: str,
    source: str,
    links: Sequence[str],
    reason: str = "",
) -> Evidence:
    return make_evidence(
        kind="approval_request",
        source=source,
        locator=f"approval:{action}:{subject}",
        content={
            "action": action,
            "subject": subject,
            "cost": dict(cost),
            "detail": dict(detail),
            "input_digest": input_digest,
            "reason": reason,
        },
        confidence="derived",
        authority="rule",
        links=tuple(links),
    )


def standing(request: Evidence) -> bool:
    """A standing approval: the newest decision counts and may be changed later."""
    return request.content.get("action") == "shared_vault_write"


def approval_decision_evidence(
    request: Evidence,
    decision: DecisionValue,
    note: str,
    revision: int = 0,
    source: str = HUMAN_SOURCE,
) -> Evidence:
    """revision: the number of earlier decisions on a standing request (keeps a re-approval
    after a revoke a distinct evidence record); 0 is left out of the content. source: the
    approver (human:cli, or handler:<name> for a registered approval handler)."""
    if request.kind != "approval_request":
        raise ValueError(f"{request.evidence_id[:12]} is a {request.kind}, not an approval_request")
    if decision not in ("approved", "rejected"):
        raise ValueError(f"decision must be approved or rejected, got {decision!r}")
    if revision < 0:
        raise ValueError(f"revision must be >= 0, got {revision}")
    content: dict[str, Any] = {
        "request_id": request.evidence_id,
        "decision": decision,
        "note": note,
    }
    if revision:
        content["revision"] = revision
    return make_evidence(
        kind="approval_decision",
        source=source,
        locator=f"approval_decision:{request.evidence_id[:12]}",
        content=content,
        confidence="observed",
        authority="human",
        links=(request.evidence_id,),
    )


def find_request(evidence: Mapping[str, Evidence], input_digest: str) -> Evidence | None:
    """The first stored request with this input digest (same digest = same request)."""
    return next((ev for ev in evidence.values() if ev.kind == "approval_request"
                 and ev.content.get("input_digest") == input_digest), None)  # fmt: skip


def decisions_for(evidence: Mapping[str, Evidence], request_id: str) -> list[Evidence]:
    """Every human decision on the request, in file order."""
    return [ev for ev in evidence.values() if ev.kind == "approval_decision"
            and ev.authority == "human" and ev.content.get("request_id") == request_id]  # fmt: skip


def human_decision_for(evidence: Mapping[str, Evidence], request_id: str) -> Evidence | None:
    """The human decision that counts: the newest one for a standing request (shared vault
    write), else the first (file order; later ones are ignored)."""
    decs = decisions_for(evidence, request_id)
    if not decs:
        return None
    req = evidence.get(request_id)
    return decs[-1] if req is not None and standing(req) else decs[0]


def decision_for(evidence: Mapping[str, Evidence], request_id: str) -> Evidence | None:
    """The answer to show for a request: a human decision (human_decision_for), else the
    newest automated answer (approval_automated; its content decision is the effective one).
    An automated answer never stands for a later gate call (gate uses human decisions only)."""
    human = human_decision_for(evidence, request_id)
    if human is not None:
        return human
    autos = automated_answers(evidence, request_id)
    return autos[-1] if autos else None


def automated_answers(evidence: Mapping[str, Evidence], request_id: str) -> list[Evidence]:
    """Every automated handler answer to the request, in file order."""
    return [ev for ev in evidence.values() if ev.kind == AUTOMATED_KIND
            and ev.content.get("request_id") == request_id]  # fmt: skip


def requires_human(content: Mapping[str, Any], gpu_hours: float = DEFAULT_GPU_HOURS) -> str | None:
    """Why only a human may approve this request (None: any configured approver may): a
    critic patch editing metric computation lines, a shared train/eval file or eval code; a
    write to the shared vault; a full run estimated at or above `gpu_hours` (the policy's
    threshold, over_gpu_threshold; an estimate that cannot be read counts as above)."""
    action = content.get("action")
    if action == "shared_vault_write":
        return "it writes to the shared vault"
    if action == "metric_protocol":
        return "it changes how the metric is read"
    if action == "full_run":
        raw = (content.get("cost") or {}).get("gpu_h")
        try:
            est = float(raw)
        except (TypeError, ValueError):
            return "the full run's GPU-hour estimate cannot be read"
        if over_gpu_threshold(est, gpu_hours):
            return f"the full run's estimate {est:g} h reaches the {gpu_hours:g} h threshold"
        return None
    if action != "critic_patch":
        return None
    d = content.get("detail") or {}
    if d.get("origin") == "revert":
        return "the patch reverts a human-approved patch"
    if (d.get(EVAL_KEY) or {}).get("files"):
        return "the patch touches evaluation code"
    if (d.get(SHARED_KEY) or {}).get("files"):
        return "the patch edits a shared train/eval file"
    if (d.get(TOUCH_KEY) or {}).get("lines"):
        return "the patch edits metric computation lines"
    return None


def automated_answer_evidence(
    request: Evidence,
    answered: DecisionValue,
    note: str,
    approver: str,
    gpu_hours: float = DEFAULT_GPU_HOURS,
    ask: int = 0,
) -> tuple[Evidence, Evidence | None]:
    """An automated handler's answer: approval_automated (authority rule, derived; links the
    request) with the EFFECTIVE decision, plus approval_auto_rejected (reason
    non_human_approver) when it approved a request that requires a human (gpu_hours: the
    policy's full-run threshold)."""
    why = requires_human(request.content, gpu_hours)
    refused = answered == "approved" and why is not None
    detail = (f"{approver} is not a human approver and {why}: its approval counts as "
              f"rejected ({NON_HUMAN})" if refused else note)  # fmt: skip
    content: dict[str, Any] = {"request_id": request.evidence_id,
                               "decision": "rejected" if refused else answered,
                               "answered": answered, "note": detail if refused else note,
                               "approver": approver, "ask": ask}  # fmt: skip
    if refused:
        content["reason"] = NON_HUMAN
    ev = make_evidence(kind=AUTOMATED_KIND, source=approver,  # type: ignore[arg-type]
                       locator=f"{AUTOMATED_KIND}:{request.evidence_id[:12]}:{ask}",
                       content=content,
                       confidence="derived", authority="rule",
                       links=(request.evidence_id,))  # fmt: skip
    if not refused:
        return ev, None
    c = request.content
    log = make_evidence(
        kind="approval_auto_rejected",
        source=request.source,
        locator=f"approval_auto_rejected:{str(c['input_digest'])[:12]}:{NON_HUMAN}:{ask}",
        content={
            "action": c["action"],
            "subject": c["subject"],
            "input_digest": c["input_digest"],
            "reason": NON_HUMAN,
            "detail": detail,
            "request_id": request.evidence_id,
        },  # fmt: skip
        confidence="derived",
        authority="rule",
        links=(request.evidence_id, ev.evidence_id),
    )
    return ev, log


def find_decision(evidence: Mapping[str, Evidence], input_digest: str) -> Status:
    """approved | rejected | pending (pending also when no request is stored yet)."""
    req = find_request(evidence, input_digest)
    dec = decision_for(evidence, req.evidence_id) if req is not None else None
    return "pending" if dec is None else dec.content["decision"]


@dataclass(frozen=True)
class GateResult:
    """What a gate decided. status None: no approval needed (proceed)."""

    status: Status | None
    reason: str
    request: Evidence | None = None
    decision: Evidence | None = None
    new_request: bool = False
    unattended: bool = False  # rejected because no approver can answer (nothing filed)
    asks: int = 0  # automated answers the stored request already had (none of them stands)

    @property
    def proceed(self) -> bool:
        return self.status in (None, "approved")

    @property
    def note(self) -> str:
        return str(self.decision.content.get("note", "")) if self.decision is not None else ""

    @property
    def rejected_reason(self) -> str:
        return f"{REJECTED_PREFIX}: {self.note or '(no note)'}"

    @property
    def rejection_text(self) -> str:
        """How a rejection is shown: by a human (with the note) or fail-closed (why)."""
        if self.unattended:
            return f"rejected fail-closed: {self.reason}"
        return f"rejected by human: {self.note or '(no note)'}"


def _unattended(request: Evidence, policy: ApprovalPolicy, why: str, asks: int = 0) -> GateResult:
    reason = f"{why}; {policy.unattended_reason or 'unattended run'}: rejected (fail-closed)"
    return GateResult("rejected", reason, request, None, unattended=True, asks=asks)


def unattended_rejection_evidence(g: GateResult) -> Evidence:
    """The log record of an approval resolved as rejected because no approver can answer
    (authority rule, derived; links what the request links). Content reason no_approver,
    detail the why (shape read by critic.code_rejection_evidence)."""
    if not g.unattended or g.request is None:
        raise ValueError("not an unattended rejection")
    c = g.request.content
    content = {
        "action": c["action"],
        "subject": c["subject"],
        "input_digest": c["input_digest"],
        "reason": "no_approver",
        "detail": g.reason,
    }
    locator = f"approval_auto_rejected:{str(c['input_digest'])[:12]}"
    if g.asks:  # a stored request gated again: each fail-closed rejection is logged
        content["ask"] = g.asks
        locator += f":{g.asks}"
    return make_evidence(
        kind="approval_auto_rejected",
        source=g.request.source,
        locator=locator,
        content=content,
        confidence="derived",
        authority="rule",
        links=tuple(g.request.links),
    )


def file_request(
    append: Callable[[Evidence], object], g: GateResult, filed: Evidence, policy: ApprovalPolicy
) -> GateResult:
    """File a new request (append: the store's) and, with a registered handler as the
    approver, ask it now and store its decision. Returns the gate result after both. For a
    request already stored (gate: pending, not new) nothing is filed: the stored request is
    asked again (a human decision would have been returned by gate)."""
    if not g.new_request and g.request is not None:
        filed = g.request
    append(filed)
    g = replace(g, request=filed)
    if policy.handler is None or policy.unattended:
        return g
    decision, note = policy.handler(filed)
    if decision not in ("approved", "rejected"):
        raise ValueError(f"approval handler {policy.approver}: decision {decision!r}")
    if policy.relays_human:
        dec = approval_decision_evidence(filed, decision, note, source=policy.approver or "handler")
        append(dec)
        return replace(g, status=decision, decision=dec)
    auto, log = automated_answer_evidence(filed, decision, note, policy.approver or "handler",
                                          policy.gpu_hours, ask=g.asks)  # fmt: skip
    append(auto)
    if log is not None:
        append(log)
    return replace(g, status=auto.content["decision"], reason=str(auto.content["note"]),
                   decision=auto)  # fmt: skip


def gate(
    evidence: Mapping[str, Evidence],
    request: Evidence,
    policy: ApprovalPolicy,
    cost: float,
) -> GateResult:
    """Decide one gated action. `request` is the request that WOULD be filed (it is filed by
    the caller only when new_request is True). A stored request with the same input digest
    is reused, whatever the policy says now (a human decision is never ignored); only a
    human decision stands: with none, it is pending again (file_request asks the approver
    again) or, unattended, rejected fail-closed again."""
    c = request.content
    digest = str(c["input_digest"])
    stored = find_request(evidence, digest)
    if stored is None:
        touch = (c.get("detail") or {}).get(TOUCH_KEY) or {}
        shared = (c.get("detail") or {}).get(SHARED_KEY) or {}
        ev_code = (c.get("detail") or {}).get(EVAL_KEY) or {}
        needed, why = needs_approval(c["action"], cost, policy, subject=str(c["subject"]),
                                     metric_lines=tuple(touch.get("lines") or ()),
                                     shared_files=tuple(shared.get("files") or ()),
                                     eval_files=tuple(ev_code.get("files") or ()))  # fmt: skip
        if not needed:
            return GateResult(None, why)
        if policy.unattended:  # nothing filed: fail-closed
            return _unattended(request, policy, why)
        return GateResult("pending", why, request, None, new_request=True)
    dec = human_decision_for(evidence, stored.evidence_id)
    if dec is None:
        if policy.unattended:  # each later gate call is its own (logged) rejection
            n = sum(1 for ev in evidence.values() if ev.kind in ("approval_auto_rejected",
                    AUTOMATED_KIND) and ev.content.get("input_digest", ev.content.get(
                    "request_id")) in (digest, stored.evidence_id))  # fmt: skip
            return _unattended(stored, policy, "awaiting a human decision", asks=n)
        return GateResult("pending", "awaiting a human decision", stored,
                          asks=len(automated_answers(evidence, stored.evidence_id)))  # fmt: skip
    return GateResult(dec.content["decision"], str(dec.content.get("note", "")), stored, dec)


# --- queue -----------------------------------------------------------------------------------


def pending_requests(evidence: Mapping[str, Evidence]) -> list[Evidence]:
    """Requests awaiting a human (file order): no human decision yet. A request answered
    only by code (approval_automated) is listed: that answer never stands for a later gate
    call (automated_answers gives it, for information)."""
    decided = {str(ev.content.get("request_id")) for ev in evidence.values()
               if ev.kind == "approval_decision" and ev.authority == "human"}  # fmt: skip
    return [ev for ev in evidence.values()
            if ev.kind == "approval_request" and ev.evidence_id not in decided]  # fmt: skip


def resolve_request_id(
    evidence: Mapping[str, Evidence], prefix: str, decision: DecisionValue | None = None
) -> Evidence:
    """The approval_request whose id starts with prefix (>= 6 chars); ValueError if none,
    ambiguous, or already decided (a duplicate decision). A standing request (shared vault
    write) may be decided again with the other decision (revoke / restore); `decision` is
    the one about to be stored."""
    prefix = prefix.strip().lower()
    if len(prefix) < 6:
        raise ValueError(f"request id {prefix!r} is too short (give at least 6 hex chars)")
    hits = [ev for ev in evidence.values()
            if ev.kind == "approval_request" and ev.evidence_id.startswith(prefix)]  # fmt: skip
    if not hits:
        raise ValueError(f"no approval request {prefix!r}")
    if len(hits) > 1:
        raise ValueError(f"request id {prefix!r} is ambiguous ({len(hits)} matches)")
    dec = human_decision_for(evidence, hits[0].evidence_id)  # a human may overrule code
    if dec is not None and standing(hits[0]) and decision is not None:
        if dec.content.get("decision") != decision:
            return hits[0]
        raise ValueError(
            f"standing request {prefix} is already {decision} "
            f"(decision {dec.evidence_id[:12]}); nothing to change"
        )
    if dec is not None:
        raise ValueError(
            f"request {prefix} was already {dec.content['decision']} "
            f"(decision {dec.evidence_id[:12]}); decisions are append-only"
        )
    return hits[0]


def cost_text(content: Mapping[str, Any]) -> str:
    cost = content.get("cost") or {}
    return ", ".join(f"{k}={v}" for k, v in cost.items()) or "-"


def detail_summary(content: Mapping[str, Any], width: int = 100) -> str:
    """One line: the command, the patched file + first diff line, or the note count."""
    d = content.get("detail") or {}
    action = content.get("action")
    if action == "full_run":
        text = str(d.get("command", ""))
    elif action == "critic_patch":
        text = f"{d.get('file')}: {d.get('rationale', '')}"
    elif action == "metric_protocol":
        text = f"{d.get('target')} -> {d.get('new_value')}: {d.get('rationale', '')}"
    else:
        notes = d.get("notes") or []
        text = f"{len(notes)} note(s): " + ", ".join(str(n) for n in notes[:3])
        text += ", ..." if len(notes) > 3 else ""
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def request_warnings(content: Mapping[str, Any]) -> list[str]:
    """Warning lines for a request (a critic patch that edits metric computation lines, a
    shared train/eval file or evaluation code)."""
    if content.get("action") == "metric_protocol":
        d = content.get("detail") or {}
        out = [f"WARNING: changes how the metric is read ({d.get('target')} -> "
               f"{d.get('new_value')}) with no supporting quote; approving caps the claim at "
               "inferred"]  # fmt: skip
        if d.get("test_set_selection"):
            out.append("WARNING: which=best not reported by the repo: picks the best test epoch "
                       "(test_set_selection)")  # fmt: skip
        return out
    if content.get("action") != "critic_patch":
        return []
    detail = content.get("detail") or {}
    out = metric_warnings(detail.get(TOUCH_KEY))
    shared = detail.get(SHARED_KEY) or {}
    if shared.get("files"):
        files = ", ".join(shared["files"])
        out.append(f"WARNING: edits shared file(s) {files} ({shared.get('role', '')}); "
                   "approving caps the claims at inferred")  # fmt: skip
    ev_code = detail.get(EVAL_KEY) or {}
    if ev_code.get("files"):
        out.append(f"WARNING: {ev_code.get('label', 'touches evaluation code')}; approving caps "
                   "the claims at inferred (never verified)")  # fmt: skip
    return out


@dataclass(frozen=True)
class EscalationQueue:
    requests: tuple[Evidence, ...]
    unknowns: tuple[UnknownState, ...]

    @property
    def empty(self) -> bool:
        return not self.requests and not self.unknowns


def escalation_queue(
    evidence: Mapping[str, Evidence], unknowns: Mapping[str, UnknownState]
) -> EscalationQueue:
    """Approval requests awaiting a human (pending_requests, file order) + open unknowns (by
    name)."""
    opened = sorted((st for st in unknowns.values() if st.status == "open"), key=lambda s: s.name)
    return EscalationQueue(tuple(pending_requests(evidence)), tuple(opened))


# --- human answers to unknowns ---------------------------------------------------------------


def human_input_evidence(name: str, value: str, note: str, opened_id: str) -> Evidence:
    return make_evidence(
        kind="human_input",
        source=HUMAN_SOURCE,
        locator=f"answer:{name}",
        content={"unknown": name, "value": value, "note": note},
        confidence="observed",
        authority="human",
        links=(opened_id,),
    )


@dataclass(frozen=True)
class Answer:
    evidence: Evidence
    event: UnknownResolved | None  # None: already resolved to the same value (no-op)


def answer_unknown(
    events: Iterable[UnknownOpened | UnknownResolved | Assumption],
    evidence: Mapping[str, Evidence],
    name: str,
    value: str,
    note: str,
) -> Answer:
    """human_input evidence + the UnknownResolved event (via resolve()) for an OPEN unknown.
    Already resolved to the same value -> event None; to a different value -> ValueError
    (fold_unknowns' conflict rule); never opened -> ValueError."""
    events = tuple(events)
    uid = unknown_id_for(name)
    opened = next((e for e in events if isinstance(e, UnknownOpened) and e.unknown_id == uid),
                  None)  # fmt: skip
    if opened is None:
        raise ValueError(f"no unknown named {name!r}")
    if not value.strip():
        raise ValueError("the answer value must not be empty")
    ev = human_input_evidence(name, value, note, opened.evidence_id)
    if any(e.kind == "answer_retracted" and e.content.get("retracts") == ev.evidence_id
           for e in evidence.values()):  # fmt: skip
        raise ValueError("this exact answer (value and note) was retracted; "
                         "answer with a different --note")  # fmt: skip
    states = fold_unknowns(events, evidence)
    st = states[uid]
    if st.status == "resolved" and st.value == value:
        return Answer(ev, None)
    event = resolve(opened, ev, value)
    fold_unknowns((*events, event), {**evidence, ev.evidence_id: ev})  # raises on a conflict
    return Answer(ev, event)


def retraction_evidence(evidence: Mapping[str, Evidence], answer_id: str, note: str) -> Evidence:
    """answer_retracted for a human_input answer (an id or a >= 6 char prefix): the ledger and
    fold_unknowns then ignore the resolution it backed and the Unknown reopens. ValueError for
    no / an ambiguous match, a record that is not a human answer, an already retracted one, or
    an empty note."""
    if not note.strip():
        raise ValueError("a retraction needs a --note (why the answer is withdrawn)")
    if len(answer_id) < 6:
        raise ValueError("give at least 6 characters of the human_input evidence id")
    hits = [ev for eid, ev in evidence.items() if eid.startswith(answer_id)]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} evidence records match {answer_id!r}; give more characters")
    ans = hits[0]
    if ans.kind != "human_input":
        raise ValueError(f"{ans.evidence_id[:12]} is {ans.kind}, not a human answer (human_input)")
    if any(ev.kind == "answer_retracted" and ev.content.get("retracts") == ans.evidence_id
           for ev in evidence.values()):  # fmt: skip
        raise ValueError(f"human_input {ans.evidence_id[:12]} is already retracted")
    c = ans.content
    name = str(c.get("unknown", ""))
    return make_evidence(
        kind="answer_retracted", source=HUMAN_SOURCE, locator=f"retract:{name}",
        content={"retracts": ans.evidence_id, "unknown_id": unknown_id_for(name), "name": name,
                 "value": c.get("value"), "note": note},
        confidence="observed", authority="human", links=(ans.evidence_id,),
    )  # fmt: skip


def human_resolution(evidence: Mapping[str, Evidence], st: UnknownState) -> Evidence | None:
    """The human_input evidence that resolved this unknown, if a human did."""
    ev = evidence.get(st.resolved_by or "")
    return ev if ev is not None and ev.kind == "human_input" else None
