"""Evidence model: immutable, append-only, content-hashed.

Pure domain: no file, network or subprocess IO. JSONL helpers only convert to/from strings.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator
from typing_extensions import Self

EvidenceKind = Literal[
    "paper_claim",
    "paper_setup",
    "repo_file",
    "readme",
    "env_spec",
    "entrypoints",
    "workflow",
    "smoke_result",
    "run_result",
    "critic_patch",
    "lesson",  # a validated Reflexion lesson (graph/nodes/reflect.py; authority llm,
    # derived): content {claim_id, trial, input_digest, run_evidence_id, lesson}; links: the
    # evidence it cites. Keyed by (claim, trial, input_digest); others of the trial are stale
    "human_input",
    "llm_proposal",
    "dataset_cache",  # a dataset verified in the shared cache (authority execution, observed)
    "data_stage_failed",  # the data stage stopped the repo before smoke (authority execution,
    # observed): content {check: scan|image|provision|verify|sandbox_proof|hf, datasets, detail,
    # at, failure_pattern: missing_data_path iff a dataset is missing / unverified,
    # gated_model_access + models when a gated HF repo has no token / accepted licence}. The
    # ledger blocks the claims on a missing dataset / gated model; any other check: open
    "known_fix",  # a zero-token rule fix (authority rule, derived; links: the smoke evidence)
    "critic_revert",  # a critic patch that left the error signature unchanged, dropped from
    # the patch stack (authority rule, derived; links: the critic_patch + the new smoke)
    "critic_revert_ignored",  # a critic_revert of a human-approved patch, ignored (a rule
    # never reverts an approved patch; graph/nodes/critic.resume_approved): authority rule,
    # derived; content {patch_id, request_id, reason}; links: the critic_revert + the request
    "approved_patch_not_applicable",  # a human-approved critic patch that does not apply on
    # top of the current stack at resume (critic.resume_approved): left out, the run goes on.
    # Authority rule, derived; content {request_id, patch_id, file, reason, stack}; links:
    # the request
    "loop_detected",  # the failure after a critic patch has the signature of the failure it
    # was meant to fix: the smoke loop stops (repeated_failure). Authority rule, derived;
    # content {stop_reason, patch_id, file, previous_signature, signature}; links: the
    # critic_patch + the new smoke
    "tolerance",  # a pre-registered claim tolerance, written before any run (authority rule,
    # derived; links: the paper_claim evidence)
    "claim_mapping",  # the orchestrator's validated claim -> repo mapping (authority llm,
    # derived; links: every evidence it cites)
    "run_plan",  # a RunPlan built by code from the claim mapping (authority rule, derived;
    # content: plan + rendered command + notes; links: claim_mapping, paper_claim, tolerance)
    "baseline_mapping",  # the rules-only baseline's claim -> repo mapping (reproduce --baseline
    # rules, graph/nodes/baseline.py; authority rule, derived; never an LLM): content
    # {input_digest, mapping (a validated ClaimMapping over the planned claims; null when the
    # rules map no claim), unplanned: claim_id -> reason, setup_rules: setup name -> {flag,
    # rule: exact | separator | alias:<name>}}; links: every evidence it cites (null mapping:
    # the tolerances). Baseline run_plans link it in place of a claim_mapping
    "preflight",  # the go / no-go before a full run (authority execution, observed): plan
    # digest, smoke timing, GPU-hour estimate, caps, decision; links: run_plan + smoke_result
    "setup_failed",  # a full run that failed before its container started (workdir copy,
    # patch, image check, ...): authority execution, observed; NOT a run attempt, no GPU
    # hours; links: run_plan + preflight
    "approval_request",  # a gated action waiting for a human (authority rule, derived): content
    # {action, subject, cost, detail, input_digest}; links: the triggering evidence
    "approval_decision",  # a human's answer to an approval_request (authority human,
    # observed): content {request_id, decision: approved|rejected, note}; links: the request
    "lesson_applied",  # code applying (or stopping on) one validated, current lesson
    # (graph/nodes/apply_lesson.py; authority rule, derived): content {claim_id, trial,
    # lesson_id, kind, target, new_value, support_evidence_id, outcome: applied | resolved |
    # reeval | stopped_no_change, detail}; links: the lesson (+ its support evidence). Plans
    # fold the applied arg / eval_protocol changes; the lesson ids enter the plan digest
    "critic_trace",  # the ReAct critic's trajectory (graph/nodes/critic_react.py; authority
    # llm, derived): content {file, error_signature, status, mode, steps: [{step, tool, args,
    # result_chars, truncated, ok, note}], outcome, fallback_reason, fallback_status,
    # llm_calls, tokens, thoughts}; links: the smoke evidence. Additive: never folded
    "run_curve",  # a run's training curve projected by code (domain/curve.py; authority
    # rule, derived): content {claim_id, run_evidence_id, run_id, summary[, partial: true for
    # a crashed / diverged run]}; links: the run_result. One per run (idempotent by run id)
    "spec_version",  # the paper records of the latest ingested spec (domain/spec_version.py;
    # authority rule, derived): content {spec_digest, paper_evidence_ids, supersedes}; links:
    # those records. Written only when a re-ingest changes them; readers skip older ones
    "metric_scale",  # a printed metric value shown to be a percent (domain/metric_resolve.py):
    # from code (authority rule, derived; locator file:line of the x100) or from a passed
    # smoke log (authority execution, observed; locator log_ref:line, a value > 1).
    # content {metric_line, value_name, scale, method, quote, ...}
    "fallback",  # a graph invocation that took the default fallback route (graph/build.py
    # fallback_node; authority rule, derived): content {router_or_node, reason, detail};
    # locator fallback:<invocation stamp>. One per invocation; claims stay open
    "frozen_manifest",  # eval files / regions frozen after subtask C (rules/frozen.py;
    # authority rule, derived): content {manifest, unlocated}; links: the workflow evidence.
    # The first one stored for a source is the one every check uses
    "patch_rejected",  # a patch refused in code before it was applied (authority rule,
    # derived): content {file, reason: frozen_eval_file | frozen_eval_region |
    # shared_file_unsourced | region_unverifiable | region_already_changed, detail, diff,
    # origin}; links: the manifest (+ request/decision)
    "patch_approved",  # a human-approved critic patch to a shared train/eval file or eval
    # code (authority rule, derived): content {file, shared, approver, decision_id, claim_ids,
    # diff, eval_code?}; links: the request + the decision. Runs using it are marked; their
    # claims cap at inferred
    "approval_auto_rejected",  # an action needing a human, rejected because no approver can
    # answer (domain/approval.py; authority rule, derived): content {action, subject,
    # input_digest, reason: no_approver | non_human_approver, detail, request_id?}; links:
    # what the request would link (no_approver: nothing was filed, a later attended run asks
    # again) or the request + the automated answer (non_human_approver)
    "approval_automated",  # an automated (not human-relaying) approval handler's answer
    # (domain/approval.py; authority rule, derived; NEVER an approval_decision): content
    # {request_id, decision (effective: an approval of a request that requires a human is
    # rejected), answered, note, approver, reason?}; links: the request. A human decision on
    # the same request takes precedence
    "eval_integrity_fail",  # a frozen eval file / region changed before an evaluation run
    # (authority execution, observed): content {claim_id, run_id, run_digest, mismatches};
    # the run is invalid: never executed, never scored. content reason: approved_diff_not_
    # applicable (+ patch_id) | frozen_file_changed | frozen_file_missing | region_changed |
    # region_unverifiable | approved_region_unverifiable; each mismatch has its own reason.
    # Also, when the claim manifest is
    # built (authority rule, derived; no run): content {reason: smoke_patch_in_claim_region,
    # patch_id, file, lines, detail, claim_ids}; links: the claim manifest
    "resume_support",  # the entrypoint's resume mechanism (rule, derived; resume_scan.py):
    # supports_resume, flag + form (store_true | path), checkpoint pattern + kind last | best;
    # links: run_plan + the '#parsed' argparse evidence
    "run_resumed",  # an interrupted run continued from its checkpoint (execution, observed):
    # {run_id, segment, from_checkpoint, checkpoint_kind, epoch, override{source repo, reason
    # resume}}; links: resume_support + the earlier segments' run_results
    "run_restarted",  # an interrupted run NOT resumed: fresh run (rule, derived): {run_id,
    # reason no_resume_flag | no_checkpoint_found | eval_integrity_fail, detail}
    "run_interrupted",  # Ctrl-C / SIGTERM during a full run (execution, observed): {run_id,
    # signal, last_epoch_seen, workdir_kept}
    "run_stalled",  # the stall watchdog stopped a full run: no output + GPU idle (execution,
    # observed): {run_id, segment, last_epoch_seen, idle_minutes, gpu_checked, gpu_max_util,
    # last_output_at}; links: its aborted run_result (interruption stalled) + plan/preflight
    "run_lost",  # a full-run segment the CLI died with, found on the next invocation
    # (execution, observed): {run_id, segment, last_output_at, last_output_source heartbeat |
    # log_mtime | none, last_epoch_seen, duration_s, container}; links: earlier segments + plan
    "gpu_reserved",  # GPU hours reserved for a full run before it starts (rule, derived;
    # domain/gpu_budget.py): {claim_id, run_digest, reserved_h, prior_h, resumed, caps, at};
    # links: run_plan + preflight
    "gpu_released",  # a reservation handed back when its run ended (rule, derived):
    # {reservation_id, claim_id, reserved_h, used_h, released_h, over_h, reason run_ended |
    # crashed | interrupted | stale, run_result_ids}; links: the reservation + run_results
    "budget_refused",  # a full run the GPU caps cannot fit, open reservations included (rule,
    # derived): {claim_id, run_digest, estimate_h, prior_h, cap run | paper, reason, caps,
    # open_reservations, at}; the claim stays open: not_planned: budget_exhausted
    "claim_crashed",  # an unexpected exception in one claim worker (rule, derived): {claim_id,
    # phase plan | run, exception_type, message, traceback_tail}; the other claims go on and
    # the claim stays open: not_planned | run_failed: internal_error
    "lessons_used",  # the lessons a run plan was given (orchestrator; rule, derived): content
    # {claim_id, trial (the claim's run_results so far + 1), lesson_ids (the claim's own
    # plan-changing applied lessons, store order; [] on trial 1), run_plan_evidence_id}; links:
    # the run_plan + the lessons. domain/lesson_effect.py links lessons to their next attempt
    "hints_used",  # the cross-claim / cross-paper lesson hints one reflection got (reflect;
    # rule, derived; domain/lesson_memory.py): content {claim_id, trial, signature,
    # hints: [{lesson_id, store, paper, claim_id, trial, step, signature, text, score, bm25,
    # boost}]}; frozen per (claim, trial). A hint is never evidence for the claim: never
    # citable support, never satisfies the metric-protocol quote check
    "architecture_check",  # the semantic architecture check of a run plan (rule, derived;
    # domain/architecture.py): {claim_id, status accepted | rejected | not_in_repo | unknown,
    # reason, flag, value, claim_model, factory {value, name, path, line, construction, depth,
    # depth_source, via, text}, suggestion, depth_unknown}; links: the paper_claim. Also the
    # stable record Unknown(architecture | architecture_depth) is opened on: {unknown, reason}
    "workdir_cleaned",  # the kept working copy of an abandoned (restarted, not resumed) run,
    # deleted once the claim's replacement run was scored (rule, derived): {claim_id, run_id,
    # bytes, path, replacement_run_id, run_restarted_id}; links: run_restarted + replacement
    "answer_retracted",  # a human retracted a human_input answer (human, observed):
    # {retracts, unknown_id, name, value, note}; fold_unknowns ignores the resolution it backed
    # (the Unknown reopens). Links: the retracted human_input
    "paper_contradiction",  # D60: a prose number contradicting a claim's (table) value
    # (paper, observed): {claim_id, quote, value, claim_value, claim_location}; links: the
    # paper_claim. Evidence only: never the claim value, status or fidelity
    "triage",  # D59: a code triage finding (rule, derived): per reason {reason, claim_ids
    # ([] = the whole paper), field (the spec field / evidence it was read from), text}, or the
    # paper outcome (locator "paper_outcome"): {outcome, reasons}; links: what it was read from
    "compute_estimate",  # the memory arithmetic of a claim before execute (rule, derived):
    # {claim_id, params, bytes_per_param, regime, factor, trainable_params, need_bytes,
    # gpu_memory_bytes, verdict in_reach | out_of_reach | unknown, arithmetic}
    "hf_asset",  # a Hugging Face model / dataset in the host HF cache at a pinned commit sha
    # (execution, observed; providers/hf.py, our code): {kind, repo_id, config, revision,
    # requested_revision, files [{path, size}], citations, asset_source}. Never a token
    "no_entrypoint",  # subtask B found 0 entrypoint candidates by code and made no LLM call
    # (rule, derived; links: the inventory): {candidates: 0, python_files, notebooks, reason}.
    # The claims stay open: not_planned: no_entrypoint
    "triage_lift",  # the triage node's check of a human's lift of a repo_mismatch (rule,
    # derived): {claim_id, finding_id, answer_id, path, line, commit, valid, reason}; links:
    # the finding + the human_input. A valid lift makes the finding stop counting
    "pin_conflict",  # subtask A stated a version for a package a requirement file lists with
    # another one (rule, derived; domain/pins.py): {package, file_spec, file_path, line_no,
    # llm_version, used}; links: the file's '#parsed' evidence + subtask A. The file wins
    "env_deviation",  # a package version changed from the repo's pin after an observed failure
    # (rule, derived; graph/nodes/data.py): {package, pinned, used, reason, error_evidence_id,
    # tried}; links: the failure evidence. Runs in that image are inferred (env_version_deviation)
    "dataset_offline_probe",  # our offline load of a prepared HF dataset in a clean prepare
    # image (execution, observed): {repo_id, config, revision, datasets_version, image, ok,
    # error}. Never repo code
    "env_resolution",  # the packages an image resolved to with a date cutoff (execution,
    # observed): {image, cutoff, resolver_pip, pip, packages {name: version}}; links: env_plan
    "pypi_release",  # the PyPI upload date of an exact pin (execution, observed; our host
    # code, providers/pypi.py): {package, version, upload_time, url}; the freeze date of
    # date-matched resolution is the newest of them, capped at the commit date
    "output_selector",  # D65: code's check of an LLM-proposed output selector against a real
    # run's outputs (rule, derived): {claim_id, notebook, selector, conversion, ok, value,
    # reason, ambiguous, candidates, run_evidence_id, run_id}; links: claim_mapping, the run's
    # smoke/run evidence, paper_claim. By terms only (never by closeness to the paper value).
    # ok false -> Unknown output_selector_<claim_id> (ambiguous: more than one selector of the
    # run matches the claim's terms -> ambiguous_selector_<claim_id>), the claim is not planned
    "smoke_reused_as_run",  # D65: an eval-only notebook whose smoke executed the whole notebook
    # successfully: that execution is the claims' run (execution, observed): {notebook,
    # smoke_evidence_id, run_id, run_digest, claim_ids, cells_executed}; links: the smoke
    "notebook_run",  # a whole notebook run once BEFORE plan (papermill, no time box, network
    # none; approval gate + GPU reservation) because no stored run had outputs matching a claim
    # by terms (execution, observed): the smoke_result fields + {full_run: true, subject
    # 'notebook:<path>', config_digest, run_id, gpu_hours, claims_without_selector}; links: the
    # approval request (if any) and the gpu reservation
    "selector_observed",  # a validated output selector: our run produced exactly this output
    # (execution, observed): {claim_id, notebook, selector, run_evidence_id, run_id,
    # output_selector_evidence_id}; links: the output_selector check, the run. Resolves the
    # claim's output_selector_<id> / ambiguous_selector_<id> Unknown (value = the selector)
    "selector_conflict_lift",  # D72: code's check of a human answer to selector_conflict_<id>
    # (rule, derived): {claim_id, answer_id, notebook, line, cell, valid, reason}; links: the
    # human_input. Valid iff the notebook is an entrypoint and the code-view line is in a cell
    "device_accounting",  # D73: the device a run actually used (execution, observed; GPU
    # utilisation sampled during the run): {run_id, run_evidence_id, device gpu | cpu,
    # gpu_hours, cpu_hours, samples, max_util, reservation_released_early}
    "device_correction",  # D73: a later correction of a stored run's device accounting (rule,
    # derived; never rewrites the run): {run_id, run_evidence_id, device, gpu_hours,
    # cpu_hours, was_gpu_hours, reason}; links: the run evidence
    "notebook_run_reused_as_run",  # execute reads the claims' selectors from that pre-plan run
    # instead of running the notebook again (execution, observed): {notebook,
    # notebook_run_evidence_id, run_id, run_digest, claim_ids}; links: the notebook_run
    "command",  # a command made by code, not read from the repo (rule, derived): locator
    # '<path>#commands', content {parser: commands, result: [{path, line, source}]}; for a
    # notebook entrypoint the papermill command from its path + parameters cell. Never an LLM
    "store_repaired",  # `repair-store` moved a torn (newline-less) final line of a store file
    # aside, or a complete last line that is not JSON (rule, derived): {file, torn_path,
    # reason torn | corrupt_json, torn_bytes, torn_sha256, offset, at}
]
Confidence = Literal["observed", "derived", "inferred"]
# "rule": a deterministic code decision (env plan, known fix). Like "llm", it never resolves
# an Unknown: a rule picks a value to proceed with, it does not observe the paper or repo.
Authority = Literal["paper", "repo", "execution", "llm", "human", "rule"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, compact, UTF-8 kept, NaN/inf rejected."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def compute_evidence_id(kind: str, source: str, locator: str, content: dict[str, Any]) -> str:
    """sha256 hex over the identifying fields only (confidence/authority/links excluded)."""
    payload = {"kind": kind, "source": source, "locator": locator, "content": content}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


class Evidence(_Frozen):
    evidence_id: str
    kind: EvidenceKind
    source: str  # e.g. paper id, repo@commit, run_id
    locator: str  # e.g. "Table 2", "train.py:L42"
    content: dict[str, Any]  # JSON-compatible
    confidence: Confidence
    authority: Authority
    links: tuple[str, ...] = ()  # evidence_ids

    @model_validator(mode="after")
    def _check_id(self) -> Self:
        try:
            expected = compute_evidence_id(self.kind, self.source, self.locator, self.content)
        except (TypeError, ValueError) as e:
            raise ValueError(f"content is not canonical-JSON compatible: {e}") from e
        if self.evidence_id != expected:
            raise ValueError(
                f"evidence_id mismatch: got {self.evidence_id!r}, expected {expected!r}"
            )
        return self

    @model_validator(mode="after")
    def _check_llm_proposal(self) -> Self:
        if self.kind == "llm_proposal" and (
            self.authority != "llm" or self.confidence != "inferred"
        ):
            raise ValueError(
                "llm_proposal evidence requires authority='llm' and confidence='inferred', "
                f"got authority={self.authority!r}, confidence={self.confidence!r}"
            )
        return self

    @model_validator(mode="after")
    def _check_tolerance(self) -> Self:
        if self.kind == "tolerance" and (
            self.authority != "rule" or self.confidence != "derived" or not self.links
        ):
            raise ValueError(
                "tolerance evidence requires authority='rule', confidence='derived' and a link "
                f"to the paper_claim, got authority={self.authority!r}, "
                f"confidence={self.confidence!r}, links={list(self.links)}"
            )
        return self

    @model_validator(mode="after")
    def _check_plan_kinds(self) -> Self:
        required = {"claim_mapping": "llm", "run_plan": "rule", "lesson": "llm",
                    "baseline_mapping": "rule"}.get(self.kind)  # fmt: skip
        if required is not None and (
            self.authority != required or self.confidence != "derived" or not self.links
        ):
            raise ValueError(
                f"{self.kind} evidence requires authority={required!r}, confidence='derived' "
                f"and links, got authority={self.authority!r}, confidence={self.confidence!r}, "
                f"links={list(self.links)}"
            )
        return self

    @model_validator(mode="after")
    def _check_triage_kinds(self) -> Self:
        if self.kind in (
            "triage",
            "compute_estimate",
            "triage_lift",
            "no_entrypoint",
            "pin_conflict",
            "env_deviation",
            "command",
            "output_selector",
            "selector_conflict_lift",
            "device_correction",
        ) and (self.authority != "rule" or self.confidence != "derived"):
            raise ValueError(f"{self.kind} evidence requires authority='rule', "
                             f"confidence='derived', got authority={self.authority!r}, "
                             f"confidence={self.confidence!r}")  # fmt: skip
        if self.kind in (
            "dataset_offline_probe",
            "env_resolution",
            "smoke_reused_as_run",
            "pypi_release",
            "notebook_run",
            "notebook_run_reused_as_run",
            "selector_observed",
            "device_accounting",
        ) and (self.authority != "execution" or self.confidence != "observed"):
            raise ValueError(
                f"{self.kind} evidence requires authority='execution', confidence='observed'"
            )
        if self.kind == "paper_contradiction" and (
            self.authority != "paper" or self.confidence != "observed" or not self.links
        ):
            raise ValueError(
                "paper_contradiction evidence requires authority='paper', "
                "confidence='observed' and a link to the paper_claim"
            )
        return self

    @model_validator(mode="after")
    def _check_lesson_applied(self) -> Self:
        if self.kind == "lesson_applied" and (
            self.authority != "rule"
            or self.confidence != "derived"
            or not self.links
            or self.links[0] != self.content.get("lesson_id")
        ):
            raise ValueError(
                "lesson_applied evidence requires authority='rule', confidence='derived' and "
                f"links starting with the lesson_id, got authority={self.authority!r}, "
                f"confidence={self.confidence!r}, links={list(self.links)}"
            )
        return self

    @model_validator(mode="after")
    def _check_run_curve(self) -> Self:
        if self.kind == "run_curve" and (
            self.authority != "rule"
            or self.confidence != "derived"
            or self.links != (self.content.get("run_evidence_id"),)
        ):
            raise ValueError(
                "run_curve evidence requires authority='rule', confidence='derived' and links "
                f"== (run_evidence_id,), got authority={self.authority!r}, "
                f"confidence={self.confidence!r}, links={list(self.links)}"
            )
        return self

    @model_validator(mode="after")
    def _check_preflight(self) -> Self:
        if self.kind == "preflight" and (
            self.authority != "execution" or self.confidence != "observed"
        ):
            raise ValueError(
                "preflight evidence requires authority='execution' and confidence='observed', "
                f"got authority={self.authority!r}, confidence={self.confidence!r}"
            )
        return self

    @model_validator(mode="after")
    def _check_approval(self) -> Self:
        if self.kind == "approval_request" and (
            self.authority != "rule" or self.confidence != "derived" or not self.links
        ):
            raise ValueError(
                "approval_request evidence requires authority='rule', confidence='derived' and "
                f"a link to the triggering evidence, got authority={self.authority!r}, "
                f"confidence={self.confidence!r}, links={list(self.links)}"
            )
        if self.kind == "approval_decision":
            # only a human approves: never llm / rule / execution authority
            if self.authority != "human" or self.confidence != "observed":
                raise ValueError(
                    "approval_decision evidence requires authority='human' and "
                    f"confidence='observed', got authority={self.authority!r}, "
                    f"confidence={self.confidence!r}"
                )
            rid = self.content.get("request_id")
            if self.content.get("decision") not in ("approved", "rejected") or self.links != (rid,):
                raise ValueError(
                    "approval_decision needs decision approved|rejected and links == "
                    f"(request_id,), got {self.content.get('decision')!r}, {list(self.links)}"
                )
        return self

    @model_validator(mode="after")
    def _check_fallback(self) -> Self:
        if self.kind == "fallback" and (
            self.authority != "rule"
            or self.confidence != "derived"
            or set(self.content) - {SYSTEM_KEY} != {"router_or_node", "reason", "detail"}
        ):
            raise ValueError(
                "fallback evidence requires authority='rule', confidence='derived' and content "
                f"{{router_or_node, reason, detail}}, got authority={self.authority!r}, "
                f"confidence={self.confidence!r}, keys={sorted(self.content)}"
            )
        return self


# --- system tag (reproduce --baseline rules) ---------------------------------------------------
# While a tag is set, make_evidence adds content["system"] = tag to every record it builds
# (before hashing: ids and links stay consistent). Readers that validate a whole content dict
# against a model drop the key first (without_system). Process-wide: the CLI sets it for the
# whole invocation on a baseline store; tests use the system_tag context manager.
SYSTEM_KEY = "system"
BASELINE_SYSTEM = "baseline_rules"
_system_tag: str | None = None


def current_system_tag() -> str | None:
    return _system_tag


def set_system_tag(tag: str | None) -> None:
    global _system_tag
    _system_tag = tag


@contextmanager
def system_tag(tag: str | None) -> Iterator[None]:
    prev = _system_tag
    set_system_tag(tag)
    try:
        yield
    finally:
        set_system_tag(prev)


def without_system(content: Mapping[str, Any]) -> dict[str, Any]:
    """content without the system tag (for whole-content model validation)."""
    return {k: v for k, v in content.items() if k != SYSTEM_KEY}


def make_evidence(
    *,
    kind: EvidenceKind,
    source: str,
    locator: str,
    content: dict[str, Any],
    confidence: Confidence,
    authority: Authority,
    links: Iterable[str] = (),
) -> Evidence:
    """Build Evidence with a computed id. Content is stored as a detached, normalized copy."""
    if _system_tag is not None and SYSTEM_KEY not in content:
        content = {**content, SYSTEM_KEY: _system_tag}
    try:
        normalized = json.loads(canonical_json(content))
    except (TypeError, ValueError) as e:
        raise ValueError(f"content is not canonical-JSON compatible: {e}") from e
    return Evidence.model_validate(
        {
            "evidence_id": compute_evidence_id(kind, source, locator, normalized),
            "kind": kind,
            "source": source,
            "locator": locator,
            "content": normalized,
            "confidence": confidence,
            "authority": authority,
            "links": tuple(links),
        }
    )


def to_jsonl_line(model: BaseModel) -> str:
    """One canonical JSON line (no trailing newline)."""
    return canonical_json(model.model_dump(mode="json"))


def evidence_from_jsonl_line(line: str) -> Evidence:
    """Parse one JSONL line; the hash is re-verified (tampered ids are rejected)."""
    return Evidence.model_validate_json(line.strip())


def dedupe(records: Iterable[Evidence]) -> tuple[Evidence, ...]:
    """Keep the first occurrence of each evidence_id, preserving order."""
    seen: set[str] = set()
    out: list[Evidence] = []
    for r in records:
        if r.evidence_id not in seen:
            seen.add(r.evidence_id)
            out.append(r)
    return tuple(out)
