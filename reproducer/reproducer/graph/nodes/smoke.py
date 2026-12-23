"""Smoke test: the first execution of repo code, sandboxed. Deterministic, no LLM.

Three stages, each a separate locked-down container (docker_runner.run_container: network
none, read-only root, host uid, caps dropped), stopping at the first failure:
  1. probe   - our GPU probe (cuInit + matmul) in an EMPTY workdir: no repo code.
               Fail -> signal "infra".
  2. imports - import the third-party modules from the import scan and the local modules the
               entrypoint imports (never the entrypoint itself), /work on sys.path, in a fresh
               copy of the clone. Fail -> signal "import_error" with the parsed traceback.
  3. run     - the smoke command (verified example + budget overrides) in a fresh copy of the
               clone, data mounted read-only, GPU on, with a timeout. The log is analysed for
               progress and the last traceback; domain.smoke_plan.decide_signal decides.
Workdirs are removed afterwards (logs kept).

smoke_loop wraps run_smoke for --auto-fix as a loop over the same steps the setup graph runs
as nodes (smoke_step -> routing.decide_smoke -> apply_fix | critic_step): classify
(rules/classify.py, code only) -> known: apply the zero-token fix (rules/known_fixes.py) and
re-smoke; infra: stop; critic: with a critic (graph/nodes/critic.py) one validated patch per
attempt, pushed on the patch stack and re-smoked (max_critic LLM attempts, separate from
max_fixes). Every failed attempt gets a traceback signature (rules/signature.py; stored in
the smoke_result and in the graph state's smoke_signatures). If the failure after a critic
patch has the signature of the failure that patch was meant to fix, the patch is reverted
(Iteration.reverted -> critic_revert evidence) and the critic is asked once more with the
failed diff ("did not change the error": a failed patch is new evidence). When the next
patch leaves that signature too (two consecutive ineffective patches), the loop ends:
repeated_failure (loop_detected evidence with both signatures and the patch id). The cap
still applies. Known-fix reruns (incl. a rule patch) are excluded: the known-fix loop guard
handles them. A critic input equal to the last one = no new evidence -> stop. Without a
critic: stop. unfixable,
a repeated fix (loop guard), max_fixes / max_critic reached, an invalid or skipped critic:
stop with capped=True. A patch rejected because it needs a human while no approver can
answer (CriticOutcome.needs_human) stops at once: needs_human_unattended, no further critic
call. A known rule_patch fix (async_kwarg) is made and checked by critic.rule_patch and goes
on the patch stack without counting as a critic attempt (rule_step). Patches are applied to
each per-run copy in order (prepare_workdir), never to the clone. A capped iteration keeps
its stop reason (smoke_result stop_reason; the ledger shows it for claims never planned).

Critic attempt counter: per invocation (graph thread). A new invocation starts at 0 (the
earlier attempts stay in the store for audit and are logged); a resumed thread keeps its
count.

The second half (prepare_smoke, make_build, record_iteration, smoke_node) reads the stored
facts for a smoke run and persists each iteration; the CLI `smoke` command and the setup
graph share it.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from reproducer.domain.data_plan import DataMountPlan
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.import_scan import local_import_modules
from reproducer.domain.ledger import make_smoke_evidence
from reproducer.domain.metric_resolve import feeding_line_texts
from reproducer.domain.notebook import (
    METRIC_FILE_SUFFIXES,
    cell_error,
    cell_of_line,
    cells_ended,
    changed_cells,
    fresh_files,
    load_notebook,
    metric_text,
    sha256_bytes,
    shim_notebook,
    write_mounts,
)
from reproducer.domain.patching import diff_sha256, error_signature
from reproducer.domain.smoke_plan import (
    NB_INPUT_DIR,
    PASSING_SIGNALS,
    TIME_BOX_S,
    BudgetArg,
    Override,
    Signal,
    SmokePlan,
    Timing,
    decide_signal,
    estimate_timing,
    metric_prefixes,
    plan_notebook_smoke,
    plan_smoke,
    progress_seen,
)
from reproducer.domain.traceback_parse import ParsedTraceback, parse_last_traceback
from reproducer.domain.unknowns import UnknownOpened, unknown_id_for
from reproducer.graph.nodes.critic import (
    MAX_CRITIC_ATTEMPTS,
    AppliedPatch,
    CriticOutcome,
    CriticState,
    critic_patch_evidence,
    critic_revert_evidence,
    critic_trace_evidence,
    fold_critic_state,
    resume_approved,
    revert_request,
)
from reproducer.graph.nodes.data import dataset_roots, latest_repo_evidence, stored_mount_plan
from reproducer.graph.nodes.env import PlanEnvFn, build_env_image, prepare_env
from reproducer.graph.nodes.frozen import approved_eval_diffs, ensure_manifest
from reproducer.graph.nodes.subtasks import candidate_entrypoints
from reproducer.graph.routing import (
    MAX_KNOWN_FIXES,
    LastSmoke,
    SmokeDecision,
    StopReason,
    decide_smoke,
    is_baseline,
)
from reproducer.providers.datasets import data_cache_dir
from reproducer.providers.docker_runner import (
    BuildResult,
    DataMounts,
    RunResult,
    new_run_dir,
    prepare_workdir,
    run_container,
)
from reproducer.providers.git import list_files, read_text
from reproducer.providers.store import RunStore, make_ref
from reproducer.rules.classify import Classification, ClassifyContext, classify
from reproducer.rules.frozen import FrozenManifest
from reproducer.rules.known_fixes import (
    RECORD_ONLY_FIXES,
    FixAction,
    FixState,
    apply_fix,
    colab_path_mount_evidence,
    colab_shim_evidence,
    count_attempts,
    fix_for,
    fold_fix_state,
    known_fix_evidence,
    smoke_input_digest,
)
from reproducer.rules.signature import traceback_signature

__all__ = ["StopReason"]  # re-exported: defined in graph/routing.py

DEFAULT_TIMEOUT_S = 20 * 60.0
IMPORT_TIMEOUT_S = 300.0
PROBE_TIMEOUT_S = 300.0
PROBE_OK = "REPRODUCER_PROBE_OK"
GPU_PROBE_CODE = (
    "import torch; torch.cuda.init(); x = torch.ones(256, 256, device='cuda'); "
    f"print({PROBE_OK!r}, torch.__version__, torch.cuda.get_device_name(0), "
    "float((x @ x).sum()))"
)
GPU_PROBE_CMD: tuple[str, ...] = ("python", "-c", GPU_PROBE_CODE)
IMPORTS_MARKER = "REPRODUCER_IMPORTS "
IMPORT_SCRIPT = f"""\
import importlib, json, sys, traceback
sys.path.insert(0, '/work')
mods = json.loads(sys.argv[1])
failed = []
for m in mods:
    try:
        importlib.import_module(m)
    except BaseException:
        traceback.print_exc()
        failed.append(m)
sys.stdout.flush()
print({IMPORTS_MARKER!r} + json.dumps({{'n': len(mods), 'failed': failed}}))
sys.exit(1 if failed else 0)
"""

Runner = Callable[..., RunResult]


@dataclass(frozen=True)
class SmokeInputs:
    image: str
    clone_dir: Path
    example: str  # the verified example command line
    arguments: tuple[BudgetArg, ...]  # argparse spec of the entrypoint
    third_party: tuple[str, ...]  # top-level modules from the import scan
    local_modules: tuple[str, ...]  # local modules the entrypoint imports (not itself)
    run_root: Path  # per-run dirs are created under it
    data_mounts: DataMounts = field(default_factory=dict)  # host -> container (ro), or pairs
    metric_prefixes: tuple[str, ...] = ()
    prep_dirs: tuple[str, ...] = ()  # known fix: dirs created in each per-run copy
    fix_overrides: tuple[Override, ...] = ()  # known fix: command overrides (after budget)
    patches: tuple[str, ...] = ()  # critic patch stack: unified diffs applied in order
    frozen: frozenset[str] = frozenset()  # frozen eval files: a patch to one is never applied
    approved_eval: frozenset[str] = frozenset()  # ... unless a human approved it (patch_approved)
    gpu: bool = True
    timeout_s: float = DEFAULT_TIMEOUT_S
    probe_cmd: tuple[str, ...] = GPU_PROBE_CMD
    mem: str = "12g"
    tty: bool = False  # known fix no_tty: containers get a pseudo-TTY
    notebook: NotebookExec | None = None  # the entrypoint is a notebook (papermill)
    full_run: bool = False  # D65: the whole run, no time box (a shared notebook run)
    # D73: called once (from the runner) when the GPU stayed idle; releases the reservation
    on_gpu_idle: Callable[[Mapping[str, Any]], None] | None = field(default=None, compare=False)


@dataclass(frozen=True)
class NotebookExec:
    """A notebook entrypoint's run inputs (domain/notebook.py): its repo path, the cells of
    the frozen eval slice (never shimmed) and the sha256 of every metric-like file the repo
    ships (never read as our metrics)."""

    path: str
    frozen_cells: frozenset[int] = frozenset()
    shipped: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SmokeResult:
    passed: bool
    signal: Signal
    stage: str  # probe | imports | run
    plan: SmokePlan
    duration_s: float  # of the repo run (0 if it never ran)
    timing: Timing
    progress_seen: bool
    traceback: ParsedTraceback | None
    exit_code: int | None
    timed_out: bool
    oom_killed: bool
    log_path: Path
    run_dir: Path
    stage_logs: dict[str, Path]
    patches_applied: tuple[str, ...] = ()  # patch ids (sha256 of each diff), in order
    time_box_s: float | None = None  # the run's limit when plan.mode == "time_boxed"
    # a notebook run: {path, colab_applied [{cell, line, text, pattern}], colab_skipped,
    # unknown_params, executed, metric_files, metric_text_ref, notebook_sha256}
    notebook: Mapping[str, Any] | None = None
    gpu_usage: Mapping[str, Any] | None = None  # D73: the run stage's RunResult.gpu_usage

    def details(
        self, *, attempt: int, log_ref: str, image: str, input_digest: str | None = None
    ) -> dict[str, Any]:
        """Additive smoke_result evidence fields (JSON-compatible)."""
        return {
            "input_digest": input_digest,
            "signal": self.signal,
            "stage": self.stage,
            "command": self.plan.command,
            "overrides": [o.model_dump(mode="json") for o in self.plan.overrides],
            "budget": {"mode": self.plan.mode, "time_box_s": self.time_box_s},
            "duration_s": round(self.duration_s, 1),
            "sec_per_epoch": self.timing.sec_per_epoch,
            "timing": {
                "method": self.timing.method,
                "confidence": self.timing.confidence,
                "detail": self.timing.detail,
            },
            "progress_seen": self.progress_seen,
            "traceback": None if self.traceback is None else self.traceback.model_dump(mode="json"),
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "log_ref": log_ref,
            "attempt": attempt,
            "image": image,
            "patches_applied": list(self.patches_applied),
            **({"notebook": dict(self.notebook)} if self.notebook is not None else {}),
        }


def _read(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def run_smoke(inp: SmokeInputs, *, runner: Runner = run_container) -> SmokeResult:
    missing: tuple[str, ...] = ()
    if inp.notebook is not None:
        plan, missing = plan_notebook_smoke(inp.notebook.path, inp.arguments, inp.fix_overrides,
                                            budget=not inp.full_run)  # fmt: skip
    else:
        plan = plan_smoke(inp.example, inp.arguments, inp.fix_overrides)  # ValueError: nothing ran
    run_dir = new_run_dir(inp.run_root, "smoke")
    out_dir = run_dir / "out"
    logs: dict[str, Path] = {}
    no_timing = Timing(sec_per_epoch=None, method="none", confidence="none")
    patch_ids = tuple(diff_sha256(d) for d in inp.patches)

    nb_info: dict[str, Any] | None = None
    collected: list[tuple[str, str]] = []

    def container(stage: str, cmd: Sequence[str], workdir: Path, timeout: float,
                  before_cleanup: Callable[[Path], None] | None = None, **kw: Any):  # type: ignore[no-untyped-def]  # fmt: skip
        logs[stage] = run_dir / f"{stage}.log"
        try:
            return runner(
                inp.image,
                list(cmd),
                workdir=workdir,
                out_dir=out_dir,
                gpu=inp.gpu,
                timeout_s=timeout,
                mem=inp.mem,
                log_path=logs[stage],
                name=f"reproducer-{run_dir.name}-{stage}",
                **({"tty": True} if inp.tty else {}),
                **kw,
            )
        finally:
            if before_cleanup is not None:
                before_cleanup(workdir)
            shutil.rmtree(workdir, ignore_errors=True)

    def early(
        stage: str, signal: Signal, res: RunResult, tb: ParsedTraceback | None
    ) -> SmokeResult:
        return SmokeResult(
            passed=False, signal=signal, stage=stage, plan=plan, duration_s=0.0,
            timing=no_timing, progress_seen=False, traceback=tb, exit_code=res.exit_code,
            timed_out=res.timed_out, oom_killed=res.oom_killed, log_path=logs[stage],
            run_dir=run_dir, stage_logs=dict(logs), patches_applied=patch_ids, notebook=nb_info,
        )  # fmt: skip

    # 1. infra probe: empty workdir, our code only
    probe_work = run_dir / "probe-work"
    probe_work.mkdir()
    res = container("probe", inp.probe_cmd, probe_work, min(PROBE_TIMEOUT_S, inp.timeout_s))
    if res.exit_code != 0 or PROBE_OK not in _read(logs["probe"]):
        tb = parse_last_traceback(_read(logs["probe"]), None if res.timed_out else res.exit_code)
        return early("probe", "infra", res, tb)

    # 2. imports: third-party + local modules, never the entrypoint
    modules = list(dict.fromkeys((*inp.third_party, *inp.local_modules)))
    work = prepare_workdir(
        inp.clone_dir,
        inp.patches,
        run_dir / "imports-work",
        inp.prep_dirs,
        inp.frozen,
        inp.approved_eval,
    )
    res = container(
        "imports",
        ["python", "-c", IMPORT_SCRIPT, json.dumps(modules)],
        work,
        min(IMPORT_TIMEOUT_S, inp.timeout_s),
        data_mounts=inp.data_mounts,
    )
    if res.exit_code != 0 or res.timed_out:
        text = _read(logs["imports"])
        tb = parse_last_traceback(text, None if res.timed_out else res.exit_code)
        return early("imports", "import_error", res, tb)

    # 3. the repo run (no epoch / step budget argument: time-boxed)
    time_box = (min(TIME_BOX_S, inp.timeout_s)
                if plan.mode == "time_boxed" and not inp.full_run else None)  # fmt: skip
    work = prepare_workdir(inp.clone_dir, inp.patches, run_dir / "run-work", inp.prep_dirs,
                           inp.frozen, inp.approved_eval)  # fmt: skip
    collect = None
    if inp.notebook is not None:
        nb_info = write_notebook_copy(inp.notebook, work)
        nb_info["unknown_params"] = list(missing)
        started_wall = time.time() - 1.0  # mtime resolution margin

        def collect(w: Path) -> None:
            collected.extend(fresh_files(w, started_wall, inp.notebook.shipped))  # type: ignore[union-attr]

    # known fix colab_path_mount: a fresh writable dir of the run copy at each path the
    # notebook writes to outside /work (its files then count as fresh run outputs)
    rw = [(str(work / m["host"]), m["target"]) for m in (nb_info or {}).get("path_mounts", ())]
    start = time.monotonic()
    res = container(
        "run", plan.argv, work, time_box if time_box is not None else inp.timeout_s,
        before_cleanup=collect, data_mounts=inp.data_mounts, **({"rw_mounts": rw} if rw else {}),
        **({"on_gpu_idle": inp.on_gpu_idle} if inp.on_gpu_idle is not None else {}),
    )  # fmt: skip
    duration = res.duration_s or (time.monotonic() - start)
    text = _read(logs["run"])
    executed = None
    if nb_info is not None:  # metrics: the executed notebook's outputs + fresh files only
        executed = load_notebook(_read(out_dir / "executed.ipynb"))
        nb_text = metric_text(executed, collected)
        (run_dir / "notebook_metrics.txt").write_text(nb_text)
        nb_info.update(executed=executed is not None,
                       metric_files=[rel for rel, _ in collected])  # fmt: skip
        text = f"{text}\n{nb_text}"
    tb = parse_last_traceback(text, None if res.timed_out else res.exit_code)
    err = cell_error(executed) if nb_info is not None and res.exit_code else None
    if err is not None and tb is not None:  # the failing cell's own exception, not papermill's
        nb_info["cell_error"] = {**err, "evalue": err["evalue"][:2000]}  # type: ignore[index]
        tb = tb.model_copy(update={
            "exc_type": err["ename"] or tb.exc_type,
            "message": " ".join(err["evalue"].split())[:1000],
            "raw": f"{tb.raw}\n[cell {err['cell']}] {err['ename']}: {err['evalue']}"[-4096:],
        })  # fmt: skip
    progress = progress_seen(text, inp.metric_prefixes)
    if nb_info is not None:  # a notebook progresses cell by cell (papermill's markers)
        nb_info["cells_ended"] = cells_ended(text)
        progress = progress or nb_info["cells_ended"] > 0
    signal = decide_signal(
        exit_code=res.exit_code,
        timed_out=res.timed_out,
        oom_killed=res.oom_killed,
        progress=progress,
        traceback=tb,
    )
    timing = estimate_timing(
        text, mode=plan.mode, exit_code=res.exit_code, duration_s=duration,
        timed_out=res.timed_out,
    )  # fmt: skip
    return SmokeResult(
        passed=signal in PASSING_SIGNALS,
        signal=signal,
        stage="run",
        plan=plan,
        duration_s=duration,
        timing=timing if progress or res.exit_code == 0 else no_timing,
        progress_seen=progress,
        traceback=None if signal in PASSING_SIGNALS else tb,
        exit_code=res.exit_code,
        timed_out=res.timed_out,
        oom_killed=res.oom_killed,
        log_path=logs["run"],
        run_dir=run_dir,
        gpu_usage=getattr(res, "gpu_usage", None),
        stage_logs=dict(logs),
        patches_applied=patch_ids,
        time_box_s=time_box,
        notebook=nb_info,
    )


def write_notebook_copy(nb: NotebookExec, work: Path) -> dict[str, Any]:
    """Write the run copy of a notebook entrypoint (Colab lines shimmed, nothing else) under
    <work>/.reproducer/ and return what was done. The clone and the notebook in the per-run
    copy are left as they are; any other changed cell is an error."""
    src = work / nb.path
    raw = src.read_bytes()
    parsed = load_notebook(raw.decode("utf-8", errors="replace"))
    if parsed is None:
        raise ValueError(f"{nb.path} is not a notebook")
    copy, applied, skipped = shim_notebook(parsed, nb.frozen_cells)
    if set(changed_cells(parsed, copy)) - {c.cell for c in applied}:
        raise ValueError("notebook copy changed a cell outside the Colab shim")
    dest = work / NB_INPUT_DIR / nb.path.rsplit("/", 1)[-1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(copy))
    mounts = write_mounts(copy)  # read from the run copy: shimmed lines never run
    return {
        "path": nb.path, "notebook_sha256": sha256_bytes(raw),
        "colab_applied": [c.model_dump(mode="json") for c in applied],
        "colab_skipped": [c.model_dump(mode="json") for c in skipped],
        **({"path_mounts": [{"target": m.target, "host": m.host_rel, "paths": list(m.paths)}
                            for m in mounts]} if mounts else {}),
    }  # fmt: skip


# --- auto-fix loop ---------------------------------------------------------------------------

# (traceback, command, patch stack, last critic signature, reverted patches for this signature
#  when a revert just happened else ()) -> outcome
CriticFn = Callable[
    [ParsedTraceback, str, tuple[AppliedPatch, ...], str | None, tuple[AppliedPatch, ...]],
    CriticOutcome,
]


@dataclass(frozen=True)
class Iteration:
    result: SmokeResult
    image: str
    state: FixState  # the fix state this run was made with
    input_digest: str
    classification: Classification | None  # None when passed
    action: FixAction | None  # the fix applied after this run, if any
    capped: bool  # set only when the loop stops for good on this run
    critic: CriticOutcome | None = None  # the critic attempt made after this run, if any
    reverted: AppliedPatch | None = None  # patch dropped: this run kept its error signature
    stop_reason: str | None = None  # why the loop stopped for good (set with capped)
    signature: str | None = None  # traceback signature of this failed run (rules/signature)
    previous_signature: str | None = None  # repeated_failure: the failure the patch targeted
    # a human-approved patch this run judged ineffective: kept (a rule never reverts it), a
    # revert request is filed for a human (record_iteration)
    kept: AppliedPatch | None = None


@dataclass(frozen=True)
class LoopOutcome:
    iterations: tuple[Iteration, ...]
    state: FixState  # final fix state
    stop: StopReason
    reason: str
    critic_state: CriticState = field(default_factory=CriticState)  # final patch stack
    critic_attempts: int = 0  # critic attempts made by this invocation (the cap's counter)


def failed_content(res: SmokeResult, image: str) -> dict[str, Any]:
    """The smoke evidence content shape that classify() reads."""
    return {"passed": res.passed, **res.details(attempt=0, log_ref="", image=image)}


@dataclass(frozen=True)
class SmokeStep:
    """One smoke run, classified and routed (routing.decide_smoke). iteration.capped is set
    iff the decision stops for good; action: the known fix to apply (route known); failed:
    reverted patches for this signature, for the critic prompt (route critic)."""

    iteration: Iteration
    critic_state: CriticState
    action: FixAction | None
    failed: tuple[AppliedPatch, ...]
    decision: SmokeDecision
    last: LastSmoke


def smoke_step(
    build: Callable[[FixState], SmokeInputs],
    ctx: ClassifyContext,
    state: FixState,
    cstate: CriticState,
    *,
    runner: Runner = run_container,
    auto_fix: bool = True,
    has_critic: bool = True,
    known_fixes_used: int = 0,
    max_fixes: int = MAX_KNOWN_FIXES,
    max_critic: int = MAX_CRITIC_ATTEMPTS,
    critic_attempts: int | None = None,
    prev_signature: str | None = None,
    prev_reverted: bool = False,
    rules_only: bool = False,
) -> SmokeStep:
    """Run, classify (code), judge the pending critic patch (the failure it was meant to fix,
    prev_signature, unchanged -> revert it; the critic sees its diff, or, when the previous
    run had already reverted a patch for it, stop repeated_failure) and decide. A known fix
    that would be a no-op becomes `unfixable` (loop guard). critic_attempts: the attempt
    counter that bounds the critic (the graph state's; default cstate.attempts).
    prev_signature: the signature of the previous failed attempt (the one the pending patch
    was made after); prev_reverted: that attempt reverted an ineffective patch. rules_only:
    the baseline smoke (known fixes only; a critic-class failure stops it, no_rule_fix)."""
    inp = replace(build(state), patches=tuple(p.diff for p in cstate.stack))
    res = run_smoke(inp, runner=runner)
    digest = smoke_input_digest(
        image=inp.image, state=state, patches=inp.patches, command=res.plan.command
    )
    c: Classification | None = None
    action: FixAction | None = None
    failed: tuple[AppliedPatch, ...] = ()
    reverted: AppliedPatch | None = None
    kept: AppliedPatch | None = None
    sig = None if res.passed or res.traceback is None else traceback_signature(res.traceback)
    repeated: str | None = None
    if not res.passed:
        mounted = ctx.mounted | {m.container for m in state.mounts}
        c = classify(failed_content(res, inp.image), ctx.model_copy(update={"mounted": mounted}))
        stops_here = c.cls == "infra" or (
            c.cls == "critic" and (rules_only or not has_critic or res.traceback is None)
        )
        if auto_fix and not stops_here:
            # the patch applied right before this run, not yet judged (a patch a later run
            # already judged is never pending: fold_critic_state)
            pending = cstate.pending
            cstate = replace(cstate, pending=None)
            unchanged = (pending is not None and pending.origin != "rule" and sig is not None
                         and sig == prev_signature)  # fmt: skip
            if unchanged and pending is not None and pending.request_id is not None:
                kept = pending  # human-approved: never reverted by a rule (a human decides)
            if unchanged and kept is None and pending is not None:
                # the critic patch left its failure unchanged: drop it (the attempt stays
                # counted); known-fix reruns (rule patches) have the loop guard
                cstate, reverted = cstate.revert(pending.patch_id)
                if prev_reverted:  # the 2nd ineffective patch in a row: stop
                    repeated = sig
                else:  # a failed patch is new evidence: show its diff to the critic
                    assert res.traceback is not None
                    old = error_signature(res.traceback.model_dump(mode="json"))
                    failed = cstate.failed_for(old) or ((reverted,) if reverted else ())
            elif c.cls == "known":
                action = fix_for(c, state)
                if action is None:
                    c = c.model_copy(
                        update={"cls": "unfixable", "reason": f"{c.reason}; fix already applied"}
                    )
    last = LastSmoke(
        passed=res.passed,
        signal=res.signal,
        cls=None if c is None else c.cls,
        reason="" if c is None else c.reason,
        has_traceback=res.traceback is not None,
    )
    decision = decide_smoke(
        last,
        known_fixes_used=known_fixes_used,
        critic_attempts=cstate.attempts if critic_attempts is None else critic_attempts,
        max_fixes=max_fixes,
        max_critic=max_critic,
        auto_fix=auto_fix,
        has_critic=has_critic,
        repeated=repeated,
        rules_only=rules_only,
    )
    it = Iteration(
        res, inp.image, state, digest, c, None, capped=decision.capped, reverted=reverted,
        stop_reason=decision.stop if decision.capped else None, signature=sig,
        previous_signature=prev_signature if repeated is not None else None, kept=kept,
    )  # fmt: skip
    return SmokeStep(it, cstate, action if decision.route == "known" else None, failed, decision,
                     last)  # fmt: skip


@dataclass(frozen=True)
class CriticStep:
    iteration: Iteration  # with critic set; capped iff stop
    critic_state: CriticState
    stop: StopReason | None  # None: patched, re-smoke
    reason: str
    attempts: int = 0  # critic attempts made in this step (each one counts towards the cap)
    counted: frozenset[str] = frozenset()  # request ids counted at awaiting_approval (critic_step)


def critic_step(
    it: Iteration,
    cstate: CriticState,
    critic: CriticFn,
    failed: tuple[AppliedPatch, ...] = (),
    max_critic: int = MAX_CRITIC_ATTEMPTS,
    used: int | None = None,
    counted: frozenset[str] = frozenset(),
) -> CriticStep:
    """One critic attempt for a `critic` iteration (cap checked by decide_smoke before).
    awaiting_approval: the patch waits for a human (not pushed, not capped: stop; it counts as
    an attempt). A rejection
    (human, in code, fail-closed) is a failed attempt (pushed); the critic is asked again with
    the rejection as new evidence while the cap allows. used: the attempt counter so far (the
    graph state's; default cstate.attempts). The cap is checked on used + the attempts made
    here (CriticStep.attempts), never on stored evidence: identical, deduplicated rejection
    records still count once per attempt. counted: approval requests this counter already
    counted when they went to approval; the first stored decision read back for one of them
    (rejected / approved) is the same attempt, not a new one (it leaves `counted`; a second
    read counts again, so the loop stays bounded). CriticStep.counted: the set afterwards."""
    res, c = it.result, it.classification
    assert res.traceback is not None and c is not None
    base = cstate.attempts if used is None else used
    made = 0
    seen = set(counted)

    def stop(out: CriticOutcome, why: StopReason, reason: str) -> CriticStep:
        capped = replace(it, capped=True, critic=out, stop_reason=why)
        return CriticStep(capped, cstate, why, reason, made, frozenset(seen))

    def new_attempt(out: CriticOutcome) -> int:
        """1, or 0 for the decision of a request already counted at awaiting_approval."""
        if out.request_id is not None and out.request_id in seen:
            seen.discard(out.request_id)
            return 0
        return 1

    out = critic(res.traceback, res.plan.command, cstate.stack, cstate.last_signature, failed)
    while out.status == "rejected":
        cstate, made = cstate.push(out), made + new_attempt(out)
        if out.needs_human:  # no approver can answer: another critic call cannot help
            return stop(out, "needs_human_unattended",
                        f"{out.reason}; needs a human and no approver is configured")  # fmt: skip
        if base + made >= max_critic:
            return stop(out, "max_critic", f"{max_critic} critic attempts used; {out.reason}")
        out = critic(res.traceback, res.plan.command, cstate.stack, cstate.last_signature, failed)
    if out.status == "awaiting_approval":  # the critic made a patch: an attempt (D11 / D28)
        if out.request_id is None or out.request_id not in seen:
            made += 1
            if out.request_id is not None:
                seen.add(out.request_id)
        return CriticStep(replace(it, critic=out), cstate, "awaiting_approval", out.reason,
                          made, frozenset(seen))  # fmt: skip
    if out.status == "skipped":
        return stop(out, "no_new_evidence", out.reason)
    if out.status == "no_target":
        return stop(out, "unfixable", f"{c.reason}; {out.reason}")
    cstate, made = cstate.push(out), made + new_attempt(out)
    if out.patch is None:
        return stop(out, "critic_failed", out.reason)
    return CriticStep(replace(it, critic=out), cstate, None, out.reason, made, frozenset(seen))


RuleFn = Callable[[Iteration, CriticState, FixAction], CriticOutcome]


def rule_step(
    it: Iteration, cstate: CriticState, action: FixAction, out: CriticOutcome
) -> CriticStep:
    """The outcome of a rule_patch known fix (critic.rule_patch) for this iteration: patched
    -> on the stack (count=False: not a critic attempt), the fix recorded with the run;
    awaiting_approval -> stop (not capped); rejected / no_target -> stop, capped
    (needs_human_unattended when no approver could answer, else unfixable)."""
    if out.status == "patched" and out.patch is not None:
        return CriticStep(replace(it, action=action, critic=out), cstate.push(out, count=False),
                          None, out.reason)  # fmt: skip
    if out.status == "awaiting_approval":
        return CriticStep(replace(it, critic=out), cstate, "awaiting_approval", out.reason)
    why: StopReason = "needs_human_unattended" if out.needs_human else "unfixable"
    return CriticStep(replace(it, critic=out, capped=True, stop_reason=why), cstate, why,
                      f"rule patch: {out.reason}")  # fmt: skip


def smoke_loop(
    build: Callable[[FixState], SmokeInputs],
    ctx: ClassifyContext,
    *,
    state: FixState | None = None,
    auto_fix: bool = True,
    max_fixes: int = 5,
    record: Callable[[Iteration], None] | None = None,
    runner: Runner = run_container,
    critic: CriticFn | None = None,
    critic_state: CriticState | None = None,
    max_critic: int = MAX_CRITIC_ATTEMPTS,
    rule: RuleFn | None = None,
    prev_signature: str | None = None,
    prev_reverted0: bool = False,
) -> LoopOutcome:
    """Smoke until it passes or a stop condition; record(iteration) persists each run (and its
    fix or critic patch) before the next one starts. critic_state carries the patch stack and
    the last critic signature (from stored evidence); the attempt counter is this call's
    (starts at 0). prev_signature: the newest stored failure signature (SmokeSetup.signature0:
    a stored, not yet judged patch was made after it); prev_reverted0: that stored attempt
    reverted a patch (SmokeSetup.reverted0). rule: makes and checks a rule_patch
    fix (critic.rule_patch; None: such a fix stops the loop, unfixable). The setup graph
    runs the same steps (smoke_step / apply_fix / rule_step / critic_step) as nodes."""
    state = state or FixState()
    cstate = critic_state or CriticState()
    used = 0  # this invocation's attempt counter (the cap's authority)
    iterations: list[Iteration] = []
    fixes = 0
    prev, prev_reverted = prev_signature, prev_reverted0

    def keep(it: Iteration) -> None:
        nonlocal prev, prev_reverted
        iterations.append(it)
        prev, prev_reverted = it.signature, it.reverted is not None
        if record is not None:
            record(it)

    while True:
        step = smoke_step(
            build, ctx, state, cstate, runner=runner, auto_fix=auto_fix,
            has_critic=critic is not None, known_fixes_used=fixes, max_fixes=max_fixes,
            max_critic=max_critic, critic_attempts=used, prev_signature=prev,
            prev_reverted=prev_reverted,
        )  # fmt: skip
        cstate, d = step.critic_state, step.decision
        if d.route == "known" and step.action is not None and step.action.kind == "rule_patch":
            if rule is None:
                why = "a rule patch needs its checks (no rule function given)"
                out = CriticOutcome(status="no_target", signature="", reason=why)
            else:
                out = rule(step.iteration, cstate, step.action)
            rs = rule_step(step.iteration, cstate, step.action, out)
            cstate = rs.critic_state
            if rs.stop is None:
                keep(rs.iteration)
                state = apply_fix(state, step.action)
                fixes += 1
                continue
            keep(rs.iteration)
            return LoopOutcome(iterations=tuple(iterations), state=state, stop=rs.stop,
                               reason=rs.reason, critic_state=cstate,
                               critic_attempts=used)  # fmt: skip
        if d.route == "known":
            assert step.action is not None
            keep(replace(step.iteration, action=step.action))
            state = apply_fix(state, step.action)
            fixes += 1
            continue
        final, stop, reason = step.iteration, d.stop, d.reason
        if d.route == "critic":
            assert critic is not None
            cs = critic_step(step.iteration, cstate, critic, step.failed, max_critic, used)
            cstate, used = cs.critic_state, used + cs.attempts
            if cs.stop is None:
                keep(cs.iteration)
                continue
            final, stop, reason = cs.iteration, cs.stop, cs.reason
        assert stop is not None
        keep(final)
        return LoopOutcome(
            iterations=tuple(iterations), state=state, stop=stop, reason=reason,
            critic_state=cstate, critic_attempts=used,
        )  # fmt: skip


# --- smoke setup from stored facts (CLI `smoke` and the setup graph) -------------------------


def _no_log(msg: str) -> None:
    pass


def smoke_entrypoint(
    evidence: Mapping[str, Evidence], source: str, path: str | None
) -> tuple[Evidence, str, str]:
    """(entrypoints evidence, entrypoint path, verified example command) from subtask B:
    the requested path, else the first train entrypoint with an example, else the first with
    one."""
    eps = [
        (ev, ep)
        for ev in evidence.values()
        if ev.kind == "entrypoints" and ev.source == source
        for ep in ev.content.get("entrypoints", [])
        if ep.get("example") or str(ep.get("path", "")).endswith(".ipynb")  # papermill
    ]
    if path is not None:
        eps = [(ev, ep) for ev, ep in eps if ep["path"] == path]
    eps.sort(key=lambda t: t[1].get("kind") != "train")
    if not eps:
        raise ValueError(
            "no entrypoint with a verified example command"
            + (f" for {path}" if path else "")
            + "; run `configure` first"
        )
    ev, ep = eps[0]
    if not ep.get("example"):  # a notebook: the command is ours (papermill), not the repo's
        return ev, str(ep["path"]), f"papermill {ep['path']}"
    return ev, str(ep["path"]), str(ep["example"]["quote"])


def entrypoint_arguments(
    evidence: Mapping[str, Evidence], source: str, path: str, text: str
) -> tuple[BudgetArg, ...]:
    """argparse spec of path: from the stored entrypoint fact if it has `arguments`, else
    parsed from the clone text (ast only)."""
    for ev in evidence.values():
        if ev.source == source and ev.locator == f"{path}#parsed":
            result = ev.content.get("result")
            if isinstance(result, Mapping) and "arguments" in result:
                return tuple(
                    BudgetArg.model_validate(
                        {k: a[k] for k in ("option_strings", "dest", "action", "type") if k in a}
                    )
                    for a in result["arguments"]
                )
    scan = candidate_entrypoints({path: text})
    if not scan.candidates:
        return ()
    return tuple(
        BudgetArg(
            option_strings=a.option_strings,
            dest=a.dest,
            action=a.action,
            default=a.default,
            type=a.type,
        )  # fmt: skip
        for a in scan.candidates[0].arguments
    )


@dataclass(frozen=True)
class SmokeSetup:
    """Everything a smoke run needs from the store and the clone (read once per entry)."""

    source: str
    entry_evidence: Evidence  # subtask B entrypoints (smoke_result links to it)
    path: str
    example: str
    repo_dir: Path
    repo_paths: frozenset[str]
    text: str  # entrypoint source
    arguments: tuple[BudgetArg, ...]
    mount_plan: DataMountPlan
    fix_state0: FixState  # from stored known_fix evidence
    known_fixes0: int  # distinct stored known_fix evidence of this source (all invocations)
    critic_state0: CriticState  # from stored critic_patch / critic_revert evidence
    metric_lines: tuple[str, ...]  # metric lines of the entrypoint
    metric_texts: dict[str, list[str]]  # path -> metric lines (critic protection)
    ctx: ClassifyContext
    cache: str
    # path -> lines computing the printed metric values, across imported repo modules
    # (metric_resolve; a critic patch touching them is flagged)
    feeding_texts: dict[str, list[str]] = field(default_factory=dict)
    manifest: FrozenManifest | None = None  # frozen eval files / regions (after subtask C)
    signature0: str | None = None  # the newest stored smoke_result's failure signature
    reverted0: bool = False  # that smoke_result reverted an ineffective critic patch
    # (code line, text) of the entrypoint's metric lines (a notebook's: code-view lines)
    metric_line_nos: tuple[tuple[int, str], ...] = ()

    @property
    def base_mounts(self) -> list[tuple[str, str]]:
        return [(m.host, m.container) for m in self.mount_plan.mounts]


def prepare_smoke(out: Path, store: RunStore, entrypoint: str | None = None) -> SmokeSetup:
    """Raises ValueError / OSError when there is nothing to smoke."""
    repo_dir = out / "repo"
    found = ensure_manifest(out, store)
    source, evidence = latest_repo_evidence(store)
    ep_ev, path, example = smoke_entrypoint(evidence, source, entrypoint)
    repo_paths = frozenset(f.path for f in list_files(repo_dir) if not f.is_symlink)
    text = read_text(repo_dir, path)[0]
    arguments = entrypoint_arguments(evidence, source, path, text)
    mount_plan = stored_mount_plan(store, source)
    stored = [e for e in store.load_evidence().values() if e.source == source]
    metric_lines = tuple(
        str(m.get("line", ""))
        for ev in evidence.values()
        if ev.locator == f"{path}#metric_lines"
        for m in ev.content.get("result", [])
    )
    metric_texts: dict[str, list[str]] = {}
    for ev in evidence.values():
        if ev.source == source and ev.locator.endswith("#metric_lines"):
            for m in ev.content.get("result", []):
                metric_texts.setdefault(str(m.get("path")), []).append(str(m.get("line", "")))
    entry_metric = [
        (int(m["line_no"]), str(m.get("line", "")))
        for ev in evidence.values()
        if ev.locator == f"{path}#metric_lines"
        for m in ev.content.get("result", [])
        if isinstance(m.get("line_no"), int)
    ]

    def read_repo(p: str) -> str | None:
        try:
            return read_text(repo_dir, p)[0]
        except (ValueError, OSError):
            return None

    feeding_texts = feeding_line_texts(read_repo, repo_paths, path, entry_metric)
    last_smoke = next((e for e in reversed(stored) if e.kind == "smoke_result"), None)
    ctx = ClassifyContext(
        repo_files=repo_paths,
        arguments=arguments,
        mounted=frozenset(m.container for m in mount_plan.mounts),
        dataset_roots=dataset_roots(store, source),
    )
    return SmokeSetup(
        source=source, entry_evidence=ep_ev, path=path, example=example, repo_dir=repo_dir,
        repo_paths=repo_paths, text=text, arguments=arguments, mount_plan=mount_plan,
        fix_state0=fold_fix_state(stored),
        known_fixes0=len({e.evidence_id for e in stored if e.kind == "known_fix"
                          and (e.content.get("action") or {}).get("kind")
                          not in RECORD_ONLY_FIXES}),
        critic_state0=fold_critic_state(stored),
        metric_lines=metric_lines, metric_line_nos=tuple(entry_metric), metric_texts=metric_texts,
        ctx=ctx,
        cache=str(data_cache_dir().resolve()), feeding_texts=feeding_texts,
        manifest=found[1] if found is not None else None,
        signature0=last_smoke.content.get("signature") if last_smoke else None,
        reverted0=last_smoke is not None and any(
            e.kind == "critic_revert" and last_smoke.evidence_id in e.links for e in stored),
    )  # fmt: skip


def make_build(
    setup: SmokeSetup,
    out: Path,
    store: RunStore,
    *,
    plan_env: PlanEnvFn,
    image_exists: Callable[[str], bool],
    builder: Callable[..., BuildResult],
    image: str | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    build_timeout: float = 3600.0,
    log: Callable[[str], None] = _no_log,
) -> Callable[[FixState], SmokeInputs]:
    def build(state: FixState) -> SmokeInputs:
        """Inputs for one smoke run under the fix state; plans the env (incl. packages from
        add_package fixes, already in the store) and builds the image if it is new."""
        pe = plan_env(out, False)
        tag = image or pe.tag
        if not image_exists(tag):
            if image is not None or not state.packages:
                raise ValueError(f"image {tag} not built; run `env --out {out}` first")
            log(f"image:          {tag} (rebuilding for packages {list(state.packages)})")
            prep = prepare_env(out, store, pe, assumptions=False)
            built, _ = build_env_image(
                out, prep, build_timeout=build_timeout, builder=builder, size_of=lambda t: None
            )
            if not built.ok:
                raise ValueError(f"image build failed: {built.log_path}")
        extra = [(setup.cache, m.container) for m in state.mounts]
        return SmokeInputs(
            image=tag,
            clone_dir=setup.repo_dir,
            example=setup.example,
            arguments=setup.arguments,
            third_party=tuple(dict.fromkeys(p.module for p in pe.scan.packages)),
            local_modules=local_import_modules(setup.path, setup.text, setup.repo_paths),
            run_root=out / "smoke",
            data_mounts=[*setup.base_mounts, *extra],
            metric_prefixes=metric_prefixes(setup.metric_lines),
            timeout_s=timeout_s,
            prep_dirs=state.prep_dirs,
            fix_overrides=state.overrides,
            tty=state.tty,
            frozen=setup.manifest.frozen_paths() if setup.manifest else frozenset(),
            approved_eval=frozenset(approved_eval_diffs(store.load_evidence(), setup.source)),
            notebook=notebook_exec(setup) if setup.path.endswith(".ipynb") else None,
        )

    return build


def notebook_exec(setup: SmokeSetup) -> NotebookExec:
    """The notebook's frozen cells (the cells holding its metric lines or its eval region in
    the frozen manifest, by code-view line) and the repo's metric-like files with sha256."""
    lines = {int(n) for n, _ in setup.metric_line_nos}
    region = setup.manifest.region(setup.path) if setup.manifest is not None else None
    for a, b in region.ranges if region is not None else ():
        lines |= set(range(a, b + 1))
    cells = {c for n in lines if (c := cell_of_line(setup.text, n)) is not None}
    shipped: dict[str, str] = {}
    for rel in sorted(setup.repo_paths):
        if rel.lower().endswith(METRIC_FILE_SUFFIXES):
            try:
                data = (setup.repo_dir / rel).read_bytes()
            except OSError:
                continue
            shipped[rel] = sha256_bytes(data)
    return NotebookExec(path=setup.path, frozen_cells=frozenset(cells), shipped=shipped)


# --- persistence of one iteration ------------------------------------------------------------


@dataclass(frozen=True)
class IterationRecord:
    smoke: Evidence
    attempts: int
    fix: Evidence | None = None
    revert: Evidence | None = None
    critic: Evidence | None = None


def record_iteration(
    store: RunStore, out: Path, setup: SmokeSetup, it: Iteration
) -> IterationRecord:
    """Persist one iteration: smoke_result (+ known_fix, critic_revert, critic_patch), each
    linked to the smoke evidence. Attempts = distinct input digests so far."""
    source = setup.source
    res, c = it.result, it.classification
    prior = [
        e.content.get("input_digest")
        for e in store.load_evidence().values()
        if e.kind == "smoke_result" and e.source == source
    ]
    attempts = count_attempts(prior, it.input_digest)
    log_ref = make_ref(out, res.log_path)
    smoke_ev = make_smoke_evidence(
        passed=res.passed,
        attempts=attempts,
        capped=it.capped,
        source=source,
        locator=f"smoke:{res.run_dir.name}",
        details={
            **res.details(
                attempt=attempts, log_ref=log_ref, image=it.image, input_digest=it.input_digest
            ),
            **({"stop_reason": it.stop_reason} if it.capped and it.stop_reason else {}),
            **({"signature": it.signature} if it.signature is not None else {}),
            # the ledger tells missing external resources (blocked) from other smoke stops
            **({"failure_pattern": c.pattern} if c is not None and c.pattern else {}),
        },
        links=(setup.entry_evidence.evidence_id,),
    )
    store.append_evidence(smoke_ev)
    nb = res.notebook
    if nb is not None and nb.get("colab_applied"):
        shim = colab_shim_evidence(nb, source=source, smoke_evidence_id=smoke_ev.evidence_id)
        store.append_evidence(shim)
    if nb is not None and nb.get("path_mounts"):
        store.append_evidence(
            colab_path_mount_evidence(nb, source=source, run_evidence_id=smoke_ev.evidence_id)
        )
    if nb is not None and nb.get("unknown_params"):  # a value no parameters cell can take
        opened = {e.unknown_id for e in store.load_events() if isinstance(e, UnknownOpened)}
        for name in nb["unknown_params"]:
            uid = unknown_id_for(f"notebook_param_{name}")
            if uid not in opened:
                ev_id = smoke_ev.evidence_id
                store.append_event(UnknownOpened(unknown_id=uid, name=f"notebook_param_{name}",
                                                 claim_ids=(), evidence_id=ev_id))  # fmt: skip
    fix_ev = rv_ev = cp_ev = None
    if it.action is not None and c is not None:
        fix_ev = known_fix_evidence(
            it.action, c, source=source, smoke_evidence_id=smoke_ev.evidence_id
        )
        store.append_evidence(fix_ev)
    if it.reverted is not None:
        patch_evs = [
            e
            for e in store.load_evidence().values()
            if e.kind == "critic_patch"
            and e.source == source
            and e.content.get("patch_id") == it.reverted.patch_id
        ]
        if not patch_evs:
            raise ValueError(f"no critic_patch evidence for patch {it.reverted.patch_id[:12]}")
        rv_ev = critic_revert_evidence(
            it.reverted,
            source=source,
            patch_evidence_id=patch_evs[-1].evidence_id,
            smoke_evidence_id=smoke_ev.evidence_id,
        )
        store.append_evidence(rv_ev)
        if it.stop_reason == "repeated_failure":
            store.append_evidence(loop_detected_evidence(
                it, source=source, smoke_evidence_id=smoke_ev.evidence_id,
                patch_evidence_id=patch_evs[-1].evidence_id,
            ))  # fmt: skip
    if it.kept is not None:  # a human decides on reverting an approved patch, never a rule
        revert_request(store, it.kept, source=source, clone_dir=setup.repo_dir,
                       failure=it.signature, links=(setup.entry_evidence.evidence_id,
                                                    smoke_ev.evidence_id))  # fmt: skip
    if it.critic is not None and it.critic.counts_as_attempt:
        cp_ev = critic_patch_evidence(
            it.critic, source=source, smoke_evidence_id=smoke_ev.evidence_id
        )
        store.append_evidence(cp_ev)
    if it.critic is not None and it.critic.trace is not None:
        store.append_evidence(
            critic_trace_evidence(it.critic, source=source, smoke_evidence_id=smoke_ev.evidence_id)
        )
    return IterationRecord(smoke_ev, attempts, fix_ev, rv_ev, cp_ev)


def loop_detected_evidence(
    it: Iteration, *, source: str, smoke_evidence_id: str, patch_evidence_id: str
) -> Evidence:
    """loop_detected (authority rule, derived): the failure after a critic patch has the
    signature of the failure the patch was meant to fix. Links the patch and the new smoke."""
    assert it.reverted is not None
    return make_evidence(
        kind="loop_detected", source=source,
        locator=f"loop_detected:{it.reverted.patch_id[:12]}:{smoke_evidence_id[:12]}",
        content={"stop_reason": "repeated_failure", "patch_id": it.reverted.patch_id,
                 "file": it.reverted.file, "previous_signature": it.previous_signature,
                 "signature": it.signature},
        confidence="derived", authority="rule", links=(patch_evidence_id, smoke_evidence_id),
    )  # fmt: skip


def prior_attempts_line(n: int) -> str:
    """The startup log line of a new invocation over a store with n earlier critic attempts
    (CLI `smoke` and the setup graph alike: per-invocation counter, D34)."""
    return (f"critic:         {n} attempt(s) by earlier invocations in the store (audit); "
            f"this invocation starts at 0/{MAX_CRITIC_ATTEMPTS}")  # fmt: skip


@dataclass(frozen=True)
class IterationSummary:
    """One smoke iteration of the setup graph, for the reproduce summary."""

    n: int
    signal: str
    passed: bool
    stage: str
    duration_s: float
    classification: str | None  # "<cls>[/<pattern>]: <reason>"
    fix: str | None  # "<kind> <params>"
    patch: str | None  # "<status> <file>: <rationale or reason>"
    reverted: str | None  # patch id
    capped: bool
    smoke_evidence: str
    log: str
    patch_by: str = "critic"  # who made `patch`: "critic" or "known_fix: <rule>"


def summarize_iteration(n: int, it: Iteration, rec: IterationRecord) -> IterationSummary:
    res, c, cr = it.result, it.classification, it.critic
    return IterationSummary(
        n=n,
        signal=res.signal,
        passed=res.passed,
        stage=res.stage,
        duration_s=res.duration_s,
        classification=None
        if c is None
        else f"{c.cls}" + (f"/{c.pattern}" if c.pattern else "") + f": {c.reason}",
        fix=None if it.action is None else f"{it.action.kind} {it.action.params}",
        patch=None
        if cr is None
        else f"{cr.status} {cr.file or '-'}: "
        + (cr.patch.rationale if cr.patch is not None else cr.reason),
        reverted=None if it.reverted is None else it.reverted.patch_id[:12],
        capped=it.capped,
        smoke_evidence=rec.smoke.evidence_id[:12],
        log=str(res.log_path),
        patch_by="critic" if cr is None else cr.label,
    )


# --- graph node ------------------------------------------------------------------------------

SETUP_STATUS_BY_ROUTE = {"ready": "ready", "infra": "infra"}  # every other stop: capped


def finish_update(stop: str | None, reason: str, route: str) -> dict[str, Any]:
    """setup_status / stop_reason / stop_detail for a terminal decision."""
    return {
        "setup_status": SETUP_STATUS_BY_ROUTE.get(route, "capped"),
        "stop_reason": stop,
        "stop_detail": reason,
    }


def smoke_node(state: Mapping[str, Any], deps: Mapping[str, Any]) -> dict[str, Any]:
    """One smoke run (unload Ollama first: the GPU is for the container). deps: store, runner,
    plan_env, image_exists, build_image, unload. A terminal decision
    (ready / infra / capped) is recorded here; known / critic iterations are recorded by the
    apply_known_fix / critic node (they add the fix / patch to the same record)."""
    out = Path(state["out_dir"])
    store = deps["store"]
    n = state.get("smoke_iterations", 0) + 1
    try:
        setup = prepare_smoke(out, store, state.get("entrypoint"))
    except (ValueError, OSError) as e:
        return {"setup_status": "smoke_failed", "stop_reason": "smoke_failed",
                "stop_detail": str(e)}  # fmt: skip
    # first entry: the stored fix / critic state; afterwards the in-state one
    fix_state = state["fix_state"] if "fix_state" in state else setup.fix_state0
    cstate = state["critic_state"] if "critic_state" in state else setup.critic_state0
    # approved patches not yet on the stack go on it before the run (resume; idempotent)
    cstate, resumed = resume_approved(store, cstate, source=setup.source,
                                      clone_dir=setup.repo_dir)  # fmt: skip
    for line in resumed:
        deps.get("log", _no_log)(line)
    # critic_attempts: the graph state's counter is the cap's authority (incremented by the
    # critic node once per attempt), per invocation: a new invocation (no state) starts at 0,
    # a resumed thread keeps its count; the earlier attempts stay in the store (audit, logged
    # here). known fixes: counted from the store, so the cap holds across invocations
    # (apply_known_fix records each fix before the next smoke entry)
    if "critic_attempts" in state:
        attempts = min(MAX_CRITIC_ATTEMPTS, int(state["critic_attempts"]))
    else:
        attempts = 0
        if setup.critic_state0.attempts:
            deps.get("log", _no_log)(prior_attempts_line(setup.critic_state0.attempts))
    used = setup.known_fixes0
    # the failure the pending critic patch was meant to fix: this thread's last attempt, or
    # (fresh invocation) the newest stored one
    sigs, slog = state.get("smoke_signatures") or [], state.get("smoke_log") or []
    prev = (sigs[-1] or None) if sigs else setup.signature0
    prev_reverted = slog[-1].reverted is not None if slog else setup.reverted0
    deps["unload"]()
    build = make_build(
        setup,
        out,
        store,
        plan_env=deps["plan_env"],
        image_exists=deps["image_exists"],
        builder=deps["build_image"],
        timeout_s=float(state.get("smoke_timeout_s", DEFAULT_TIMEOUT_S)),
        build_timeout=float(state.get("build_timeout_s", 3600)),
    )
    try:
        step = smoke_step(build, setup.ctx, fix_state, cstate, runner=deps["runner"],
                          known_fixes_used=used, critic_attempts=attempts,
                          prev_signature=prev, prev_reverted=prev_reverted,
                          rules_only=is_baseline(state))  # fmt: skip
    except ValueError as e:
        return {"setup_status": "smoke_failed", "stop_reason": "smoke_failed",
                "stop_detail": str(e)}  # fmt: skip
    update: dict[str, Any] = {
        "smoke_setup": setup,
        "fix_state": fix_state,
        "critic_state": step.critic_state,
        "critic_attempts": attempts,
        "known_fixes_used": used,
        "last_smoke": step.last,
        "smoke_iterations": n,
        "smoke_signatures": [step.iteration.signature or ""],  # "" = passed / no traceback
        "pending": step,
    }
    d = step.decision
    if d.route in ("known", "critic"):
        return update
    rec = record_iteration(store, out, setup, step.iteration)
    summary = summarize_iteration(n, step.iteration, rec)
    update.update(pending=None, smoke_log=[summary], **finish_update(d.stop, d.reason, d.route))
    return update
