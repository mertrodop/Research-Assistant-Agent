"""Resume an interrupted full run through the repo's own mechanism (no code patch, argument
overrides only). Used by execute.run_claims; the scan itself is domain/resume_scan.py.

  1. resume_support evidence (rule, derived; links the run_plan and the entrypoint's
     '#parsed' argparse evidence): supports_resume, the flag and its form (store_true | path),
     the checkpoint path pattern and kind (last | best | unknown). Written at pre-flight time
     for every plan that is not already completed.
  2. the claim's latest run with this run digest (the run_id stamp orders runs; candidates are
     its run_result records and the run_meta.json the execute node writes at container start).
     It is resumable when its newest record is aborted or timed out, or it has no record at
     all (lost: the CLI died with it). A lost segment is recorded first (record_lost_segment):
     a leftover container of it is stopped and removed, then run_lost {run_id, segment,
     last_output_at (the log heartbeat; the newest log file mtime for older logs), last epoch
     seen, container} and an aborted run_result (interruption "lost", duration = last output
     - segment start) so its GPU time counts; like every interrupted segment it is not a new
     attempt (ledger.attempt_keys). A run that finished (exit code reported, no timeout) is not
     resumed: it goes through the normal routing.
  3. decision: Resume (same run dir and working copy; the resume flag added as an override:
     source repo, reason resume) when the entrypoint supports it and the checkpoint file exists
     in the kept working copy; else Restart with reason no_resume_flag | no_checkpoint_found |
     eval_integrity_fail (an eval_integrity_fail named the run: never resumed). The execute
     node records run_resumed (after the integrity check of the kept copy passed) or
     run_restarted (when the fresh run starts).
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from reproducer.domain.contracts import ArgOption
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.ledger import (
    RUN_ABORTED,
    integrity_failed_runs,
    make_aborted_run_evidence,
)
from reproducer.domain.resume_scan import (
    CheckpointKind,
    FlagForm,
    ResumeSupport,
    checkpoint_epoch_from_log,
    checkpoint_epoch_from_name,
    last_epoch_seen,
    resume_support,
)
from reproducer.providers.run_log import last_output_time, read_log
from reproducer.providers.store import RunStore, make_ref

RUN_META = "run_meta.json"
FIRST_LOG = "run.log"
_STAMP_RE = re.compile(r"-(\d{8}-\d{6})-[^-]+$")

RestartReason = Literal["no_resume_flag", "no_checkpoint_found", "eval_integrity_fail"]


# --- 1. resume support evidence --------------------------------------------------------------


def resume_support_evidence(
    support: ResumeSupport, *, source: str, links: Sequence[str]
) -> Evidence:
    return make_evidence(
        kind="resume_support",
        source=source,
        locator=f"{support.entrypoint}#resume",
        content=support.as_content(),
        confidence="derived",
        authority="rule",
        links=tuple(dict.fromkeys(links)),
    )


def record_resume_support(
    store: RunStore,
    *,
    repo_dir: Path,
    entrypoint: str,
    spec: Sequence[ArgOption],
    argv: Sequence[str],
    source: str,
    plan_evidence_id: str,
    parsed_evidence_id: str | None,
) -> tuple[ResumeSupport, Evidence]:
    """Scan the entrypoint of the clone (read as text, never run) and store the evidence."""
    path = Path(repo_dir) / entrypoint
    try:
        text: str | None = path.read_text(errors="replace") if path.is_file() else None
    except OSError:
        text = None
    support = resume_support(entrypoint, text, spec, argv)
    links = [plan_evidence_id] + ([parsed_evidence_id] if parsed_evidence_id else [])
    ev = resume_support_evidence(support, source=source, links=links)
    store.append_evidence(ev)
    return support, ev


# --- 2. the latest run -----------------------------------------------------------------------


def run_stamp(run_id: str) -> str:
    m = _STAMP_RE.search(run_id)
    return m[1] if m else ""


def read_meta(run_dir: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((run_dir / RUN_META).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_meta(run_dir: Path, *, claim_id: str, run_digest: str, log_name: str,
               segment: int, argv: Sequence[str]) -> None:  # fmt: skip
    """run_meta.json of the run dir: the run's identity and one entry per segment start."""
    meta = read_meta(run_dir) or {"claim_id": claim_id, "run_digest": run_digest, "segments": []}
    meta["segments"] = [s for s in meta.get("segments", []) if s.get("segment") != segment]
    meta["segments"].append({"segment": segment, "log": log_name, "started_at": time.time(),
                             "argv": list(argv)})  # fmt: skip
    tmp = run_dir / (RUN_META + ".tmp")
    tmp.write_text(json.dumps(meta, indent=1, sort_keys=True))
    os.replace(tmp, run_dir / RUN_META)


def segment_logs(run_dir: Path) -> list[Path]:
    """The run's segment logs in order: run.log, run.resume-1.log, run.resume-2.log, ..."""
    rest = sorted(run_dir.glob("run.resume-*.log"),
                  key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))  # fmt: skip
    first = run_dir / FIRST_LOG
    return ([first] if first.is_file() else []) + rest


def _resumable(content: Mapping[str, Any]) -> bool:
    """aborted, timed out (new records: timed_out; old ones: exit_code -1 = no exit code)."""
    return (content.get("status") == RUN_ABORTED or content.get("timed_out") is True
            or content.get("exit_code") == -1)  # fmt: skip


@dataclass(frozen=True)
class LatestRun:
    run_id: str
    run_dir: Path
    records: tuple[Evidence, ...]  # its run_result records, file order
    orphan: bool  # the newest segment has no run_result (the CLI was killed with it)


def latest_incomplete_run(
    out: Path, evidence: Mapping[str, Evidence], claim_id: str, digest: str
) -> LatestRun | None:
    """The claim's latest run with this run digest when it is resumable (module docstring)."""
    records: dict[str, list[Evidence]] = {}
    for ev in evidence.values():
        c = ev.content
        if (ev.kind == "run_result" and c.get("claim_id") == claim_id
                and c.get("config_digest") == digest and not c.get("reeval_of")):  # fmt: skip
            records.setdefault(str(c.get("run_id")), []).append(ev)
    metas: dict[str, dict[str, Any]] = {}
    runs_dir = out / "runs"
    if runs_dir.is_dir():
        for d in runs_dir.glob(f"run-{claim_id}-*"):
            meta = read_meta(d)
            if meta and meta.get("claim_id") == claim_id and meta.get("run_digest") == digest:
                metas[d.name] = meta
    ids = set(records) | set(metas)
    if not ids:
        return None
    run_id = max(ids, key=lambda r: (run_stamp(r), r))
    recs = tuple(records.get(run_id, ()))
    run_dir = runs_dir / run_id
    meta = metas.get(run_id)
    last_log = None
    if meta and meta.get("segments"):
        last_log = str(max(meta["segments"], key=lambda s: s.get("segment", 0)).get("log"))
    logged = {Path(str(r.content.get("log_ref", ""))).name for r in recs}
    orphan = last_log is not None and last_log not in logged
    if not orphan and (not recs or not _resumable(recs[-1].content)):
        return None
    return LatestRun(run_id=run_id, run_dir=run_dir, records=recs, orphan=orphan)


def container_name(run_id: str, segment: int) -> str:
    """The container name execute_job gives a segment (segment 1: no suffix)."""
    return f"reproducer-{run_id}" + (f"-r{segment - 1}" if segment > 1 else "")


def record_lost_segment(
    out: Path, store: RunStore, latest: LatestRun, *, claim_id: str, digest: str, source: str,
    links: Sequence[str], reap: Callable[[str], Mapping[str, Any]] | None = None,
) -> LatestRun:  # fmt: skip
    """A segment the CLI never recorded (it died with it): stop + remove its leftover
    container (reap, e.g. docker_runner.reap_container), then run_lost and an aborted
    run_result (interruption "lost") whose duration is the last output (heartbeat, else the
    newest log file mtime) - the segment start (run_meta.json). Returns latest with it."""
    meta = read_meta(latest.run_dir) or {}
    seg = max(meta.get("segments") or [{}], key=lambda s: s.get("segment", 0))
    segment = int(seg.get("segment") or 1)
    log = latest.run_dir / str(seg.get("log") or FIRST_LOG)
    container = dict(reap(container_name(latest.run_id, segment))) if reap is not None else None
    started = seg.get("started_at")
    end, end_source = last_output_time(log)
    if end is None:
        end = started if isinstance(started, (int, float)) else 0.0
    duration = max(0.0, end - started) if isinstance(started, (int, float)) else 0.0
    try:
        epoch = last_epoch_seen(read_log(log))
    except OSError:
        epoch = None
    lost = make_evidence(
        kind="run_lost",
        source=source,
        locator=latest.run_id,
        content={
            "claim_id": claim_id,
            "run_id": latest.run_id,
            "segment": segment,
            "last_output_at": end if end_source != "none" else None,
            "last_output_source": end_source,
            "last_epoch_seen": epoch,
            "duration_s": round(duration, 1),
            "log_ref": make_ref(out, log),
            "workdir_kept": (latest.run_dir / "work").is_dir(),
            "container": container,
            "config_digest": digest,
        },  # fmt: skip
        confidence="observed",
        authority="execution",
        links=tuple(dict.fromkeys((*(r.evidence_id for r in latest.records), *links))),
    )
    store.append_evidence(lost)
    prev = latest.records[-1].evidence_id if latest.records else None
    where = {"heartbeat": "the heartbeat's last output", "log_mtime": "the log's last write",
             "none": "unknown: 0 s"}[end_source]  # fmt: skip
    ev = make_aborted_run_evidence(
        claim_id=claim_id, run_id=latest.run_id, log_ref=make_ref(out, log),
        config_digest=digest, duration_s=duration,
        reason=f"lost: no run_result was written (duration from {where})",
        spec_faithful=False, assumption_evidence_ids=(), source=source,
        links=(lost.evidence_id, *links), resume_keys={"resumed_from": prev} if prev else None,
        interruption="lost",
    )  # fmt: skip
    store.append_evidence(ev)
    return LatestRun(latest.run_id, latest.run_dir, (*latest.records, ev), orphan=False)


# --- 3. decision -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Resume:
    run_id: str
    run_dir: Path
    segment: int  # this segment's number (2 = the first resume)
    checkpoint: str  # repo-relative path in the working copy
    kind: CheckpointKind
    epoch: int | None  # as the log prints it, else from the file name
    epoch_source: Literal["log", "file_name"] | None
    flag: str
    flag_form: FlagForm
    override: tuple[str, ...]  # tokens added to the command
    prior_ids: tuple[str, ...]  # run_result ids of the earlier segments
    prior_duration_s: float
    prior_gpu_h: float
    prior_logs: tuple[Path, ...]
    support_evidence_id: str

    @property
    def log_name(self) -> str:
        return f"run.resume-{self.segment - 1}.log"


@dataclass(frozen=True)
class Restart:
    run_id: str
    reason: RestartReason
    detail: str
    prior_ids: tuple[str, ...]
    support_evidence_id: str


def _num(v: Any) -> float:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0


def find_checkpoint(work: Path, pattern: str) -> Path | None:
    """The newest regular file in the working copy matching the pattern (no symlinks, never
    outside the copy)."""
    root = work.resolve()
    hits = []
    for p in work.glob(pattern):
        if p.is_symlink() or not p.is_file():
            continue
        try:
            p.resolve().relative_to(root)
        except ValueError:
            continue
        hits.append(p)
    return max(hits, key=lambda p: (p.stat().st_mtime, str(p)), default=None)


def resume_argv(argv: Sequence[str], option_strings: Sequence[str], form: FlagForm,
                flag: str, checkpoint: str) -> tuple[tuple[str, ...], tuple[str, ...]]:  # fmt: skip
    """(new argv, override tokens): store_true -> the flag (unless passed); path -> any value
    the command passes for the option is replaced by the checkpoint."""
    opts = set(option_strings)
    out: list[str] = []
    skip = False
    for i, tok in enumerate(argv):
        if skip:
            skip = False
            continue
        if form == "path" and tok in opts:
            skip = i + 1 < len(argv)
            continue
        if form == "path" and "=" in tok and tok.split("=", 1)[0] in opts:
            continue
        out.append(tok)
    if form == "store_true":
        if any(t in opts for t in argv):
            return tuple(argv), ()
        return (*out, flag), (flag,)
    return (*out, flag, checkpoint), (flag, checkpoint)


def decide_resume(
    latest: LatestRun,
    evidence: Mapping[str, Evidence],
    support: ResumeSupport,
    support_ev: Evidence,
    argv: Sequence[str],
) -> tuple[Resume | Restart, tuple[str, ...]]:
    """(decision, the argv to run)."""
    prior = tuple(r.evidence_id for r in latest.records)
    sid = support_ev.evidence_id

    def restart(reason: RestartReason, detail: str) -> tuple[Restart, tuple[str, ...]]:
        return Restart(latest.run_id, reason, detail, prior, sid), tuple(argv)

    if latest.run_id in integrity_failed_runs(list(evidence.values())):
        return restart("eval_integrity_fail", "an eval_integrity_fail names this run")
    if support.flag is None or support.flag_form is None:
        return restart("no_resume_flag", support.reason)
    site = support.site
    if site is None or site.pattern is None:
        return restart("no_checkpoint_found", support.reason)
    work = latest.run_dir / "work"
    if not work.is_dir():
        return restart("no_checkpoint_found", f"no working copy kept in {latest.run_id}")
    ckpt = find_checkpoint(work, site.pattern)
    if ckpt is None:
        return restart("no_checkpoint_found",
                       f"no file matching {site.pattern} in the kept working copy")  # fmt: skip
    rel = ckpt.relative_to(work).as_posix()
    logs = tuple(segment_logs(latest.run_dir))
    text = "".join(read_log(p) for p in logs)
    epoch = checkpoint_epoch_from_log(text, site.kind, site.marker)
    src: Literal["log", "file_name"] | None = "log" if epoch is not None else None
    if epoch is None:
        epoch = checkpoint_epoch_from_name(rel)
        src = "file_name" if epoch is not None else None
    new_argv, override = resume_argv(argv, support.flag_option_strings, support.flag_form,
                                     support.flag, rel)  # fmt: skip
    return Resume(
        run_id=latest.run_id, run_dir=latest.run_dir, segment=len(logs) + 1, checkpoint=rel,
        kind=site.kind, epoch=epoch, epoch_source=src, flag=support.flag,
        flag_form=support.flag_form, override=override, prior_ids=prior,
        prior_duration_s=sum(_num(r.content.get("duration")) for r in latest.records),
        prior_gpu_h=sum(_num(r.content.get("gpu_hours")) for r in latest.records),
        prior_logs=logs, support_evidence_id=sid,
    ), new_argv  # fmt: skip


def remaining_epochs(planned: int | None, rs: Resume | None) -> int | None:
    """Epochs a resumed segment still runs: planned - the checkpoint's epoch as printed (a
    0-based count errs one epoch high); unknown epoch -> all of them."""
    if planned is None or rs is None or rs.epoch is None:
        return planned
    return max(1, planned - rs.epoch)


# --- evidence --------------------------------------------------------------------------------


def run_resumed_evidence(rs: Resume, *, claim_id: str, digest: str, argv: Sequence[str],
                         source: str, links: Sequence[str]) -> Evidence:  # fmt: skip
    value = rs.checkpoint if rs.flag_form == "path" else None
    return make_evidence(
        kind="run_resumed",
        source=source,
        locator=rs.run_id,
        content={
            "claim_id": claim_id,
            "run_id": rs.run_id,
            "segment": rs.segment,
            "from_checkpoint": rs.checkpoint,
            "checkpoint_kind": rs.kind,
            "epoch": rs.epoch,
            "epoch_source": rs.epoch_source,
            "override": {"flag": rs.flag, "value": value, "source": "repo", "reason": "resume"},
            "command": shlex.join(argv),
            "config_digest": digest,
            "prior_run_result_ids": list(rs.prior_ids),
            "prior_duration_s": round(rs.prior_duration_s, 1),
            "prior_gpu_hours": round(rs.prior_gpu_h, 4),
        },
        confidence="observed",
        authority="execution",
        links=tuple(dict.fromkeys((rs.support_evidence_id, *rs.prior_ids, *links))),
    )


def run_restarted_evidence(rs: Restart, *, claim_id: str, digest: str, source: str,
                           links: Sequence[str]) -> Evidence:  # fmt: skip
    return make_evidence(
        kind="run_restarted",
        source=source,
        locator=rs.run_id,
        content={
            "claim_id": claim_id,
            "run_id": rs.run_id,
            "reason": rs.reason,
            "detail": rs.detail,
            "config_digest": digest,
        },  # fmt: skip
        confidence="derived",
        authority="rule",
        links=tuple(dict.fromkeys((rs.support_evidence_id, *rs.prior_ids, *links))),
    )


def run_interrupted_evidence(
    *, claim_id: str, run_id: str, segment: int, signal: str, last_epoch: int | None,
    workdir_kept: bool, log_ref: str, digest: str, source: str, links: Sequence[str],
) -> Evidence:  # fmt: skip
    return make_evidence(
        kind="run_interrupted",
        source=source,
        locator=run_id,
        content={
            "claim_id": claim_id,
            "run_id": run_id,
            "segment": segment,
            "signal": signal,
            "last_epoch_seen": last_epoch,
            "workdir_kept": workdir_kept,
            "log_ref": log_ref,
            "config_digest": digest,
        },  # fmt: skip
        confidence="observed",
        authority="execution",
        links=tuple(links),
    )


def run_stalled_evidence(
    *, claim_id: str, run_id: str, segment: int, last_epoch: int | None, idle_s: float,
    gpu_checked: bool, gpu_max_util: float | None, last_output_at: float | None,
    workdir_kept: bool, log_ref: str, digest: str, source: str, links: Sequence[str],
) -> Evidence:  # fmt: skip
    """The stall watchdog stopped the segment (no output + GPU idle): an interrupted segment,
    resumed on the next invocation."""
    return make_evidence(
        kind="run_stalled",
        source=source,
        locator=run_id,
        content={
            "claim_id": claim_id,
            "run_id": run_id,
            "segment": segment,
            "last_epoch_seen": last_epoch,
            "idle_minutes": round(idle_s / 60.0, 1),
            "gpu_checked": gpu_checked,
            "gpu_max_util": gpu_max_util,
            "last_output_at": last_output_at,
            "workdir_kept": workdir_kept,
            "log_ref": log_ref,
            "config_digest": digest,
        },  # fmt: skip
        confidence="observed",
        authority="execution",
        links=tuple(dict.fromkeys(links)),
    )


# --- 5. cleanup of abandoned working copies ----------------------------------------------------


def _scored(content: Mapping[str, Any]) -> bool:
    """A finished run_result with a metric (exit 0, a finite non-raw metric)."""
    metrics = content.get("metrics")
    return content.get("exit_code") == 0 and isinstance(metrics, Mapping) and any(
        not str(k).startswith("raw:") and isinstance(v, (int, float)) and not isinstance(v, bool)
        for k, v in metrics.items()
    )  # fmt: skip


def _tree_bytes(root: Path) -> int:
    total = 0
    for p in root.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except OSError:
            continue
    return total


def cleanup_abandoned_workdirs(
    out: Path, store: RunStore, claim_id: str, *, source: str
) -> list[Evidence]:
    """Delete the kept working copies of the claim's ABANDONED runs once a replacement is
    scored, recording workdir_cleaned {claim_id, run_id, bytes, ...} for each. Abandoned: a
    run_restarted names the run (a fresh run replaced it instead of resuming it) and no
    run_resumed for it follows. Scored replacement: a later run_result of the claim, of
    another run, that finished with a metric. Never touched: a run that was not restarted
    (it may still be resumed), a restarted run without a scored replacement, a run resumed
    after all, the replacement itself."""
    records = list(store.load_evidence().values())
    cleaned = {str(ev.content.get("run_id")) for ev in records if ev.kind == "workdir_cleaned"}
    out_evs: list[Evidence] = []
    for i, ev in enumerate(records):
        c = ev.content
        if ev.kind != "run_restarted" or c.get("claim_id") != claim_id:
            continue
        rid = str(c.get("run_id"))
        later = records[i + 1 :]
        if rid in cleaned or any(e.kind == "run_resumed" and e.locator == rid for e in later):
            continue
        replacement = next((e for e in later if e.kind == "run_result"
                            and e.content.get("claim_id") == claim_id
                            and str(e.content.get("run_id")) != rid
                            and _scored(e.content)), None)  # fmt: skip
        work = out / "runs" / rid / "work"
        if replacement is None or not work.is_dir() or work.is_symlink():
            continue
        size = _tree_bytes(work)
        shutil.rmtree(work)
        done = make_evidence(
            kind="workdir_cleaned", source=source, locator=rid,
            content={"claim_id": claim_id, "run_id": rid, "bytes": size,
                     "path": make_ref(out, work),
                     "replacement_run_id": replacement.content.get("run_id"),
                     "run_restarted_id": ev.evidence_id},
            confidence="derived", authority="rule",
            links=(ev.evidence_id, replacement.evidence_id),
        )  # fmt: skip
        store.append_evidence(done)
        cleaned.add(rid)
        out_evs.append(done)
    return out_evs
