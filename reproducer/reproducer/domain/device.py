"""D73 device accounting (pure, no IO). A run's GPU utilisation is sampled while it runs
(providers/docker_runner.GpuUsage -> RunResult.gpu_usage). A run whose GPU stayed idle (at
least one sample read, none above the threshold, no failed query) used the CPU: gpu_hours 0,
cpu_hours = wall time, device cpu. Not sampled -> the GPU is assumed used (fail-closed for
the GPU budget). Stored runs are never rewritten: a later device_correction record (rule,
derived) re-labels one run's hours, and every reader goes through run_device()."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from reproducer.domain.evidence import Evidence, make_evidence

DEVICE_CORRECTION_KIND = "device_correction"
RUN_KINDS = ("notebook_run", "run_result")


def gpu_idle(usage: Mapping[str, Any] | None) -> bool:
    """The sampled GPU stayed idle the whole run (see the module docstring)."""
    return bool(usage) and bool(usage.get("idle")) and not usage.get("failed")  # type: ignore[union-attr]


def device_fields(duration_s: float, usage: Mapping[str, Any] | None) -> dict[str, Any]:
    """Additive run-record fields: {device, gpu_hours, cpu_hours, gpu_usage}."""
    hours = round(max(0.0, duration_s) / 3600.0, 4)
    idle = gpu_idle(usage)
    return {"device": "cpu" if idle else "gpu", "gpu_hours": 0.0 if idle else hours,
            "cpu_hours": hours if idle else 0.0,
            **({"gpu_usage": dict(usage)} if usage else {})}  # fmt: skip


def device_correction_evidence(run: Evidence, reason: str, *, source: str) -> Evidence:
    """Re-label a stored run's GPU hours as CPU hours (the run record stays as it is)."""
    if run.kind not in RUN_KINDS:
        raise ValueError(f"{run.evidence_id[:12]} is a {run.kind}, not a run record")
    was = float(run.content.get("gpu_hours") or 0.0)
    return make_evidence(
        kind=DEVICE_CORRECTION_KIND, source=source,
        locator=f"device_correction:{run.content.get('run_id')}",
        content={"run_id": run.content.get("run_id"), "run_evidence_id": run.evidence_id,
                 "device": "cpu", "gpu_hours": 0.0, "cpu_hours": round(was, 4),
                 "was_gpu_hours": round(was, 4), "reason": reason},
        confidence="derived", authority="rule", links=(run.evidence_id,),
    )  # fmt: skip


def corrections(evidence: Iterable[Evidence]) -> dict[str, Mapping[str, Any]]:
    """run_id -> the newest device_correction content."""
    out: dict[str, Mapping[str, Any]] = {}
    for ev in evidence:
        if ev.kind == DEVICE_CORRECTION_KIND:
            out[str(ev.content.get("run_id"))] = ev.content
    return out


def run_device(run: Evidence, fixes: Mapping[str, Mapping[str, Any]]) -> tuple[str, float, float]:
    """(device, gpu_hours, cpu_hours) of a run record, after any correction. A record
    written before D73 (no device field) counts as gpu."""
    c = run.content
    fix = fixes.get(str(c.get("run_id")))
    if fix is not None:
        return str(fix["device"]), float(fix["gpu_hours"]), float(fix["cpu_hours"])
    gpu = c.get("gpu_hours")
    gpu_h = float(gpu) if isinstance(gpu, (int, float)) else 0.0
    return str(c.get("device") or "gpu"), gpu_h, float(c.get("cpu_hours") or 0.0)


def device_totals(evidence: Iterable[Evidence]) -> tuple[float, float, str]:
    """(gpu_hours, cpu_hours, device) over every run record, each run_id once (a shared run
    and the pre-plan notebook_run its results reuse: one execution), after corrections.
    device: gpu | cpu | gpu+cpu | '-' (no runs)."""
    evs = list(evidence)
    fixes = corrections(evs)
    seen: set[str] = set()
    gpu = cpu = 0.0
    devices: set[str] = set()
    for ev in evs:
        if ev.kind not in RUN_KINDS:
            continue
        rid = str(ev.content.get("run_id"))
        if rid in seen:
            continue
        seen.add(rid)
        dev, g, c = run_device(ev, fixes)
        gpu, cpu = gpu + g, cpu + c
        devices.add(dev)
    label = "+".join(d for d in ("gpu", "cpu") if d in devices) or "-"
    return round(gpu, 4), round(cpu, 4), label
