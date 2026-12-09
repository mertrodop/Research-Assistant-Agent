"""Persist node: the configure graph's fan-in and its single writer of evidence/events."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from reproducer.domain.unknowns import UnknownOpened
from reproducer.graph.nodes.frozen import ensure_manifest
from reproducer.graph.nodes.subtasks import SUBTASK_KINDS
from reproducer.graph.state import event_key


def persist(state: Mapping[str, Any], deps: Mapping[str, Any]) -> dict[str, Any]:
    """Fan-in, single writer: append evidence (store dedupes by id) and events not already
    stored (an UnknownOpened whose unknown is already open is skipped: first wins).
    Status: configured iff every subtask reported ok; else failure_reason names the first
    failed subtask (by kind) and the first line of its last error. After subtask C succeeded,
    the frozen eval manifest is built from its workflow evidence (once per source)."""
    store = deps["store"]
    ev_written = sum(store.append_evidence(ev) for ev in state.get("evidence", ()))
    stored = store.load_events()
    seen = {event_key(e) for e in stored}
    opened = {e.unknown_id for e in stored if isinstance(e, UnknownOpened)}
    n_events = 0
    for event in state.get("events", ()):
        key = event_key(event)
        if key in seen or (isinstance(event, UnknownOpened) and event.unknown_id in opened):
            continue
        store.append_event(event)
        seen.add(key)
        if isinstance(event, UnknownOpened):
            opened.add(event.unknown_id)
        n_events += 1
    outcomes = state.get("outcomes", ())
    if state.get("out_dir") and any(o.kind == "C" and o.ok for o in outcomes):
        ensure_manifest(Path(state["out_dir"]), store)
    kinds = {o.kind for o in outcomes}
    ok = kinds == set(SUBTASK_KINDS) and all(o.ok for o in outcomes)
    update: dict[str, Any] = {
        "status": "configured" if ok else "configure_failed",
        "evidence_written": ev_written,
        "events_written": n_events,
    }
    if not ok:
        update["failure_reason"] = subtask_failure_reason(outcomes, kinds)
    return update


def subtask_failure_reason(outcomes: Any, kinds: set[str]) -> str:
    """The reason "subtask <kind> failed: <first line of its last error>" of the first failed
    subtask (by kind); a subtask that reported nothing counts as failed."""
    failed = sorted((o for o in outcomes if not o.ok), key=lambda o: o.kind)
    if failed:
        o = failed[0]
        line = o.errors[-1].splitlines()[0] if o.errors and o.errors[-1] else ""
        return f"subtask {o.kind} failed" + (f": {line}" if line else "")
    missing = sorted(set(SUBTASK_KINDS) - kinds)
    return f"subtask {missing[0]} failed: no outcome reported" if missing else "configure failed"
