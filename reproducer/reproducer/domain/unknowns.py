"""Unknowns: setup details not stated by paper or repo.

Event-sourced and append-only. An Unknown is never guessed: it is resolved only by
observed/derived evidence from a trusted authority. Assumptions let a run proceed but do not
resolve the Unknown (the ledger later marks such claims fidelity=inferred).
Pure domain: no file, network or subprocess IO.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator
from typing_extensions import Self

from reproducer.domain.contracts import ReproSpec, ResultClaim
from reproducer.domain.evidence import Evidence, make_evidence

UNKNOWN_PREFIX = "unk:"
RESOLVING_CONFIDENCE = frozenset({"observed", "derived"})
RESOLVING_AUTHORITY = frozenset({"paper", "repo", "execution", "human"})
# Never resolve, whatever their confidence: llm (proposals) and rule (deterministic code
# decisions such as env plans; they choose a value to proceed with -> Assumption only).
NON_RESOLVING_AUTHORITY = frozenset({"llm", "rule"})


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def unknown_id_for(name: str) -> str:
    return UNKNOWN_PREFIX + name


# --- Events --------------------------------------------------------------------------------


class UnknownOpened(_Frozen):
    event: Literal["opened"] = "opened"
    unknown_id: str
    name: str
    claim_ids: tuple[str, ...] = ()  # empty = global
    evidence_id: str  # the paper_setup evidence with value None

    @model_validator(mode="after")
    def _check_id(self) -> Self:
        if self.unknown_id != unknown_id_for(self.name):
            raise ValueError(f"unknown_id {self.unknown_id!r} != {unknown_id_for(self.name)!r}")
        return self


class UnknownResolved(_Frozen):
    """Build via resolve(...) so the evidence policy is enforced."""

    event: Literal["resolved"] = "resolved"
    unknown_id: str
    value: str
    evidence_id: str


class Assumption(_Frozen):
    """Inferred / LLM-proposed value. Does NOT resolve the Unknown."""

    event: Literal["assumption"] = "assumption"
    unknown_id: str
    value: str
    evidence_id: str


UnknownEvent = Annotated[
    Union[UnknownOpened, UnknownResolved, Assumption],  # noqa: UP007
    Field(discriminator="event"),
]
_EVENT_ADAPTER: TypeAdapter[UnknownEvent] = TypeAdapter(UnknownEvent)


def event_from_jsonl_line(line: str) -> UnknownOpened | UnknownResolved | Assumption:
    """Parse one JSONL line into the event type named by its `event` field."""
    return _EVENT_ADAPTER.validate_json(line.strip())


# --- Resolution policy ---------------------------------------------------------------------


def _check_resolving_evidence(evidence: Evidence) -> None:
    if evidence.kind == "llm_proposal":
        raise ValueError(f"evidence {evidence.evidence_id}: llm_proposal cannot resolve an unknown")
    if evidence.authority in NON_RESOLVING_AUTHORITY:
        raise ValueError(
            f"evidence {evidence.evidence_id}: {evidence.authority!r} authority cannot resolve "
            "an unknown (record an Assumption instead)"
        )
    if evidence.confidence not in RESOLVING_CONFIDENCE:
        raise ValueError(
            f"evidence {evidence.evidence_id} has confidence {evidence.confidence!r}; "
            f"resolution requires one of {sorted(RESOLVING_CONFIDENCE)}"
        )
    if evidence.authority not in RESOLVING_AUTHORITY:
        raise ValueError(
            f"evidence {evidence.evidence_id} has authority {evidence.authority!r}; "
            f"resolution requires one of {sorted(RESOLVING_AUTHORITY)}"
        )


def resolve(opened: UnknownOpened, evidence: Evidence, value: str) -> UnknownResolved:
    """Resolve an Unknown; raises ValueError unless the evidence is observed/derived and
    comes from paper/repo/execution/human (llm and rule authority never resolve)."""
    _check_resolving_evidence(evidence)
    return UnknownResolved(
        unknown_id=opened.unknown_id, value=value, evidence_id=evidence.evidence_id
    )


# --- Fold ----------------------------------------------------------------------------------


class UnknownState(_Frozen):
    name: str
    claim_ids: tuple[str, ...]
    status: Literal["open", "resolved"]
    value: str | None = None
    resolved_by: str | None = None
    assumptions: tuple[Assumption, ...] = ()


def fold_unknowns(
    events: Iterable[UnknownOpened | UnknownResolved | Assumption],
    evidence: Mapping[str, Evidence],
) -> dict[str, UnknownState]:
    """Fold events (in order) into per-unknown state.

    Raises ValueError on: evidence_id missing from the index; Resolved/Assumption for an
    unopened unknown; a Resolved whose evidence fails the resolve() policy; a second Resolved
    with a different value (conflict -> needs human); an Assumption for an already-resolved
    unknown; a re-Open differing from the first.

    A Resolved whose evidence a human retracted (answer_retracted evidence naming it in
    "retracts") is skipped: the Unknown stays (or is again) open. Nothing is edited; the
    retraction is one more appended record.
    """
    retracted = {str(e.content.get("retracts")) for e in evidence.values()
                 if e.kind == "answer_retracted"}  # fmt: skip
    opened: dict[str, UnknownOpened] = {}
    states: dict[str, UnknownState] = {}
    for ev in events:
        if ev.evidence_id not in evidence:
            raise ValueError(
                f"{ev.event} event for {ev.unknown_id!r} references unknown "
                f"evidence_id {ev.evidence_id!r}"
            )
        if isinstance(ev, UnknownOpened):
            prior = opened.get(ev.unknown_id)
            if prior is None:
                opened[ev.unknown_id] = ev
                states[ev.unknown_id] = UnknownState(
                    name=ev.name, claim_ids=ev.claim_ids, status="open"
                )
            elif prior != ev:
                raise ValueError(f"conflicting re-open of {ev.unknown_id!r}")
            continue

        state = states.get(ev.unknown_id)
        if state is None:
            raise ValueError(f"{ev.event} event for unopened unknown {ev.unknown_id!r}")

        if isinstance(ev, UnknownResolved):
            if ev.evidence_id in retracted:
                continue
            _check_resolving_evidence(evidence[ev.evidence_id])
            if state.status == "resolved":
                if state.value != ev.value:
                    raise ValueError(
                        f"conflicting resolution for {ev.unknown_id!r}: "
                        f"{state.value!r} vs {ev.value!r} (needs human)"
                    )
                continue  # idempotent; keep first resolved_by
            states[ev.unknown_id] = state.model_copy(
                update={"status": "resolved", "value": ev.value, "resolved_by": ev.evidence_id}
            )
        else:  # Assumption
            if state.status == "resolved":
                raise ValueError(
                    f"unknown already resolved; assumption not allowed ({ev.unknown_id!r})"
                )
            states[ev.unknown_id] = state.model_copy(
                update={"assumptions": (*state.assumptions, ev)}
            )
    return states


# --- Spec -> evidence ----------------------------------------------------------------------


def contradiction_note(
    claim: ResultClaim, value: float, claims: Sequence[ResultClaim]
) -> str | None:
    """D60, code-derived: the prose value is another claim's value in the same table (same
    metric and dataset): '37.04 equals ST-Ra-Rand+Edit in Table 2; likely a label typo in the
    prose.' The label is that claim's setting up to its first ' ('."""
    other = next((o for o in claims if o.claim_id != claim.claim_id and o.value == value
                  and o.location == claim.location and o.metric == claim.metric
                  and o.dataset == claim.dataset), None)  # fmt: skip
    if other is None:
        return None
    label = (other.setting or other.claim_id).split(" (")[0]
    return f"{value:g} equals {label} in {other.location}; likely a label typo in the prose."


def spec_to_evidence(
    spec: ReproSpec, source: str
) -> tuple[tuple[Evidence, ...], tuple[UnknownOpened, ...]]:
    """One paper_claim per ResultClaim, one paper_setup per SetupField, and one
    UnknownOpened (global, claim_ids=()) per SetupField with value None. D60: each claim
    contradiction becomes a paper_contradiction record linked to its paper_claim (the
    paper_claim content leaves contradictions out, so its id is what it always was)."""
    records: list[Evidence] = []
    unknowns: list[UnknownOpened] = []
    for claim in spec.claims:
        claim_ev = make_evidence(
            kind="paper_claim",
            source=source,
            locator=claim.location,
            content=claim.model_dump(mode="json", exclude={"location", "contradictions"}),
            # D59: a value read off a figure (quote None) is derived, not observed
            confidence="derived" if claim.from_figure else "observed",
            authority="paper",
        )
        records.append(claim_ev)
        for c in claim.contradictions:
            content = {
                "claim_id": claim.claim_id,
                "quote": c.quote,
                "value": c.value,
                "claim_value": claim.value,
                "claim_location": claim.location,
            }
            if (note := contradiction_note(claim, c.value, spec.claims)) is not None:
                content["note"] = note
            records.append(make_evidence(
                kind="paper_contradiction", source=source, locator=c.location, content=content,
                confidence="observed", authority="paper", links=(claim_ev.evidence_id,),
            ))  # fmt: skip
    for field in spec.setup:
        ev = make_evidence(
            kind="paper_setup",
            source=source,
            locator=field.location,
            content={"name": field.name, "value": field.value, "quote": field.quote},
            confidence="observed",
            authority="paper",
        )
        records.append(ev)
        if field.value is None:
            unknowns.append(
                UnknownOpened(
                    unknown_id=unknown_id_for(field.name),
                    name=field.name,
                    claim_ids=(),
                    evidence_id=ev.evidence_id,
                )
            )
    return tuple(records), tuple(unknowns)
