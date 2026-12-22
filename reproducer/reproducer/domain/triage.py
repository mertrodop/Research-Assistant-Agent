"""Triage (D58): a spec with no code link or no result claim never reaches configure or an LLM.

    code_links=[]  -> blocked (no_code_link)
    claims=[]      -> no_reproducible_claims (takes precedence; no_code_link is added as a
                      second reason when the links are empty too)

`ingest_spec` calls `triage_spec` right after validating the spec and ends the graph with
status "triaged". The same vocabulary labels the eval set's gold outcomes (evals/<paper>/
expected.json, `ExpectedOutcome`): how a paper and each of its claims should end. Pure: no IO.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator
from typing_extensions import Self

from reproducer.domain.contracts import ReproSpec

TriageReason = Literal[
    "no_code_link",
    "api_model_required",
    "dataset_not_public",
    "repo_mismatch",
    "compute_out_of_reach",
    "no_reproducible_claims",
    "runnable",
]
PaperOutcome = Literal["runnable", "blocked", "no_reproducible_claims"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Triage(_Frozen):
    outcome: PaperOutcome
    reasons: tuple[TriageReason, ...]
    text: str


def triage_spec(spec: ReproSpec) -> Triage | None:
    """The code-decided triage stop for a spec, or None when it may go on to configure."""
    no_code = not spec.code_links
    if not spec.claims:
        reasons: tuple[TriageReason, ...] = ("no_reproducible_claims",)
        reasons += ("no_code_link",) if no_code else ()
        return Triage(outcome="no_reproducible_claims", reasons=reasons,
                      text="the spec has no result claim to reproduce"
                           + (" and no code link" if no_code else ""))  # fmt: skip
    if no_code:
        return Triage(
            outcome="blocked",
            reasons=("no_code_link",),
            text=f"no code link for {len(spec.claims)} claim(s): nothing to run",
        )
    return None


class ExpectedOutcome(_Frozen):
    """Gold labels of an eval paper (evals/<paper>/expected.json)."""

    paper_outcome: PaperOutcome
    reasons: tuple[TriageReason, ...]
    per_claim: dict[str, TriageReason]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.paper_outcome == "runnable" and set(self.reasons) - {"runnable"}:
            raise ValueError(f"runnable paper with blocking reasons {list(self.reasons)}")
        if self.paper_outcome == "blocked" and not set(self.reasons) - {"runnable"}:
            raise ValueError("blocked paper needs at least one blocking reason")
        if self.paper_outcome == "no_reproducible_claims" and self.per_claim:
            raise ValueError("no_reproducible_claims paper must list no claims")
        return self

    def check_spec(self, spec: ReproSpec) -> list[str]:
        """Problems between these labels and the paper's spec: claim ids must match exactly."""
        ids = {c.claim_id for c in spec.claims}
        out = []
        if missing := sorted(ids - set(self.per_claim)):
            out.append(f"spec claims without an expected outcome: {missing}")
        if extra := sorted(set(self.per_claim) - ids):
            out.append(f"expected outcomes for claims not in the spec: {extra}")
        t = triage_spec(spec)
        if t is not None and t.outcome != self.paper_outcome:
            out.append(f"triage says {t.outcome} ({', '.join(t.reasons)}), "
                       f"expected {self.paper_outcome}")  # fmt: skip
        return out
