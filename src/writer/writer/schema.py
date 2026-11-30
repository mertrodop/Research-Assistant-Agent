"""Typed contracts: what the LLM may return, and the evidence the draft is built from."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

EvidenceKind = Literal["related_work", "summary", "result", "unknown"]


class EvidenceCard(BaseModel):
    """One piece of evidence, created by code from a vault note (never written by the LLM)."""

    id: str
    kind: EvidenceKind
    source: str  # vault-relative path of the note
    locator: str  # heading, claim id or unknown name inside the note
    quote: str  # exact text from the note
    cite_key: str | None = None  # BibTeX key of the paper this evidence belongs to
    fields: dict[str, str] = Field(default_factory=dict)  # values exactly as in the note


# ---- LLM outputs -------------------------------------------------------------------------


class SectionBrief(BaseModel):
    id: str = Field(description="snake_case id, e.g. related_work")
    title: str
    intent: str = Field(description="what this section must say, in one or two sentences")
    evidence_needs: list[str] = Field(
        default_factory=list,
        description="search queries for the vault, or 'reproduction:<paper id>'",
    )
    include_results_table: bool = False


class Outline(BaseModel):
    title: str
    sections: list[SectionBrief]


ToolName = Literal[
    "search", "read_section", "list_reproductions", "read_reproduction", "keep", "finish"
]


class ResearchAction(BaseModel):
    """One ReAct step: a thought, then exactly one tool call."""

    thought: str
    tool: ToolName
    arg: str = ""


class GapDecision(BaseModel):
    section_id: str
    action: Literal["retry", "drop", "mark_missing"]
    new_queries: list[str] = Field(default_factory=list)
    reason: str


class Replan(BaseModel):
    decisions: list[GapDecision]


class SectionDraft(BaseModel):
    latex: str = Field(description="LaTeX body of the section, without the \\section line")


class JudgeFinding(BaseModel):
    section_id: str
    principle: Literal["grounding", "overclaim", "coverage"]
    exact_quote: str
    fix_instruction: str


class JudgeVerdict(BaseModel):
    passes: bool
    findings: list[JudgeFinding] = Field(default_factory=list)


class Lesson(BaseModel):
    failed_step: Literal["plan", "research", "write"]
    lesson: str


# ---- internal ----------------------------------------------------------------------------


class Finding(BaseModel):
    section_id: str | None = None
    level: Literal["section", "compile", "plan"] = "section"
    check: str
    message: str
