"""OfflinePolicy: a deterministic stand-in for the LLM, so the whole graph runs without an
API key (demo, CI). It reads the structured `ctx` each node passes and follows fixed rules.
It is not a language model: the prose is template text, and the judge always passes."""

from __future__ import annotations

import re
from typing import Any, TypeVar

from pydantic import BaseModel

from writer.llm import BaseLLM
from writer.schema import (JudgeVerdict, Lesson, Outline, Replan, ResearchAction, SectionBrief,
                           SectionDraft, GapDecision)

T = TypeVar("T", bound=BaseModel)
_HANDLE_RE = re.compile(r"^\d+\. \[\w+\] (.+?) :: ", re.M)


class OfflinePolicy(BaseLLM):
    name = "offline policy (no LLM)"

    def structured(self, schema: type[T], *, task: str, system: str, user: str,
                   ctx: dict[str, Any] | None = None) -> T:
        self.check_budget()
        self.usage.add(task, 0, 0)
        ctx = ctx or {}
        out = getattr(self, f"_{task}")(ctx)
        return out if isinstance(out, schema) else schema.model_validate(out)

    # ---- plan ------------------------------------------------------------------------------

    def _plan(self, ctx: dict) -> Outline:
        inv = ctx["inventory"]
        reps = inv.get("reproductions", [])
        rep = reps[0] if reps else None
        title_words = rep["paper_title"] if rep and rep.get("paper_title") else ctx["goal"]
        secs = [SectionBrief(id="abstract", title="Abstract",
                             intent="Summarise what this draft reports and where its evidence comes from."),
                SectionBrief(id="introduction", title="Introduction",
                             intent="Introduce the paper whose results are reproduced and why reproduction matters.",
                             evidence_needs=[title_words, "replicate research agents"]),
                SectionBrief(id="related_work", title="Related Work",
                             intent="Summarise work on evaluating AI agents that replicate research.",
                             evidence_needs=["replication benchmark rubric judge"])]
        if rep:
            secs += [SectionBrief(id="results", title="Reproduction Results",
                                  intent="Report every reproduced claim against the paper value and its verdict.",
                                  evidence_needs=[f"reproduction:{rep['id']}"], include_results_table=True),
                     SectionBrief(id="limitations", title="Limitations",
                                  intent="List the open unknowns and assumptions of the reproduction.",
                                  evidence_needs=[f"reproduction:{rep['id']}"])]
        return Outline(title=ctx["goal"][:120], sections=secs)

    # ---- research (fixed script per need, driven by the observations) ----------------------

    def _research(self, ctx: dict) -> ResearchAction:
        sec = ctx["section"]
        history = ctx["history"]
        script: list[tuple[str, str]] = []
        for need in sec["evidence_needs"]:
            if need.startswith("reproduction:"):
                script += [("read_reproduction", need.split(":", 1)[1]), ("keep_rep", "")]
            else:
                script += [("search", need), ("read_top", ""), ("keep_top", "")]
        pos = len(history)
        if pos >= len(script):
            return ResearchAction(thought="All suggested queries are done.", tool="finish")
        tool, arg = script[pos]
        last = history[-1] if history else None
        if tool == "read_top":
            done = {h["arg"] for h in history if h["tool"] == "read_section"}
            handles = [h for h in _HANDLE_RE.findall(last["obs"] if last else "") if h not in done]
            if not handles:
                return ResearchAction(thought="Search found nothing new.", tool="finish")
            return ResearchAction(thought="Read the best hit.", tool="read_section", arg=handles[0])
        if tool == "keep_top":
            cands = [c for c, _ in ctx["last_candidates"]][:2]
            if not cands:
                return ResearchAction(thought="Nothing to keep.", tool="finish")
            return ResearchAction(thought="Keep the first two paragraphs.", tool="keep", arg=",".join(cands))
        if tool == "keep_rep":
            want = "unknown" if "limit" in sec["id"] else "result"
            cands = [c for c, k in ctx["last_candidates"] if k == want]
            if not cands:
                return ResearchAction(thought=f"No {want} cards.", tool="finish")
            return ResearchAction(thought=f"Keep the {want} cards.", tool="keep", arg=",".join(cands))
        return ResearchAction(thought=f"Look up '{arg}'.", tool=tool, arg=arg)

    def _replan(self, ctx: dict) -> Replan:
        return Replan(decisions=[GapDecision(section_id=g["id"], action="mark_missing",
                                             reason="the vault has no evidence for this section")
                                 for g in ctx["gaps"]])

    # ---- write -----------------------------------------------------------------------------

    def _write(self, ctx: dict) -> SectionDraft:
        sec, cards = ctx["section"], ctx["cards"]
        if sec["id"] == "abstract":
            return SectionDraft(latex="This draft was assembled by the writer agent from the team "
                                      "vault only: related-work notes and reproduction results. "
                                      "Every citation and number below is taken from a vault note.")
        parts: list[str] = []
        if ctx.get("has_table"):
            parts.append("Table~\\ref{tab:results} lists the reproduced claims.")
        by_key: dict[str, list[dict]] = {}
        for c in cards:
            if c["kind"] in ("related_work", "summary"):
                by_key.setdefault(c["cite_key"] or "", []).append(c)
        for key, group in by_key.items():
            ids = ",".join(c["id"] for c in group)
            heads = ", ".join(dict.fromkeys(re.sub(r"[\d.]+\s*", "", c["locator"]).strip().lower()
                                            for c in group))
            parts.append(f"The vault notes on this work ({heads}) are relevant here \\vcite{{{ids}}}.")
        for c in cards:
            f = c["fields"]
            if c["kind"] == "result":
                s = f"For {f.get('setting', c['locator'])}, the paper reports \\val{{{c['id']}.paper}}"
                if "ours" in f:
                    s += (f" and our run obtains \\val{{{c['id']}.ours}}, which is "
                          f"{f.get('verdict_text', 'unknown')}")
                else:
                    s += ", and our reproduction has no completed run"
                s += f" (status {f.get('status')}, fidelity {f.get('fidelity')}) \\vcite{{{c['id']}}}."
                parts.append(s)
            elif c["kind"] == "unknown":
                s = f"The reproduction leaves {f.get('unknown', c['locator'])} {f.get('status', 'open')}"
                if f.get("assumed"):
                    s += f", assuming \\val{{{c['id']}.assumed}}"
                parts.append(s + ".")
        return SectionDraft(latex="\n\n".join(parts) or "\\missing{no usable evidence}")

    def _revise(self, ctx: dict) -> SectionDraft:
        draft = re.sub(r"(?<![\w\-.\\{])\d+(?:[.,]\d+)?(?![\w\-]|\.\d)", "", ctx["draft"])
        return SectionDraft(latex=draft)

    def _compile_fix(self, ctx: dict) -> SectionDraft:
        return SectionDraft(latex=ctx["draft"])

    def _judge(self, ctx: dict) -> JudgeVerdict:
        return JudgeVerdict(passes=True)

    def _reflect(self, ctx: dict) -> Lesson:
        return Lesson(failed_step="write", lesson="Keep sections to what the evidence cards state.")
