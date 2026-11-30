"""The writer agent: a LangGraph state graph.

  load_memory -> plan --(plan gate fails, retry)--> plan
                  |
               research (ReAct per section) --(gaps)--> replan --(retry)--> research
                  |                                       |
                write  <----------------------------------+
                  |
               assemble -> check --(compile error)--> compile_fix -> assemble
                             |   --(code findings)--> revise -> assemble
                           judge --(findings)--> revise
                             |   --(most sections fail)--> reflect (lesson) -> plan
                          finalize

Every loop is bounded by `Limits`; when a bound or the token budget trips, the run ends in
finalize with what it has, and report.md says what failed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from writer import prompts as P
from writer.bib import bibtex_entry, cite_key
from writer.config import Settings
from writer.latex import Document, build_document, compile_pdf, latex_escape, resolve, results_table, sanitize
from writer.ledger import Ledger
from writer.llm import BaseLLM, BudgetExceeded, LLMError
from writer.memory import Memory
from writer.schema import (EvidenceCard, Finding, JudgeVerdict, Lesson, Outline, Replan,
                           ResearchAction, SectionBrief, SectionDraft)
from writer.tools import ResearchTools
from writer.validate import check_outline, check_section
from writer.vault import Vault


class WState(TypedDict, total=False):
    goal: str
    trial: int
    lessons: list[str]
    outline: dict | None
    plan_attempts: int
    plan_errors: list[str]
    pending: list[str]
    evidence: dict[str, list[str]]
    replans: int
    missing: dict[str, str]
    drafts: dict[str, str]
    findings: list[dict]
    compile_attempts: int
    revisions: int
    compiled: bool | None
    judge_passed: bool | None
    stop_reason: str


@dataclass
class Run:
    settings: Settings
    vault: Vault
    llm: BaseLLM
    log: Callable[[str], None] = print
    ledger: Ledger = field(default_factory=Ledger)
    trace: list[dict] = field(default_factory=list)
    doc: Document | None = None
    source_map: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.tools = ResearchTools(self.vault, self.ledger, self.settings.limits.obs_chars)
        self.memory = Memory(self.settings.memory_dir)

    def event(self, node: str, msg: str, **data: Any) -> None:
        self.trace.append({"t": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "node": node, "msg": msg, **data})
        self.log(f"[{node}] {msg}")


def _outline(state: WState) -> Outline:
    return Outline.model_validate(state["outline"])


def fallback_outline(goal: str, inventory: dict) -> Outline:
    """Used when the planner fails the plan gate every time (graceful degradation)."""
    secs = [SectionBrief(id="introduction", title="Introduction",
                         intent="State the goal of this report and the papers it builds on.",
                         evidence_needs=[goal]),
            SectionBrief(id="related_work", title="Related Work",
                         intent="Summarise the related work found in the vault.",
                         evidence_needs=[goal, "related work"])]
    for rep in inventory.get("reproductions", [])[:1]:
        secs.append(SectionBrief(id="results", title="Reproduction Results",
                                 intent="Report each reproduced claim against the paper value.",
                                 evidence_needs=[f"reproduction:{rep['id']}"],
                                 include_results_table=True))
    return Outline(title=goal[:120], sections=secs)


def build_graph(run: Run):
    L = run.settings.limits
    llm = run.llm

    def guarded(name: str, fn: Callable[[WState], dict]) -> Callable[[WState], dict]:
        def node(state: WState) -> dict:
            if state.get("stop_reason") and name != "finalize":
                return {}
            try:
                return fn(state)
            except BudgetExceeded as e:
                run.event(name, f"circuit breaker: {e}")
                return {"stop_reason": f"token budget exceeded in {name}"}
            except LLMError as e:
                run.event(name, f"LLM failure: {e}")
                return {"stop_reason": f"LLM failure in {name}: {e}"}
        return node

    def cards_of(state: WState, sid: str) -> list[EvidenceCard]:
        return [c for c in (run.ledger.get(i) for i in state.get("evidence", {}).get(sid, [])) if c]

    # ---- nodes ---------------------------------------------------------------------------

    def load_memory(state: WState) -> dict:
        lessons = run.memory.lessons(state["goal"])
        run.event("load_memory", f"{len(lessons)} lesson(s) from earlier runs")
        return {"trial": 1, "lessons": lessons, "plan_attempts": 0, "plan_errors": [],
                "evidence": {}, "replans": 0, "missing": {}, "drafts": {}, "findings": [],
                "compile_attempts": 0, "revisions": 0, "compiled": None, "judge_passed": None}

    def plan(state: WState) -> dict:
        inv = run.vault.inventory()
        attempt = state.get("plan_attempts", 0) + 1
        outline, problems = None, []
        try:
            outline = llm.structured(
                Outline, task="plan", system=P.PLAN_SYSTEM,
                user=P.plan_user(state["goal"], inv, state.get("lessons", []),
                                 state.get("plan_errors", []), L.max_sections),
                ctx={"goal": state["goal"], "inventory": inv, "attempt": attempt,
                     "lessons": state.get("lessons", []), "errors": state.get("plan_errors", [])})
            problems = check_outline(outline, L.max_sections)
        except BudgetExceeded:
            raise
        except LLMError as e:
            problems = [str(e)]
        if not problems:
            run.event("plan", f"outline accepted (attempt {attempt}): "
                      + ", ".join(s.id for s in outline.sections))
        elif attempt < L.plan_attempts:
            run.event("plan", f"plan gate rejected attempt {attempt}: {'; '.join(problems)}")
            return {"outline": None, "plan_attempts": attempt, "plan_errors": problems}
        else:
            outline = fallback_outline(state["goal"], inv)
            run.event("plan", f"plan gate failed {attempt} times; using fallback outline")
        return {"outline": outline.model_dump(), "plan_attempts": attempt, "plan_errors": [],
                "pending": [s.id for s in outline.sections if s.id != "abstract"]}

    def react(state: WState, sec: SectionBrief) -> list[str]:
        """One bounded ReAct loop for one section."""
        history: list[dict] = []
        kept: list[str] = []
        seen: set[tuple[str, str]] = set()
        errors = 0
        system = P.research_system(ResearchTools.DESCRIPTION, L.cards_per_section)
        for step in range(L.research_steps):
            last = history[-1]["candidates"] if history else []
            try:
                act = llm.structured(
                    ResearchAction, task="research", system=system,
                    user=P.research_user(state["goal"], sec, _scratchpad(history, L.keep_last_obs),
                                         kept, L.research_steps - step),
                    ctx={"section": sec.model_dump(), "step": step, "history": history,
                         "kept": kept, "last_candidates": [(c, run.ledger.get(c).kind) for c in last]})
            except BudgetExceeded:
                raise
            except LLMError as e:  # one bad call ends this section's research, not the run
                run.event("research", f"{sec.id}: LLM failure, research stopped: {e}")
                break
            if act.tool == "finish":
                run.event("research", f"{sec.id}: finish after {step} step(s): {act.thought[:100]}")
                break
            key = (act.tool, act.arg.strip().lower())
            if key in seen:
                run.event("research", f"{sec.id}: repeated {act.tool}({act.arg!r}); stopping")
                break
            seen.add(key)
            obs = run.tools.run(act.tool, act.arg)
            for cid in obs.kept:
                if cid not in kept and len(kept) < L.cards_per_section:
                    kept.append(cid)
            errors = errors + 1 if obs.error else 0
            history.append({"thought": act.thought, "tool": act.tool, "arg": act.arg,
                            "obs": obs.text, "candidates": obs.candidates})
            run.event("research", f"{sec.id}: {act.tool}({act.arg[:60]!r}) -> "
                      f"{obs.text.splitlines()[0][:90] if obs.text else ''}",
                      section=sec.id, tool=act.tool, arg=act.arg, error=obs.error)
            if errors >= L.research_errors:
                run.event("research", f"{sec.id}: {errors} tool errors in a row; stopping")
                break
        else:
            run.event("research", f"{sec.id}: step limit {L.research_steps} reached")
        return kept

    def research(state: WState) -> dict:
        outline = _outline(state)
        evidence = dict(state.get("evidence", {}))
        for sid in state.get("pending", []):
            sec = next(s for s in outline.sections if s.id == sid)
            evidence[sid] = react(state, sec)
            run.event("research", f"{sid}: kept {evidence[sid] or 'nothing'}")
        return {"evidence": evidence, "pending": []}

    def gaps_of(state: WState) -> list[SectionBrief]:
        return [s for s in _outline(state).sections
                if s.id != "abstract" and not state.get("evidence", {}).get(s.id)
                and s.id not in state.get("missing", {})]

    def replan(state: WState) -> dict:
        gaps = gaps_of(state)
        try:
            decision = llm.structured(
                Replan, task="replan", system=P.REPLAN_SYSTEM,
                user=json.dumps({"goal": state["goal"], "inventory": run.vault.inventory(),
                                 "sections_without_evidence": [g.model_dump() for g in gaps]},
                                indent=1),
                ctx={"gaps": [g.model_dump() for g in gaps], "inventory": run.vault.inventory()})
        except BudgetExceeded:
            raise
        except LLMError as e:  # default route: every gap becomes a visible missing box
            run.event("replan", f"LLM failure, marking gaps missing: {e}")
            decision = Replan(decisions=[])
        outline = _outline(state)
        missing = dict(state.get("missing", {}))
        pending: list[str] = []
        by_id = {d.section_id: d for d in decision.decisions}
        for g in gaps:
            d = by_id.get(g.id)
            if d is None or d.action == "mark_missing" or (d.action == "retry" and not d.new_queries):
                missing[g.id] = d.reason if d else "no evidence found in the vault"
                run.event("replan", f"{g.id}: mark missing ({missing[g.id][:80]})")
            elif d.action == "drop":
                outline.sections = [s for s in outline.sections if s.id != g.id]
                run.event("replan", f"{g.id}: dropped ({d.reason[:80]})")
            else:
                for s in outline.sections:
                    if s.id == g.id:
                        s.evidence_needs = d.new_queries
                pending.append(g.id)
                run.event("replan", f"{g.id}: retry with {d.new_queries}")
        return {"outline": outline.model_dump(), "missing": missing, "pending": pending,
                "replans": state.get("replans", 0) + 1}

    def write(state: WState) -> dict:
        outline = _outline(state)
        missing = dict(state.get("missing", {}))
        drafts: dict[str, str] = {}
        all_ids = list(dict.fromkeys(i for ids in state.get("evidence", {}).values() for i in ids))
        for sec in outline.sections:
            cards = ([run.ledger.get(i) for i in all_ids[:10]] if sec.id == "abstract"
                     else cards_of(state, sec.id))
            if sec.id != "abstract" and not cards and sec.id not in missing:
                missing[sec.id] = "no evidence for this section was found in the vault"
            if sec.id in missing:
                drafts[sec.id] = f"\\missing{{{latex_escape(missing[sec.id])}}}"
                run.event("write", f"{sec.id}: missing-input box")
                continue
            table_cards = [c for c in cards if c.kind == "result"] if sec.include_results_table else []
            note = (f"A results table built by code from cards {', '.join(c.id for c in table_cards)} "
                    "appears at the top of this section as Table~\\ref{tab:results}; refer to it."
                    if table_cards else "")
            try:
                draft = llm.structured(
                    SectionDraft, task="write", system=P.WRITE_SYSTEM,
                    user=P.write_user(state["goal"], sec, cards, note, state.get("lessons", [])),
                    ctx={"section": sec.model_dump(), "cards": [c.model_dump() for c in cards],
                         "has_table": bool(table_cards)})
            except BudgetExceeded:
                raise
            except LLMError as e:
                missing[sec.id] = "this section could not be written (model failure)"
                drafts[sec.id] = f"\\missing{{{latex_escape(missing[sec.id])}}}"
                run.event("write", f"{sec.id}: LLM failure, missing-input box: {e}")
                continue
            drafts[sec.id] = draft.latex
            run.event("write", f"{sec.id}: {len(draft.latex)} chars from {len(cards)} card(s)")
        return {"drafts": drafts, "missing": missing}

    def assemble(state: WState) -> dict:
        _assemble(run, state)
        return {}

    def check(state: WState) -> dict:
        findings: list[Finding] = []
        for sid, body in state.get("drafts", {}).items():
            findings += check_section(sid, sanitize(body), run.ledger)
        compiled = None
        if run.settings.compile and run.doc is not None:
            compiled, cf = compile_pdf(run.settings.out_dir, run.doc)
            if compiled is None:
                run.event("check", "latexmk not found: compile skipped")
            else:
                findings += cf
        run.event("check", f"{len(findings)} finding(s)"
                  + (f"; compiled={compiled}" if compiled is not None else "")
                  + "".join(f"\n    - {f.section_id}: {f.check}: {f.message[:120]}" for f in findings))
        return {"findings": [f.model_dump() for f in findings], "compiled": compiled}

    def compile_fix(state: WState) -> dict:
        drafts = dict(state["drafts"])
        errs: dict[str, list[str]] = {}
        for f in state["findings"]:
            if f["level"] == "compile" and f["section_id"] in drafts:
                errs.setdefault(f["section_id"], []).append(f["message"])
        for sid, messages in errs.items():
            fixed = llm.structured(SectionDraft, task="compile_fix", system=P.COMPILE_FIX_SYSTEM,
                                   user=P.compile_fix_user(drafts[sid], messages),
                                   ctx={"draft": drafts[sid], "errors": messages})
            drafts[sid] = fixed.latex
            run.event("compile_fix", f"{sid}: patched for {len(messages)} error(s)")
        return {"drafts": drafts, "compile_attempts": state.get("compile_attempts", 0) + 1}

    def revise(state: WState) -> dict:
        outline = _outline(state)
        drafts = dict(state["drafts"])
        by_sec: dict[str, list[str]] = {}
        for f in state["findings"]:
            if f["level"] == "section" and f["section_id"] in drafts and f["section_id"] not in state.get("missing", {}):
                by_sec.setdefault(f["section_id"], []).append(f"{f['check']}: {f['message']}")
        for sid, msgs in by_sec.items():
            sec = next(s for s in outline.sections if s.id == sid)
            cards = cards_of(state, sid) if sid != "abstract" else [
                c for c in (run.ledger.get(i) for ids in state["evidence"].values() for i in ids) if c][:10]
            new = llm.structured(SectionDraft, task="revise", system=P.REVISE_SYSTEM,
                                 user=P.revise_user(sec, drafts[sid], msgs, cards),
                                 ctx={"section": sec.model_dump(), "draft": drafts[sid],
                                      "findings": msgs, "cards": [c.model_dump() for c in cards]})
            drafts[sid] = new.latex
            run.event("revise", f"{sid}: revised for {len(msgs)} finding(s)")
        return {"drafts": drafts, "revisions": state.get("revisions", 0) + 1}

    def judge(state: WState) -> dict:
        outline = _outline(state)
        items = [(s, state["drafts"][s.id], cards_of(state, s.id)) for s in outline.sections
                 if s.id in state["drafts"] and s.id not in state.get("missing", {})]
        try:
            verdict = llm.structured(JudgeVerdict, task="judge", system=P.JUDGE_SYSTEM,
                                     user=P.judge_user(items),
                                     ctx={"sections": [(s.id, d) for s, d, _ in items]})
        except BudgetExceeded:
            raise
        except LLMError as e:  # the draft passed the code checks; it is kept, unjudged
            run.event("judge", f"LLM failure, draft left unjudged: {e}")
            return {"findings": [], "judge_passed": None}
        ids = {s.id for s, _, _ in items}
        findings = [Finding(section_id=f.section_id, check=f"judge:{f.principle}",
                            message=f'"{f.exact_quote[:150]}" -> {f.fix_instruction}')
                    for f in verdict.findings if f.section_id in ids]
        passed = not findings
        run.event("judge", "pass" if passed else f"{len(findings)} finding(s)"
                  + "".join(f"\n    - {f.section_id}: {f.check}: {f.message[:120]}" for f in findings))
        return {"findings": [f.model_dump() for f in findings], "judge_passed": passed}

    def reflect(state: WState) -> dict:
        outline = _outline(state)
        msgs = [f"{f['section_id']}: {f['check']}: {f['message']}" for f in state["findings"]]
        lesson = llm.structured(Lesson, task="reflect", system=P.REFLECT_SYSTEM,
                                user=P.reflect_user(state["goal"], [s.id for s in outline.sections],
                                                    msgs, state.get("missing", {})),
                                ctx={"findings": msgs})
        run.memory.save_lesson(state["goal"], lesson.failed_step, lesson.lesson)
        run.event("reflect", f"trial {state['trial']} failed at {lesson.failed_step}: {lesson.lesson}")
        return {"trial": state["trial"] + 1, "lessons": [lesson.lesson, *state.get("lessons", [])],
                "outline": None, "plan_attempts": 0, "plan_errors": [], "pending": [],
                "evidence": {}, "replans": 0, "missing": {}, "drafts": {}, "findings": [],
                "compile_attempts": 0, "revisions": 0, "compiled": None, "judge_passed": None}

    def finalize(state: WState) -> dict:
        if state.get("drafts") and state.get("outline"):
            _assemble(run, state)
        _write_report(run, state)
        return {}

    # ---- routing -------------------------------------------------------------------------

    def after_plan(state: WState) -> str:
        if state.get("stop_reason"):
            return "finalize"
        return "plan" if state.get("outline") is None else "research"

    def after_research(state: WState) -> str:
        if state.get("stop_reason"):
            return "finalize"
        if state.get("pending"):
            return "research"
        if gaps_of(state) and state.get("replans", 0) < L.replans:
            return "replan"
        return "write"

    def after_check(state: WState) -> str:
        if state.get("stop_reason"):
            return "finalize"
        fs = state.get("findings", [])
        if any(f["level"] == "compile" and f["section_id"] for f in fs) \
                and state.get("compile_attempts", 0) < L.compile_attempts:
            return "compile_fix"
        if any(f["level"] == "compile" for f in fs):
            return "finalize"
        if any(f["level"] == "section" for f in fs):
            return "revise" if state.get("revisions", 0) < L.revisions else "finalize"
        return "judge"

    def after_judge(state: WState) -> str:
        if state.get("stop_reason") or state.get("judge_passed") is not False:
            return "finalize"  # passed, or the judge itself failed
        failing = {f["section_id"] for f in state.get("findings", [])}
        n = len(_outline(state).sections)
        if len(failing) > n / 2 and state.get("trial", 1) < L.trials:
            return "reflect"
        return "revise" if state.get("revisions", 0) < L.revisions else "finalize"

    g = StateGraph(WState)
    for name, fn in [("load_memory", load_memory), ("plan", plan), ("research", research),
                     ("replan", replan), ("write", write), ("assemble", assemble),
                     ("check", check), ("compile_fix", compile_fix), ("revise", revise),
                     ("judge", judge), ("reflect", reflect), ("finalize", finalize)]:
        g.add_node(name, guarded(name, fn))
    g.add_edge(START, "load_memory")
    g.add_edge("load_memory", "plan")
    g.add_conditional_edges("plan", after_plan, ["plan", "research", "finalize"])
    g.add_conditional_edges("research", after_research, ["research", "replan", "write", "finalize"])
    g.add_conditional_edges("replan", after_research, ["research", "replan", "write", "finalize"])
    g.add_edge("write", "assemble")
    g.add_edge("assemble", "check")
    g.add_conditional_edges("check", after_check, ["compile_fix", "revise", "judge", "finalize"])
    g.add_edge("compile_fix", "assemble")
    g.add_edge("revise", "assemble")
    g.add_conditional_edges("judge", after_judge, ["finalize", "revise", "reflect"])
    g.add_edge("reflect", "plan")
    g.add_edge("finalize", END)
    return g.compile()


def _scratchpad(history: list[dict], keep_last: int) -> str:
    """Thought/Action/Observation log; observations older than `keep_last` shrink to a line."""
    out = []
    for i, h in enumerate(history, 1):
        obs = h["obs"]
        if i <= len(history) - keep_last:
            first = obs.splitlines()[0][:100] if obs else ""
            cands = f" [cards {', '.join(h['candidates'])}]" if h["candidates"] else ""
            obs = f"(older, shortened) {first}{cands}"
        out.append(f"Thought {i}: {h['thought']}\nAction {i}: {h['tool']}({h['arg']!r})\n"
                   f"Observation {i}:\n{obs}")
    return "\n".join(out)


def _assemble(run: Run, state: WState) -> None:
    outline = _outline(state)
    sections = []
    source_map: dict[str, list[str]] = {}
    for sec in outline.sections:
        body = state.get("drafts", {}).get(sec.id)
        if body is None:
            continue
        res = resolve(sanitize(body), run.ledger)
        latex = res.latex
        used = list(res.used)
        if sec.include_results_table:
            table_cards = [c for c in (run.ledger.get(i) for i in state.get("evidence", {}).get(sec.id, []))
                           if c and c.kind == "result"]
            if table_cards:
                latex = results_table(table_cards) + latex
                used = list(dict.fromkeys([*(c.id for c in table_cards), *used]))
        sections.append((sec.id, sec.title, latex))
        source_map[sec.id] = used
    tex_keys = {k.strip() for m in re.finditer(r"\\cite\{([^}]*)\}", "\n".join(s[2] for s in sections))
                for k in m.group(1).split(",") if k.strip()}
    papers = {cite_key(n.meta): n.meta for n in run.vault.papers()}
    doc = build_document(outline.title, sections, has_citations=bool(tex_keys))
    out = run.settings.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "main.tex").write_text(doc.tex, encoding="utf-8")
    (out / "refs.bib").write_text("".join(bibtex_entry(k, papers[k]) for k in sorted(tex_keys) if k in papers),
                                  encoding="utf-8")
    run.doc = doc
    run.source_map = source_map


def run_status(state: WState) -> str:
    """ok = no stop, judged and passed, no open finding, compiled (or compile skipped)."""
    ok = (not state.get("stop_reason") and state.get("judge_passed") is True
          and not state.get("findings") and state.get("compiled") is not False)
    return "ok" if ok else "degraded"


def _write_report(run: Run, state: WState) -> None:
    out = run.settings.out_dir
    out.mkdir(parents=True, exist_ok=True)
    findings = state.get("findings", [])
    status = run_status(state)
    smap = {sid: [run.ledger.get(i).model_dump() for i in ids] for sid, ids in run.source_map.items()}
    (out / "source_map.json").write_text(json.dumps(smap, indent=1, ensure_ascii=False), encoding="utf-8")
    with (out / "trace.jsonl").open("w", encoding="utf-8") as f:
        for ev in run.trace:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    u = run.llm.usage
    joins = []
    for r in run.vault.reproductions():
        pid = str(r.meta.get("paper"))
        paper, how = run.vault.paper_for_reproduction(pid)
        joins.append(f"- `{pid}` -> {paper.path if paper else 'no paper note'} ({how})")
    steps = sum(1 for e in run.trace if e["node"] == "research" and "tool" in e)
    lines = [
        f"# Writer run report", "",
        f"- Goal: {state.get('goal')}",
        f"- Status: **{status}**" + (f" ({state['stop_reason']})" if state.get("stop_reason") else ""),
        f"- Model: {run.llm.name}",
        f"- LLM calls: {u.calls}, tokens: {u.total} (by task: {u.by_task})",
        f"- Trials: {state.get('trial', 1)}, plan attempts: {state.get('plan_attempts', 0)}, "
        f"re-plans: {state.get('replans', 0)}, research tool calls: {steps}, "
        f"compile fixes: {state.get('compile_attempts', 0)}, revisions: {state.get('revisions', 0)}",
        f"- Compiled: {state.get('compiled')}; judge passed: {state.get('judge_passed')}", "",
        "## Sections", "",
    ]
    if state.get("outline"):
        for s in _outline(state).sections:
            ev = state.get("evidence", {}).get(s.id, [])
            miss = state.get("missing", {}).get(s.id)
            lines.append(f"- `{s.id}` {s.title}: {len(ev)} card(s)"
                         + (f"; **missing input:** {miss}" if miss else ""))
    else:
        lines.append("- no outline")
    lines += ["", "## Open findings", ""]
    lines += [f"- {f.get('section_id')}: {f['check']}: {f['message']}" for f in findings] or ["- none"]
    lines += ["", "## Reproduction joins", "", *(joins or ["- none"])]
    if state.get("lessons"):
        lines += ["", "## Lessons in use", "", *[f"- {x}" for x in state["lessons"]]]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    run.memory.save_episode({"goal": state.get("goal"), "status": status,
                             "stop_reason": state.get("stop_reason"), "trial": state.get("trial"),
                             "sections": list(run.source_map), "open_findings": len(findings),
                             "tokens": u.total, "out_dir": str(out)})
    run.event("finalize", f"status {status}; wrote {out / 'main.tex'} and report.md")


def run_writer(goal: str, run: Run) -> WState:
    app = build_graph(run)
    return app.invoke({"goal": goal}, config={"recursion_limit": 150})
