"""End-to-end runs of the agent graph: offline policy, and scripted LLMs that drive every loop."""

import json
import re
from pathlib import Path

from writer.config import Limits, make_settings
from writer.graph import Run, run_writer
from writer.llm import ScriptedLLM
from writer.offline import OfflinePolicy
from writer.schema import JudgeFinding, JudgeVerdict, Outline, SectionBrief
from writer.vault import Vault

GOAL = "Reproducibility report on Cutout"


def make_run(vault_dir: Path, tmp_path: Path, llm) -> Run:
    s = make_settings(vault_dir, tmp_path / "out", tmp_path / "mem", compile=False)
    s.limits = Limits()  # standard bounds, whatever model the environment selects
    return Run(settings=s, vault=Vault(vault_dir), llm=llm, log=lambda _: None)


def messages(run: Run) -> list[str]:
    return [f"[{e['node']}] {e['msg']}" for e in run.trace]


# ---- offline policy ----------------------------------------------------------------------


def test_offline_run_is_grounded(vault_dir, tmp_path):
    run = make_run(vault_dir, tmp_path, OfflinePolicy())
    state = run_writer(GOAL, run)
    out = tmp_path / "out"
    tex = (out / "main.tex").read_text(encoding="utf-8")
    assert not state.get("findings") and state["judge_passed"]
    # numbers come verbatim from Mert's claim notes
    for value in ("3.99", "4.10", "21.96", "21.60"):
        assert value in tex
    # every cite key has a BibTeX entry generated from Ece's frontmatter
    bib = (out / "refs.bib").read_text(encoding="utf-8")
    keys = {k for m in re.finditer(r"\\cite\{([^}]*)\}", tex) for k in m.group(1).split(",")}
    assert keys == {"devries2017improved", "starace2025paperbench"}
    assert all(f"@misc{{{k}," in bib for k in keys)
    smap = json.loads((out / "source_map.json").read_text(encoding="utf-8"))
    assert {c["source"] for c in smap["results"]} == {
        "Claims/cutout__c10plus_resnet18_cutout.md", "Claims/cutout__c100plus_resnet18_cutout.md"}
    assert "Status: **ok**" in (out / "report.md").read_text(encoding="utf-8")
    assert (tmp_path / "mem" / "episodes.jsonl").exists()


def test_claim_without_a_run_is_reported_not_invented(vault_dir, tmp_path):
    claim = vault_dir / "Claims" / "cutout__c100plus_resnet18_cutout.md"
    text = claim.read_text(encoding="utf-8")
    text = text.replace("verdict: within_tolerance", "verdict: no_completed_run")
    text = re.sub(r"(?m)^- Ours: .*$", "- Ours: - (no completed run)", text)
    claim.write_text(text, encoding="utf-8")
    run = make_run(vault_dir, tmp_path, OfflinePolicy())
    state = run_writer(GOAL, run)
    tex = (tmp_path / "out" / "main.tex").read_text(encoding="utf-8")
    assert "no completed run" in tex and "21.60" not in tex
    assert not state.get("findings")


# ---- scripted LLM: the agentic loops -------------------------------------------------------

INTRO = SectionBrief(id="introduction", title="Introduction",
                     intent="Introduce research replication by AI agents.",
                     evidence_needs=["replicate research rubric"])
RESULTS = SectionBrief(id="results", title="Results", intent="Report every reproduced claim.",
                       evidence_needs=["reproduction:cutout"], include_results_table=True)
BASELINES = SectionBrief(id="baselines", title="Baselines",
                         intent="Compare against quantum chromodynamics baselines.",
                         evidence_needs=["quantum chromodynamics"])


def research(ctx):
    sid, h = ctx["section"]["id"], ctx["history"]
    if sid == "introduction":
        if len(h) == 0:
            return {"thought": "search", "tool": "search", "arg": "replicate research rubric"}
        if len(h) == 1:
            handle = re.search(r"^1\. \[\w+\] (.+?) :: ", h[0]["obs"], re.M).group(1)
            return {"thought": "read", "tool": "read_section", "arg": handle}
        if len(h) == 2:
            return {"thought": "keep", "tool": "keep", "arg": h[1]["candidates"][0]}
    if sid == "results":
        if len(h) == 0:
            return {"thought": "read", "tool": "read_reproduction", "arg": "cutout"}
        if len(h) == 1:
            ids = [c for c, k in ctx["last_candidates"] if k == "result"]
            return {"thought": "keep", "tool": "keep", "arg": ",".join(ids)}
    if sid == "baselines":  # nothing in the vault; the model repeats itself
        return {"thought": "try again", "tool": "search", "arg": "quantum chromodynamics"}
    return {"thought": "done", "tool": "finish", "arg": ""}


def write(ctx):
    ids = [c["id"] for c in ctx["cards"]]
    if ctx["section"]["id"] == "introduction":
        return {"latex": f"PaperBench grades agents on 20 papers \\vcite{{{ids[0]}}}."}
    r = [c for c in ctx["cards"] if c["kind"] == "result"]
    return {"latex": " ".join(f"The paper reports \\val{{{c['id']}.paper}}; we obtain "
                              f"\\val{{{c['id']}.ours}} \\vcite{{{c['id']}}}." for c in r)}


def revise(ctx):
    return {"latex": re.sub(r" on \d+ papers", " on a set of papers", ctx["draft"])}


def good_outline(ctx):
    return Outline(title="Cutout report", sections=[INTRO, RESULTS, BASELINES])


def test_scripted_run_exercises_every_loop(vault_dir, tmp_path):
    llm = ScriptedLLM({
        "plan": [Outline(title="t", sections=[INTRO]), good_outline],  # 1st fails the plan gate
        "research": [research],
        "replan": [{"decisions": [{"section_id": "baselines", "action": "mark_missing",
                                   "reason": "no baseline results in the vault"}]}],
        "write": [write],
        "revise": [revise],
        "judge": [JudgeVerdict(passes=False, findings=[JudgeFinding(
                      section_id="results", principle="overclaim", exact_quote="we obtain",
                      fix_instruction="say the fidelity is inferred")]),
                  JudgeVerdict(passes=True)],
    })
    run = make_run(vault_dir, tmp_path, llm)
    state = run_writer(GOAL, run)
    log = "\n".join(messages(run))
    assert "plan gate rejected attempt 1" in log and state["plan_attempts"] == 2
    assert "baselines: repeated search" in log  # loop breaker, not the model, stopped it
    assert "baselines: mark missing" in log
    assert "unsourced_number" in log  # code caught the typed "20" before any judge call
    assert [t for t, _ in llm.calls].count("judge") == 2 and state["revisions"] == 2
    tex = (tmp_path / "out" / "main.tex").read_text(encoding="utf-8")
    assert r"\missing{no baseline results in the vault}" in tex
    assert "on a set of papers" in tex and "4.10" in tex
    assert state["judge_passed"] and not state["findings"]


def test_reflexion_stores_a_lesson_and_replans(vault_dir, tmp_path):
    fail = JudgeVerdict(passes=False, findings=[
        JudgeFinding(section_id=s, principle="grounding", exact_quote="x", fix_instruction="y")
        for s in ("introduction", "results")])
    llm = ScriptedLLM({
        "plan": [lambda ctx: Outline(title="t", sections=[INTRO, RESULTS])],
        "research": [research],
        "write": [lambda ctx: {"latex": write(ctx)["latex"].replace(" on 20 papers", "")}],
        "judge": [fail, JudgeVerdict(passes=True)],
        "reflect": [{"failed_step": "plan", "lesson": "Plan fewer sections."}],
    })
    run = make_run(vault_dir, tmp_path, llm)
    state = run_writer(GOAL, run)
    assert state["trial"] == 2 and state["judge_passed"]
    plans = [ctx for t, ctx in llm.calls if t == "plan"]
    assert plans[1]["lessons"][0] == "Plan fewer sections."
    lessons = (tmp_path / "mem" / "lessons.jsonl").read_text(encoding="utf-8")
    assert "Plan fewer sections." in lessons


def test_failing_replan_and_judge_degrade_locally(vault_dir, tmp_path):
    """Found in the first real run: one failed call must not end the whole run."""
    llm = ScriptedLLM({  # no "replan" and no "judge" responses: both calls fail
        "plan": [good_outline], "research": [research], "write": [write], "revise": [revise]})
    run = make_run(vault_dir, tmp_path, llm)
    state = run_writer(GOAL, run)
    log = "\n".join(messages(run))
    assert "LLM failure, marking gaps missing" in log and "draft left unjudged" in log
    assert not state.get("stop_reason") and state["judge_passed"] is None
    tex = (tmp_path / "out" / "main.tex").read_text(encoding="utf-8")
    assert r"\missing{no evidence found in the vault}" in tex and "4.10" in tex


def test_token_budget_breaker_degrades_gracefully(vault_dir, tmp_path):
    llm = ScriptedLLM({"plan": [good_outline], "research": [research]}, token_budget=10)
    run = make_run(vault_dir, tmp_path, llm)
    state = run_writer(GOAL, run)
    assert "token budget" in state["stop_reason"]
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "Status: **degraded**" in report and "token budget" in report
