import asyncio

import pytest
from langchain_core.messages import AIMessage

from conftest import SLUG, SLUG2, local_tools
from wiki_agent import agent
from wiki_agent.scripted import ScriptedChatModel, call


def run_script(ws, replies, decide=lambda r: "approve", memory=None, loop="", **limits):
    g = agent.build_graph(ScriptedChatModel(replies=replies), local_tools(ws), **limits)
    return asyncio.run(agent.run(g, "system", "task", decide, memory=memory, loop=loop))


def test_add_loop_creates_topic_and_files_paper(ws):
    out = run_script(ws, [call("read_map"), call("extract_facts", slug=SLUG),
                          call("create_topic", name="Demo", description="toy"),
                          call("place_paper", slug=SLUG, topic="Demo", summary="One sentence."),
                          AIMessage(content="filed")])
    assert not out.get("failure") and ws.wiki.read_map()["Demo"]["papers"][0][0] == SLUG
    assert "^F00001" in ws.wiki.read_note("Demo", SLUG)


def test_rejected_write_changes_nothing(ws):
    out = run_script(ws, [call("create_topic", name="Demo", description="toy"), AIMessage(content="ok")],
                     decide=lambda r: "reject")
    assert ws.wiki.read_map() == {} and "rejected by the human" in out["messages"][-2].content


def test_previews_reach_the_human(ws):
    seen = []
    run_script(ws, [call("create_topic", name="Demo", description="toy"), AIMessage(content="x")],
               decide=lambda r: seen.append(r) or "approve")
    assert seen[0]["tool"] == "create_topic" and "Wiki/Demo/" in seen[0]["preview"]


def test_repeated_and_unknown_calls_come_back_as_errors(ws):
    out = run_script(ws, [call("read_map"), call("read_map"), call("rm_rf"), AIMessage(content="x")])
    errs = [m.content for m in out["messages"] if getattr(m, "name", "") in ("read_map", "rm_rf") and '"ok": false' in m.content]
    assert len(errs) == 1  # only rm_rf: a read may repeat once (see test_read_may_repeat_once_but_not_twice)


def test_step_budget_stops_the_run(ws):
    out = run_script(ws, [call("read_map")] + [call("list_topic_papers", topic=f"T{i}") for i in range(5)], max_steps=3)
    assert "step budget" in out["failure"]


def test_maintain_loop_rejects_bad_citation_then_writes(ws):
    for s in (SLUG, SLUG2):
        ws.extract_facts(s)
    ws.wiki.create_topic("Demo", "toy")
    ws.place_paper(SLUG, "Demo", "a"); ws.place_paper(SLUG2, "Demo", "b")
    good = f"## Relations\n- {SLUG} -> {SLUG2}: extends - same setup [[{SLUG}#^F00001]] [[{SLUG2}#^F00002]]\n"
    out = run_script(ws, [call("list_topic_papers", topic="Demo"), call("read_paper_note", topic="Demo", slug=SLUG),
                          call("write_literature_review", topic="Demo", text=f"[[{SLUG}#^F77777]]"),
                          call("write_literature_review", topic="Demo", text=good), AIMessage(content="done")])
    assert "F77777" in " ".join(m.content for m in out["messages"] if getattr(m, "name", "") == "write_literature_review")
    assert "extends" in ws.wiki.review_path("Demo").read_text()


def test_read_may_repeat_once_but_not_twice(ws):
    out = run_script(ws, [call("read_map"), call("read_map"), call("read_map"), AIMessage(content="x")])
    results = [m.content for m in out["messages"] if getattr(m, "name", "") == "read_map"]
    assert '"ok": true' in results[0] and '"ok": true' in results[1] and "same call already made" in results[2]


def test_fit_context_shrinks_old_tool_results_without_touching_state():
    from langchain_core.messages import HumanMessage, ToolMessage
    msgs = [HumanMessage("task")] + [ToolMessage(content="x" * 4000, tool_call_id=str(i), name="t") for i in range(6)]
    fitted = agent.fit_context(msgs, budget=3000, keep_last=2)
    assert fitted[1].content.startswith("[evicted]") and fitted[-1].content == "x" * 4000 and fitted[-2].content == "x" * 4000
    assert msgs[1].content == "x" * 4000          # the original list is unchanged
    assert agent.fit_context(msgs, budget=10**6) == msgs  # under budget: nothing shrinks


def test_fit_context_shrinks_details_before_pinned_index_views():
    from langchain_core.messages import HumanMessage, ToolMessage
    index = ToolMessage(content="i" * 4000, tool_call_id="a", name="read_paper_note")
    detail = ToolMessage(content="d" * 4000, tool_call_id="b", name="read_facts")
    tail = [ToolMessage(content="t" * 40, tool_call_id=str(n), name="read_map") for n in range(2)]
    fitted = agent.fit_context([HumanMessage("task"), index, detail, *tail], budget=1500, keep_last=2)
    assert fitted[2].content.startswith("[evicted]") and fitted[1].content == "i" * 4000   # detail went first, index kept
    tighter = agent.fit_context([HumanMessage("task"), index, detail, *tail], budget=100, keep_last=2)
    assert tighter[1].content.startswith("[evicted]")                                    # pinned shrinks only when it must


def test_empty_reply_is_nudged_then_the_run_continues(ws):
    out = run_script(ws, [AIMessage(content=""), call("read_map"), AIMessage(content="done")])
    assert out["messages"][-1].content == "done" and any("was empty" in str(m.content) for m in out["messages"])


def test_three_empty_replies_fail_the_run(ws):
    out = run_script(ws, [AIMessage(content="")] * 3)
    assert "empty replies" in out["failure"]


@pytest.mark.parametrize("loop,expected", [
    ("add", {"read_map", "search_wiki", "recall_episodes", "extract_facts", "suggest_topics", "ask_human", "create_topic",
             "place_paper", "find_related", "read_facts", "read_literature_review", "write_literature_review", "save_procedure",
             "preview_create_topic", "preview_place_paper", "preview_write_literature_review", "preview_save_procedure"}),
    ("maintain", {"read_map", "list_topic_papers", "read_paper_note", "read_facts", "read_literature_review", "find_related",
                  "search_wiki", "recall_episodes", "write_literature_review", "save_procedure",
                  "preview_write_literature_review", "preview_save_procedure"})])
def test_mcp_stdio_exposes_the_loop_tools(loop, expected):
    tools = asyncio.run(agent.load_tools(loop))
    assert {t.name for t in tools} == expected
    assert "self" not in next(t for t in tools if t.name == "read_paper_note" or t.name == "place_paper").args


def test_report_says_where_and_why_a_run_stopped(ws):
    out = run_script(ws, [call("read_map")] + [call("list_topic_papers", topic=f"T{i}") for i in range(5)], max_steps=3)
    r = out["report"]
    assert r["outcome"] == "failed" and "step budget" in r["sentence"] and "Last successful tool: list_topic_papers" in r["sentence"]
    assert "Wrote: nothing." in r["sentence"]
    done = run_script(ws, [call("create_topic", name="Demo", description="toy"), AIMessage(content="ok")])["report"]
    assert done["outcome"] == "done" and done["wrote"] == ["create_topic"] and done["answer"] == "ok"
    rej = run_script(ws, [call("create_topic", name="Other", description="toy"), AIMessage(content="ok")], decide=lambda r: "reject")["report"]
    assert "Rejected by the human: create_topic" in rej["sentence"]


def test_episodes_are_logged_and_recalled(ws):
    run_script(ws, [call("read_map"), AIMessage(content="done")], memory=ws.memory, loop="add")
    run_script(ws, [call("create_topic", name="Demo", description="toy"), AIMessage(content="x")], decide=lambda r: "reject",
               memory=ws.memory, loop="maintain")
    rows = ws.memory.episodes()
    assert [r["loop"] for r in rows] == ["add", "maintain"] and rows[1]["approvals"] == [{"tool": "create_topic", "answer": "reject"}]
    assert len(ws.memory.episodes("add")) == 1
    assert "maintain" in ws.recall_episodes("maintain")["episodes"]


def test_procedures_reach_the_system_prompt_and_need_approval_to_save(ws):
    seen = []
    run_script(ws, [call("save_procedure", loop="add", rule="Topic names are specific, never just 'AI'."), AIMessage(content="x")],
               decide=lambda r: seen.append(r) or "approve", memory=ws.memory, loop="add")
    assert "+- Topic names are specific" in seen[0]["preview"]
    assert ws.save_procedure("add", "Topic names are specific, never just 'AI'.")["ok"] is False       # duplicate
    assert ws.save_procedure("../x", "some general rule here")["ok"] is False                          # loop name is checked
    assert "never just 'AI'" in ws.memory.procedures_text("add") and ws.memory.procedures_text("maintain") == ""
    captured = {}

    class Spy(ScriptedChatModel):
        def _generate(self, messages, *a, **k):
            captured["system"] = messages[0].content
            return super()._generate(messages, *a, **k)
    g = agent.build_graph(Spy(replies=[AIMessage(content="x")]), local_tools(ws))
    asyncio.run(agent.run(g, "BASE", "task", lambda r: "approve", memory=ws.memory, loop="add"))
    assert captured["system"].startswith("BASE") and "never just 'AI'" in captured["system"]


def test_search_wiki_recalls_notes(ws):
    ws.extract_facts(SLUG); ws.wiki.create_topic("Demo", "toy"); ws.place_paper(SLUG, "Demo", "s")
    hits = ws.search_wiki("test accuracy 80%")["hits"]
    assert "F00002" in hits and ws.search_wiki("xylophone quartz")["hits"] == "no matches"


def other_topic(ws):
    """A topic about something else entirely, with a hand-written note (no Stage 1 needed)."""
    md = ws.wiki.papers / "other" / "md" / "other.md"
    md.parent.mkdir(parents=True)
    md.write_text("---\ntitle: Other\n---\n# Other\nProteins fold in water.\n")
    ws.wiki.create_topic("Biology", "protein folding and chemistry")
    ws.wiki.place_paper("other", "Biology", "# Other\n\n## Facts\n- Proteins fold quickly in cold water. (Intro L1-1) ^F00001\n")


def test_suggest_topics_ranks_the_closest_topic_first(ws):
    other_topic(ws)
    ws.extract_facts(SLUG); ws.extract_facts(SLUG2)
    ws.wiki.create_topic("Models", "model layers and test accuracy"); ws.place_paper(SLUG, "Models", "s")
    rows = ws.suggest_topics(SLUG2)["topics"]
    assert [r["topic"] for r in rows] == ["Models", "Biology"] and rows[0]["score"] > 0.9 > rows[1]["score"]
    ws.wiki.create_topic("Empty", "nothing yet")
    assert ws.suggest_topics(SLUG2)["topics"][-1] == {"topic": "Empty", "score": None, "papers": 0, "description": "nothing yet"}


def test_ask_human_answer_comes_back_and_is_remembered(ws):
    asked = []

    def decide(req):
        asked.append(req)
        return "Models" if req["tool"] == "ask_human" else "approve"
    out = run_script(ws, [call("ask_human", question="Which topic?", options=["Models", "new topic: Biology"]),
                          AIMessage(content="ok")], decide=decide, memory=ws.memory, loop="add")
    assert asked[0]["tool"] == "ask_human" and asked[0]["args"]["options"][0] == "Models" and asked[0]["preview"] == "Which topic?"
    assert '"answer": "Models"' in " ".join(m.content for m in out["messages"] if getattr(m, "name", "") == "ask_human")
    assert ws.memory.episodes()[-1]["approvals"] == [{"tool": "ask_human", "answer": "Models"}]


def test_ask_human_needs_a_real_question_with_options(ws):
    out = run_script(ws, [call("ask_human", question="Which?", options=["only one"]), AIMessage(content="x")],
                     decide=lambda r: (_ for _ in ()).throw(AssertionError("must not reach the human")))
    assert "2-4 options" in " ".join(m.content for m in out["messages"] if getattr(m, "name", "") == "ask_human")


def test_add_loop_files_the_paper_and_updates_the_review_with_relations(ws):
    for s in (SLUG, SLUG2):
        ws.extract_facts(s)
    ws.wiki.create_topic("Models", "model layers and test accuracy"); ws.place_paper(SLUG, "Models", "first")
    first_review = f"## Papers\n- [[{SLUG}]]: study [[{SLUG}#^F00001]]\n"
    ws.write_literature_review("Models", first_review)
    relation = f"## Relations\n- {SLUG2} -> {SLUG}: supports - same accuracy [[{SLUG2}#^F00002]] [[{SLUG}#^F00002]]\n"
    out = run_script(ws, [call("suggest_topics", slug=SLUG2), call("place_paper", slug=SLUG2, topic="Models", summary="second"),
                          call("find_related", topic="Models", slug=SLUG2), call("read_facts", topic="Models", slug=SLUG2, ids=["F00002"]),
                          call("write_literature_review", topic="Models", text=first_review + f"- [[{SLUG2}]]: again [[{SLUG2}#^F00001]]\n" + relation),
                          AIMessage(content="filed under Models; review gained a supports relation")])
    assert not out.get("failure") and SLUG2 in ws.wiki.topic_slugs("Models")
    assert "supports" in ws.wiki.review_path("Models").read_text() and out["report"]["wrote"] == ["place_paper", "write_literature_review"]


def test_maintain_loop_writes_cross_topic_links(ws):
    for slug in (SLUG, SLUG2):
        ws.extract_facts(slug)
    ws.wiki.create_topic("Models", "toy a"); ws.wiki.create_topic("Elsewhere", "toy b")
    ws.place_paper(SLUG, "Models", "a"); ws.place_paper(SLUG2, "Elsewhere", "b")
    text = (f"## Papers\n- [[{SLUG}]] study [[{SLUG}#^F00001]]\n\n## Cross-topic links\n"
            f"- {SLUG} -> {SLUG2} (Elsewhere): supports - same accuracy [[{SLUG}#^F00002]] [[{SLUG2}#^F00002]]\n")
    bad = text.replace(f"[[{SLUG}#^F00002]] ", "")
    out = run_script(ws, [call("list_topic_papers", topic="Models"), call("find_related", topic="Models", scope="other_topics"),
                          call("read_facts", topic="Elsewhere", slug=SLUG2, ids=["F00002"]),
                          call("write_literature_review", topic="Models", text=bad),          # refused: no id of this topic in the link
                          call("write_literature_review", topic="Models", text=text), AIMessage(content="added 1 cross-topic link")])
    assert not out.get("failure") and "Cross-topic links" in ws.wiki.review_path("Models").read_text()
    assert any("another topic" in m.content for m in out["messages"] if getattr(m, "name", "") == "write_literature_review")
