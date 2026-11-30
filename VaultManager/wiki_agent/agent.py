"""One ReAct graph for both loops: agent -> check -> (approve) -> tools -> agent.

- check (async): unknown tool / repeated call -> error back to the model; write tools get a preview from their preview_ twin.
- approve (sync, because interrupt() needs a sync node on Python 3.10): a human approves or rejects every write.
- limits: steps, consecutive errors. A tripped limit ends the run with `failure` set (nothing is committed by the limit itself).
"""
import json
import os
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.types import Command, interrupt

from . import config
from .tools import PREVIEW, TOOL_KINDS


class State(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    steps: int
    errors: int
    seen: list
    pending: dict  # the tool call waiting for approval/execution
    preview: str
    approved: bool
    failure: str
    empties: int


def text_of(raw) -> str:
    """MCP adapters may return a string or a list of content blocks; the tools always send one JSON text."""
    if isinstance(raw, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in raw)
    return str(raw)


def fit_context(messages, budget=config.CONTEXT_BUDGET, keep_last=config.KEEP_LAST, pinned=config.PINNED):
    """Messages for one model call. While the estimate (chars/4) is over budget, old tool results shrink to a stub:
    first the detail results, then (only if still over) the pinned index views. The last `keep_last` messages never
    shrink. Returns a copy: the graph state keeps the full results."""
    size = lambda ms: sum(len(str(m.content)) + len(str(getattr(m, "tool_calls", ""))) for m in ms) // 4
    out = list(messages)
    old = range(max(0, len(out) - keep_last))
    for only_pinned in (False, True):
        for i in old:
            m = out[i]
            if size(out) <= budget:
                return out
            if isinstance(m, ToolMessage) and (m.name in pinned) == only_pinned and not str(m.content).startswith("[evicted]"):
                head = " ".join(str(m.content).split())[:120]
                out[i] = m.model_copy(update={"content": f"[evicted] {head}... (call the same tool again if you need it)"})
    return out


def signature(name: str, args: dict) -> str:
    return name + json.dumps(args, sort_keys=True, default=str)


def build_chat_model(model: str = config.AGENT_MODEL):
    from langchain_openai import ChatOpenAI

    config.load_env()
    return ChatOpenAI(model=model, base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"],
                      temperature=0, timeout=300, max_tokens=config.AGENT_MAX_TOKENS)


def build_graph(model, tools, max_steps=config.MAX_STEPS, max_errors=config.MAX_ERRORS, checkpointer=None):
    """tools: LangChain tools incl. the preview_ twins; the model only sees the non-preview ones."""
    by_name = {t.name: t for t in tools}
    bound = model.bind_tools([t for t in tools if not t.name.startswith(PREVIEW)], parallel_tool_calls=False)

    def reply(call, text, ok=False):
        return ToolMessage(content=json.dumps({"ok": ok, "error" if not ok else "note": text}), tool_call_id=call["id"], name=call["name"])

    async def agent(state: State):
        if state.get("steps", 0) >= max_steps:
            return {"failure": f"step budget of {max_steps} used up"}
        if state.get("errors", 0) >= max_errors:
            return {"failure": f"{max_errors} errors in a row"}
        view = fit_context(state["messages"])
        if os.getenv("WIKI_DEBUG"):
            size = lambda ms: sum(len(str(m.content)) + len(str(getattr(m, "tool_calls", ""))) for m in ms) // 4
            print(f"[ctx] step {state.get('steps', 0) + 1}: {len(view)} msgs, ~{size(state['messages'])} tok full -> ~{size(view)} tok sent, "
                  f"{sum(str(m.content).startswith('[evicted]') for m in view)} evicted")
        ai = await bound.ainvoke(view)
        if os.getenv("WIKI_DEBUG"):
            print(f"[ctx]   reply: finish={ai.response_metadata.get('finish_reason')} tool_calls={len(ai.tool_calls)} text={len(str(ai.content))} chars")
        if not ai.tool_calls and not str(ai.content).strip():  # an empty reply is not a finished run: nudge, then give up
            if state.get("empties", 0) >= 2:
                return {"failure": "the model sent empty replies three times in a row"}
            return {"messages": [ai, HumanMessage("Your last reply was empty. Continue with the next step, or say in one line why you stopped.")],
                    "steps": state.get("steps", 0) + 1, "empties": state.get("empties", 0) + 1, "pending": {}}
        if ai.tool_calls:  # one call at a time: every write is reviewed alone
            ai = ai.model_copy(update={"tool_calls": ai.tool_calls[:1]})
        return {"messages": [ai], "steps": state.get("steps", 0) + 1, "pending": ai.tool_calls[0] if ai.tool_calls else {}}

    def after_agent(state: State):
        if state.get("failure"):
            return END
        if state.get("pending"):
            return "check"
        return "agent" if isinstance(state["messages"][-1], HumanMessage) else END  # a nudge goes back to the model

    async def check(state: State):
        call = state["pending"]
        name, args = call["name"], call["args"]
        error = None
        if name not in TOOL_KINDS or name.startswith(PREVIEW) or name not in by_name:
            error = f"unknown tool {name!r}"
        elif state.get("seen", []).count(signature(name, args)) >= (2 if TOOL_KINDS[name] == "read" else 1):
            error = "same call already made; change the arguments or finish"  # a read may repeat once: its result may have been evicted
        if not error and name == "ask_human":
            opts = args.get("options")
            if not str(args.get("question", "")).strip() or not isinstance(opts, list) or not 2 <= len(opts) <= 4:
                error = "ask_human needs a question and 2-4 options"
        out = {"preview": "", "approved": False}
        if not error and TOOL_KINDS[name] == "write":
            res = json.loads(text_of(await by_name[PREVIEW + name].ainvoke(args)) or "{}") if (PREVIEW + name) in by_name else {"ok": False, "error": "no preview"}
            if not res.get("ok"):
                error = res.get("error", "preview failed")
            else:
                out["preview"] = res["preview"]
        if error:
            return {**out, "messages": [reply(call, error)], "errors": state.get("errors", 0) + 1, "pending": {}}
        return {**out, "seen": [*state.get("seen", []), signature(name, args)]}

    def after_check(state: State):
        if not state.get("pending"):
            return "agent"
        kind = TOOL_KINDS[state["pending"]["name"]]
        return {"write": "approve", "ask": "ask"}.get(kind, "tools")

    def ask(state: State, config: RunnableConfig):
        """The agent is unsure and asks the human: the answer (free text or one of the options) comes back as the tool result."""
        call = state["pending"]
        token = var_child_runnable_config.set(config)
        try:
            answer = interrupt({"tool": "ask_human", "args": call["args"], "preview": call["args"].get("question", "")})
        finally:
            var_child_runnable_config.reset(token)
        return {"messages": [ToolMessage(content=json.dumps({"ok": True, "answer": str(answer)}), tool_call_id=call["id"], name=call["name"])],
                "errors": 0, "pending": {}}

    def approve(state: State, config: RunnableConfig):
        call = state["pending"]
        # Python 3.10: the config contextvar is not set in this thread, so set it by hand for interrupt().
        token = var_child_runnable_config.set(config)
        try:
            answer = interrupt({"tool": call["name"], "args": call["args"], "preview": state["preview"]})
        finally:
            var_child_runnable_config.reset(token)
        return {"approved": answer == "approve"}

    def after_approve(state: State):
        return "tools" if state.get("approved") else "rejected"

    def rejected(state: State):
        return {"messages": [reply(state["pending"], "rejected by the human; do not retry this write, report instead")], "pending": {}}

    async def run_tools(state: State):
        call = state["pending"]
        raw = await by_name[call["name"]].ainvoke(call["args"])
        text = text_of(raw)
        try:
            ok = bool(json.loads(text).get("ok"))
        except (ValueError, AttributeError):
            ok = False
        return {"messages": [ToolMessage(content=text, tool_call_id=call["id"], name=call["name"])],
                "errors": 0 if ok else state.get("errors", 0) + 1, "pending": {}}

    g = StateGraph(State)
    for n, f in [("agent", agent), ("check", check), ("approve", approve), ("ask", ask), ("rejected", rejected), ("tools", run_tools)]:
        g.add_node(n, f)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, ["agent", "check", END])
    g.add_conditional_edges("check", after_check, ["agent", "approve", "ask", "tools"])
    g.add_edge("ask", "agent")
    g.add_conditional_edges("approve", after_approve, ["tools", "rejected"])
    g.add_edge("rejected", "agent")
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def report(out) -> dict:
    """Error report: where a run stopped and why, in plain words. Built from the message log after the run."""
    calls = []
    for m in out["messages"]:
        if m.type == "tool":
            try:
                r = json.loads(m.content)
            except ValueError:
                r = {}
            calls.append({"tool": m.name, "ok": bool(r.get("ok")), "error": r.get("error")})
    wrote = [c["tool"] for c in calls if c["ok"] and TOOL_KINDS.get(c["tool"]) == "write"]
    bad = [c for c in calls if not c["ok"]]
    last_ok = next((c["tool"] for c in reversed(calls) if c["ok"]), None)
    steps, failure = out.get("steps", 0), out.get("failure")
    outcome = ("incomplete" if wrote else "failed") if failure else "done"
    sentence = f"Finished in {steps} steps." if not failure else f"Stopped at step {steps}: {failure}."
    if failure and bad:
        sentence += f" Last error: {bad[-1]['tool']}: {bad[-1]['error']}."
    if failure:
        sentence += f" Last successful tool: {last_ok or 'none'}."
    sentence += f" Wrote: {', '.join(wrote) if wrote else 'nothing'}."
    rejected = [c["tool"] for c in bad if "rejected by the human" in (c["error"] or "")]
    if rejected:
        sentence += f" Rejected by the human: {', '.join(rejected)}."
    last = out["messages"][-1]
    answer = " ".join(str(last.content).split())[:300] if last.type == "ai" else ""
    return {"outcome": outcome, "steps": steps, "failure": failure, "wrote": wrote, "errors": len(bad), "sentence": sentence, "answer": answer}


async def run(graph, system: str, task: str, decide, thread_id: str = "run-1", memory=None, loop: str = ""):
    """Drive the graph; `decide(request) -> "approve" | "reject"` answers each approval interrupt. Returns the final state
    with out["report"]. With memory + loop: learned rules are added to the system prompt and the run is logged as an episode."""
    if memory and loop and (rules := memory.procedures_text(loop)):
        system += "\n\nRules learned in earlier runs (follow them):\n" + rules
    approvals = []

    def tracked(req):
        answer = decide(req)
        approvals.append({"tool": req["tool"], "answer": answer})
        return answer

    cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": 100}
    out = await graph.ainvoke({"messages": [SystemMessage(system), HumanMessage(task)]}, cfg)
    while "__interrupt__" in out:
        out = await graph.ainvoke(Command(resume=tracked(out["__interrupt__"][0].value)), cfg)
    out["report"] = rep = report(out)
    if memory and loop:
        memory.log_episode({"loop": loop, "task": task, "approvals": approvals, **rep})
    return out


async def load_tools(loop: str):
    """Start the MCP server for a loop over stdio and return its LangChain tools (incl. preview_ twins)."""
    import sys

    from langchain_mcp_adapters.client import MultiServerMCPClient

    config.load_env()
    env = {**os.environ, "PYTHONPATH": str(config.ROOT)}
    client = MultiServerMCPClient({"wiki": {"transport": "stdio", "command": sys.executable,
                                            "args": ["-m", "wiki_agent.mcp_server", "--loop", loop], "env": env}})
    return await client.get_tools()


def console_decide(auto: bool = False):
    """Prompt for notebooks. Writes: shows the preview, asks a/r. ask_human: shows the question and options, returns your answer
    (a number picks an option, other text is used as is). auto=True approves writes and picks option 1 without asking."""
    def decide(req):
        if req["tool"] == "ask_human":
            opts = req["args"]["options"]
            print(f"\n=== QUESTION FROM THE AGENT\n{req['args']['question']}\n" + "\n".join(f"  {i}. {o}" for i, o in enumerate(opts, 1)))
            if auto:
                print("(auto) option 1")
                return opts[0]
            answer = input("your answer (number or text): ").strip()
            return opts[int(answer) - 1] if answer.isdigit() and 1 <= int(answer) <= len(opts) else answer
        print(f"\n=== APPROVAL: {req['tool']}({json.dumps(req['args'], ensure_ascii=False)[:300]})\n{req['preview']}")
        return "approve" if auto else ("approve" if input("approve? [a/r] ").strip().lower().startswith("a") else "reject")
    return decide


def transcript(out, width=500):
    for m in out["messages"][2:]:
        if getattr(m, "tool_calls", None):
            c = m.tool_calls[0]
            print(f"-> {c['name']}({json.dumps(c['args'], ensure_ascii=False)[:width]})")
        elif m.type == "tool":
            print(f"   <- {m.content[:width]}")
        else:
            print(f"== {m.content}")
    if out.get("report"):
        print("REPORT:", out["report"]["sentence"])
