"""LangGraph orchestration of the Stage II loop.

    START ─route─► close_round ─► plan ─route─► execute ─► [verify] ─► commit ─route─► ...
                        │           │                                        │
                        └──────────►└──────────────► finish ◄────────────────┘ ─► END

LangGraph owns control flow only: which phase runs next and when the loop stops.
Scientific behaviour (prompts, schemas, plan normalisation, validation, verification
rules, commit semantics, eviction) stays in AdaptiveAgent and is identical to v4.3.

The persistent scientific State is still written to state.json at exactly the same
points as the hand-written v4.3 step loop:
  * close_round  saves round bookkeeping before the planner call;
  * plan         saves the accepted plan (or the planner-stopped termination);
  * commit       saves the episode after each task, successful or not.
A task is therefore still atomic on disk: an interruption inside execute/verify
re-runs that task on resume, and AuditedLLM replays its already-logged calls.
No LangGraph checkpointer is used; state.json and call_logs/ remain the single
source of truth, so existing run directories and audit tooling keep working.
"""
import json
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from .schema import State, Task, Result, Review, Plan
from .prompts import PLANNER, VERIFIER
from .audit import BudgetExceeded, StructuredCallFailed
from .eviction import ContextBudgetExceeded
from ..stage1.pipeline import atomic_json, fingerprint

# Exceptions that end a task (or planning) gracefully, exactly as in v4.3.
HANDLED = (ValueError, BudgetExceeded, StructuredCallFailed)


class LoopState(TypedDict, total=False):
    state: State          # persistent scientific state (mirrors state.json)
    single_step: bool     # True: stop after one plan, one task or termination (AdaptiveAgent.step)
    task: Task            # effective task of the current dispatch (after section-fact expansion)
    ident: str            # task id, e.g. R002_T01
    episode: dict         # episode record being built for the current task
    ctx: dict             # selected scientific context shared by executor and verifier
    result: Result | None # filtered executor proposals
    review: Review | None # normalised verifier review (None: not verified)
    event: dict | None    # user-facing event from plan / commit / finish


def loop_recursion_limit(config):
    """Upper bound on node executions for one full run.

    A round is close_round + plan + up to max_tasks_per_round × (execute, verify, commit).
    Every planning round consumes at least one logged LLM call, so rounds are bounded by
    max_llm_calls; the loop always terminates earlier through the v4.3 safeguards.
    """
    return (config.max_llm_calls + 2) * (2 + 3 * config.max_tasks_per_round) + 5


def build_graph(agent):
    """Compile the plan → execute → verify → commit loop for one AdaptiveAgent."""
    from .agent import wire_result, compact  # local import: agent.py imports this module
    cfg = agent.config

    def fail(s, e, exc):
        e['note'] = (e['note'] + ' | ' + str(exc)).strip(' |'); e['error'] = str(exc)
        if isinstance(exc, BudgetExceeded):
            s.termination = 'API budget reached; unverified proposals were not committed'

    # ---------------------------------------------------------------- routing
    def route(g):
        """Deterministic dispatcher (no LLM): stop, plan a new round, or run the next task."""
        s = g['state']
        if s.termination: return 'finish'
        if s.cursor >= len(s.pending): return 'close_round'
        return 'execute'

    def after_close_round(g):
        return 'finish' if g['state'].termination else 'plan'

    def after_plan(g):
        # A failed planner call emits no plan event; report the termination directly.
        if g.get('event') is None: return 'finish'
        return END if g.get('single_step') else route(g)

    def after_execute(g):
        e, r = g['episode'], g.get('result')
        if 'error' in e or r is None or not r.proposals: return 'commit'
        # Proposed questions are leads, not scientific claims; they skip verification.
        return 'verify' if any(p.kind != 'question' for p in r.proposals) else 'commit'

    def after_commit(g):
        return END if g.get('single_step') else route(g)

    # ------------------------------------------------------------------ nodes
    def close_round(g):
        s = g['state']
        if s.pending:
            s.no_progress = s.no_progress + 1 if s.substantive_revision == s.round_start_substantive else 0
            s.pending = []; s.cursor = 0
        if s.round >= cfg.max_rounds or s.no_progress >= cfg.max_no_progress:
            s.termination = 'Round limit' if s.round >= cfg.max_rounds else 'No substantive progress (question generation and negative searches alone do not reset this safeguard)'
        # Persist bookkeeping before a call; replay sees same state and cached log.
        agent.save(s)
        return {'state': s}

    def plan(g):
        s = g['state']; rid = f'R{s.round+1:03d}'
        evictions = agent.root/'evictions'/f'{rid}.json'
        try:
            snapshot = agent.root/'plan_inputs'/f'{rid}.json'
            if snapshot.exists(): p = json.loads(snapshot.read_text(encoding='utf-8'))
            else:
                if not agent.audit.available(): raise BudgetExceeded('API budget reached')
                try:
                    p = agent.planner_payload(s)
                except ContextBudgetExceeded as exc:
                    atomic_json(evictions, exc.report)
                    raise
                atomic_json(evictions, agent.last_eviction)
                atomic_json(snapshot, p)
            plan, log = agent.audit.call(f'{rid}_planner', PLANNER, p, Plan, cfg.planner, lambda x: None)
        except HANDLED as exc:
            s.termination = f'Planner stopped: {exc}'; agent.save(s)
            return {'state': s, 'event': None}
        s.round += 1; s.round_start_revision = s.revision; s.round_start_substantive = s.substantive_revision
        s.pending, issues = agent.apply_plan(s, plan, p)
        s.plans.append({'round': s.round, 'eviction_report': json.loads(evictions.read_text()) if evictions.exists() else {}, 'plan': plan.model_dump(mode='json'), 'resolved_tasks': [t.model_dump(mode='json') for t in s.pending], 'validation_errors': issues, 'normalizations': agent.plan_normalizations, 'log': log})
        s.cursor = 0
        if plan.tasks and not s.pending: s.no_progress += 1
        if not plan.tasks: s.termination = plan.reason or 'Planner terminated'
        agent.save(s)
        event = {'event': 'plan', 'round': s.round, **plan.model_dump(mode='json'), 'tasks': [t.model_dump(mode='json') for t in s.pending], 'validation_errors': issues, 'normalizations': agent.plan_normalizations, 'eviction_report': s.plans[-1]['eviction_report']}
        return {'state': s, 'event': event}

    def execute(g):
        s = g['state']; t = s.pending[s.cursor]; ident = f'R{s.round:03d}_T{s.cursor+1:02d}'
        e = {'id': ident, 'action': t.action, 'prompt': t.prompt, 'selected': {'facts': t.facts, 'questions': t.questions, 'assessments': t.assessments, 'sections': t.sections}, 'note': '', 'accepted': [], 'rejected': [], 'logs': []}
        ctx, r = {}, None
        try:
            t, section_added = agent.with_section_facts(t, s)
            e['section_facts_added'] = section_added
            e['selected']['facts'] = t.facts
            system, payload, schema = agent.executor_request(t, s)
            ctx = {k: payload[k] for k in ('facts', 'questions', 'assessments', 'source', 'question_member_history') if k in payload}
            if len(compact(payload)) > cfg.max_context_chars: raise ValueError('Task context exceeds cap; select fewer sections/IDs')
            # Same exact context with no scientific change is not repeated.
            h = fingerprint(payload); e['context_hash'] = h
            if any(old.get('context_hash') == h for old in s.episodes): raise ValueError('Identical investigation already attempted; change context or approach')
            w, log = agent.audit.call(ident+'_executor', system, payload, schema, cfg.executor, lambda x: None)
            r, issues = wire_result(w, t); r, more = agent.filter_result(r, t)
            e['validation_errors'] = issues+more; e['logs'].append(log); e['executor_feedback'] = r.note; e['proposals'] = [p.model_dump(mode='json') for p in r.proposals]
        except HANDLED as exc:
            fail(s, e, exc)
        return {'state': s, 'task': t, 'ident': ident, 'episode': e, 'ctx': ctx, 'result': r, 'review': None}

    def verify(g):
        s, e, r = g['state'], g['episode'], g['result']; v = None
        try:
            v, log = agent.audit.call(g['ident']+'_verifier', VERIFIER, agent.verify_payload(g['ctx'], r), Review, cfg.verifier, lambda x: None)
            e['logs'].append(log)
            v, issues = agent.normalize_review(v, r); e['validation_errors'].extend(issues)
        except HANDLED as exc:
            fail(s, e, exc)
        return {'state': s, 'episode': e, 'review': v}

    def commit(g):
        s, e, r = g['state'], g['episode'], g.get('result')
        if 'error' not in e and r is not None and r.proposals:
            v = g.get('review')
            if v is None: v = Review(checks=[])
            try:
                e['checks'] = [c.model_dump(mode='json') for c in v.checks]; e['rejected'] = [c.model_dump(mode='json') for c in v.checks if not c.ok]
                e['unverified_questions'] = [i for i, p in enumerate(r.proposals) if p.kind == 'question']
                # Python alone commits verified updates, on a copy so a failure leaves memory unchanged.
                updated = s.model_copy(deep=True); e['accepted'] = agent.commit(updated, g['task'], r, v, g['ident']); s = updated
            except HANDLED as exc:
                fail(s, e, exc)
        s.episodes.append(e); s.cursor += 1; agent.save(s)
        return {'state': s, 'event': {'event': 'task', **e}}

    def finish(g):
        return {'event': {'event': 'terminated', 'reason': g['state'].termination}}

    # ------------------------------------------------------------------ graph
    builder = StateGraph(LoopState)
    for name, fn in (('close_round', close_round), ('plan', plan), ('execute', execute), ('verify', verify), ('commit', commit), ('finish', finish)):
        builder.add_node(name, fn)
    loop_targets = ['close_round', 'execute', 'finish']
    builder.add_conditional_edges(START, route, loop_targets)
    builder.add_conditional_edges('close_round', after_close_round, ['plan', 'finish'])
    builder.add_conditional_edges('plan', after_plan, loop_targets+[END])
    builder.add_conditional_edges('execute', after_execute, ['verify', 'commit'])
    builder.add_edge('verify', 'commit')
    builder.add_conditional_edges('commit', after_commit, loop_targets+[END])
    builder.add_edge('finish', END)
    return builder.compile()
