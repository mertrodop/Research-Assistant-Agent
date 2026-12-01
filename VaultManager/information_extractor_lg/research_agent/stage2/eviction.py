"""Deterministic planner projection eviction. Never mutates durable memory."""
from copy import deepcopy
import json
import re


def size(payload):
    return len(json.dumps(payload, ensure_ascii=False, separators=(',', ':')))


class ContextBudgetExceeded(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__(f"context_budget_exhausted: protected planner projection requires {report['after_chars']} characters; limit={report['limit_chars']}. Full memory preserved.")


def round_id(row):
    # All tasks belonging to one planning instance are evicted together at FIFO.
    m = re.match(r'(R\d+)(?:_|$)', row['task'])
    return m.group(1) if m else row['task']


def evict(payload, config, protected_deferred=(), feedback_signatures=None):
    """Return a detached projection and an audit report, including on overflow.

    Character budget applies to serialized user payload, not model context tokens.
    80% activates low-risk removals; 95% after priority removals activates FIFO.
    The 70% target is aspirational; protected scientific records are never evicted.
    """
    p = deepcopy(payload)
    feedback_signatures = feedback_signatures or {}
    limit = config.max_planner_chars
    before = size(p)
    target = int(limit * config.eviction_target)
    report = dict(before_chars=before, after_chars=before, limit_chars=limit,
                  trigger_chars=int(limit * config.eviction_trigger),
                  fifo_chars=int(limit * config.eviction_fifo_threshold),
                  target_chars=target, triggered=before >= limit * config.eviction_trigger,
                  events=[], evicted_fact_ids=[], persistent_memory_modified=False)

    def record(strategy, ids, old, **extra):
        report['events'].append(dict(strategy=strategy, ids=ids, before_chars=old,
                                     after_chars=size(p), **extra))

    def finish():
        report['after_chars'] = size(p)
        report['evicted_question_ids'] = [i for e in report['events'] if e['strategy']=='priority_question' for i in e['ids']]
        report['evicted_plan_instances'] = [i for e in report['events'] if e['strategy']=='fifo_plan' for i in e['ids']]
        report['target_met'] = size(p) <= target
        report['fits'] = size(p) <= limit
        if not report['fits']:
            raise ContextBudgetExceeded(report)
        return p, report

    if not report['triggered']:
        return finish()

    # Remove only optional, empty fields; leave semantic text, search scope,
    # section catalog, budget, limits and reference IDs intact.
    old = size(p); removed = []
    for qid, q in p.get('questions', {}).items():
        for field in ('facts', 'searched', 'member_history'):
            if field in q and not q[field]:
                del q[field]; removed.append(f'{qid}.{field}')
    for row in p.get('history', []):
        for field in ('refs', 'sections', 'committed'):
            if field in row and not row[field]:
                del row[field]; removed.append(f"{row['task']}.{field}")
    if removed: record('empty_metadata', removed, old)
    if size(p) <= target: return finish()

    # Deduplicate only identical feedback with identical task scope AND text.
    # Keeping the newest representative avoids dropping a different failure.
    seen = set(); old = size(p); removed = []
    for row in reversed(p.get('history', [])):
        scope = (row.get('action'), row.get('objective_preview'), tuple(sorted(row.get('refs', []))), tuple(sorted(row.get('sections', []))))
        for field in ('executor_feedback', 'verifier_feedback', 'error'):
            if not row.get(field): continue
            key = feedback_signatures.get((row['task'],field), (scope, field, json.dumps(row[field], ensure_ascii=False, sort_keys=True)))
            if key in seen:
                del row[field]; removed.append(f"{row['task']}.{field}")
            else: seen.add(key)
    if removed: record('duplicate_feedback', removed, old)
    if size(p) <= target: return finish()

    # Only old successful, feedback-free episodes are eligible for routine
    # eviction. Recent episodes remain until FIFO; failures are not called
    # obsolete merely because they are old.
    history = p.get('history', [])
    recent = {r['task'] for r in history[-config.recent_episodes:]}
    for row in list(history):
        if row['task'] in recent or not row.get('committed') or any(row.get(f) for f in ('error','executor_feedback','verifier_feedback','outcome')): continue
        old = size(p); history.remove(row)
        record('priority_episode', [row['task']], old)
        if size(p) <= target: return finish()

    # Only planner-deferred questions without any answer or historical
    # search/answer information are low priority. Active facts, partial answers,
    # answers and assessments are protected; do not use recency for facts.
    protected = set(protected_deferred)
    deferred = p.get('deferred', {})
    for qid in list(deferred):
        if qid in protected: continue
        old = size(p); del deferred[qid]
        record('priority_question', [qid], old)
        if size(p) <= target: return finish()

    # Critical pressure: FIFO by generated plan instance, not individual
    # messages. Carry material feedback out of the evicted round when possible.
    if size(p) >= limit * config.eviction_fifo_threshold:
        while history and size(p) > target:
            rid = round_id(history[0]); old = size(p)
            rows = [r for r in history if round_id(r) == rid]
            for row in rows:
                fields = {f:row[f] for f in ('error','executor_feedback','verifier_feedback') if row.get(f)}
                if fields:
                    p.setdefault('retained_feedback', []).append({k:row[k] for k in ('task','objective_preview','refs','sections') if k in row} | fields)
            history[:] = [r for r in history if round_id(r) != rid]
            record('fifo_plan', [rid], old, task_ids=[r['task'] for r in rows])
        # Feedback is operational, not verified semantic memory. Only if the
        # hard limit is still exceeded, drop the oldest carried feedback.
        feedback = p.get('retained_feedback', [])
        while feedback and size(p) > limit:
            old = size(p); row = feedback.pop(0)
            record('fifo_feedback_last_resort', [row['task']], old)

    return finish()
