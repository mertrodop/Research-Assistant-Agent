"""LangGraph orchestration: same behaviour as the v4.3 step loop, now managed by a graph."""
import json
import pytest
from research_agent.stage2.agent import AdaptiveAgent
from research_agent.stage2.demo import DemoLLM, demo_handoff
from research_agent.stage2.schema import Config


@pytest.fixture
def handoff(tmp_path):
    return demo_handoff(tmp_path/'fixture')


def make(handoff, root):
    return AdaptiveAgent(handoff, Config(), DemoLLM(), root)


def test_graph_structure(handoff, tmp_path):
    a = make(handoff, tmp_path/'run')
    nodes = set(a.graph.get_graph().nodes)
    assert {'close_round', 'plan', 'execute', 'verify', 'commit', 'finish'} <= nodes
    mermaid = a.graph_mermaid()
    assert 'plan' in mermaid and 'verify' in mermaid
    assert json.loads((a.root/'manifest.json').read_text())['orchestrator'] == 'langgraph'


def test_step_stops_after_each_event(handoff, tmp_path):
    a = make(handoff, tmp_path/'run')
    e = a.step()
    assert e['event'] == 'plan' and e['round'] == 1
    assert a.audit.usage()['calls'] == 1          # planner only; no task dispatched yet
    e = a.step()
    # Demo task 1 proposes only a question: executor runs, verifier is skipped by the graph.
    assert e['event'] == 'task' and e['id'] == 'R001_T01' and len(e['logs']) == 1
    assert a.audit.usage()['calls'] == 2
    assert a.load().cursor == 1
    e = a.step()
    # Demo task 2 proposes a scientific finding: executor + verifier.
    assert e['event'] == 'task' and e['id'] == 'R001_T02' and len(e['logs']) == 2
    assert a.audit.usage()['calls'] == 4


def test_run_streams_events_as_they_happen(handoff, tmp_path):
    a = make(handoff, tmp_path/'run'); seen = []
    def callback(e):
        seen.append((e['event'], a.audit.usage()['calls']))
    a.run(callback)
    # The first plan event reaches the callback before any executor call is made.
    assert seen[0] == ('plan', 1)
    assert seen[-1][0] == 'terminated' and sum(k == 'terminated' for k, _ in seen) == 1


def test_run_equals_repeated_steps(handoff, tmp_path):
    ran = make(handoff, tmp_path/'run'); events_run = []
    s1 = ran.run(events_run.append)
    stepped = make(handoff, tmp_path/'step'); events_step = []
    while True:
        e = stepped.step(); events_step.append(e)
        if e['event'] == 'terminated': break
    s2 = stepped.load()
    assert [e['event'] for e in events_run] == [e['event'] for e in events_step]
    assert (s1.round, s1.revision, s1.substantive_revision, s1.termination) == (s2.round, s2.revision, s2.substantive_revision, s2.termination)
    assert {k: f.text for k, f in s1.knowledge.facts.items()} == {k: f.text for k, f in s2.knowledge.facts.items()}
    assert s1.question_merges == s2.question_merges
    assert ran.audit.usage()['calls'] == stepped.audit.usage()['calls'] == 15


def test_terminated_state_is_idempotent(handoff, tmp_path):
    a = make(handoff, tmp_path/'run'); a.run(lambda e: None)
    calls = a.audit.usage()['calls']
    assert a.step()['event'] == 'terminated'
    assert a.run(lambda e: None).termination
    assert a.audit.usage()['calls'] == calls
