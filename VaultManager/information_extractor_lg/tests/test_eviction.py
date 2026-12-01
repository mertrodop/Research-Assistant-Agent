import json
from copy import deepcopy
import pytest
from research_agent.stage2.agent import AdaptiveAgent, compact
from research_agent.stage2.demo import DemoLLM, demo_handoff, task
from research_agent.stage2.schema import Config, Plan, Review, result_schema
from research_agent.stage2.eviction import evict, size, ContextBudgetExceeded


def row(round, t=1, *, committed=True, feedback='', length=200):
    r={'task':f'R{round:03d}_T{t:02d}','action':'INVESTIGATE','objective_preview':'x'*length,'refs':['F00001'],'sections':['S001'],'committed':['F00001'] if committed else []}
    if feedback: r['executor_feedback']=feedback
    if not committed: r['outcome']='no committed updates'
    return r


def payload(history=(), fact_size=100):
    return {'facts':{'F00001':['f'*fact_size,['S001'],'extracted']},'questions':{},'sections':{'S001':['Method',3]},'assessments':{'A00001':['not_found','not found',['Q0001'],['S001']]},'history':list(history)}


def test_below_threshold_unchanged():
    p=payload([row(1)]); out, report=evict(p,Config())
    assert out==p and out is not p and not report['triggered'] and not report['events']


def test_priority_old_success_and_deferred_without_mutation():
    p=payload([row(1,length=500),row(2,feedback='important',length=500),row(3,length=200)])
    p['deferred']={'Q0001':['x'*500,[]],'Q0002':['y'*50,['S001']]}
    old=deepcopy(p); cfg=Config(max_planner_chars=2000,recent_episodes=1)
    out,r=evict(p,cfg,protected_deferred={'Q0002'})
    assert p==old and out['facts']==p['facts'] and out['assessments']==p['assessments']
    assert 'Q0002' in out['deferred'] and 'Q0001' not in out['deferred']
    assert 'R001_T01' not in [x['task'] for x in out['history']]
    assert any(x.get('executor_feedback')=='important' for x in out['history']+out.get('retained_feedback',[]))
    assert r['evicted_question_ids']==['Q0001']


def test_fifo_grouped_round_and_feedback_retention():
    p=payload([row(1,1,feedback='fix premise',length=400),row(1,2,length=400),row(2,1,length=400)])
    out,r=evict(p,Config(max_planner_chars=1400,recent_episodes=10))
    assert r['evicted_plan_instances'][0]=='R001'
    assert all(not x['task'].startswith('R001') for x in out['history'])
    assert any(x.get('executor_feedback')=='fix premise' for x in out['retained_feedback'])
    assert size(out)<=1400 and out['facts']==p['facts']


def test_exact_feedback_dedup_preserves_distinct_raw_messages():
    p=payload([row(1,feedback='same preview',length=400),row(2,feedback='same preview',length=400)])
    cfg=Config(max_planner_chars=1500)
    _,r=evict(p,cfg,feedback_signatures={('R001_T01','executor_feedback'):'full A',('R002_T01','executor_feedback'):'full B'})
    assert not any(e['strategy']=='duplicate_feedback' for e in r['events'])
    _,r=evict(p,cfg)
    assert any(e['strategy']=='duplicate_feedback' for e in r['events'])


def test_overflow_protected_memory():
    p=payload([row(1,feedback='important')],fact_size=3000); before=deepcopy(p)
    with pytest.raises(ContextBudgetExceeded) as exc: evict(p,Config(max_planner_chars=1000))
    assert p==before and not exc.value.report['fits'] and exc.value.report['evicted_fact_ids']==[]


def test_threshold_validation():
    with pytest.raises(ValueError): Config(eviction_target=.9)


class FeedbackLLM(DemoLLM):
    identity='feedback-test'
    def complete(self,messages,schema,config):
        raw=super().complete(messages,schema,config)
        content=raw['choices'][0]['message']['content']; d=json.loads(content)
        if schema.__name__=='ScopedResult': d['feedback']='Planner premise is unsupported. Reconsider the available evidence.'
        if schema is Review:
            for c in d['checks']: c['ok']=False; c['reason']='The stated inference is not established.'
        raw['choices'][0]['message']['content']=json.dumps(d); return raw


def test_feedback_from_executor_and_verifier_visible_not_semantic(tmp_path):
    a=AdaptiveAgent(demo_handoff(tmp_path/'fixture'),Config(),FeedbackLLM(),tmp_path/'run')
    a.step(); a.step(); a.step(); s=a.load(); p=a.planner_payload(s)
    assert any(e.get('executor_feedback') for e in s.episodes)
    assert any(e.get('verifier_feedback') for e in p['history'])
    assert any('inference is not established' in json.dumps(e) for e in p['history'])
    assert not any('Planner premise' in f.text for f in s.knowledge.facts.values())
    assert (a.root/'evictions'/'R001.json').exists()
    assert (a.root/'input_archive'/'manuscript.md').read_bytes()==a.source.markdown.read_bytes()
    assert len(list((a.root/'state_history').glob('*.json')))>=3
    for f in a.audit.root.glob('*.json'):
        d=json.loads(f.read_text()); assert d['messages'][0]['role']=='system' and d['schema_json']


def test_context_failure_checkpoints_without_api(tmp_path):
    llm=DemoLLM(); a=AdaptiveAgent(demo_handoff(tmp_path/'fixture'),Config(max_planner_chars=1000),llm,tmp_path/'run')
    s=a.load(); s.knowledge.facts['F00001'].text+=' '+('long scientific detail '*200); a.save(s)
    e=a.step(); final=a.load()
    assert e['event']=='terminated' and 'context_budget_exhausted' in e['reason'] and not llm.calls
    assert final.knowledge==s.knowledge
    assert not json.loads((a.root/'evictions'/'R001.json').read_text())['fits']


def test_partial_answer_protected_even_when_deferred(tmp_path):
    a=AdaptiveAgent(demo_handoff(tmp_path/'fixture'),Config(),DemoLLM(),tmp_path/'run')
    s=a.load(); q=s.knowledge.questions['Q0001']; q.status='partial'; q.answer='Important unique conclusion.'
    s.question_triage['Q0001']={'decision':'defer','round':1}
    p=a.planner_payload(s)
    assert p['questions']['Q0001']['partial']==q.answer
    assert 'Q0001' not in p.get('deferred',{})
