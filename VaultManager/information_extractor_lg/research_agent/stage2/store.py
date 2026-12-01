"""Read a Stage I handoff; persist Stage II separately with idempotent commits."""
import json
from pathlib import Path
from ..stage1.source import PaperSource, ReadingUnit
from ..stage1.pipeline import atomic_json, fingerprint
from ..schemas.scientific import KnowledgeStore

class PaperBundle:
    def __init__(self, handoff_path, source_paths=None, allow_partial=False):
        self.path=Path(handoff_path).resolve()
        self.raw=json.loads(self.path.read_text(encoding='utf-8'))
        if self.raw.get('schema_version')!='stage1-agent-handoff-v2.1':
            raise ValueError('Expected no-summary Stage I v2.1 handoff')
        if not self.raw['reading_complete'] and not allow_partial:
            raise ValueError('Stage I incomplete. Finish extraction or explicitly allow_partial_stage1.')
        p=self.raw['source_paths']
        self.source=PaperSource(*(source_paths or (p['markdown'],p['parsed_paper'],p['section_catalog'])))
        if self.source.sha256!=self.raw['source_sha256'] or self.source.paper_id!=self.raw['paper_id']:
            raise ValueError('Stage I handoff/source mismatch')
        if self.raw['sections']!=self.source.catalog:
            raise ValueError('Stage I handoff/catalog mismatch')
        self.units={u['unit_id']:ReadingUnit.model_validate(u) for u in self.raw['reading_plan']}
        # Skipped sections can be retrieved, using section ID as their evidence unit.
        for sid,s in self.source.sections.items():
            if not any(u.section_id==sid for u in self.units.values()) and s['line_start']<=s['local_end']:
                self.units[sid]=ReadingUnit(unit_id=sid,section_id=sid,title=s['title'],kind=s['kind'],heading_path=s.get('heading_path',[]),line_start=s['line_start'],line_end=s['local_end'],oversized_atomic_block=False)
        for uid,u in self.units.items():
            s=self.source.sections[u.section_id]
            if not s['line_start']<=u.line_start<=u.line_end<=s['local_end']:
                raise ValueError('Invalid reading unit boundaries: '+uid)
        for sid,s in self.source.sections.items():
            if s['line_start']>s['local_end']: continue
            spans=sorted((u.line_start,u.line_end) for u in self.units.values() if u.section_id==sid)
            cursor=s['line_start']
            for a,z in spans:
                if a!=cursor: raise ValueError('Reading units do not cover complete local section '+sid)
                cursor=z+1
            if cursor!=s['local_end']+1: raise ValueError('Incomplete local section '+sid)
        self.initial=KnowledgeStore.model_validate({k:self.raw[k] for k in ('paper_id','facts','candidate_facts','questions','clusters','contradictions')})
        self.validate_initial()
        self.identity=fingerprint({'handoff':self.raw,'parsed':self.source.parsed,'catalog':self.source.catalog})

    def check_evidence(self,e):
        u=self.units.get(e.unit_id)
        if not u or u.section_id!=e.section_id or not u.line_start<=e.line_start<=e.line_end<=u.line_end:
            raise ValueError(f'Invalid evidence reference: {e}')

    def validate_initial(self):
        k=self.initial
        for fid,f in k.facts.items():
            if fid!=f.fact_id or not f.evidence: raise ValueError('Invalid fact: '+fid)
            for e in f.evidence: self.check_evidence(e)
            if f.source_candidate_id not in k.candidate_facts: raise ValueError('Missing source candidate')
        for cid,c in k.candidate_facts.items():
            if cid!=c.candidate_id or (c.verdict=='supported')!=(c.accepted_fact_id in k.facts): raise ValueError('Invalid candidate mapping: '+cid)
            if c.accepted_fact_id and k.facts[c.accepted_fact_id].source_candidate_id!=cid: raise ValueError('Invalid candidate backlink')
            for e in c.evidence: self.check_evidence(e)
        for qid,q in k.questions.items():
            if qid!=q.question_id or not set(q.motivating_candidate_ids)<=k.candidate_facts.keys() or not set(q.motivating_fact_ids)<=k.facts.keys(): raise ValueError('Invalid question anchors: '+qid)
            if set(q.motivating_candidate_ids)!={a.candidate_id for a in q.motivating_candidates}: raise ValueError('Invalid anchor list')
            for a in q.motivating_candidates:
                c=k.candidate_facts[a.candidate_id]
                if (a.verdict,a.accepted_fact_id,a.checker_reason)!=(c.verdict,c.accepted_fact_id,c.reason): raise ValueError('Invalid anchor snapshot')
