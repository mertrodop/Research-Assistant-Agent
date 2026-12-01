"""Shared audited calls for the global reader and grouped checker."""
import hashlib, json, time, uuid
from pathlib import Path
from ..core.llm_client import parse_completion
from ..schemas.scientific import utc_now

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def atomic_json(path, obj):
    path=Path(path); tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def archive_file(src, dest):
    """Write exact input bytes atomically; refuse to overwrite a different archive."""
    src,dest=Path(src),Path(dest)
    data=src.read_bytes()
    if dest.exists():
        if dest.read_bytes()!=data: raise ValueError('Archived input mismatch: '+str(dest))
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_name(dest.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        tmp.write_bytes(data); tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


class AuditedStage1Calls:
    def _call(self, unit, stage, messages, schema, model, validator):
        # Log every attempt; the original raw completion is never overwritten.
        path=self.log_dir/f'{unit.unit_id}_{stage}_{time.time_ns()}_{uuid.uuid4().hex[:6]}.json'
        log={'unit_id':unit.unit_id,'stage':stage,'at':utc_now(),'run_fingerprint':self.run_fingerprint,'prompt_hash':fingerprint(messages),'messages':messages,'model':model.model_dump(mode='json'),'schema':schema.__name__,'schema_json':schema.model_json_schema(),'raw':None,'parsed':None,'error':None,'status':'started'}
        atomic_json(path,log)
        start=time.monotonic()
        try:
            raw=self.llm.complete(messages,schema,model); log['raw']=raw
            # Persist raw data before any semantic/structural checks.
            atomic_json(path,log)
            result=parse_completion(raw,schema); log['parsed']=result.model_dump(mode='json')
            validator(result); log['status']='success'
            return result,str(path.relative_to(self.run_dir))
        except Exception as exc:
            log['error']=f'{type(exc).__name__}: {exc}'; log['status']='failed'
            raise
        finally:
            log['duration_seconds']=round(time.monotonic()-start,3)
            atomic_json(path,log)


    def usage_summary(self):
        records=[json.loads(p.read_text(encoding='utf-8')) for p in self.log_dir.glob('*.json')]
        records=[r for r in records if r.get('run_fingerprint')==self.run_fingerprint]
        usage=[(r.get('raw') or {}).get('usage') or {} for r in records]
        costs=[u.get('cost') for u in usage if isinstance(u.get('cost'),(int,float))]
        return {'attempts':len(records),'responses':sum(r.get('raw') is not None for r in records),'successful_calls':sum(r['status']=='success' for r in records),'failed_or_interrupted':sum(r['status']!='success' for r in records),'input_tokens':sum(u.get('prompt_tokens') or 0 for u in usage),'output_tokens':sum(u.get('completion_tokens') or 0 for u in usage),'reasoning_tokens':sum((u.get('completion_tokens_details') or {}).get('reasoning_tokens') or 0 for u in usage),'responses_with_reasoning_token_count':sum((u.get('completion_tokens_details') or {}).get('reasoning_tokens') is not None for u in usage),'total_tokens':sum(u.get('total_tokens') or 0 for u in usage),'reported_cost_usd':sum(costs) if costs else None,'responses_with_reported_cost':len(costs)}


