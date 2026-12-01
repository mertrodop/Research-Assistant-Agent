"""Tiny synthetic fixture for debugging without a real paper or API key."""
from pathlib import Path
import json, hashlib


def make_demo_source(root):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    text='# Example Study\nThe model uses two layers.\nThe test accuracy is 80%.\n\n## Limitations\nThe authors did not evaluate external datasets.\n'
    md=root/'demo.md'; md.write_text(text,encoding='utf-8')
    sections=[dict(section_id='S001',title='Example Study',kind='front_matter',heading_path=['Example Study'],parent_id=None,line_start=1,local_end=4,subtree_end=6,chunk_ids=[]),dict(section_id='S002',title='Limitations',kind='section',heading_path=['Example Study','Limitations'],parent_id='S001',line_start=5,local_end=6,subtree_end=6,chunk_ids=[])]
    blocks=[dict(section_id='S001',kind='heading',line_start=1,line_end=1),dict(section_id='S001',kind='paragraph',line_start=2,line_end=3),dict(section_id='S002',kind='heading',line_start=5,line_end=5),dict(section_id='S002',kind='paragraph',line_start=6,line_end=6)]
    parsed={'source':{'sha256':hashlib.sha256(md.read_bytes()).hexdigest(),'line_count':6},'metadata':{'title':'Example Study','title_source_line':1},'sections':sections,'blocks':blocks}
    p=root/'ParsedPaper.json'; c=root/'SectionCatalog.json'
    p.write_text(json.dumps(parsed),encoding='utf-8'); c.write_text(json.dumps(sections),encoding='utf-8')
    return md,p,c
