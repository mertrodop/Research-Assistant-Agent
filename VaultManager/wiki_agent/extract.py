"""Paper markdown -> Stage 0 -> Stage 1 global pipeline -> handoff dict (facts + open questions)."""
import json
import os
from pathlib import Path

from . import config
from .parse import parse_paper


def extract_paper(md_path, run_dir, llm=None, max_workers=3) -> dict:
    """Run (or resume: Stage 1 reuses its call logs) the extraction. Needs OPENROUTER_API_KEY unless llm is given."""
    from research_agent.core.config import ModelConfig
    from research_agent.core.llm_client import OpenAIClient
    from research_agent.stage1.global_pipeline import GlobalStage1Config, GlobalStage1Pipeline, GroupFailures
    from research_agent.stage1.source import PaperSource

    run_dir = Path(run_dir)
    handoff = run_dir / "stage1" / "stage1_agent_handoff.json"
    if handoff.exists():
        return json.loads(handoff.read_text(encoding="utf-8"))
    if llm is None:
        config.load_env()
        llm = OpenAIClient(provider="openrouter", timeout=300)
    pp, cp = parse_paper(md_path, run_dir / "stage0")
    extra = {"reasoning": {"effort": "low"}}
    cfg = GlobalStage1Config(
        reader=ModelConfig(model=config.STAGE1_MODEL, max_tokens=16000, temperature=0.7, extra_body=extra),
        checker=ModelConfig(model=config.STAGE1_MODEL, max_tokens=8000, temperature=0.2, extra_body=extra),
        max_facts_per_group=12, max_questions_per_group=4)
    p = GlobalStage1Pipeline(PaperSource(md_path, pp, cp), cfg, llm, run_dir / "stage1")
    reader, log, _, candidates, groups = p.read()
    for attempt in range(3):  # a group can hit the token limit by chance; successful groups stay cached, only failures rerun
        try:
            results = p.check_all(groups, candidates, max_workers=max_workers)
            break
        except GroupFailures:
            if attempt == 2:
                raise
    return p.commit(reader, log, results)
