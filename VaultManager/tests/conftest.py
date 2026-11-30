import json
import shutil

import pytest
from langchain_core.tools import StructuredTool

from research_agent.stage1.global_demo import GlobalDemoLLM, make_demo_source
from wiki_agent.tools import PREVIEW, TOOL_KINDS, Workspace

SLUG = "example-study"
SLUG2 = "example-study-follow-up"


def fake_embed(texts):
    """Bag-of-words hashing vectors: similar wording -> high cosine. No network."""
    import re
    import zlib
    out = []
    for t in texts:
        v = [0.0] * 4096
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            v[zlib.crc32(w.encode()) % 4096] += 1.0
        out.append(v)
    return out


@pytest.fixture
def ws(tmp_path):
    """Workspace over a tmp vault with two OCR'd papers; Stage 1 runs for real against the offline demo LLM."""
    md, _, _ = make_demo_source(tmp_path / "demo")
    for slug in (SLUG, SLUG2):
        dst = tmp_path / "vault" / "Papers" / slug / "md" / f"{slug}.md"
        dst.parent.mkdir(parents=True)
        shutil.copy(md, dst)
    return Workspace(tmp_path / "vault", tmp_path / "cache", llm=GlobalDemoLLM(), embed=fake_embed)


def local_tools(ws):
    """The same tools the MCP server exposes, but in-process (results as JSON text, like the MCP adapters return)."""
    names = [*TOOL_KINDS, *(PREVIEW + n for n, k in TOOL_KINDS.items() if k == "write")]
    out = []
    for n in names:
        fn = getattr(ws, n)
        out.append(StructuredTool.from_function(func=lambda _fn=fn, **kw: json.dumps(_fn(**kw)), name=n,
                                                description=fn.__doc__ or n, args_schema=_schema(fn)))
    return out


def _schema(fn):
    import inspect
    from pydantic import create_model
    sig = inspect.signature(fn)
    return create_model(fn.__name__, **{k: (p.annotation, ... if p.default is p.empty else p.default) for k, p in sig.parameters.items()})
