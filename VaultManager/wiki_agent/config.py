"""Paths and models. Everything is overridable by env vars so the MCP subprocess sees the same values."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # VaultManager/
V4 = ROOT / "research_agent_v4"
if str(V4) not in sys.path:  # Stage 1 lives in the old folder; import it in place
    sys.path.insert(0, str(V4))


def vault_dir() -> Path:
    return Path(os.getenv("WIKI_VAULT", ROOT / "vault")).resolve()


def cache_dir() -> Path:
    return Path(os.getenv("WIKI_CACHE", ROOT / ".cache")).resolve()


AGENT_MODEL = os.getenv("WIKI_AGENT_MODEL", "qwen/qwen3.8-27b")
STAGE1_MODEL = os.getenv("WIKI_STAGE1_MODEL", "qwen/qwen3.8-27b")
AGENT_MAX_TOKENS = 8000  # per reply, reasoning included; without it OpenRouter reserves the model maximum (131k) and refuses when credits are low
MAX_STEPS = 28
MAX_ERRORS = 3
CONTEXT_BUDGET = 40000  # estimated tokens (chars/4) the model may see before old tool results are shrunk
PINNED = {"read_paper_note", "list_topic_papers"}  # index views: shrunk only after every other old tool result
KEEP_LAST = 4           # most recent messages are never shrunk


def load_env() -> None:
    """Read the key from VaultManager/.env or the repo root .env. Accepts OPENROUTER_API_KEY or OPEN_ROUTER_API_KEY."""
    import os

    from dotenv import load_dotenv
    for d in (ROOT, ROOT.parent):
        load_dotenv(d / ".env")
    if not os.getenv("OPENROUTER_API_KEY") and os.getenv("OPEN_ROUTER_API_KEY"):
        os.environ["OPENROUTER_API_KEY"] = os.environ["OPEN_ROUTER_API_KEY"]
