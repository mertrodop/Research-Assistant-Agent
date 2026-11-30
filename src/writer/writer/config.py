"""Settings. The model interface follows the team's choice: an OpenAI-compatible endpoint,
OpenRouter by default. Keys come from the environment or `src/writer/.env` (git-ignored)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent  # src/writer

# Mert's reproducer reads OPENROUTER_API_KEY, Ece's ra_agent reads OPEN_ROUTER_API_KEY.
API_KEY_ENVS = ("OPENROUTER_API_KEY", "OPEN_ROUTER_API_KEY")


def load_dotenv(path: Path) -> None:
    """Minimal .env reader (KEY=VALUE, optional `export`). Never overrides the environment."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass
class LLMSettings:
    base_url: str = "https://openrouter.ai/api/v1"
    # Free model (no cost; 20 requests/min, 50/day without bought credits). It supports
    # json_schema. google/gemma-4-31b-it:free (json_mode object) is the alternative; its
    # upstream provider returned 429 on 2026-11-30.
    model: str = "nvidia/nemotron-3.5-super-vl:free"
    api_key_envs: tuple[str, ...] = API_KEY_ENVS
    temperature: float = 0.0
    max_tokens: int = 2500
    json_mode: str = "schema"  # schema | object | none (same values as OPENROUTER_JSON_MODE)
    timeout_s: float = 120.0
    min_interval_s: float = 0.0  # pause between calls; 3.2 s keeps under 20 requests/min
    # Reasoning models spend reply tokens on thinking; "low" leaves room for the JSON.
    # Sent as OpenRouter's `reasoning` parameter; empty string = do not send it.
    reasoning_effort: str = "low"

    @property
    def is_free(self) -> bool:
        return self.model.endswith(":free")

    def api_key(self) -> str | None:
        for name in self.api_key_envs:
            value = os.environ.get(name)
            if value:
                return value
        return None


@dataclass
class Limits:
    """Every loop is bounded here; code, not the model, decides when to stop."""

    plan_attempts: int = 3  # first plan + 2 retries after a failed plan gate
    research_steps: int = 8  # ReAct steps per section
    research_errors: int = 2  # consecutive tool errors before a section stops
    replans: int = 1  # gap-driven re-plans
    compile_attempts: int = 3
    revisions: int = 2
    trials: int = 2  # Reflexion: first trial + 1 retry with a lesson
    token_budget: int = 200_000
    obs_chars: int = 1500  # cap on one tool observation
    keep_last_obs: int = 3  # older observations shrink to one line
    cards_per_section: int = 8
    max_sections: int = 8


@dataclass
class Settings:
    vault_dir: Path
    out_dir: Path
    memory_dir: Path
    llm: LLMSettings = field(default_factory=LLMSettings)
    limits: Limits = field(default_factory=Limits)
    compile: bool = True
    # Reproducer paper id -> OCR note slug. Needed until interface request 1 is resolved.
    paper_aliases: dict[str, str] = field(default_factory=dict)


def make_settings(
    vault_dir: Path,
    out_dir: Path,
    memory_dir: Path | None = None,
    *,
    compile: bool = True,
    paper_aliases: dict[str, str] | None = None,
) -> Settings:
    load_dotenv(PACKAGE_ROOT / ".env")
    llm = LLMSettings()
    llm.base_url = os.environ.get("WRITER_LLM_BASE_URL", llm.base_url)
    llm.model = os.environ.get("WRITER_LLM_MODEL", llm.model)
    llm.json_mode = os.environ.get(
        "WRITER_JSON_MODE", os.environ.get("OPENROUTER_JSON_MODE", llm.json_mode)
    )
    llm.reasoning_effort = os.environ.get("WRITER_REASONING_EFFORT", llm.reasoning_effort)
    llm.min_interval_s = float(os.environ.get("WRITER_MIN_INTERVAL_S", 3.2 if llm.is_free else 0))
    limits = Limits()
    if llm.is_free:
        # Free tier: 50 requests a day. A 6-section run with 5 steps each used all 50 (run
        # nemotron-2, 2026-11-30), so: at most 4 sections, 4 steps each (about 25-30 calls).
        limits.plan_attempts, limits.research_steps, limits.replans = 2, 4, 1
        limits.max_sections = 4
        limits.compile_attempts, limits.revisions, limits.trials = 1, 1, 1
    if os.environ.get("WRITER_TOKEN_BUDGET"):
        limits.token_budget = int(os.environ["WRITER_TOKEN_BUDGET"])
    if os.environ.get("WRITER_RESEARCH_STEPS"):
        limits.research_steps = int(os.environ["WRITER_RESEARCH_STEPS"])
    return Settings(
        vault_dir=Path(vault_dir),
        out_dir=Path(out_dir),
        memory_dir=Path(memory_dir) if memory_dir else PACKAGE_ROOT / "memory",
        llm=llm,
        limits=limits,
        compile=compile,
        paper_aliases=dict(paper_aliases or {}),
    )
