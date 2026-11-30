"""Episodic memory (one line per run) and Reflexion lessons, as JSONL under memory_dir."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Memory:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _append(self, name: str, record: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": _now(), **record}, ensure_ascii=False) + "\n")

    def _read(self, name: str) -> list[dict]:
        path = self.root / name
        if not path.exists():
            return []
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def save_lesson(self, goal: str, failed_step: str, lesson: str) -> None:
        self._append("lessons.jsonl", {"goal": goal, "failed_step": failed_step, "lesson": lesson})

    def lessons(self, goal: str, limit: int = 5) -> list[str]:
        """Lessons for the same goal first, then the most recent others."""
        rows = self._read("lessons.jsonl")
        same = [r["lesson"] for r in rows if r.get("goal") == goal]
        other = [r["lesson"] for r in rows if r.get("goal") != goal]
        return list(dict.fromkeys(same[::-1] + other[::-1]))[:limit]

    def save_episode(self, record: dict) -> None:
        self._append("episodes.jsonl", record)
