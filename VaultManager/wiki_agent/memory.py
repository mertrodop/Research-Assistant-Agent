"""Agent memory, kept in the vault so it is readable and editable in Obsidian.

- episodic   Memory/episodes.jsonl            one line per finished run, written by the runner (not by the LLM)
- procedural Memory/procedures/<loop>.md      rules ("how to do it here"); `all.md` applies to every loop. Injected into
                                              the system prompt; an agent can propose a rule, a human approves it
- semantic   the wiki itself (facts, questions, reviews); `search` is the recall over it
"""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from .wiki import diff

LOOP_RE = re.compile(r"^(add|maintain|all)$")


class Memory:
    def __init__(self, vault):
        self.vault = Path(vault)
        self.root = self.vault / "Memory"
        self.episodes_path = self.root / "episodes.jsonl"

    # ---- episodic ----
    def log_episode(self, episode: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        row = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **episode}
        with self.episodes_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def episodes(self, loop: str = "", n: int = 5) -> list:
        if not self.episodes_path.exists():
            return []
        rows = [json.loads(line) for line in self.episodes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [r for r in rows if not loop or r.get("loop") == loop][-max(1, min(n, 20)):]

    # ---- procedural ----
    def procedure_path(self, loop: str) -> Path:
        if not LOOP_RE.match(loop):
            raise ValueError(f"loop must be add, maintain or all, got {loop!r}")
        return self.root / "procedures" / f"{loop}.md"

    def procedures_text(self, loop: str) -> str:
        parts = [self.procedure_path(k).read_text(encoding="utf-8").strip() for k in ("all", loop) if self.procedure_path(k).exists()]
        return "\n".join(p for p in parts if p)

    def with_rule(self, loop: str, rule: str) -> str:
        rule = " ".join(rule.split())
        if not 10 <= len(rule) <= 300:
            raise ValueError("a rule is one sentence of 10-300 characters")
        p = self.procedure_path(loop)
        old = p.read_text(encoding="utf-8") if p.exists() else f"# Rules for the {loop} loop\n\n"
        if f"- {rule}" in old:
            raise ValueError("this rule is already saved")
        return old.rstrip("\n") + f"\n- {rule}\n"

    def save_rule(self, loop: str, rule: str) -> None:
        new = self.with_rule(loop, rule)
        p = self.procedure_path(loop)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(new, encoding="utf-8")

    def rule_diff(self, loop: str, rule: str) -> str:
        p = self.procedure_path(loop)
        return diff(p.read_text(encoding="utf-8") if p.exists() else "", self.with_rule(loop, rule), f"Memory/procedures/{loop}.md")

    # ---- semantic recall over the wiki ----
    def search(self, query: str, k: int = 8) -> list:
        """Lines of Wiki notes and reviews that contain the most query words. Plain word match, no embeddings."""
        words = {w for w in re.findall(r"[a-z0-9]{3,}", query.lower())}
        if not words:
            return []
        hits = []
        for path in sorted((self.vault / "Wiki").glob("*/*.md")):
            for line in path.read_text(encoding="utf-8").splitlines():
                score = len(words & set(re.findall(r"[a-z0-9]{3,}", line.lower())))
                if score and len(line) > 20:
                    ident = re.search(r"\^([FQ]\d+)\s*$", line)
                    where = f"{path.parent.name}/{path.stem}" + (f"#^{ident.group(1)}" if ident else "")
                    hits.append((score, where, re.sub(r"\s*\^[FQ]\d+\s*$", "", line.lstrip("- "))[:220]))
        hits.sort(key=lambda h: -h[0])
        return [{"where": w, "text": t} for _, w, t in hits[:max(1, min(k, 20))]]
