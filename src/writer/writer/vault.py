"""Read-only access to the team vault. Formats (see tests/fixtures/README.md):

- OCR paper notes (Ece): Papers/<slug>/md/<slug>.md, YAML frontmatter with `source_pdf`.
- Reproducer notes (Mert): Papers/<paper>.md, Claims/, Runs/, Unknowns/, Lessons/, with
  `generated_by: reproducer` and `type` in the frontmatter.
- Summaries (Emre): Summaries/<slug>.md (folder assumed until the format is agreed).

The writer never writes into the vault.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_FM_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.S)
_HEAD_RE = re.compile(r"(?m)^(#{1,6})[ \t]+(.+?)[ \t]*$")
_WORD_RE = re.compile(r"[a-z0-9]+")
_SKIP_DIRS = {"raw", "figures", "Inbox", ".obsidian", "staging"}
# Sections that are bookkeeping, not content.
_SKIP_HEADINGS = {"references check", "validation", "references", "acknowledgements",
                  "impact statement", "totals", "environment", "runs", "tolerance", "info",
                  "approvals", "command", "execution", "metrics"}
_STOP = set("""a an and are as at be but by can do for from has have in into is it its of on
or our that the their this to was we were what which with without about how why using use
paper papers work study""".split())


def tokens(text: str) -> list[str]:
    return [t for t in _WORD_RE.findall(text.lower()) if len(t) > 2 and t not in _STOP]


@dataclass
class Note:
    path: str  # vault-relative, forward slashes
    meta: dict
    body: str
    kind: str  # paper | summary | concept | reproduction | claim | run | unknown | lesson | other
    title: str
    _sections: list[tuple[str, str]] | None = field(default=None, repr=False)

    @property
    def slug(self) -> str:
        """OCR notes and summaries: the paper slug (folder / file stem)."""
        parts = self.path.split("/")
        if self.kind == "paper" and len(parts) >= 4:
            return parts[1]
        return Path(self.path).stem

    def sections(self) -> list[tuple[str, str]]:
        """(heading, text) for each heading of level >= 2; the title heading is skipped."""
        if self._sections is None:
            body = self.body.replace("<!-- reproducer:begin -->", "").replace(
                "<!-- reproducer:end -->", "")
            out: list[tuple[str, str]] = []
            matches = [m for m in _HEAD_RE.finditer(body) if len(m.group(1)) >= 2]
            for i, m in enumerate(matches):
                end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
                text = re.sub(r"<!--.*?-->", "", body[m.end():end], flags=re.S).strip()
                out.append((m.group(2).strip(), text))
            self._sections = out
        return self._sections

    def section(self, heading: str) -> tuple[str, str] | None:
        want = heading.strip().lower()
        secs = self.sections()
        for h, t in secs:
            if h.lower() == want:
                return h, t
        for h, t in secs:  # "Related Work" finds "6. Related Work"
            if want in h.lower():
                return h, t
        return None


@dataclass
class Hit:
    path: str
    heading: str
    title: str
    kind: str
    score: float
    snippet: str


def _kind(rel: str, meta: dict) -> str:
    if meta.get("generated_by") == "reproducer":
        t = str(meta.get("type", "other"))
        return "reproduction" if t == "paper" else t
    if "source_pdf" in meta:
        return "paper"
    top = rel.split("/", 1)[0]
    return {"Summaries": "summary", "Concepts": "concept"}.get(top, "other")


def parse_note(root: Path, path: Path) -> Note:
    text = path.read_text(encoding="utf-8")
    meta: dict = {}
    body = text
    m = _FM_RE.match(text)
    if m:
        loaded = yaml.safe_load(m.group(1))
        meta = loaded if isinstance(loaded, dict) else {}
        body = text[m.end():]
    rel = path.relative_to(root).as_posix()
    title = str(meta.get("title") or "")
    if not title:
        h1 = re.search(r"(?m)^#[ \t]+(.+?)[ \t]*$", body)
        title = h1.group(1) if h1 else path.stem
    return Note(rel, meta, body, _kind(rel, meta), title)


class Vault:
    def __init__(self, root: Path, aliases: dict[str, str] | None = None):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"vault not found: {self.root}")
        self.aliases = dict(aliases or {})
        self.notes: dict[str, Note] = {}
        for p in sorted(self.root.rglob("*.md")):
            rel_parts = p.relative_to(self.root).parts
            if any(part in _SKIP_DIRS for part in rel_parts[:-1]):
                continue
            note = parse_note(self.root, p)
            self.notes[note.path] = note

    # ---- listing ---------------------------------------------------------------------

    def of_kind(self, kind: str) -> list[Note]:
        return [n for n in self.notes.values() if n.kind == kind]

    def papers(self) -> list[Note]:
        return self.of_kind("paper")

    def reproductions(self) -> list[Note]:
        return self.of_kind("reproduction")

    def reproduction(self, paper_id: str) -> Note | None:
        for n in self.reproductions():
            if str(n.meta.get("paper")) == paper_id:
                return n
        return None

    def claims(self, paper_id: str) -> list[Note]:
        return [n for n in self.of_kind("claim") if str(n.meta.get("paper")) == paper_id]

    def unknowns(self, paper_id: str) -> list[Note]:
        return [n for n in self.of_kind("unknown") if str(n.meta.get("paper")) == paper_id]

    def paper_by_slug(self, slug: str) -> Note | None:
        for n in self.papers():
            if n.slug == slug:
                return n
        return None

    def paper_for_reproduction(self, paper_id: str) -> tuple[Note | None, str]:
        """Join a reproducer paper id to its OCR note. There is no shared key yet
        (interface request 1), so: an explicit alias, else a unique title-word match."""
        if paper_id in self.aliases:
            return self.paper_by_slug(self.aliases[paper_id]), "alias"
        want = paper_id.lower()
        matches = [n for n in self.papers() if want in tokens(n.title)]
        if len(matches) == 1:
            return matches[0], "title match (no shared key yet)"
        return None, "not found" if not matches else "ambiguous title match"

    def paper_for_summary(self, summary: Note) -> Note | None:
        return self.paper_by_slug(Path(summary.path).stem)

    def inventory(self) -> dict:
        """Short overview for the planner (projected: titles and ids only)."""
        reps = []
        for r in self.reproductions():
            pid = str(r.meta.get("paper"))
            paper, how = self.paper_for_reproduction(pid)
            reps.append({
                "id": pid,
                "claims_total": r.meta.get("claims_total"),
                "claims_verified": r.meta.get("claims_verified"),
                "paper_title": paper.title if paper else None,
                "joined_by": how,
            })
        return {
            "papers": [{"slug": n.slug, "title": n.title, "year": str(n.meta.get("year") or "")}
                       for n in self.papers()],
            "summaries": [n.title for n in self.of_kind("summary")],
            "concepts": [n.title for n in self.of_kind("concept")],
            "reproductions": reps,
        }

    # ---- search ----------------------------------------------------------------------

    def search(self, query: str, k: int = 5) -> list[Hit]:
        """Keyword search over content sections (papers, summaries, concepts). Scores are
        tf-idf-like over sections; reproduction notes are reached with their own tools."""
        q = set(tokens(query))
        if not q:
            return []
        docs: list[tuple[Note, str, str, list[str]]] = []
        for n in self.notes.values():
            if n.kind not in {"paper", "summary", "concept"}:
                continue
            for heading, text in n.sections():
                if heading.lower().rstrip(".") in _SKIP_HEADINGS or len(text) < 40:
                    continue
                docs.append((n, heading, text, tokens(text)))
        df: dict[str, int] = {t: 0 for t in q}
        for *_, toks in docs:
            s = set(toks)
            for t in q:
                df[t] += t in s
        hits: list[Hit] = []
        for n, heading, text, toks in docs:
            score = 0.0
            head_t, title_t = set(tokens(heading)), set(tokens(n.title))
            for t in q:
                tf = toks.count(t)
                idf = math.log(1 + len(docs) / (1 + df[t]))
                score += idf * (math.log1p(tf) + 1.5 * (t in head_t) + 1.0 * (t in title_t))
            if score > 0:
                snippet = " ".join(text.split())[:160]
                hits.append(Hit(n.path, heading, n.title, n.kind, round(score, 2), snippet))
        hits.sort(key=lambda h: -h.score)
        return hits[:k]


# ---- reproducer note parsing ---------------------------------------------------------------

_RESULT_PATTERNS = {
    "paper": re.compile(r"^- Paper: (?P<paper_value>\S+)(?: (?P<unit>\S+))? ± (?P<tolerance>\S+)$"),
    "ours": re.compile(r"^- Ours: (?P<our_value>\S+)"),
    "diff": re.compile(r"^- \|diff\|: (?P<abs_diff>\S+) (?P<cmp><=|>) \S+$"),
}


def parse_claim(note: Note) -> dict[str, str]:
    """Fields of a reproducer claim note, as strings exactly as rendered. Numbers are only in
    the Markdown body today (interface request 3), so they are read from `## Result`."""
    m = note.meta
    out: dict[str, str] = {k: str(m[k]) for k in
                           ("paper", "claim_id", "metric", "status", "fidelity", "verdict")
                           if m.get(k) is not None}
    body = note.body
    quote = re.search(r"(?m)^> (.+)$", body)
    if quote:
        out["quote"] = quote.group(1).strip()
    for key, rx in (("location", r"^- Location: (.+)$"), ("setting", r"^- Setting: (.+)$")):
        mm = re.search(rx, body, re.M)
        if mm:
            out[key] = mm.group(1).strip()
    mm = re.search(r"(?m)^- Metric: `[^`]+`(?: (\S+))?; dataset (.+?), split (.+)$", body)
    if mm:
        out["dataset"], out["split"] = mm.group(2).strip(), mm.group(3).strip()
    sec = note.section("Result")
    for line in (sec[1].splitlines() if sec else []):
        line = line.strip()
        for rx in _RESULT_PATTERNS.values():
            mm = rx.match(line)
            if mm:
                out.update({k: v for k, v in mm.groupdict().items() if v is not None})
    if out.get("our_value") == "-":  # "- Ours: - (no completed run)"
        del out["our_value"]
    out.pop("cmp", None)
    return out


def parse_unknown(note: Note) -> dict[str, str]:
    m = note.meta
    out = {k: str(m[k]) for k in ("paper", "unknown", "status", "origin") if m.get(k) is not None}
    sec = note.section("Assumptions")
    if sec:
        vals = [ln[2:].split(" (by ")[0].strip() for ln in sec[1].splitlines()
                if ln.startswith("- ") and ln.strip() != "- None."]
        if vals:
            out["assumed"] = ", ".join(dict.fromkeys(vals))
    sec = note.section("Status")
    if sec:
        res = re.search(r"(?m)^- Resolution: (.+?)(?: by .*)?$", sec[1])
        if res:
            out["resolution"] = res.group(1).strip()
    return out
