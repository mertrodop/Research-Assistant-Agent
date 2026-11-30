"""The LLM wiki on disk: Wiki/map.md, Wiki/<Topic>/<slug>.md (facts + open questions), Wiki/<Topic>/LiteratureReview.md.

All writes go through this class so the guards (topic names, cited ids) hold for every caller.
"""
import difflib
import re
from pathlib import Path

import yaml

TOPIC_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]{0,39}$")
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,119}$")
REF_RE = re.compile(r"\[\[([^\]#|]+)#\^([FQ]\d+)\]\]")  # [[slug#^F00001]] points at a block id in a paper note
ID_RE = re.compile(r"\^([FQ]\d+)\s*$", re.M)
CROSS_RE = re.compile(r"(?ms)^## Cross-topic links[ \t]*$.*?(?=^## |\Z)")  # section whose bullets may cite other topics
BULLET_RE = re.compile(r"^- \[\[([^\]]+)\]\]\s*—\s*(.*)$")


def diff(old: str, new: str, name: str) -> str:
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), f"a/{name}", f"b/{name}")) or "(no change)"


def frontmatter(text: str) -> dict:
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    return (yaml.safe_load(m.group(1)) or {}) if m else {}


class Wiki:
    def __init__(self, vault):
        self.vault = Path(vault)
        self.wiki, self.papers = self.vault / "Wiki", self.vault / "Papers"
        self.map_path = self.wiki / "map.md"

    # ---- map ----
    def read_map(self) -> dict:
        topics, cur = {}, None
        if self.map_path.exists():
            for line in self.map_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("## "):
                    cur = topics.setdefault(line[3:].strip(), {"description": "", "papers": []})
                elif cur is not None and (m := BULLET_RE.match(line)):
                    cur["papers"].append((m.group(1), m.group(2)))
                elif cur is not None and line.strip() and not cur["description"]:
                    cur["description"] = line.strip()
        return topics

    @staticmethod
    def render_map(topics: dict) -> str:
        out = ["# Wiki Map", "", "Topic -> papers. Each topic folder has a `LiteratureReview.md`.", ""]
        for name, t in sorted(topics.items()):
            out += [f"## {name}", t["description"] or "(no description)"]
            out += [f"- [[{s}]] — {title}" for s, title in t["papers"]] + [""]
        return "\n".join(out)

    def map_text(self) -> str:
        return self.render_map(self.read_map())

    # ---- papers ----
    def paper_md(self, slug: str) -> Path:
        if not SLUG_RE.match(slug):
            raise ValueError(f"bad paper slug {slug!r}")
        return self.papers / slug / "md" / f"{slug}.md"

    def paper_title(self, slug: str) -> str:
        return str(frontmatter(self.paper_md(slug).read_text(encoding="utf-8")).get("title") or slug)

    def filed(self) -> set:
        return {s for t in self.read_map().values() for s, _ in t["papers"]}

    def unfiled(self) -> list:
        return sorted(p.name for p in self.papers.glob("*") if (p / "md" / f"{p.name}.md").exists() and p.name not in self.filed())

    # ---- topics ----
    def topic_dir(self, topic: str) -> Path:
        if not TOPIC_RE.match(topic):
            raise ValueError(f"bad topic name {topic!r}: letters, digits, space, _ or -, max 40 chars")
        return self.wiki / topic

    def review_path(self, topic: str) -> Path:
        return self.topic_dir(topic) / "LiteratureReview.md"

    def create_topic(self, topic: str, description: str) -> None:
        d = self.topic_dir(topic)
        topics = self.read_map()
        if topic in topics:
            raise ValueError(f"topic {topic!r} already exists")
        if any(topic.lower() == t.lower() for t in topics):
            raise ValueError(f"topic {topic!r} differs from an existing topic only by case")
        d.mkdir(parents=True, exist_ok=True)
        topics[topic] = {"description": " ".join(description.split())[:200], "papers": []}
        self.review_path(topic).write_text(f"# {topic} — Literature Review\n\n_No relations written yet._\n", encoding="utf-8")
        self._save_map(topics)

    def _save_map(self, topics: dict) -> None:
        self.wiki.mkdir(parents=True, exist_ok=True)
        self.map_path.write_text(self.render_map(topics), encoding="utf-8")

    def note_path(self, topic: str, slug: str) -> Path:
        if not SLUG_RE.match(slug):
            raise ValueError(f"bad paper slug {slug!r}")
        return self.topic_dir(topic) / f"{slug}.md"

    def place_paper(self, slug: str, topic: str, note_text: str) -> None:
        topics = self.read_map()
        if topic not in topics:
            raise ValueError(f"unknown topic {topic!r}; create_topic first")
        if slug in self.filed():
            raise ValueError(f"{slug} is already filed")
        self.note_path(topic, slug).write_text(note_text, encoding="utf-8")
        topics[topic]["papers"].append((slug, self.paper_title(slug)))
        self._save_map(topics)

    def topic_slugs(self, topic: str) -> list:
        return [s for s, _ in self.read_map().get(topic, {}).get("papers", [])]

    def read_note(self, topic: str, slug: str) -> str:
        return self.note_path(topic, slug).read_text(encoding="utf-8")

    def note_items(self, topic: str, slug: str) -> dict:
        """id -> text for every fact (^F) and open question (^Q) line of a paper note, in file order."""
        items = {}
        for line in self.read_note(topic, slug).splitlines():
            if m := re.search(r"\^([FQ]\d+)\s*$", line):
                items[m.group(1)] = re.sub(r"^- ", "", line[: m.start()]).strip()
        return items

    # ---- literature review ----
    def known_ids(self, topic: str) -> set:
        return {(s, i) for s in self.topic_slugs(topic) for i in ID_RE.findall(self.read_note(topic, s))}

    def all_known_ids(self) -> set:
        return {x for t in self.read_map() for x in self.known_ids(t)}

    def check_review(self, topic: str, text: str) -> list:
        """Problems that block writing. Main part: every citation must exist in this topic's notes. The '## Cross-topic links'
        section: every bullet must cite at least one id of this topic AND one id of another topic, all ids must exist."""
        cross = "\n".join(m.group(0) for m in CROSS_RE.finditer(text))
        main = CROSS_RE.sub("", text)
        here, everywhere = self.known_ids(topic), self.all_known_ids()
        problems = [f"unknown citation [[{s}#^{i}]]" for s, i in sorted({r for r in REF_RE.findall(main) if r not in here})]
        for bullet in (b for b in cross.splitlines() if b.lstrip().startswith("- ")):
            refs = REF_RE.findall(bullet)
            bad = sorted({r for r in refs if r not in everywhere})
            if bad:
                problems += [f"unknown citation [[{s}#^{i}]]" for s, i in bad]
            elif not any(r in here for r in refs) or not any(r not in here for r in refs):
                problems.append(f"cross-topic link must cite an id of this topic and an id of another topic: {bullet.strip()[:70]}")
        if not REF_RE.findall(text):
            problems.append("no citations: every relation must cite [[slug#^F00001]] or [[slug#^Q0001]]")
        return problems

    def write_review(self, topic: str, text: str) -> None:
        if problems := self.check_review(topic, text):
            raise ValueError("; ".join(problems))
        self.review_path(topic).write_text(text.rstrip() + "\n", encoding="utf-8")


def render_paper_note(slug: str, topic: str, handoff: dict, title: str, summary: str) -> str:
    sec = {s["section_id"]: s["title"] for s in handoff["sections"]}
    fm = yaml.safe_dump({"title": title, "slug": slug, "topic": topic, "source": f"[[Papers/{slug}/md/{slug}]]",
                         "summary": " ".join(summary.split()), "sha256": handoff["source_sha256"],
                         "facts": len(handoff["facts"]), "open_questions": len(handoff["questions"])},
                        allow_unicode=True, sort_keys=False, width=10**6)
    one = lambda s: " ".join(str(s).split())
    out = [f"---\n{fm}---", f"# {title}", "", "## Facts"]
    for f in handoff["facts"].values():
        ev = ", ".join(f"{sec.get(e['section_id'], e['section_id'])} L{e['line_start']}-{e['line_end']}" for e in f["evidence"])
        out.append(f"- {one(f['text'])} ({ev}) ^{f['fact_id']}")
    out += ["", "## Open questions"]
    for q in handoff["questions"].values():
        why = ", ".join(f"[[{slug}#^{i}]]" for i in q["motivating_fact_ids"])
        out.append(f"- {one(q['question'])}" + (f" (motivated by {why})" if why else "") + f" ^{q['question_id']}")
    return "\n".join(out) + "\n"
