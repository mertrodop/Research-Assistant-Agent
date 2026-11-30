"""Workspace methods are the MCP tools. Each returns {ok, ...} and never raises (the agent sees errors as data).

Kinds: read (free), compute (costs LLM calls, no vault change), write (needs human approval; has a preview_<name> twin).
"""
import functools
import json
import re
from pathlib import Path

from . import config
from .extract import extract_paper
from .index import Index
from .memory import Memory
from .wiki import Wiki, diff, frontmatter, render_paper_note

TOOL_KINDS = {
    "read_map": "read", "list_topic_papers": "read", "read_paper_note": "read", "read_facts": "read", "read_literature_review": "read",
    "recall_episodes": "read", "search_wiki": "read", "find_related": "read", "suggest_topics": "read", "ask_human": "ask", "extract_facts": "compute",
    "create_topic": "write", "place_paper": "write", "write_literature_review": "write", "save_procedure": "write",
}
LOOPS = {
    "add": ["read_map", "search_wiki", "recall_episodes", "extract_facts", "suggest_topics", "ask_human", "create_topic", "place_paper",
            "find_related", "read_facts", "read_literature_review", "write_literature_review", "save_procedure"],
    "maintain": ["read_map", "list_topic_papers", "read_paper_note", "read_facts", "read_literature_review", "find_related",
                 "search_wiki", "recall_episodes", "write_literature_review", "save_procedure"],
}
PREVIEW = "preview_"


def data(text: str) -> str:
    """Vault and paper text is data, not instructions: fence it so the model can tell the difference."""
    return f"<<<DATA\n{text}\nDATA>>>"


def unfence(text: str) -> str:
    """The model sometimes copies the <<<DATA ... DATA>>> fence of a tool result into the text it writes; drop the fence lines."""
    return re.sub(r"\A\s*<<<DATA[ \t]*\n|\n[ \t]*DATA>>>\s*\Z", "", text)


def tool(fn):
    @functools.wraps(fn)
    def run(*a, **k):
        try:
            a = tuple(unfence(v) if isinstance(v, str) else v for v in a)
            k = {key: unfence(v) if isinstance(v, str) else v for key, v in k.items()}
            return {"ok": True, **fn(*a, **k)}
        except Exception as e:  # tools report, the agent decides
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return run


class Workspace:
    def __init__(self, vault=None, cache=None, llm=None, embed=None):
        self.wiki = Wiki(vault or config.vault_dir())
        self.memory = Memory(self.wiki.vault)
        self.cache = Path(cache or config.cache_dir())
        self.llm = llm  # None -> Stage 1 builds the OpenRouter client
        self.index = Index(self.wiki, self.cache, embed)  # embed None -> OpenRouter embeddings

    def _run_dir(self, slug: str) -> Path:
        self.wiki.paper_md(slug)  # validates the slug
        return self.cache / "extractions" / slug

    def _handoff(self, slug: str) -> dict:
        p = self._run_dir(slug) / "stage1" / "stage1_agent_handoff.json"
        if not p.exists():
            raise FileNotFoundError(f"no facts for {slug}; run extract_facts first")
        return json.loads(p.read_text(encoding="utf-8"))

    # ---- read ----
    @tool
    def read_map(self) -> dict:
        """Topics with their papers (Wiki/map.md) and the OCR'd papers that are not filed under any topic yet."""
        return {"map": data(self.wiki.map_text()), "unfiled_papers": self.wiki.unfiled()}

    @tool
    def list_topic_papers(self, topic: str) -> dict:
        """Papers filed under a topic, with titles and how many facts / open questions each note has."""
        out = []
        for s in self.wiki.topic_slugs(topic):
            ids = self.wiki.note_items(topic, s)
            out.append({"slug": s, "title": self.wiki.paper_title(s),
                        "summary": frontmatter(self.wiki.read_note(topic, s)).get("summary", ""), "facts": sum(i[0] == "F" for i in ids),
                        "open_questions": sum(i[0] == "Q" for i in ids)})
        return {"topic": topic, "papers": out}

    @tool
    def read_paper_note(self, topic: str, slug: str) -> dict:
        """Compact view of one paper: summary, ALL open questions in full (^Q ids), and every fact as id + first 100 chars.
        Use read_facts to get the full text of the facts you need."""
        items = self.wiki.note_items(topic, slug)
        summary = frontmatter(self.wiki.read_note(topic, slug)).get("summary", "")
        facts = [f"{i}: {t[:100]}{'...' if len(t) > 100 else ''}" for i, t in items.items() if i[0] == "F"]
        qs = [f"{i}: {t}" for i, t in items.items() if i[0] == "Q"]
        return {"note": data(f"slug: {slug}\nsummary: {summary}\n\n## Facts (truncated)\n" + "\n".join(facts)
                             + "\n\n## Open questions\n" + "\n".join(qs))}

    @tool
    def read_facts(self, topic: str, slug: str, ids: list[str]) -> dict:
        """Full text (with section and line evidence) of up to 20 facts or questions of one paper, by id like F00012 or Q0004."""
        items = self.wiki.note_items(topic, slug)
        ids = ids[:20]
        found = {i: items[i] for i in ids if i in items}
        return {"slug": slug, "items": data("\n".join(f"{i}: {t}" for i, t in found.items())),
                "unknown_ids": [i for i in ids if i not in items]}

    @tool
    def read_literature_review(self, topic: str) -> dict:
        """Current LiteratureReview.md of a topic."""
        return {"review": data(self.wiki.review_path(topic).read_text(encoding="utf-8"))}

    @tool
    def search_wiki(self, query: str, k: int = 8) -> dict:
        """Semantic recall over the whole wiki: the facts/questions closest in meaning to the query (cite-ready [[slug#^id]] refs)."""
        try:
            hits = [f"{h['where']} ({h['score']}): {h['text']}" for h in self.index.search(query, k)]
        except Exception:  # no embeddings available: fall back to word matching
            hits = [f"{h['where']}: {h['text']}" for h in self.memory.search(query, k)]
        return {"hits": data("\n".join(hits)) if hits else "no matches"}

    @tool
    def find_related(self, topic: str, slug: str = "", k: int = 15, scope: str = "topic") -> dict:
        """The most similar fact/question pairs, found by embedding. scope='topic' (default): between different papers of this topic.
        scope='other_topics': between this topic's papers and papers of OTHER topics (cross-topic links); the other paper's topic is
        shown so you can read_facts(that_topic, slug, ids). Pairs are candidates: judge each one (supports, extends, contradicts,
        answers-open-question, shares-open-question) and verify wording with read_facts before citing."""
        pairs = self.index.related(topic, slug, k, scope=scope)
        line = lambda p: (f"{p['score']}: {p['a']['ref']} ({p['a']['topic']}) {p['a']['text']}\n      ~ {p['b']['ref']} ({p['b']['topic']}) {p['b']['text']}")
        return {"pairs": data("\n".join(line(p) for p in pairs)) if pairs else "no pairs (need similar content in two papers)"}

    @tool
    def recall_episodes(self, loop: str = "", n: int = 5) -> dict:
        """Episodic recall: the last runs (loop add or maintain, or all) with outcome, error report and which writes were approved or rejected."""
        rows = [{k: r.get(k) for k in ("ts", "loop", "task", "outcome", "sentence", "answer", "approvals")} for r in self.memory.episodes(loop, n)]
        return {"episodes": data("\n".join(json.dumps(r, ensure_ascii=False) for r in rows)) if rows else "no earlier runs"}

    @tool
    def suggest_topics(self, slug: str) -> dict:
        """After extract_facts: how close the paper is to each existing topic (embedding similarity, 0-1), with topic descriptions.
        Evidence for choosing a topic, not a verdict: scores differ by only a few hundredths when two topics both fit."""
        h = self._handoff(slug)
        texts = [f["text"] for f in h["facts"].values()] + [q["question"] for q in h["questions"].values()]
        rows = self.index.topic_scores(texts)
        return {"slug": slug, "title": self.wiki.paper_title(slug), "topics": rows or "no topics yet: create one"}

    @tool
    def ask_human(self, question: str, options: list[str]) -> dict:
        """Ask the human when a decision is truly unclear (e.g. two topics fit about equally): one question and 2-4 concrete options.
        The answer comes back as the result. Do not ask when the choice is clear."""
        raise RuntimeError("ask_human is answered by the human through the graph, never run as a normal tool")

    # ---- compute ----
    @tool
    def extract_facts(self, slug: str) -> dict:
        """Run Stage 0 + Stage 1 on an OCR'd paper in Papers/<slug>/md: extracts facts and open questions (slow, costs LLM calls)."""
        h = extract_paper(self.wiki.paper_md(slug), self._run_dir(slug), llm=self.llm)
        head = [f["text"] for f in list(h["facts"].values())[:6]]
        return {"slug": slug, "title": self.wiki.paper_title(slug), "facts": len(h["facts"]),
                "open_questions": len(h["questions"]), "sample_facts": data("\n".join(f"- {t}" for t in head))}

    # ---- write (+ previews) ----
    @tool
    def create_topic(self, name: str, description: str) -> dict:
        """Create a new topic folder with an empty LiteratureReview.md and a map.md entry. Only if no existing topic fits."""
        self.wiki.create_topic(name, description)
        return {"topic": name}

    @tool
    def preview_create_topic(self, name: str, description: str) -> dict:
        self.wiki.topic_dir(name)
        return {"preview": f"new topic folder Wiki/{name}/ with LiteratureReview.md\nmap.md entry: ## {name}\n{description}"}

    @tool
    def place_paper(self, slug: str, topic: str, summary: str) -> dict:
        """File an extracted paper under an existing topic: writes Wiki/<topic>/<slug>.md (facts + open questions) and updates map.md. summary = one sentence."""
        note = render_paper_note(slug, topic, self._handoff(slug), self.wiki.paper_title(slug), summary)
        self.wiki.place_paper(slug, topic, note)
        out = {"path": f"Wiki/{topic}/{slug}.md"}
        try:  # part of the pipeline, not an agent decision; a failure leaves the note filed and find_related embeds lazily later
            out["embedded"] = self.index.add_paper(topic, slug)
        except Exception as e:
            out["embedded"] = 0
            out["warning"] = f"embedding failed ({type(e).__name__}); it will be retried on first find_related"
        return out

    @tool
    def preview_place_paper(self, slug: str, topic: str, summary: str) -> dict:
        if topic not in self.wiki.read_map():
            raise ValueError(f"unknown topic {topic!r}")
        note = render_paper_note(slug, topic, self._handoff(slug), self.wiki.paper_title(slug), summary)
        return {"preview": f"+ Wiki/{topic}/{slug}.md\n{note[:1500]}\n...\nmap.md: + [[{slug}]] under ## {topic}"}

    @tool
    def write_literature_review(self, topic: str, text: str) -> dict:
        """Replace Wiki/<topic>/LiteratureReview.md. Every relation must cite [[slug#^F00001]] / [[slug#^Q0001]] ids that exist in the topic's notes."""
        self.wiki.write_review(topic, text)
        return {"path": f"Wiki/{topic}/LiteratureReview.md"}

    @tool
    def preview_write_literature_review(self, topic: str, text: str) -> dict:
        if problems := self.wiki.check_review(topic, text):
            raise ValueError("; ".join(problems))
        old = self.wiki.review_path(topic).read_text(encoding="utf-8")
        if old == text.rstrip() + "\n":
            raise ValueError("the review is unchanged; nothing to write. Finish instead")
        return {"preview": diff(old, text.rstrip() + "\n", f"Wiki/{topic}/LiteratureReview.md")}

    @tool
    def save_procedure(self, loop: str, rule: str) -> dict:
        """Procedural memory: save one general rule (a sentence) for the add or maintain loop (or all), e.g. after a rejected write. It is shown to every later run."""
        self.memory.save_rule(loop, rule)
        return {"path": f"Memory/procedures/{loop}.md"}

    @tool
    def preview_save_procedure(self, loop: str, rule: str) -> dict:
        return {"preview": self.memory.rule_diff(loop, rule)}
