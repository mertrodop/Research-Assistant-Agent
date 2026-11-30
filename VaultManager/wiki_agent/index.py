"""Embedding index over the facts and open questions of the wiki (the retrieval half of RAG).

find_related turns "read every note and match them in your head" into a lookup: the nearest fact/question pairs between
papers of a topic. The LLM then only judges those pairs. Vectors are cached per text, so a paper is embedded once.
"""
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from . import config

EMBED_MODEL = os.getenv("WIKI_EMBED_MODEL", "openai/text-embedding-3-small")
EVIDENCE = re.compile(r"\s*\([^()]*\bL\d+-\d+\)\s*$")          # "(Abstract L58-58)" at the end of a fact
MOTIVATION = re.compile(r"\s*\(motivated by [^()]*\)\s*$")      # "(motivated by [[slug#^F1]])" at the end of a question


def clean(text: str) -> str:
    return MOTIVATION.sub("", EVIDENCE.sub("", text)).strip()


def openrouter_embed(texts: list) -> list:
    from openai import OpenAI
    config.load_env()
    client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")
    out = []
    for i in range(0, len(texts), 128):
        out += [d.embedding for d in client.embeddings.create(model=EMBED_MODEL, input=texts[i:i + 128]).data]
    return out


class Index:
    def __init__(self, wiki, cache_dir, embed=None):
        self.wiki, self.embed = wiki, embed or openrouter_embed
        tag = re.sub(r"[^a-z0-9]+", "-", EMBED_MODEL.lower()) if embed is None else "custom"
        self.path = Path(cache_dir) / f"embeddings-{tag}.json"
        # ponytail: one JSON of rounded floats, loaded whole. Fine for tens of papers; switch to .npy/sqlite beyond that.
        self.store = json.loads(self.path.read_text()) if self.path.exists() else {}

    def items_t(self, topics: list) -> list:
        return [(tp, s, i, clean(t)) for tp in topics for s in self.wiki.topic_slugs(tp) for i, t in self.wiki.note_items(tp, s).items()]

    def items(self, topic: str = "") -> list:
        """(slug, id, cleaned text) for every fact and question; one topic, or the whole wiki when topic is empty."""
        return [(s, i, t) for _, s, i, t in self.items_t([topic] if topic else list(self.wiki.read_map()))]

    def _vectors(self, texts: list) -> np.ndarray:
        keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
        missing = sorted({(k, t) for k, t in zip(keys, texts) if k not in self.store})
        if missing:
            for (k, _), v in zip(missing, self.embed([t for _, t in missing])):
                self.store[k] = [round(float(x), 5) for x in v]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.store))
        m = np.array([self.store[k] for k in keys], dtype=np.float32)
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)

    def add_paper(self, topic: str, slug: str) -> int:
        """Embed one paper's facts and questions now (called when the paper is filed). Returns how many lines it has."""
        texts = [clean(t) for t in self.wiki.note_items(topic, slug).values()]
        self._vectors(texts)
        return len(texts)

    def topic_scores(self, texts: list) -> list:
        """How close a (not yet filed) paper is to each topic: for every paper line the best match in the topic, averaged over
        the 10 best lines. Evidence for the topic choice, not a verdict. Topics without papers get no score."""
        v = self._vectors([clean(t) for t in texts])
        out = []
        for topic, info in self.wiki.read_map().items():
            items = self.items(topic)
            if not items:
                out.append({"topic": topic, "score": None, "papers": 0, "description": info["description"]})
                continue
            best = np.sort((v @ self._vectors([t for _, _, t in items]).T).max(axis=1))[::-1][:10]
            out.append({"topic": topic, "score": round(float(best.mean()), 3), "papers": len({s for s, _, _ in items}),
                        "description": info["description"]})
        return sorted(out, key=lambda r: -(r["score"] if r["score"] is not None else -1))

    def related(self, topic: str, slug: str = "", k: int = 15, min_score: float = 0.35, scope: str = "topic") -> list:
        """Most similar fact/question pairs. scope 'topic': between different papers of the topic. scope 'other_topics': between the
        topic's papers and papers of other topics. Only pairs involving `slug` if given. A line appears in at most 2 pairs."""
        if scope not in ("topic", "other_topics"):
            raise ValueError("scope must be 'topic' or 'other_topics'")
        if scope == "topic":
            rows_a = rows_b = self.items_t([topic])
        else:
            rows_a = self.items_t([topic])
            rows_b = self.items_t([t for t in self.wiki.read_map() if t != topic])
        if not rows_a or not rows_b or (scope == "topic" and len({r[1] for r in rows_a}) < 2):
            return []
        va, vb = self._vectors([r[3] for r in rows_a]), self._vectors([r[3] for r in rows_b])
        sim = va @ vb.T
        pa, pb = np.array([r[1] for r in rows_a]), np.array([r[1] for r in rows_b])
        keep = (pa[:, None] != pb[None, :]) & (sim >= min_score)
        if scope == "topic":
            keep &= np.triu(np.ones_like(keep, dtype=bool), 1)
        if slug:
            keep &= (pa[:, None] == slug) | (pb[None, :] == slug)
        ia, ib = np.nonzero(keep)
        pairs, used = [], {}
        for t in np.argsort(-sim[ia, ib]):  # best first; a line may appear in at most 2 pairs, so the list stays varied
            ka, kb = ("a", ia[t]), ("b", ib[t]) if scope == "other_topics" else ("a", ib[t])
            if used.get(ka, 0) < 2 and used.get(kb, 0) < 2:
                x, y = rows_a[ia[t]], rows_b[ib[t]]
                pairs.append({"score": round(float(sim[ia[t], ib[t]]), 3),
                              "a": {"ref": f"[[{x[1]}#^{x[2]}]]", "topic": x[0], "text": x[3][:260]},
                              "b": {"ref": f"[[{y[1]}#^{y[2]}]]", "topic": y[0], "text": y[3][:260]}})
                used[ka], used[kb] = used.get(ka, 0) + 1, used.get(kb, 0) + 1
            if len(pairs) >= max(1, min(k, 30)):
                break
        return pairs

    def search(self, query: str, k: int = 8, min_score: float = 0.25) -> list:
        items = self.items()
        if not items:
            return []
        v, q = self._vectors([t for _, _, t in items]), self._vectors([query])[0]
        order = [i for i in np.argsort(-(v @ q))[:max(1, min(k, 20))] if v[i] @ q >= min_score]
        return [{"where": f"[[{items[i][0]}#^{items[i][1]}]]", "text": items[i][2][:220], "score": round(float(v[i] @ q), 3)} for i in order]
