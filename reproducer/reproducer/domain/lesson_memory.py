"""Episodic memory across claims and papers (pure): which stored Reflexion lessons of OTHER
claims a reflection gets as hints, ranked beyond recency or exact matching.

  documents  one per current lesson (the newest stored for its claim + trial) of every store:
             its step, its failure signature and its text (lesson_docs)
  signature  how the run the lesson was about failed, computed by code: the run outcome class
             + direction vs the paper ("out_of_tolerance:worse", "not_completed", ...); a
             lesson stored with content failure_signature uses that (reflect writes it)
  ranking    BM25 (k1 1.5, b 0.75, idf ln(1 + (N - n + .5) / (n + .5))) of the query (the
             claim's signature, metric, dataset, setting, the code reason and its own earlier
             lessons) over step + signature + text, plus a boost for an exact signature match
             (SIGNATURE_BOOST) and for the claim's previous step (STEP_BOOST). A document is a
             candidate only with an exact signature match or a text score >= MIN_BM25;
             top-k by (-score, store, claim, trial, lesson id): the same stores always give the
             same hints.
Hints are LLM-written lessons of another claim: shown labelled ("hint from another claim, not
evidence for this claim"), never citable support (the reflect gate refuses rule evidence as
support; apply_lesson refuses a hints_used support for a metric-protocol change).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

from reproducer.domain.evidence import Evidence, without_system

K1 = 1.5
B = 0.75
SIGNATURE_BOOST = 2.0
STEP_BOOST = 1.0
MIN_BM25 = 1.0
TOP_K = 2
HINT_LABEL = "hint from another claim, not evidence for this claim"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    """Lower-case alphanumeric runs ("out_of_tolerance:worse" -> out, of, tolerance, worse)."""
    return _TOKEN_RE.findall(text.lower())


def outcome_signature(cls: str, direction: str | None) -> str:
    """The failure signature of a classified run outcome (rules/classify_run.RunOutcome)."""
    return f"{cls}:{direction}" if direction else cls


def _finite(v: object) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v) if math.isfinite(v) else None


def _direction(metric: str, diff: float) -> str | None:
    if diff == 0:
        return None
    from reproducer.domain.run_plan import metric_direction  # local: run_plan is heavy

    try:
        d = metric_direction(metric)
    except ValueError:
        return None
    return "better" if (diff > 0) == (d == "max") else "worse"


def run_signature(
    run: Mapping[str, object], metric: str, paper: float, abs_tol: float | None,
    rel_tol: float | None,
) -> str:  # fmt: skip
    """The signature of a stored run_result content, from evidence alone: not_completed (no
    finite claim metric with exit 0), verified (within the tolerance), else out_of_tolerance
    with the direction vs the paper."""
    metrics = run.get("metrics")
    value = _finite(metrics.get(metric)) if isinstance(metrics, Mapping) else None
    if run.get("exit_code") != 0 or value is None:
        return "not_completed"
    bound = max(abs_tol or 0.0, (rel_tol or 0.0) * abs(paper))
    diff = value - paper
    if abs(diff) <= bound + 1e-12:
        return "verified"
    return outcome_signature("out_of_tolerance", _direction(metric, diff))


@dataclass(frozen=True)
class LessonDoc:
    store: str  # the store folder name
    paper: str  # the paper source of the claim (paper_claim evidence), else the store name
    claim_id: str
    trial: int
    step: str
    signature: str
    text: str
    lesson_id: str
    group: str = ""  # the store's repeat group (providers/repeats.py); "" = the store name


def lesson_docs(store: str, evidence: Mapping[str, Evidence], group: str = "") -> list[LessonDoc]:
    """The current lesson (newest stored) per (claim, trial) of one store, in store order of
    first appearance, with its failure signature."""
    claims = {str(ev.content.get("claim_id")): ev for ev in evidence.values()
              if ev.kind == "paper_claim"}  # fmt: skip
    tols: dict[str, Evidence] = {}
    for ev in evidence.values():
        if ev.kind == "tolerance":
            tols.setdefault(str(ev.content.get("claim_id")), ev)
    newest: dict[tuple[str, int], Evidence] = {}
    for ev in evidence.values():
        c = ev.content
        if ev.kind != "lesson" or not isinstance(c.get("trial"), int):
            continue
        newest[(str(c.get("claim_id")), int(c["trial"]))] = ev
    out: list[LessonDoc] = []
    for (cid, trial), ev in newest.items():
        c, les = ev.content, ev.content.get("lesson") or {}
        sig = c.get("failure_signature")
        if not isinstance(sig, str):
            sig = "unknown"
            run = evidence.get(str(c.get("run_evidence_id")))
            claim, tol = claims.get(cid), tols.get(cid)
            if run is not None and claim is not None:
                cc = without_system(claim.content)
                paper = _finite(cc.get("value"))
                if paper is not None:
                    t = tol.content if tol is not None else {}
                    sig = run_signature(run.content, str(cc.get("metric")), paper,
                                        _finite(t.get("abs")), _finite(t.get("rel")))  # fmt: skip
        paper_src = claims[cid].source if cid in claims else store
        out.append(LessonDoc(store, paper_src, cid, trial, str(les.get("step", "")), sig,
                             str(les.get("text", "")), ev.evidence_id, group or store))  # fmt: skip
    return out


@dataclass(frozen=True)
class HintQuery:
    store: str  # the reflecting claim's store: its own lessons are excluded
    claim_id: str
    signature: str
    text: str  # metric, dataset, setting, code reason, the claim's earlier lessons
    previous_step: str | None = None
    paper: str = ""  # the claim's paper id (paper_claim source)
    group: str = ""  # the reflecting store's repeat group


@dataclass(frozen=True)
class Hint:
    doc: LessonDoc
    score: float  # bm25 + boost, rounded to 4 places
    bm25: float
    boost: float

    def as_content(self) -> dict[str, object]:
        return {**asdict(self.doc), "score": self.score, "bm25": self.bm25, "boost": self.boost}


def same_source(d: LessonDoc, q: HintQuery) -> bool:
    """The document is the claim's own lesson, or from another store of its paper / group."""
    if d.store == q.store:
        return d.claim_id == q.claim_id
    return bool((q.paper and d.paper == q.paper) or (q.group and (d.group or d.store) == q.group))


def _doc_tokens(d: LessonDoc) -> list[str]:
    return tokens(f"{d.step} {d.signature} {d.text}")


def bm25_scores(query: Sequence[str], docs: Sequence[Sequence[str]]) -> list[float]:
    """Okapi BM25 of the query terms (each distinct term once) against each document."""
    n = len(docs)
    if n == 0:
        return []
    avg = sum(len(d) for d in docs) / n or 1.0
    df = Counter(t for d in docs for t in set(d))
    terms = list(dict.fromkeys(query))
    out: list[float] = []
    for d in docs:
        tf = Counter(d)
        s = 0.0
        for t in terms:
            f = tf.get(t, 0)
            if not f:
                continue
            idf = math.log(1.0 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * f * (K1 + 1) / (f + K1 * (1 - B + B * len(d) / avg))
        out.append(s)
    return out


def rank_hints(docs: Sequence[LessonDoc], q: HintQuery, k: int = TOP_K) -> list[Hint]:
    """The top-k hints for the query (see the module docstring); the claim's own lessons (same
    store and claim) are never hints, and neither is any lesson of ANOTHER store of the same
    paper (same paper id) or the same repeat group, so repeats never feed each other hints
    (the reflecting store's other claims stay). Deterministic for the same documents."""
    pool = [d for d in docs if not same_source(d, q)]
    scores = bm25_scores(tokens(f"{q.signature} {q.text}"), [_doc_tokens(d) for d in pool])
    hits: list[Hint] = []
    for d, s in zip(pool, scores, strict=True):
        same_sig = d.signature == q.signature
        if not same_sig and s < MIN_BM25:
            continue
        boost = (SIGNATURE_BOOST if same_sig else 0.0) + (
            STEP_BOOST if q.previous_step and d.step == q.previous_step else 0.0)  # fmt: skip
        hits.append(Hint(d, round(s + boost, 4), round(s, 4), boost))
    hits.sort(key=lambda h: (-h.score, h.doc.store, h.doc.claim_id, h.doc.trial, h.doc.lesson_id))
    return hits[:k]


def hint_line(alias: str, h: Mapping[str, object]) -> str:
    """One labelled prompt line for a stored hint (hints_used content)."""
    return (f"[{alias}] {HINT_LABEL}: paper {h.get('paper')}, claim {h.get('claim_id')}, trial "
            f"{h.get('trial')}, step {h.get('step')}, failure {h.get('signature')} (score "
            f"{h.get('score')}): {h.get('text')}")  # fmt: skip
