"""Read-only tools of the researcher (ReAct). Each returns a short, projected observation;
evidence cards are created here by code, with exact quotes, and the model only chooses which
to keep."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from writer.bib import cite_key
from writer.ledger import Ledger
from writer.vault import Note, Vault, parse_claim, parse_unknown

VERDICT_TEXT = {"within_tolerance": "within tolerance", "outside_tolerance": "outside tolerance",
                "no_completed_run": "no completed run"}


@dataclass
class Observation:
    text: str
    candidates: list[str] = field(default_factory=list)  # card ids offered to the model
    kept: list[str] = field(default_factory=list)
    error: bool = False


def _clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    if len(text) <= n:
        return text
    cut = text[:n]
    stop = cut.rfind(". ")
    return cut[: stop + 1] if stop > n // 2 else cut + " ..."


class ResearchTools:
    def __init__(self, vault: Vault, ledger: Ledger, obs_chars: int = 1500):
        self.vault = vault
        self.ledger = ledger
        self.obs_chars = obs_chars
        self.offered: set[str] = set()

    DESCRIPTION = """Tools (arg is one string):
- search: arg = keywords. Finds sections of paper notes and summaries. Returns note#heading handles.
- read_section: arg = "<note path>#<heading>" exactly as search printed it. Returns the section split into candidate evidence cards.
- list_reproductions: arg = "". Lists the papers the reproducer ran, with claim counts.
- read_reproduction: arg = "<paper id>". Returns one candidate card per reproduced claim (numbers in fields) and per open/resolved unknown.
- keep: arg = comma-separated card ids, e.g. "E3,E5". Keeps candidates for this section.
- finish: arg = "". Ends research for this section."""

    def run(self, tool: str, arg: str) -> Observation:
        fn = getattr(self, f"_t_{tool}", None)
        if fn is None:
            return Observation(f"Error: unknown tool '{tool}'.", error=True)
        try:
            return fn(arg.strip())
        except Exception as e:  # tool failures go back to the model as observations
            return Observation(f"Error: {type(e).__name__}: {e}", error=True)

    # ---- tools -------------------------------------------------------------------------

    def _t_search(self, arg: str) -> Observation:
        if not arg:
            return Observation("Error: search needs keywords.", error=True)
        if arg.lower().startswith("reproduction:"):  # the plan's notation; route it, don't fail
            return self._t_read_reproduction(arg.split(":", 1)[1].strip())
        hits = self.vault.search(arg, k=5)
        if not hits:
            return Observation(f"No sections match '{arg}'. Try other keywords or finish.")
        lines = [f"{i}. [{h.kind}] {h.path}#{h.heading} :: {h.snippet[:120]}"
                 for i, h in enumerate(hits, 1)]
        return Observation("\n".join(lines))

    def _t_read_section(self, arg: str) -> Observation:
        if "#" not in arg:
            return Observation('Error: arg must be "<note path>#<heading>".', error=True)
        path, heading = arg.split("#", 1)
        note = self.vault.notes.get(path.strip())
        if note is None:
            return Observation(f"Error: no note '{path.strip()}'.", error=True)
        found = note.section(heading)
        if found is None:
            heads = ", ".join(h for h, _ in note.sections()[:12])
            return Observation(f"Error: no heading '{heading}'. Headings: {heads}", error=True)
        head, text = found
        kind, key = self._paper_kind_and_key(note)
        paras = [p.strip() for p in re.split(r"\n\s*\n", text)
                 if len(p.strip()) >= 40 and not p.lstrip().startswith(("![", ">", "|"))]
        if not paras:
            return Observation(f"Section '{head}' has no usable text.")
        lines, cands, used = [], [], 0
        per = max(200, min(500, self.obs_chars // max(1, min(len(paras), 4))))
        for p in paras[:4]:
            quote = _clip(p, per)
            card = self.ledger.propose(kind, note.path, head, quote, key)
            self.offered.add(card.id)
            cands.append(card.id)
            lines.append(f"{card.id} ({kind}, cites {key or 'nothing'}): {quote}")
            used += len(quote)
        more = f"\n[{len(paras) - 4} more paragraphs not shown]" if len(paras) > 4 else ""
        return Observation(f"{note.title} § {head}\n" + "\n".join(lines) + more, candidates=cands)

    def _t_list_reproductions(self, arg: str) -> Observation:
        reps = self.vault.reproductions()
        if not reps:
            return Observation("No reproductions in the vault.")
        lines = []
        for r in reps:
            pid = str(r.meta.get("paper"))
            paper, how = self.vault.paper_for_reproduction(pid)
            lines.append(f"- {pid}: claims {r.meta.get('claims_total')} "
                         f"(verified {r.meta.get('claims_verified')}), repo {r.meta.get('repo')}, "
                         f"paper note: {paper.title if paper else 'NONE'} ({how})")
        return Observation("\n".join(lines))

    def _t_read_reproduction(self, arg: str) -> Observation:
        rep = self.vault.reproduction(arg)
        if rep is None:
            ids = ", ".join(str(r.meta.get("paper")) for r in self.vault.reproductions())
            return Observation(f"Error: no reproduction '{arg}'. Known: {ids or 'none'}", error=True)
        paper, how = self.vault.paper_for_reproduction(arg)
        key = cite_key(paper.meta) if paper else None
        lines = [f"Reproduction of '{paper.title if paper else arg}' (paper note joined by {how})."]
        cands: list[str] = []
        for claim in self.vault.claims(arg):
            f = parse_claim(claim)
            f["paper_id"] = f.pop("paper", arg)
            quote = f.pop("quote", "")
            unit = f" {f['unit']}" if f.get("unit") else ""
            f["paper"] = f"{f.get('paper_value', '?')}{unit} ± {f.get('tolerance', '?')}"
            if "our_value" in f:
                f["ours"] = f"{f['our_value']}{unit}"
            f["verdict_text"] = VERDICT_TEXT.get(f.get("verdict", ""), f.get("verdict", "-"))
            card = self.ledger.propose("result", claim.path, f.get("claim_id", claim.title),
                                       quote, key, f)
            self.offered.add(card.id)
            cands.append(card.id)
            lines.append(
                f"{card.id} result {f.get('claim_id')}: {f.get('setting', '')}; paper {f['paper']}, "
                f"ours {f.get('ours', 'no completed run')}, verdict {f['verdict_text']}, "
                f"status {f.get('status')}, fidelity {f.get('fidelity')}. "
                f"Fields: {', '.join(sorted(f))}")
        for unk in self.vault.unknowns(arg):
            f = parse_unknown(unk)
            detail = f.get("resolution") or (f"assumed {f['assumed']}" if f.get("assumed") else "")
            quote = f"{f.get('unknown')}: {f.get('status')}" + (f", {detail}" if detail else "")
            # An unknown belongs to our reproduction, not to the paper: nothing to cite.
            # It stays traceable through the source map.
            card = self.ledger.propose("unknown", unk.path, f.get("unknown", unk.title),
                                       quote, None, f)
            self.offered.add(card.id)
            cands.append(card.id)
            lines.append(f"{card.id} unknown ({f.get('origin')}): {quote}")
        if len(lines) == 1:
            lines.append("No claim or unknown notes found for it.")
        return Observation(_clip_lines(lines, self.obs_chars * 2), candidates=cands)

    def _t_keep(self, arg: str) -> Observation:
        ids = [x.strip() for x in re.split(r"[,\s]+", arg) if x.strip()]
        good = [i for i in ids if i in self.offered]
        bad = [i for i in ids if i not in self.offered]
        if not good:
            return Observation(f"Error: none of {ids} were offered by a read tool.", error=True)
        msg = f"Kept {', '.join(good)}."
        if bad:
            msg += f" Ignored unknown ids {', '.join(bad)}."
        return Observation(msg, kept=good)

    def _t_finish(self, arg: str) -> Observation:
        return Observation("Finished.")

    # ---- helpers -----------------------------------------------------------------------

    def _paper_kind_and_key(self, note: Note):
        if note.kind == "paper":
            return "related_work", cite_key(note.meta)
        if note.kind == "summary":
            paper = self.vault.paper_for_summary(note)
            return "summary", cite_key(paper.meta) if paper else None
        return "related_work", None


def _clip_lines(lines: list[str], n: int) -> str:
    out, total = [], 0
    for ln in lines:
        if total + len(ln) > n:
            out.append(f"[{len(lines) - len(out)} more lines not shown]")
            break
        out.append(ln)
        total += len(ln)
    return "\n".join(out)
