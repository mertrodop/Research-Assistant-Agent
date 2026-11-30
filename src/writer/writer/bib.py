"""BibTeX from OCR-note frontmatter. Deterministic: the LLM never writes a reference."""

from __future__ import annotations

import re
import unicodedata

from writer.latex import latex_escape

_TITLE_STOP = {"a", "an", "the", "on", "of", "for", "with", "and", "to", "in", "towards", "toward"}


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def cite_key(meta: dict) -> str:
    """lastname + year + first title word, e.g. starace2025paperbench."""
    authors = meta.get("authors") or []
    last = _ascii(str(authors[0])).split()[-1] if authors else "anon"
    year = str(meta.get("year") or "nd")
    words = [w for w in re.findall(r"[A-Za-z]+", _ascii(str(meta.get("title") or "")))
             if w.lower() not in _TITLE_STOP]
    first = words[0] if words else "untitled"
    return re.sub(r"[^a-z0-9]", "", f"{last}{year}{first}".lower())


def bibtex_entry(key: str, meta: dict) -> str:
    fields: list[tuple[str, str]] = [("title", "{" + latex_escape(str(meta.get("title", ""))) + "}")]
    authors = [latex_escape(str(a)) for a in meta.get("authors") or []]
    if authors:
        fields.append(("author", " and ".join(authors)))
    if meta.get("year"):
        fields.append(("year", str(meta["year"])))
    venue = str(meta.get("venue") or "")
    arxiv = str(meta.get("arxiv_id") or "")
    if venue:
        fields.append(("howpublished", latex_escape(venue)))
    if arxiv:
        fields.append(("eprint", arxiv))
        fields.append(("archiveprefix", "arXiv"))
    if meta.get("doi"):
        fields.append(("doi", str(meta["doi"])))
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields)
    return f"@misc{{{key},\n{body}\n}}\n"
