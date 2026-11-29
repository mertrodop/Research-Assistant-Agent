from __future__ import annotations

import re

import yaml
from rapidfuzz import fuzz

from ..schema import NoteFrontmatter, OcrDocument, Route


def dump_frontmatter(data: dict) -> str:
    """No line folding: a folded long value would break line-level edits."""
    body = yaml.safe_dump(
        data, sort_keys=False, allow_unicode=True, width=float("inf")
    ).strip()
    return f"---\n{body}\n---\n"


def _frontmatter(document: OcrDocument) -> str:
    verified = sum(1 for page in document.pages if page.status == "verified")
    figures = [figure for page in document.pages for figure in page.figures]
    meta = NoteFrontmatter(
        title=document.title,
        source_pdf=document.source_pdf,
        sha256=document.sha256,
        metadata=(
            "verified"
            if document.meta and document.meta.source in {"arxiv", "crossref"}
            else "unverified"
        ),
        engines={
            route.value: sum(1 for page in document.pages if page.route is route)
            for route in Route
        },
        pages=len(document.pages),
        token_usage=document.token_usage,
        verified_pages=verified,
        status=document.status,
        created_at=document.created_at.isoformat(timespec="seconds"),
        tags=["ocr", document.status],
        figures=len(figures),
        figure_files=[f"figures/{figure.filename}" for figure in figures],
        figure_readings=sum(
            1
            for figure in figures
            if figure.interpretation is not None and not figure.interpretation.error
        ),
        **(
            document.meta.model_dump(include={"authors", "year", "venue", "doi", "arxiv_id", "code", "citation_count", "abstract"})
            if document.meta
            else {}
        ),
    )
    return dump_frontmatter(meta.model_dump())


def _drop_title_heading(markdown: str, title: str) -> str:
    """The note starts with `# title`; drop the engine's first heading if it repeats it."""
    def flat(text: str) -> str:
        return " ".join(re.findall(r"\w+", text.lower()))

    lines = markdown.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("#"):
            if fuzz.ratio(flat(line), flat(title)) >= 90:
                return "\n".join(lines[:i] + lines[i + 1 :]).lstrip("\n")
            break
    return markdown


def render_note(document: OcrDocument) -> str:
    # The pipeline writes figure links as figures/fig-N.png; the note lives in
    # Papers/<slug>/md/ and the figures in Papers/<slug>/figures/.
    body = _drop_title_heading(document.markdown, document.title).replace("](figures/", "](../figures/")
    parts = [
        _frontmatter(document),
        f"# {document.title}",
        "",
        body,
    ]
    return "\n".join(parts).strip() + "\n"
