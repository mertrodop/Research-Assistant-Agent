"""Deterministic content validators (run before any LLM judge: code checks are free).

- every placeholder resolves (no unknown card, no missing field, no uncitable card)
- no number typed by the model: numbers must come through \\val{}
- no overclaim: "reproduced"-style wording only when every result card used is within tolerance
- no empty section: a section without evidence must say so with \\missing{}
"""

from __future__ import annotations

import re

from writer.latex import resolve
from writer.ledger import Ledger
from writer.schema import Finding, Outline

# Placeholders, refs and labels may hold digits; everything else may not.
_MASK_RE = re.compile(r"\\(?:vcite|val|ref|label|cite|missing)\{[^}]*\}")
# A standalone number: not part of a name like ResNet18, CIFAR-10, sm_89 or E5.
_NUMBER_RE = re.compile(r"(?<![\w\-.\\{])\d+(?:[.,]\d+)?(?![\w\-]|\.\d)")
_OVERCLAIM_RE = re.compile(
    r"successfully reproduc|fully reproduc|exactly reproduc|confirm(?:s|ed)? (?:the|all|their)"
    r"|perfectly match|reproduces all", re.I)


def check_section(section_id: str, body: str, ledger: Ledger) -> list[Finding]:
    out: list[Finding] = []
    res = resolve(body, ledger)
    for p in res.problems:
        out.append(Finding(section_id=section_id, check="placeholder", message=p))

    plain = _MASK_RE.sub(" ", body)
    numbers = _NUMBER_RE.findall(plain)
    if numbers:
        out.append(Finding(section_id=section_id, check="unsourced_number",
                           message="numbers typed without \\val{}: " + ", ".join(numbers[:6])))

    results = [ledger.get(c) for c in res.used]
    weak = [c for c in results if c and c.kind == "result"
            and c.fields.get("verdict") != "within_tolerance"]
    if weak and _OVERCLAIM_RE.search(body):
        out.append(Finding(section_id=section_id, check="overclaim",
                           message="claims success but "
                           + ", ".join(f"{c.id} is {c.fields.get('verdict', 'unknown')}" for c in weak)))

    text_only = re.sub(r"\\[A-Za-z]+|[{}\s]", "", body)
    if len(text_only) < 20 and "\\missing{" not in body:
        out.append(Finding(section_id=section_id, check="empty",
                           message="section has no content and no \\missing{} note"))
    return out


def check_outline(outline: Outline, max_sections: int = 8) -> list[str]:
    """Plan gate. Returns problems; empty means the plan is accepted."""
    problems: list[str] = []
    if not 2 <= len(outline.sections) <= max_sections:
        problems.append(f"need 2-{max_sections} sections, got {len(outline.sections)}")
    ids = [s.id for s in outline.sections]
    if len(set(ids)) != len(ids):
        problems.append("section ids are not unique")
    for s in outline.sections:
        if not re.fullmatch(r"[a-z][a-z0-9_]{1,30}", s.id):
            problems.append(f"bad section id '{s.id}' (snake_case, 2-31 chars)")
        if len(s.intent.split()) < 4:
            problems.append(f"section '{s.id}' has no real intent")
        if s.id != "abstract" and not s.evidence_needs:
            problems.append(f"section '{s.id}' lists no evidence needs")
    if sum(s.include_results_table for s in outline.sections) > 1:
        problems.append("only one section may hold the results table")
    return problems
