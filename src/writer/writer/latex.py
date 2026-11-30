"""LaTeX side: escaping, placeholder resolution, the results table, the document, compiling.

The section writers emit two placeholders that only code resolves:
  \\vcite{E1,E4}      -> \\cite{<keys of the papers behind those cards>}
  \\val{E5.ours}      -> the value of field `ours` of card E5, verbatim from the vault
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from writer.ledger import Ledger
from writer.schema import EvidenceCard, Finding

VCITE_RE = re.compile(r"\\vcite\{([^}]*)\}")
VAL_RE = re.compile(r"\\val\{([A-Za-z0-9]+)\.([A-Za-z_]+)\}")
_UNICODE = {"±": r"$\pm$", "×": r"$\times$", "’": "'", "‘": "`", "“": "``", "”": "''",
            "–": "--", "—": "---", "≤": r"$\leq$", "≥": r"$\geq$", "→": r"$\rightarrow$",
            "…": "...", "\u00a0": " "}
_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
            "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}"}


def latex_escape(text: str) -> str:
    out = "".join(_SPECIAL.get(ch, ch) for ch in str(text))
    for k, v in _UNICODE.items():
        out = out.replace(k, v)
    return out


# Segments the sanitizer must not touch: placeholders, refs, math, commands.
_PROTECT_RE = re.compile(
    r"\\(?:vcite|val|ref|label|cite|eqref)\{[^}]*\}"
    r"|\$[^$]*\$"
    r"|\\[A-Za-z@]+\*?"
    r"|\\[%&#_$]"
)


def sanitize(body: str) -> str:
    """Zero-token fixes before compiling: escape stray % & # _ and map common unicode."""
    out, last = [], 0
    for m in _PROTECT_RE.finditer(body):
        out.append(_fix_plain(body[last:m.start()]))
        out.append(m.group(0))
        last = m.end()
    out.append(_fix_plain(body[last:]))
    return "".join(out)


def _fix_plain(s: str) -> str:
    s = re.sub(r"(?<!\\)([%&#_])", r"\\\1", s)
    for k, v in _UNICODE.items():
        s = s.replace(k, v)
    return s


@dataclass
class Resolved:
    latex: str
    used: list[str] = field(default_factory=list)  # card ids, in order of first use
    problems: list[str] = field(default_factory=list)


def resolve(body: str, ledger: Ledger) -> Resolved:
    res = Resolved(latex="")

    def use(cid: str) -> EvidenceCard | None:
        card = ledger.get(cid)
        if card is None:
            res.problems.append(f"unknown evidence id {cid}")
            return None
        if card.id not in res.used:
            res.used.append(card.id)
        return card

    def cite(m: re.Match) -> str:
        keys: list[str] = []
        for cid in [c.strip() for c in m.group(1).split(",") if c.strip()]:
            card = use(cid)
            if card is None:
                continue
            if not card.cite_key:
                res.problems.append(f"{cid} has no paper to cite ({card.source})")
                continue
            if card.cite_key not in keys:
                keys.append(card.cite_key)
        return f"\\cite{{{','.join(keys)}}}" if keys else ""

    def val(m: re.Match) -> str:
        card = use(m.group(1))
        if card is None:
            return r"\textbf{??}"
        value = card.fields.get(m.group(2))
        if value is None:
            res.problems.append(
                f"{card.id} has no field '{m.group(2)}' (has: {', '.join(sorted(card.fields))})")
            return r"\textbf{??}"
        return latex_escape(value)

    def one(m: re.Match) -> str:  # one pass, so `used` follows the order of the text
        inner = VCITE_RE.fullmatch(m.group(0))
        return cite(inner) if inner else val(VAL_RE.fullmatch(m.group(0)))

    res.latex = merge_cites(_PLACEHOLDER_RE.sub(one, body))
    return res


_ADJ_CITES_RE = re.compile(r"\\cite\{([^}]*)\}(\s*)\\cite\{([^}]*)\}")


def merge_cites(latex: str) -> str:
    """\\cite{a} \\cite{a,b} -> \\cite{a,b} (the model cites card by card)."""
    def join(m: re.Match) -> str:
        keys = [k.strip() for k in f"{m.group(1)},{m.group(3)}".split(",") if k.strip()]
        return f"\\cite{{{','.join(dict.fromkeys(keys))}}}"
    prev = None
    while prev != latex:
        prev, latex = latex, _ADJ_CITES_RE.sub(join, latex)
    return latex


_PLACEHOLDER_RE = re.compile(f"{VCITE_RE.pattern}|{VAL_RE.pattern}")


def results_table(cards: list[EvidenceCard]) -> str:
    """Built by code from result cards: the numbers never pass through the LLM."""
    rows = []
    for c in cards:
        f = c.fields
        rows.append(" & ".join(latex_escape(x) for x in (
            f.get("setting", c.locator), f.get("dataset", "-"), f.get("paper", "-"),
            f.get("ours", "no completed run"), f.get("verdict_text", "-"),
        )) + r" \\")
    keys = sorted({c.cite_key for c in cards if c.cite_key})
    cite = f" from \\cite{{{','.join(keys)}}}" if keys else ""
    return "\n".join([
        r"\begin{table}[ht]", r"\centering\small",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{4.2cm}llll}", r"\toprule",
        r"Setting & Dataset & Paper ($\pm$ tol.) & Ours & Verdict \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}",
        f"\\caption{{Reproduced claims{cite}. Tolerances were fixed before the runs.}}",
        r"\label{tab:results}", r"\end{table}", "",
    ])


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{booktabs}
\usepackage{array}
\usepackage[hidelinks]{hyperref}
\newcommand{\missing}[1]{\par\noindent\fbox{\parbox{0.95\linewidth}{\textbf{Missing input:} #1}}\par}
"""


@dataclass
class Document:
    tex: str
    section_lines: list[tuple[int, str]]  # (first line number, section id)

    def section_at(self, line: int) -> str | None:
        current = None
        for start, sid in self.section_lines:
            if start <= line:
                current = sid
        return current


def build_document(title: str, sections: list[tuple[str, str, str]], has_citations: bool) -> Document:
    """sections: (id, title, resolved body). A section with id 'abstract' becomes the abstract."""
    lines = PREAMBLE.splitlines()
    lines += [f"\\title{{{latex_escape(title)}}}",
              r"\author{Draft by the writer agent (check before use)}", r"\date{\today}",
              r"\begin{document}", r"\maketitle"]
    marks: list[tuple[int, str]] = []
    for sid, stitle, body in sections:
        marks.append((len(lines) + 1, sid))
        if sid == "abstract":
            lines += [r"\begin{abstract}", *body.splitlines(), r"\end{abstract}"]
        else:
            lines += ["", f"\\section{{{latex_escape(stitle)}}}\\label{{sec:{sid}}}",
                      *body.splitlines()]
    if has_citations:
        lines += ["", r"\bibliographystyle{plain}", r"\bibliography{refs}"]
    lines += [r"\end{document}", ""]
    return Document("\n".join(lines), marks)


_LOG_ERR_RE = re.compile(r"^(?:\./)?main\.tex:(\d+): (.*)$")


def compile_pdf(out_dir: Path, doc: Document, timeout: int = 180) -> tuple[bool | None, list[Finding]]:
    """latexmk without shell escape. Returns (ok, findings); ok is None when no LaTeX."""
    exe = shutil.which("latexmk")
    if exe is None:
        return None, [Finding(level="compile", check="compile", message="latexmk not found")]
    cmd = [exe, "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
           "-no-shell-escape", "main.tex"]
    try:
        proc = subprocess.run(cmd, cwd=out_dir, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, [Finding(level="compile", check="compile", message="latexmk timed out")]
    if proc.returncode == 0 and (out_dir / "main.pdf").exists():
        return True, []
    log_path = out_dir / "main.log"
    log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    findings: list[Finding] = []
    log_lines = log.splitlines()
    for i, line in enumerate(log_lines):
        m = _LOG_ERR_RE.match(line)
        if m:
            context = " ".join(x.strip() for x in log_lines[i + 1:i + 3])
            findings.append(Finding(section_id=doc.section_at(int(m.group(1))), level="compile",
                                    check="compile",
                                    message=f"line {m.group(1)}: {m.group(2)} {context}".strip()))
    if not findings:
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-5:]
        findings.append(Finding(level="compile", check="compile",
                                message="latexmk failed: " + " | ".join(tail)))
    return False, findings
