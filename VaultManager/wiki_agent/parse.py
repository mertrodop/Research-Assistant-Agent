"""Stage 0: markdown -> ParsedPaper.json + SectionCatalog.json for Stage 1.

Ported from VaultManager/research_agent_v4/Paper_Preprocessing_Debug.ipynb. Only what Stage 1 reads is kept
(source, metadata, sections, blocks); tables, figures, equations, bibliography and chunks are skipped.
"""
import json
import re
from hashlib import sha256
from pathlib import Path

from markdown_it import MarkdownIt

PARSER_VERSION = "stage0-wiki-1.0"
_MD = MarkdownIt("commonmark").enable("table")
_BLOCKS = {
    "heading_open": "heading", "paragraph_open": "paragraph", "bullet_list_open": "list",
    "ordered_list_open": "list", "table_open": "table", "blockquote_open": "blockquote",
    "fence": "code", "code_block": "code", "html_block": "html", "hr": "rule",
}


def _kind(title: str) -> str:
    n = re.sub(r"^[IVXLC]+\.\s*", "", title, flags=re.I).strip()
    if re.match(r"^(references|bibliography|works cited)\s*$", n, flags=re.I):
        return "bibliography"
    if re.match(r"^(appendix|appendices|supplementary|supplemental)\b", n, flags=re.I):
        return "appendix"
    return "abstract" if n.lower() == "abstract" else "body"


def parse_sections(tokens, lines):
    heads = [
        {"title": re.sub(r"^\s{0,3}#{1,6}\s*", "", lines[t.map[0]].rstrip("\r\n")).strip(" #"),
         "level": int(t.tag[1:]), "start": t.map[0] + 1}
        for t in tokens if t.type == "heading_open" and t.map
    ]
    n = len(lines)
    sections = []
    if not heads or heads[0]["start"] > 1:
        end = heads[0]["start"] - 1 if heads else n
        sections.append({"section_id": "S000", "title": "UNSECTIONED", "level": 0, "parent_id": None,
                         "child_ids": [], "line_start": 1, "local_end": end, "subtree_end": end,
                         "kind": "front_matter", "heading_path": []})
    by_id = {s["section_id"]: s for s in sections}
    stack = []
    for i, h in enumerate(heads):
        while stack and stack[-1]["level"] >= h["level"]:
            stack.pop()
        parent = stack[-1] if stack else None
        s = {"section_id": f"S{i + 1:03d}", "title": h["title"], "level": h["level"],
             "parent_id": parent["section_id"] if parent else None, "child_ids": [],
             "line_start": h["start"], "local_end": n, "subtree_end": n, "kind": _kind(h["title"]),
             "heading_path": (parent["heading_path"] if parent else []) + [h["title"]]}
        if parent:
            parent["child_ids"].append(s["section_id"])
        sections.append(s)
        by_id[s["section_id"]] = s
        stack.append(s)
    for i, s in enumerate(sections):
        if s["section_id"] == "S000":
            continue
        if i + 1 < len(sections):
            s["local_end"] = sections[i + 1]["line_start"] - 1
        for later in sections[i + 1:]:
            if later["level"] <= s["level"]:
                s["subtree_end"] = later["line_start"] - 1
                break
    # ponytail: the notebook also splits acknowledgements after the reference list into a back_matter
    # section; skipped (references are not read by Stage 1 by default). Port it if that text leaks in.
    return sections


def parse_blocks(tokens, lines, sections):
    def owner(line):
        hit = [s for s in sections if s["line_start"] <= line <= s["local_end"]]
        return hit[0]["section_id"] if len(hit) == 1 else None

    out, depth = [], 0
    for t in tokens:
        if depth == 0 and t.type in _BLOCKS and t.map:
            a, z = t.map[0] + 1, t.map[1]
            out.append({"block_id": f"B{len(out) + 1:03d}", "kind": _BLOCKS[t.type], "line_start": a,
                        "line_end": z, "section_id": owner(a),
                        "source_hash": sha256("".join(lines[a - 1:z]).encode()).hexdigest()[:16]})
        depth = max(0, depth + t.nesting)
    return out


def parse_metadata(sections, lines, text):
    titles = [s for s in sections if s["level"] == 1 and s["kind"] != "front_matter"]
    title = titles[0] if titles else None
    doi = re.search(r"\b10\.\d{4,9}/[^\s<>\"\]]+", text, re.I)
    return {"title": title["title"] if title else None,
            "title_source_line": title["line_start"] if title else None,
            "authors_candidate": [], "authors_source_line": None,  # authors come from note frontmatter
            "doi": doi.group(0).rstrip(".,;") if doi else None, "abstract_raw": None}


def parse_paper(md_path: Path, out_dir: Path) -> tuple[Path, Path]:
    """Write ParsedPaper.json and SectionCatalog.json into out_dir; return their paths."""
    md_path, out_dir = Path(md_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with md_path.open("r", encoding="utf-8-sig", newline="") as f:
        text = f.read()
    lines = text.splitlines(keepends=True)
    tokens = _MD.parse(text)
    sections = parse_sections(tokens, lines)
    parsed = {"schema_version": PARSER_VERSION,
              "source": {"path": str(md_path.resolve()), "sha256": sha256(md_path.read_bytes()).hexdigest(),
                         "line_count": len(lines), "character_count": len(text)},
              "metadata": parse_metadata(sections, lines, text), "sections": sections,
              "blocks": parse_blocks(tokens, lines, sections)}
    keys = ("section_id", "title", "heading_path", "parent_id", "kind", "line_start", "local_end", "subtree_end")
    catalog = [{k: s[k] for k in keys} for s in sections]
    pp, cp = out_dir / "ParsedPaper.json", out_dir / "SectionCatalog.json"
    pp.write_text(json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8")
    cp.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    return pp, cp
