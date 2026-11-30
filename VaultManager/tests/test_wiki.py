import pytest

from conftest import SLUG, SLUG2
from wiki_agent.extract import extract_paper
from wiki_agent.parse import parse_paper
from wiki_agent.wiki import Wiki


def test_parse_matches_stage1_source(tmp_path, ws):
    from research_agent.stage1.source import PaperSource
    md = ws.wiki.paper_md(SLUG)
    pp, cp = parse_paper(md, tmp_path / "s0")
    src = PaperSource(md, pp, cp)  # raises if hash/line count/catalog disagree
    assert [s["title"] for s in src.catalog] == ["Example Study", "Limitations"]


def test_extract_gives_facts_and_questions(ws):
    h = extract_paper(ws.wiki.paper_md(SLUG), ws._run_dir(SLUG), llm=ws.llm)
    assert h["facts"] and h["questions"]
    assert extract_paper(ws.wiki.paper_md(SLUG), ws._run_dir(SLUG), llm=None) == h  # second call reads the handoff, no LLM


def test_topic_and_place_guards(ws):
    w = ws.wiki
    assert w.unfiled() == sorted([SLUG, SLUG2])
    for bad in ("../x", "", "a/b", "x" * 41):
        with pytest.raises(ValueError):
            w.create_topic(bad, "d")
    w.create_topic("Agents", "agent benchmarks")
    with pytest.raises(ValueError):
        w.create_topic("agents", "dup by case")
    assert ws.place_paper(SLUG, "Nope", "s")["ok"] is False  # unknown topic
    assert ws.extract_facts(SLUG)["ok"]
    assert ws.place_paper(SLUG, "Agents", "s")["ok"]
    assert ws.place_paper(SLUG, "Agents", "s")["ok"] is False  # already filed
    assert w.unfiled() == [SLUG2]
    assert w.read_map()["Agents"]["papers"][0][0] == SLUG
    assert any(i.startswith("F") for _, i in w.known_ids("Agents"))


def test_review_citations_are_checked(ws):
    ws.extract_facts(SLUG); ws.wiki.create_topic("Agents", "d"); ws.place_paper(SLUG, "Agents", "s")
    assert ws.write_literature_review("Agents", "no cites")["ok"] is False
    assert ws.write_literature_review("Agents", f"x [[{SLUG}#^F99999]]")["ok"] is False
    assert ws.write_literature_review("Agents", f"x [[{SLUG}#^F00001]]")["ok"] is True


def test_compact_note_and_read_facts(ws):
    ws.extract_facts(SLUG); ws.wiki.create_topic("Agents", "d"); ws.place_paper(SLUG, "Agents", "A summary.")
    note = ws.read_paper_note("Agents", SLUG)["note"]
    assert "summary: A summary." in note and "F00001:" in note and "Q0001: Which dataset was used for testing?" in note
    got = ws.read_facts("Agents", SLUG, ["F00001", "Q0001", "F99999"])
    assert "Example Study L2-2" in got["items"] and got["unknown_ids"] == ["F99999"]
    assert ws.list_topic_papers("Agents")["papers"][0]["facts"] == 3


def test_find_related_pairs_across_papers_only(ws):
    for slug in (SLUG, SLUG2):
        ws.extract_facts(slug)
    ws.wiki.create_topic("Demo", "toy")
    ws.place_paper(SLUG, "Demo", "a"); ws.place_paper(SLUG2, "Demo", "b")
    pairs = ws.index.related("Demo", k=5)
    assert pairs and pairs[0]["score"] > 0.99                               # the two papers say the same thing
    assert pairs[0]["a"]["ref"].split("#")[0] != pairs[0]["b"]["ref"].split("#")[0]   # never within one paper
    assert "Example Study L" not in pairs[0]["a"]["text"]                  # evidence suffix is stripped before embedding
    assert all(SLUG in p["a"]["ref"] + p["b"]["ref"] for p in ws.index.related("Demo", SLUG, k=30))
    refs = [r for p in ws.index.related("Demo", k=30) for r in (p["a"]["ref"], p["b"]["ref"])]
    assert max(refs.count(r) for r in set(refs)) <= 2                       # no line dominates the list
    first = ws.index.related("Demo", k=3)
    ws.index.embed = lambda texts: (_ for _ in ()).throw(AssertionError("vectors should be cached"))
    assert ws.index.related("Demo", k=3) == first                           # second call embeds nothing


def test_search_wiki_is_semantic_and_falls_back(ws):
    ws.extract_facts(SLUG); ws.wiki.create_topic("Demo", "toy"); ws.place_paper(SLUG, "Demo", "s")
    assert "F00002" in ws.search_wiki("what is the test accuracy")["hits"]
    ws.index.embed = lambda texts: (_ for _ in ()).throw(RuntimeError("no embeddings"))
    ws.index.store.clear()
    assert "F00002" in ws.search_wiki("test accuracy")["hits"]             # word-match fallback


def test_filing_a_paper_embeds_it_and_survives_embedding_failure(ws):
    ws.extract_facts(SLUG); ws.extract_facts(SLUG2); ws.wiki.create_topic("Demo", "toy")
    out = ws.place_paper(SLUG, "Demo", "s")
    assert out["ok"] and out["embedded"] == 4 and len(ws.index.store) > 0       # 3 facts + 1 question, embedded at filing time
    calls = []
    ws.index.store.clear()  # the demo papers have identical text, so drop the cache to force a real embedding call
    ws.index.embed = lambda texts: (_ for _ in ()).throw(RuntimeError("offline"))
    out2 = ws.place_paper(SLUG2, "Demo", "s")
    assert out2["ok"] and out2["embedded"] == 0 and "embedding failed" in out2["warning"]   # note is filed anyway
    assert SLUG2 in ws.wiki.topic_slugs("Demo")
