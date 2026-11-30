from writer.bib import bibtex_entry, cite_key
from writer.ledger import Ledger
from writer.tools import ResearchTools
from writer.vault import Vault, parse_claim, parse_unknown

from conftest import CUTOUT_SLUG, FIXTURE_VAULT


def test_note_kinds_follow_teammates_formats():
    v = Vault(FIXTURE_VAULT)
    counts = {k: len(v.of_kind(k)) for k in ("paper", "summary", "reproduction", "claim", "run", "unknown")}
    assert counts == {"paper": 2, "summary": 1, "reproduction": 1, "claim": 2, "run": 2, "unknown": 5}


def test_claim_values_are_read_verbatim():
    v = Vault(FIXTURE_VAULT)
    f = parse_claim(v.notes["Claims/cutout__c10plus_resnet18_cutout.md"])
    assert (f["paper_value"], f["unit"], f["tolerance"], f["our_value"]) == ("3.99", "%", "0.26", "4.10")
    assert f["verdict"] == "within_tolerance" and f["fidelity"] == "inferred"
    assert f["dataset"] == "CIFAR-10" and f["location"] == "Table 1"


def test_unknown_parsing():
    v = Vault(FIXTURE_VAULT)
    assert parse_unknown(v.notes["Unknowns/cutout__seed.md"])["assumed"] == "0"
    res = parse_unknown(v.notes["Unknowns/cutout__dataset_source.md"])
    assert res["status"] == "resolved" and res["resolution"] == "torchvision:CIFAR10"


def test_reproduction_joins_paper_note_by_title_or_alias():
    paper, how = Vault(FIXTURE_VAULT).paper_for_reproduction("cutout")
    assert paper.slug == CUTOUT_SLUG and how.startswith("title match")
    paper, how = Vault(FIXTURE_VAULT, {"cutout": CUTOUT_SLUG}).paper_for_reproduction("cutout")
    assert paper.slug == CUTOUT_SLUG and how == "alias"


def test_search_finds_content_not_bookkeeping():
    hits = Vault(FIXTURE_VAULT).search("replicate research rubric judge")
    assert hits and all(h.heading.lower() != "references check" for h in hits)
    assert "paperbench" in hits[0].path


def test_cite_keys_and_bibtex():
    v = Vault(FIXTURE_VAULT)
    meta = v.paper_by_slug(CUTOUT_SLUG).meta
    assert cite_key(meta) == "devries2017improved"
    bib = bibtex_entry("devries2017improved", meta)
    assert "eprint = {1708.04552}" in bib and "DeVries and Graham W. Taylor" in bib


def test_tools_offer_cards_and_keep_only_offered():
    t = ResearchTools(Vault(FIXTURE_VAULT), Ledger())
    obs = t.run("read_reproduction", "cutout")
    kinds = [t.ledger.get(c).kind for c in obs.candidates]
    assert kinds.count("result") == 2 and kinds.count("unknown") == 5
    result = next(t.ledger.get(c) for c in obs.candidates if t.ledger.get(c).kind == "result")
    assert result.cite_key == "devries2017improved"
    unknown = next(t.ledger.get(c) for c in obs.candidates if t.ledger.get(c).kind == "unknown")
    assert unknown.cite_key is None  # our reproduction's unknowns are not the paper's claims
    assert t.run("keep", "E1,E999").kept == ["E1"]
    assert t.run("keep", "E999").error
    assert t.run("read_section", "no-such.md#x").error
    assert t.run("teleport", "").error
    # the plan's "reproduction:<id>" notation passed to search is routed, not failed
    assert "Reproduction of" in t.run("search", "reproduction:cutout").text
    # short but real lines (a table row) are offered as evidence
    obs = t.run("read_section", f"Papers/{CUTOUT_SLUG}/md/{CUTOUT_SLUG}.md#Table 1")
    assert any("3.99" in t.ledger.get(c).quote for c in obs.candidates)
