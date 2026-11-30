from writer.latex import resolve, sanitize
from writer.ledger import Ledger
from writer.schema import Outline, SectionBrief
from writer.validate import check_outline, check_section


def ledger() -> Ledger:
    led = Ledger()
    led.propose("related_work", "Papers/a/md/a.md", "Intro", "quote a", "smith2020a")
    led.propose("result", "Claims/x.md", "c1", "q", "smith2020a",
                {"paper": "3.99 % ± 0.26", "ours": "4.10 %", "verdict": "within_tolerance"})
    led.propose("result", "Claims/y.md", "c2", "q2", "smith2020a",
                {"paper": "21.96 % ± 0.48", "verdict": "outside_tolerance"})
    led.propose("unknown", "Unknowns/s.md", "seed", "seed: open", None, {"assumed": "0"})
    return led


def test_placeholders_resolve_from_the_ledger():
    r = resolve(r"We get \val{E2.ours} vs \val{E2.paper} \vcite{E1,E2}.", ledger())
    assert r.latex == r"We get 4.10 \% vs 3.99 \% $\pm$ 0.26 \cite{smith2020a}."
    assert r.problems == [] and r.used == ["E2", "E1"]


def test_adjacent_cites_merge():
    r = resolve(r"See \vcite{E1} \vcite{E2} and \vcite{E1}.", ledger())
    assert r.latex == r"See \cite{smith2020a} and \cite{smith2020a}."


def test_unresolvable_placeholders_are_problems():
    r = resolve(r"\val{E9.ours} \val{E3.ours} \vcite{E4}", ledger())
    assert any("unknown evidence id E9" in p for p in r.problems)
    assert any("E3 has no field 'ours'" in p for p in r.problems)
    assert any("E4 has no paper to cite" in p for p in r.problems)


def test_sanitize_escapes_but_keeps_placeholders_and_math():
    out = sanitize(r"50% of A&B use x_1 \val{E2.our_value} $a_b$ \% ok")
    assert out == r"50\% of A\&B use x\_1 \val{E2.our_value} $a_b$ \% ok"


def test_typed_numbers_are_flagged_but_names_are_not():
    led = ledger()
    ok = check_section("s", r"ResNet18 on CIFAR-10 gets \val{E2.ours} \vcite{E2}. Fine text here, long enough.", led)
    assert not [f for f in ok if f.check == "unsourced_number"]
    bad = check_section("s", r"ResNet18 gets 4.10 and 3 runs \vcite{E2}. Long enough text here.", led)
    assert [f for f in bad if f.check == "unsourced_number"][0].message.endswith("4.10, 3")


def test_overclaim_needs_a_weak_result():
    led = ledger()
    weak = check_section("s", r"We successfully reproduced \val{E3.paper} \vcite{E3}. More words here.", led)
    assert any(f.check == "overclaim" for f in weak)
    strong = check_section("s", r"We successfully reproduced \val{E2.ours} \vcite{E2}. More words here.", led)
    assert not any(f.check == "overclaim" for f in strong)


def test_empty_section_needs_missing_box():
    assert any(f.check == "empty" for f in check_section("s", "Short.", ledger()))
    assert not check_section("s", r"\missing{no reproduction in the vault}", ledger())


def test_plan_gate():
    good = Outline(title="t", sections=[
        SectionBrief(id="intro", title="I", intent="say what the paper does", evidence_needs=["q"]),
        SectionBrief(id="results", title="R", intent="report the reproduced claims", evidence_needs=["reproduction:x"])])
    assert check_outline(good) == []
    bad = Outline(title="t", sections=[SectionBrief(id="Intro!", title="I", intent="x")])
    problems = check_outline(bad)
    assert any("2-8 sections" in p for p in problems) and any("bad section id" in p for p in problems)
    assert any("no evidence needs" in p for p in problems)
