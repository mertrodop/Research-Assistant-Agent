"""D70: unit-consistent default tolerance, registered before any output; late ones rejected.
D74: re-registration after outputs only when rule-derived and strictly tighter."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from reproducer.domain.contracts import ResultClaim
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.ledger import (
    TOLERANCE_RULE_VERSION,
    TOLERANCE_UNKNOWN,
    default_tolerance_abs,
    human_tolerance,
    is_unknown_tolerance,
    pre_registered_tolerance,
    stored_tolerance,
    stored_tolerance_evidence,
    tighter_rule_tolerance,
    tolerance_evidence,
    tolerance_unknowns,
)
from reproducer.domain.unknowns import unknown_id_for
from reproducer.graph.tolerances import register_tolerances, retighten_tolerances
from reproducer.providers.store import RunStore

SOURCE = "paper:x"


def _claim(cid: str = "c", value: float = 0.92, unit: str | None = None) -> ResultClaim:
    return ResultClaim(claim_id=cid, metric="accuracy", value=value, unit=unit,
                       dataset="e-SNLI", split="test", setting="xsmall", location="Table 1",
                       quote="0.92")  # fmt: skip


def _claim_ev(c: ResultClaim) -> Evidence:
    return make_evidence(kind="paper_claim", source=SOURCE, locator=c.location,
                         content=c.model_dump(mode="json", exclude={"location"}),
                         confidence="observed", authority="paper")  # fmt: skip


def _output(n: int = 1) -> Evidence:
    return make_evidence(kind="notebook_run", source="repo:r", locator=f"notebook_run:{n}",
                         content={"run_id": f"r{n}", "exit_code": 0},
                         confidence="observed", authority="execution")  # fmt: skip


@pytest.mark.parametrize(
    ("unit", "value", "abs_"),
    [("%", 96.0, 0.5), (None, 0.92, 0.005), ("fraction", 0.5, 0.005), ("", 1.0, 0.005),
     (None, 3.99, None), ("BLEU", 27.3, None), ("ratio", 1.7, None)],
)  # fmt: skip
def test_default_is_unit_consistent(unit: str | None, value: float, abs_: float | None) -> None:
    c = _claim(value=value, unit=unit)
    assert default_tolerance_abs(c) == abs_
    tol, sigma, reason = pre_registered_tolerance(c)
    assert sigma is None
    assert (tol.abs if tol else None) == abs_
    if abs_ is None:
        assert "Unknown" in reason


def test_unknown_unit_gets_a_record_without_bound_and_an_unknown() -> None:
    c = _claim(value=3.99, unit=None)
    ev = tolerance_evidence(c, claim_evidence_id="p", source=SOURCE)
    assert is_unknown_tolerance(ev) and ev.content["abs"] is None
    (u,) = tolerance_unknowns([ev])
    assert u.unknown_id == unknown_id_for(TOLERANCE_UNKNOWN.format(claim_id="c"))
    # a fraction claim: a bound, no Unknown
    assert tolerance_unknowns([tolerance_evidence(_claim(), claim_evidence_id="p",
                                                  source=SOURCE)]) == []  # fmt: skip
    # an unknown tolerance never passes: its bound is 0 and the ledger keeps the claim open
    got = stored_tolerance({ev.evidence_id: ev}, c)
    assert got is not None and got[0].abs == 0.0


def test_percent_record_id_is_unchanged_by_d70() -> None:
    c = _claim(value=96.0, unit="%")
    ev = tolerance_evidence(c, claim_evidence_id="p", source=SOURCE)
    assert ev.content["abs"] == 0.5 and "unknown" not in ev.content


def test_a_tolerance_written_after_an_output_is_rejected() -> None:
    c = _claim()
    tol = tolerance_evidence(c, claim_evidence_id="p", source=SOURCE)
    before = {tol.evidence_id: tol, _output().evidence_id: _output()}
    assert stored_tolerance_evidence(before, c) == tol
    late = {_output().evidence_id: _output(), tol.evidence_id: tol}
    assert stored_tolerance_evidence(late, c) is None


def test_register_writes_before_outputs_and_refuses_after(tmp_path: Path) -> None:
    a, b = _claim("a"), _claim("b", value=3.99)
    store = RunStore(tmp_path)
    got = register_tolerances(store, [(a, _claim_ev(a)), (b, _claim_ev(b))])
    assert set(got) == {"a", "b"} and is_unknown_tolerance(got["b"])
    opened = [e.unknown_id for e in store.load_events()]
    assert opened == [unknown_id_for("tolerance_b")]
    again = register_tolerances(store, [(a, _claim_ev(a)), (b, _claim_ev(b))])
    assert again == got and len(store.load_events()) == 1  # idempotent
    store.append_evidence(_output())
    c = _claim("c")
    assert register_tolerances(store, [(c, _claim_ev(c))]) == {}  # after outputs: none
    assert not any(ev.locator == "tolerance:c" for ev in store.load_evidence().values())


def test_human_tolerance_counts_only_before_the_first_output() -> None:
    c = _claim(value=3.99)
    ans = make_evidence(kind="human_input", source="human:cli", locator="answer:tolerance_c",
                        content={"unknown": "tolerance_c", "value": "0.1"},
                        confidence="observed", authority="human")  # fmt: skip
    uid = unknown_id_for("tolerance_c")
    st = {uid: SimpleNamespace(status="resolved", evidence_id=ans.evidence_id, value="0.1")}
    out = _output()
    assert human_tolerance({ans.evidence_id: ans, out.evidence_id: out}, st, c) == 0.1  # type: ignore[arg-type]
    assert human_tolerance({out.evidence_id: out, ans.evidence_id: ans}, st, c) is None  # type: ignore[arg-type]


# --- D74: re-registration after outputs only when rule-derived and strictly tighter --------


def _loose(c: ResultClaim, claim_ev: Evidence) -> Evidence:
    """A pre-D70 default: abs 0.5 on a fraction claim (heyen2024)."""
    return make_evidence(kind="tolerance", source=SOURCE, locator=f"tolerance:{c.claim_id}",
                         content={"claim_id": c.claim_id, "metric": c.metric, "value": c.value,
                                  "unit": c.unit, "abs": 0.5, "rel": None, "sigma": None,
                                  "k": None, "reason": "default abs 0.5"},
                         confidence="derived", authority="rule",
                         links=(claim_ev.evidence_id,))  # fmt: skip


def _late_store(tmp_path: Path) -> tuple[RunStore, ResultClaim, Evidence, Evidence]:
    c = _claim()
    cev = _claim_ev(c)
    store = RunStore(tmp_path)
    store.append_evidence(cev)
    old = _loose(c, cev)
    store.append_evidence(old)
    store.append_evidence(_output())
    return store, c, cev, old


def test_a_tighter_rule_derived_tolerance_is_accepted_after_outputs(tmp_path: Path) -> None:
    store, c, cev, old = _late_store(tmp_path)
    (rec,) = retighten_tolerances(store, [(c, cev)])
    assert rec.content["abs"] == 0.005 and rec.content["was_abs"] == 0.5
    assert rec.content["rule_version"] == TOLERANCE_RULE_VERSION
    assert rec.content["supersedes"] == old.evidence_id
    ev = store.load_evidence()
    assert old.evidence_id in ev  # the old record stays
    assert stored_tolerance_evidence(ev, c) == rec  # the newest valid one is used
    assert retighten_tolerances(store, [(c, cev)]) == []  # nothing tighter: nothing written


def test_a_looser_rule_derived_tolerance_is_rejected(tmp_path: Path) -> None:
    store, c, cev, _ = _late_store(tmp_path)
    (tight,) = retighten_tolerances(store, [(c, cev)])
    # the rule with a larger default (abs 0.01) would loosen 0.005: never written, never used
    assert retighten_tolerances(store, [(c, cev)], default_abs=1.0) == []
    looser = make_evidence(kind="tolerance", source=SOURCE, locator="tolerance:c",
                           content={**tight.content, "abs": 0.01, "default_abs": 1.0},
                           confidence="derived", authority="rule",
                           links=tight.links)  # fmt: skip
    store.append_evidence(looser)
    ev = store.load_evidence()
    assert stored_tolerance_evidence(ev, c) == tight
    assert "not strictly smaller" in (tighter_rule_tolerance(looser, c, tight) or "")


def test_a_hand_written_tolerance_after_outputs_is_rejected(tmp_path: Path) -> None:
    store, c, cev, old = _late_store(tmp_path)
    no_rule = make_evidence(kind="tolerance", source=SOURCE, locator="tolerance:c",
                            content={**old.content, "abs": 0.001},
                            confidence="derived", authority="rule",
                            links=old.links)  # fmt: skip
    store.append_evidence(no_rule)
    # claims the rule but its bound is not what the rule gives (0.001 != 0.005)
    forged = make_evidence(kind="tolerance", source=SOURCE, locator="tolerance:c",
                           content={**old.content, "abs": 0.001, "default_abs": 0.5,
                                    "rule_version": TOLERANCE_RULE_VERSION},
                           confidence="derived", authority="rule",
                           links=old.links)  # fmt: skip
    store.append_evidence(forged)
    old_version = make_evidence(kind="tolerance", source=SOURCE, locator="tolerance:c",
                                content={**old.content, "abs": 0.005, "default_abs": 0.5,
                                         "rule_version": "D0"},
                                confidence="derived", authority="rule",
                                links=old.links)  # fmt: skip
    store.append_evidence(old_version)
    assert stored_tolerance_evidence(store.load_evidence(), c) == old
    assert "current tolerance rule" in (tighter_rule_tolerance(no_rule, c, old) or "")
    assert "not what the rule gives" in (tighter_rule_tolerance(forged, c, old) or "")


def test_no_registered_tolerance_is_never_created_by_retightening(tmp_path: Path) -> None:
    c = _claim()
    store = RunStore(tmp_path)
    store.append_evidence(_output())
    assert retighten_tolerances(store, [(c, _claim_ev(c))]) == []
