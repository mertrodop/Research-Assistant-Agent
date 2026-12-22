"""Setup value normalisation (domain/setup_value.py) and its use in build_run_plan: a paper
value with commentary or a unit passes its single value; one with no single value opens an
Unknown (unparseable_value) instead of reaching argument parsing."""

from __future__ import annotations

import pytest
from conftest import C10, CUTOUT_ARGS
from test_run_plan import _build

from reproducer.domain.contracts import ResultClaim
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.run_plan import ClaimMapping, SetupArg, render_command
from reproducer.domain.setup_value import (
    UNPARSEABLE,
    is_compound_setup_value,
    normalize_setup_value,
)


@pytest.mark.parametrize(("text", "value", "unit"), [
    ("0.05 (std of the Gaussian input noise)", "0.05", None),
    ("128 images", "128", "images"),
    ("5e-4", "5e-4", None),
    ("95%", "95", "%"),
    ("200", "200", None),
    ("3 epochs (warmup 1)", "3", "epochs"),
])  # fmt: skip
def test_leading_number_and_unit_are_parsed(text: str, value: str, unit: str | None) -> None:
    nv = normalize_setup_value(text)
    assert (nv.value, nv.unit, nv.reason, nv.text) == (value, unit, None, text)


@pytest.mark.parametrize("text", [
    "0.1-0.2", "0.1 to 0.2", "SGD with Nesterov momentum",
    "divide by 5 after epochs 60, 120, 160", "per-channel mean and std",
])  # fmt: skip
def test_no_single_value_is_unparseable(text: str) -> None:
    nv = normalize_setup_value(text)
    assert (nv.value, nv.reason, nv.text) == (None, UNPARSEABLE, text)


def _with_setup(evidence: dict[str, Evidence], paper_setup: list[Evidence], name: str,
                value: str) -> tuple[dict[str, Evidence], list[Evidence]]:  # fmt: skip
    old = next(ev for ev in paper_setup if ev.content["name"] == name)
    new = make_evidence(kind="paper_setup", source=old.source, locator=old.locator,
                        content={**old.content, "value": value, "quote": f"we use {value}"},
                        confidence=old.confidence, authority=old.authority)  # fmt: skip
    setup = [new if ev is old else ev for ev in paper_setup]
    rest = {i: ev for i, ev in evidence.items() if ev is not old}
    return {**rest, new.evidence_id: new}, setup


@pytest.mark.parametrize(("text", "want"), [
    ("96 images", "96"),
    ("96 (per GPU)", "96"),
])  # fmt: skip
def test_plan_passes_the_normalised_value_with_paper_source(
    text: str, want: str, cutout_claims: dict[str, ResultClaim],
    cutout_mappings: dict[str, ClaimMapping], cutout_evidence: dict[str, Evidence],
    paper_setup: list[Evidence],
) -> None:  # fmt: skip
    evidence, setup = _with_setup(cutout_evidence, paper_setup, "batch_size", text)
    mapping = cutout_mappings[C10].model_copy(
        update={"setup_args": (SetupArg(setup="batch_size", flag="--batch_size"),)}
    )
    plan, _, notes = _build(cutout_claims[C10], mapping, evidence, setup)
    arg = {a.flag: a for a in plan.args}["--batch_size"]
    assert (arg.value, arg.source) == (want, "paper")
    assert render_command(plan, CUTOUT_ARGS)[-2:] == ["--batch_size", want]
    assert "unk:batch_size" not in plan.depends_on_unknowns
    assert not any(n.detail.startswith(UNPARSEABLE) for n in notes)


@pytest.mark.parametrize("text", ["0.1-0.2", "a large batch"])
def test_unparseable_value_becomes_an_unknown_not_a_parse_error(
    text: str, cutout_claims: dict[str, ResultClaim],
    cutout_mappings: dict[str, ClaimMapping], cutout_evidence: dict[str, Evidence],
    paper_setup: list[Evidence],
) -> None:  # fmt: skip
    evidence, setup = _with_setup(cutout_evidence, paper_setup, "learning_rate", text)
    mapping = cutout_mappings[C10].model_copy(
        update={"setup_args": (SetupArg(setup="learning_rate", flag="--learning_rate"),)}
    )
    plan, assumptions, notes = _build(cutout_claims[C10], mapping, evidence, setup)
    assert "unk:learning_rate" in plan.depends_on_unknowns  # capped, never guessed as paper
    [a] = [a for a in assumptions if a.unknown_id == "unk:learning_rate"]
    assert a.value == "0.1"  # the repo default is assumed
    [n] = [n for n in notes if n.field == "learning_rate"]
    assert n.status == "assumption" and n.detail.startswith(f"{UNPARSEABLE} {text!r}")
    assert all(x.source != "paper" for x in plan.args if x.flag == "--learning_rate")


@pytest.mark.parametrize(("text", "compound"), [
    ("p=0.5, sl=0.02, sh=0.4, r1=0.3", True),
    ("alpha=1; beta = 2", True),
    ("mixup alpha=1", False),  # one pair: a single value with commentary
    ("0.1-0.2", False),
    ("SGD with Nesterov momentum", False),
])  # fmt: skip
def test_compound_detection(text: str, compound: bool) -> None:
    assert is_compound_setup_value(text) is compound


def test_compound_value_is_a_plan_error_asking_to_split_but_a_range_is_unknown(
    cutout_claims: dict[str, ResultClaim], cutout_mappings: dict[str, ClaimMapping],
    cutout_evidence: dict[str, Evidence], paper_setup: list[Evidence],
) -> None:  # fmt: skip
    mapping = cutout_mappings[C10].model_copy(
        update={"setup_args": (SetupArg(setup="learning_rate", flag="--learning_rate"),)}
    )
    evidence, setup = _with_setup(cutout_evidence, paper_setup, "learning_rate",
                                  "lr=0.1, gamma=0.2")  # fmt: skip
    with pytest.raises(ValueError, match="split compound setup fields"):
        _build(cutout_claims[C10], mapping, evidence, setup)
    evidence, setup = _with_setup(cutout_evidence, paper_setup, "learning_rate", "0.1-0.2")
    plan, _, _ = _build(cutout_claims[C10], mapping, evidence, setup)
    assert "unk:learning_rate" in plan.depends_on_unknowns
