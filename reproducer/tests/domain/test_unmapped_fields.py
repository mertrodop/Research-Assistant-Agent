"""Unmapped paper fields as info (domain/unmapped_fields.py): field, value, reason and the repo
default with its location (AST only), or the mapping's setup check."""

from __future__ import annotations

from typing import Any

from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.unmapped_fields import repo_default, unmapped_fields

TRANSFORMS = '''class RandomErasing(object):
    """doc"""
    def __init__(self, probability = 0.5, sl = 0.02, sh = 0.4, r1 = 0.3):
        self.sl = sl

def other(sl=0.9):
    pass
'''
FILES = {"cifar.py": "import transforms\n", "transforms.py": TRANSFORMS}


def _store(mapping: dict[str, Any]) -> dict[str, Evidence]:
    recs = [make_evidence(kind="paper_setup", source="paper", locator="S4",
                          content={"name": n, "value": v, "quote": f"{n} {v}"},
                          confidence="observed", authority="paper")
            for n, v in (("re_sl", "0.02"), ("num_runs", "5"), ("lr_schedule", "x"),
                         ("seed", None))]  # fmt: skip
    recs.append(
        make_evidence(
            kind="claim_mapping",
            source="s",
            locator="orchestrator:cm",
            content={"input_digest": "d", "mapping": mapping},
            confidence="derived",
            authority="llm",
            links=("z" * 64,),
        )
    )
    return {ev.evidence_id: ev for ev in recs}


MAPPING = {
    "claims": [],
    "unmapped_setup": [{"setup_name": "re_sl", "reason": "no flag"},
                       {"setup_name": "num_runs", "reason": "experiment-level"},
                       {"setup_name": "lr_schedule", "reason": "no single flag"},
                       {"setup_name": "seed", "reason": "unknown"}],
    "setup_checks": [{"setup_name": "lr_schedule", "consistent": True, "note": "n",
                      "repo_citation": {"evidence_id": "e", "quote": "milestones=[60]"}}],
}  # fmt: skip


def test_unmapped_field_with_repo_default_and_location() -> None:
    out = unmapped_fields(_store(MAPPING), FILES.get, list(FILES))
    texts = [f.text for f in out]
    assert texts[0] == ("re_sl=0.02: no flag; repo RandomErasing default 0.02 at transforms.py:3")
    assert texts[1] == "num_runs=5: experiment-level; no repo default found"
    assert texts[2] == (
        'lr_schedule=x: no single flag; setup check consistent: repo "milestones=[60]"'
    )
    assert len(out) == 3  # seed is UNKNOWN: an Unknown, not an unmapped stated value


def test_equal_default_wins_over_the_first_match() -> None:
    hit = repo_default("re_sl", "0.9", FILES.get, list(FILES))
    assert hit is not None and (hit.owner, hit.value, hit.line) == ("other", "0.9", 6)
    assert repo_default("re_sl", "7", FILES.get, list(FILES)).value == "0.02"  # type: ignore[union-attr]
    assert unmapped_fields({}) == []
