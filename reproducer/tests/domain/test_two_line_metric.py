"""Random Erasing's training-time metric: a label line then a value line (cifar.py:205-206),
a running best (which = best, decided at plan time), the plan-time smoke-log check, and the
repo logger file as curve info."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from conftest import C10, CUTOUT_ARGS
from pydantic import ValidationError

from reproducer.domain.contracts import ClaimMap, ResultClaim, metric_line_of
from reproducer.domain.curve import LOGGER_COLUMN, points_from_logger, summarize
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.metric_resolve import resolve_metric_value
from reproducer.domain.run_plan import ClaimMapping as PlanMapping
from reproducer.domain.run_plan import (
    build_run_plan,
    extract_metric,
    metric_candidates,
    metric_conversions,
    parse_metric_line,
    two_line_parts,
)
from reproducer.graph.nodes.diagnose import CurveSpec, compute_curve

LABEL, VALUE = "print('Best acc:')", "print(best_acc)"
PAIR = f"{LABEL}\n{VALUE}"
# the end of runs/random_erasing's passed smoke run.log, verbatim
TAIL = (
    "Epoch: [1 | 1] LR: 0.100000\n"
    "The PostScript backend does not support transparency; partially transparent artists "
    "will be rendered opaque.\n"
    "Best acc:\n"
    "42.99\n"
)
RESULTS = [  # cifar.py#metric_lines, as stored
    {"path": "cifar.py", "line_no": 175,
     "line": "print(' Test Loss:  %.8f, Test Acc:  %.2f' % (test_loss, test_acc))"},
    {"path": "cifar.py", "line_no": 205, "line": LABEL},
    {"path": "cifar.py", "line_no": 206, "line": VALUE},
]  # fmt: skip


# --- 1. the two-line pattern -----------------------------------------------------------------


def test_label_then_value_line_reads_the_exact_log_tail() -> None:
    mp = parse_metric_line(PAIR)
    assert mp.name == "best_acc"
    assert extract_metric("Best acc:\n42.99", mp.pattern, "best", "max") == 42.99
    assert extract_metric(TAIL, mp.pattern, "best", "max") == 42.99
    assert extract_metric("Best acc:\r\n42.99\r\n", mp.pattern, "last", "max") == 42.99
    assert extract_metric("Best acc: 42.99\n", mp.pattern, "last", "max") is None  # one line
    assert extract_metric("Best acc:\nepoch 3\n", mp.pattern, "last", "max") is None


def test_pairs_are_adjacent_label_and_bare_value_prints() -> None:
    keys = [k for k, _, _ in metric_candidates(RESULTS)]
    assert PAIR in keys
    assert (PAIR, "cifar.py", 206) in metric_candidates(RESULTS)
    apart = [{**RESULTS[1]}, {**RESULTS[2], "line_no": 210}]
    assert [k for k, _, _ in metric_candidates(apart)] == [LABEL, VALUE]  # not adjacent
    with pytest.raises(ValueError, match="must print only a label"):
        two_line_parts(f"print('acc %.2f' % a)\n{VALUE}")
    with pytest.raises(ValueError, match="must print one value"):
        two_line_parts(f"{LABEL}\nprint('done')")


def test_the_quote_cites_both_lines() -> None:
    text = "\n".join(r["line"] for r in RESULTS)
    assert metric_line_of(text, PAIR) == PAIR
    assert metric_line_of(text, f"{LABEL}\n  {VALUE}") == PAIR
    with pytest.raises(ValueError, match="right after it"):
        metric_line_of(text, f"{RESULTS[0]['line']}\n{VALUE}")


# --- validator: conversions, label-only quote, smoke check -----------------------------------

CLAIM = ResultClaim(
    claim_id="c10",
    metric="test_error",
    value=6.73,
    unit="%",
    dataset="cifar10",
    split="test",
    setting="ResNet-20",
    location="T1",
    quote="cifar10 6.73",
)
SRC = "repo:o/r@c"


@pytest.fixture
def ctx() -> dict[str, Any]:
    from reproducer.domain.contracts import ArgOption

    lines = make_evidence(kind="repo_file", source=SRC, locator="cifar.py#metric_lines",
                          content={"parser": "metric_lines", "result": RESULTS},
                          confidence="derived", authority="repo")  # fmt: skip
    texts = {"code": "best_acc = max(test_acc, best_acc)\n",
             lines.evidence_id: "\n".join(r["line"] for r in RESULTS)}  # fmt: skip
    return {
        "claims": {"c10": CLAIM},
        "paper_setup": {},
        "argparse_spec": (ArgOption(option_strings=("--dataset",), dest="dataset",
                                    choices=("cifar10", "cifar100")),),  # fmt: skip
        "metric_conversions": metric_conversions([lines], [CLAIM]),
        "code_evidence_ids": frozenset({"code"}),
        "train_config_ids": frozenset(),
        "texts": texts,
        "aliases": {"E1": "code", "E2": lines.evidence_id},
        "evidence_ids": frozenset(texts),
        "scale_facts": {PAIR: {"c10": {"evidence_id": "f", "locator": "utils/eval.py:17",
                                        "quote": "x.mul_(100.0 / n)", "method": "code"}}},
    }  # fmt: skip


def _cm(quote: str) -> dict[str, Any]:
    return {
        "claim_id": "c10",
        "claim_args": [{"flag": "--dataset", "value": "cifar10"}],
        "setup_mappings": [],
        "metric": {
            "metric_line_ref": "E2",
            "metric_line_quote": {"evidence_id": "E2", "quote": quote},
            "conversion": "accuracy_percent_to_error_percent",
            "scale_citation": {"evidence_id": "E1", "quote": "best_acc = max(test_acc, best_acc)"},
        },
    }


def test_two_line_mapping_validates(ctx: dict[str, Any]) -> None:
    (per_line,) = ctx["metric_conversions"].values()
    assert "accuracy_percent_to_error_percent" in per_line[PAIR]["c10"]
    ClaimMap.model_validate(_cm(PAIR), context=ctx)


def test_quoting_only_the_label_says_quote_the_value_line_too(ctx: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="prints only a label: quote it together"):
        ClaimMap.model_validate(_cm(LABEL), context=ctx)


def test_metric_line_never_printed_in_the_smoke_run(ctx: dict[str, Any]) -> None:
    test_acc = RESULTS[0]["line"]
    ctx["smoke_printed"] = {"log_ref": "smoke/s/run.log",
                            "lines": {PAIR: {"c10": True}, test_acc: {"c10": False}}}  # fmt: skip
    ClaimMap.model_validate(_cm(PAIR), context=ctx)
    data = _cm(test_acc)
    with pytest.raises(ValidationError, match="metric line never printed in the smoke run"):
        ClaimMap.model_validate(data, context=ctx)


def test_smoke_printed_reads_the_passed_smoke_log(tmp_path: Path) -> None:
    from test_metric_resolve import _claims, _evidence, _target

    from reproducer.graph.nodes.orchestrator import smoke_printed

    files = {"cifar.py": "x = 1\n"}
    ev = _evidence(files, "log")
    lines_ev = next(e for e in ev.values() if e.locator == "cifar.py#metric_lines")
    ev[lines_ev.evidence_id] = lines_ev.model_copy(
        update={"content": {"parser": "metric_lines", "result": RESULTS}}
    )
    log = tmp_path / "smoke" / "s1" / "run.log"
    log.parent.mkdir(parents=True)
    log.write_text(TAIL)
    got = smoke_printed(ev, _target(files), _claims(), tmp_path)
    assert got is not None and got["log_ref"] == "smoke/s1/run.log"
    assert got["lines"][PAIR] == {"c10": True}
    assert got["lines"][RESULTS[0]["line"]] == {"c10": False}  # only under --evaluate
    assert smoke_printed(ev, _target(files), _claims(), None) is None  # no log: no check


# --- 2. running best -> which = best -------------------------------------------------------

MAIN = """\
best_acc = 0

def main():
    global best_acc
    for epoch in range(3):
        test_loss, test_acc = test()
        best_acc = max(test_acc, best_acc)
    print('Best acc:')
    print(best_acc)

def test():
    return 0.5, 100. * correct / total
"""


def test_running_best_is_resolved() -> None:
    r = resolve_metric_value({"cifar.py": MAIN}.get, {"cifar.py"}, "cifar.py", 9, 0)
    assert r.running_best is not None
    assert (r.running_best.line, r.running_best.quote) == (7, "best_acc = max(test_acc, best_acc)")
    assert r.scale is not None and r.scale.line == 12
    last = MAIN.replace("best_acc = max(test_acc, best_acc)", "best_acc = test_acc")
    assert resolve_metric_value({"cifar.py": last}.get, {"cifar.py"}, "cifar.py", 9,
                                0).running_best is None  # fmt: skip


def test_running_best_plans_which_best_with_an_assumption(
    cutout_evidence: dict[str, Evidence],
    cutout_claims: dict[str, ResultClaim],
    cutout_mappings: dict[str, PlanMapping],
    paper_setup: list[Evidence],
) -> None:
    files = frozenset({"train.py", "README.md"})
    base = cutout_mappings[C10]
    plan, assumptions, notes = build_run_plan(
        cutout_claims[C10], base, cutout_evidence, CUTOUT_ARGS, paper_setup, repo_files=files
    )
    assert plan.metric_source.which == "last"  # unchanged without a running best
    best = base.model_copy(update={"running_best": "train.py:7: best = max(acc, best)"})
    plan, assumptions, notes = build_run_plan(
        cutout_claims[C10], best, cutout_evidence, CUTOUT_ARGS, paper_setup, repo_files=files
    )
    assert plan.metric_source.which == "best"
    (ckpt,) = [a for a in assumptions if a.unknown_id == "unk:eval_checkpoint"]
    assert ckpt.value == "best"
    (note,) = [n for n in notes if n.field == "eval_checkpoint"]
    assert note.status == "assumption"
    assert note.detail.startswith("which=best: repository reports only the best test accuracy")


# --- 4. the repo logger file as curve info ---------------------------------------------------

LOGGER = (
    "Learning Rate\tTrain Loss\tValid Loss\tTrain Acc.\tValid Acc.\t\n"
    "0.100000\t1.900000\t1.600000\t30.000000\t42.990000\t\n"
    "0.100000\t1.300000\t1.200000\t55.000000\t58.100000\t\n"
    "0.100000\t1.100000\t1.250000\t62.000000\t55.400000\t\n"
)


def test_points_from_the_logger_file() -> None:
    assert points_from_logger(LOGGER) == [(0, 42.99), (1, 58.1), (2, 55.4)]
    assert points_from_logger("epoch\tacc\n1\t2\n") is None
    s = summarize(points_from_logger(LOGGER) or [], metric="test_error", column=LOGGER_COLUMN,
                  conversion="accuracy_percent_to_error_percent", direction="min",
                  source="logger", source_ref="x")  # fmt: skip
    assert (s.final, s.best, s.best_epoch) == (44.6, 41.9, 1)  # last vs best, as info


def test_diagnose_reads_the_logger_artifact(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "r1"
    (run_dir / "artifacts" / "checkpoint").mkdir(parents=True)
    (run_dir / "artifacts" / "checkpoint" / "log.txt").write_text(LOGGER)
    (run_dir / "run.log").write_text(TAIL.replace("42.99", "58.10"))
    run = make_evidence(kind="run_result", source=SRC, locator="run:r1",
                        content={"claim_id": "c10", "run_id": "r1", "exit_code": 0,
                                 "log_ref": "runs/r1/run.log",
                                 "artifacts": ["runs/r1/artifacts/checkpoint/log.txt"]},
                        confidence="observed", authority="execution")  # fmt: skip
    spec = CurveSpec(
        claim_metric="test_error",
        pattern=parse_metric_line(PAIR).pattern,
        conversion="accuracy_percent_to_error_percent",
        raw_name="best_acc",
    )
    cv = compute_curve(tmp_path, run, spec)
    assert cv is not None and cv.source == "logger" and cv.column == LOGGER_COLUMN
    assert cv.source_ref.endswith("checkpoint/log.txt")
    assert (cv.n_points, cv.final, cv.best) == (3, 44.6, 41.9)
    loss = CurveSpec(claim_metric="test_loss", pattern=spec.pattern, conversion="identity",
                     raw_name="best_loss")  # fmt: skip
    assert compute_curve(tmp_path, run, loss).source == "log"  # type: ignore[union-attr]
