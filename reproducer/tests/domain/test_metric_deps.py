"""Metric-feeding lines (pure ast) and the flag a critic patch gets when it edits them."""

from __future__ import annotations

from pathlib import Path

from reproducer.domain.approval import ApprovalPolicy, needs_approval, request_warnings
from reproducer.domain.contracts import LineEdit
from reproducer.domain.metric_deps import (
    TOUCH_KEY,
    metric_feeding_lines,
    metric_touch,
    metric_warnings,
)

TOY = Path(__file__).resolve().parents[2] / "evals" / "toy_critic" / "toyrepo" / "train.py"

FIXTURE = (
    "def evaluate(model, loader):\n"  # 1
    "    unused = 3\n"  # 2
    "    stats = batch_stats(model, loader)\n"  # 3
    "    correct = stats['correct'].item()\n"  # 4
    "    total = len(loader)\n"  # 5
    "    acc = correct / total\n"  # 6
    "    print(f'test_acc: {acc}')\n"  # 7
)


def _toy() -> tuple[str, list[str]]:
    text = TOY.read_text()
    return text, text.splitlines()


def _line(lines: list[str], needle: str) -> int:
    return next(i for i, ln in enumerate(lines, start=1) if needle in ln)


def _edit(lines: list[str], n: int, new: str) -> LineEdit:
    return LineEdit(start_line=n, end_line=n, original=lines[n - 1], replacement=new)


def test_fixture_print_acc_correct_stats_are_all_traced() -> None:
    lines = metric_feeding_lines(FIXTURE, [7])
    assert {3, 4, 6} <= lines  # stats -> correct -> acc -> print
    assert 5 in lines  # total feeds acc too
    assert 2 not in lines and 7 not in lines  # unrelated; the print line is protected apart


def test_depth_is_bounded_and_scope_is_local() -> None:
    chain = "".join(f"v{i} = v{i - 1} + 1\n" for i in range(1, 9)) + "print(v8)\n"
    src = "v0 = 0\n" + chain
    lines = metric_feeding_lines(src, [10])
    assert lines == {5, 6, 7, 8, 9}  # 5 hops from the print line (v8 .. v4)
    nested = "acc = 1\ndef f():\n    acc = 2\n    return acc\nprint(acc)\n"
    assert metric_feeding_lines(nested, [5]) == {1}  # the def body is another scope


def test_accumulators_and_unparsable_source() -> None:
    src = "correct = 0\nfor b in data:\n    correct += hit(b)\nprint(correct)\n"
    assert metric_feeding_lines(src, [4]) == {1, 2, 3}  # the loop target b feeds hit(b)
    assert metric_feeding_lines("def (:\n", [1]) == frozenset()


def test_toy_react_key_rename_is_flagged_without_source_warning() -> None:
    text, lines = _toy()
    n, p = _line(lines, 'stats["correct"]'), _line(lines, 'print("test_acc')
    new = lines[n - 1].replace('"correct"', '"num_correct"').replace('"total"', '"num_seen"')
    touch = metric_touch(text, [_edit(lines, n, new)], [p])
    assert touch == {"lines": [n], "replaces_source": []}
    assert metric_warnings(touch) == [
        f"WARNING: edits lines that compute the reported metric: L{n}"
    ]


def test_toy_single_inline_recomputation_replaces_the_metric_source() -> None:
    text, lines = _toy()
    n, p = _line(lines, 'stats["correct"]'), _line(lines, 'print("test_acc')
    new = "    correct, total = int((output.argmax(dim=1) == target).sum().item()), len(target)"
    touch = metric_touch(text, [_edit(lines, n, new)], [p])
    assert touch == {"lines": [n], "replaces_source": [n]}
    assert metric_warnings(touch)[1] == f"WARNING: replaces the metric source: L{n}"
    h = _line(lines, "stats = batch_stats(")  # dropping the helper call itself
    inline = '    stats = {"correct": (output.argmax(dim=1) == target).sum(), "total": 4}'
    assert metric_touch(text, [_edit(lines, h, inline)], [p])["replaces_source"] == [h]


def test_patch_on_unrelated_lines_is_not_flagged() -> None:
    text, lines = _toy()
    p = _line(lines, 'print("test_acc')
    n = _line(lines, "time.sleep(0.05)")
    assert metric_touch(text, [_edit(lines, n, "        time.sleep(0.050)")], [p]) == {}
    assert metric_warnings({}) == [] and metric_warnings(None) == []


def test_flagged_critic_patch_needs_approval_even_when_off() -> None:
    off = ApprovalPolicy(mode="off")
    assert needs_approval("critic_patch", 2, off)[0] is False
    needed, why = needs_approval("critic_patch", 2, off, metric_lines=(30,))
    assert needed and "L30" in why
    content = {
        "action": "critic_patch",
        "detail": {TOUCH_KEY: {"lines": [30], "replaces_source": [30]}},
    }
    assert len(request_warnings(content)) == 2
    assert request_warnings({"action": "full_run", "detail": {TOUCH_KEY: {"lines": [1]}}}) == []
