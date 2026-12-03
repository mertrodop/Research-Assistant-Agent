"""parse_python (legacy-grammar retry) and every repo-Python scanner on an async=True file."""

from __future__ import annotations

import ast

import pytest

from reproducer.domain.data_scan import find_dataset_calls
from reproducer.domain.import_scan import local_import_modules, third_party_imports
from reproducer.domain.metric_deps import metric_feeding_lines
from reproducer.domain.pyparse import parse_python
from reproducer.domain.train_config import find_training_config_lines
from reproducer.graph.nodes.subtasks import candidate_entrypoints

# `x.cuda(async=True)`: a SyntaxError since Python 3.7 (async is a keyword), valid in 3.6
LEGACY = """import argparse
import torch
import torch.optim as optim
import torchvision.datasets as datasets
import numpy as np
import helpers

parser = argparse.ArgumentParser()
parser.add_argument('--lr', default=0.1, type=float)
parser.add_argument('--p', default=0, type=float)
args = parser.parse_args()

trainset = datasets.CIFAR10(root='./data', train=True, download=True)
model = torch.nn.Linear(2, 2)
optimizer = optim.SGD(model.parameters(), lr=args.lr,
                      momentum=0.9, weight_decay=5e-4)

def train(inputs):
    return inputs.cuda(async=True)

if __name__ == '__main__':
    acc = 100.0 * train(np.zeros(2))
    print('test_acc', acc)
"""
PY2 = "print 'hello'\n"


def test_legacy_fixture_fails_plain_ast_parse() -> None:
    with pytest.raises(SyntaxError):
        ast.parse(LEGACY)


def test_parse_python_modern_legacy_and_failing() -> None:
    _, legacy = parse_python("x = 1\n")
    assert legacy is False
    tree, legacy = parse_python(LEGACY)
    assert legacy is True and isinstance(tree, ast.Module)
    with pytest.raises(SyntaxError) as got:
        parse_python(PY2, filename="old.py")
    with pytest.raises(SyntaxError) as plain:
        ast.parse(PY2, filename="old.py")
    # both fail -> the ORIGINAL error: stored messages (and evidence ids) stay the same
    assert str(got.value) == str(plain.value) and got.value.filename == "old.py"


def test_parse_python_does_not_hide_other_errors() -> None:
    with pytest.raises(ValueError):
        parse_python("x = 1\x00\n")  # null byte: ValueError from ast.parse, no retry


def test_entrypoint_scan_reads_the_legacy_file() -> None:
    scan = candidate_entrypoints({"train.py": LEGACY})
    (c,) = scan.candidates
    assert scan.legacy_syntax == ("train.py",) and not scan.unparsable
    assert c.arg_names == ("--lr", "--p") and c.has_main_guard


def test_import_scan_reads_the_legacy_file() -> None:
    files = {"train.py": LEGACY, "helpers.py": ""}
    scan = third_party_imports({"train.py": LEGACY}, files)
    assert scan.unparsed == ()
    assert [p.pip_name for p in scan.packages] == ["torch", "torchvision", "numpy"]
    assert local_import_modules("train.py", LEGACY, set(files)) == ("helpers",)


def test_train_config_scan_uses_ast_not_the_regex_fallback() -> None:
    (sgd,) = find_training_config_lines({"train.py": LEGACY})
    # the regex fallback sees only the first physical line; ast spans the whole call
    assert (sgd.name, sgd.line_no, sgd.end_line_no) == ("SGD", 15, 16)
    assert sgd.kwargs == {"lr": "args.lr", "momentum": "0.9", "weight_decay": "5e-4"}


def test_dataset_scan_reads_the_legacy_file() -> None:
    scan = find_dataset_calls({"train.py": LEGACY})
    assert scan.scanned == ("train.py",) and scan.unparsed == ()
    (call,) = scan.calls
    assert (call.cls, call.root, call.download, call.line) == ("CIFAR10", "./data", True, 13)


def test_metric_deps_trace_the_legacy_file() -> None:
    print_line = LEGACY.splitlines().index("    print('test_acc', acc)") + 1
    assert print_line - 1 in metric_feeding_lines(LEGACY, [print_line])  # acc = ...


def test_modern_files_scan_exactly_as_before() -> None:
    modern = LEGACY.replace("async=True", "non_blocking=True")
    assert ast.parse(modern)  # parses without the retry
    assert candidate_entrypoints({"train.py": modern}).legacy_syntax == ()
    legacy_lines = find_training_config_lines({"train.py": LEGACY})
    assert find_training_config_lines({"train.py": modern}) == legacy_lines
