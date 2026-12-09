"""Compile-time SyntaxError of the started script (no "Traceback" header): parsed as a
python traceback at the repo file and line, classified critic (never unfixable)."""

from __future__ import annotations

from typing import Any

from reproducer.domain.traceback_parse import parse_last_traceback
from reproducer.graph.nodes.critic import _failing_file
from reproducer.rules.classify import ClassifyContext, classify

# runs/random_erasing smoke #2 run.log, verbatim (Python 3.7 in the container)
RE_LOG = """\
  File "cifar.py", line 225
    inputs, targets = inputs.cuda(), targets.cuda(async=True)
                                                      ^
SyntaxError: invalid syntax
"""
FILES = frozenset(
    {"cifar.py", "fashionmnist.py", "README.md", "models/__init__.py", "models/cifar/resnet.py"}
)
CTX = ClassifyContext(repo_files=FILES)
CMD = "python cifar.py --dataset cifar10 --arch resnet --depth 20 --epochs 1"


def _content(log: str, exit_code: int | None = 1) -> dict[str, Any]:
    tb = parse_last_traceback(log, exit_code)
    return {
        "passed": False,
        "signal": "traceback",
        "command": CMD,
        "traceback": None if tb is None else tb.model_dump(mode="json"),
    }


def test_random_erasing_log_parses_to_the_repo_line() -> None:
    tb = parse_last_traceback(RE_LOG, 1)
    assert tb is not None
    assert (tb.exc_type, tb.message, tb.kind) == ("SyntaxError", "invalid syntax", "python")
    assert tb.repo_frame is not None
    assert (tb.repo_frame.file, tb.repo_frame.line) == ("cifar.py", 225)
    assert tb.frames == (tb.repo_frame,)
    assert tb.raw == RE_LOG.rstrip()  # File line .. error line, caret included


def test_random_erasing_log_is_the_async_kwarg_known_fix_at_that_location() -> None:
    c = classify(_content(RE_LOG), CTX)
    assert (c.cls, c.pattern) == ("known", "async_kwarg")  # zero tokens, never the critic
    assert (c.params["file"], c.params["line"]) == ("cifar.py", 225)
    assert "targets.cuda(async=True)" in c.params["source"]
    tb = parse_last_traceback(RE_LOG, 1)
    assert _failing_file(tb, FILES) == ("cifar.py", 225)  # type: ignore[arg-type]


def test_another_repo_syntax_error_still_goes_to_the_critic() -> None:
    log = RE_LOG.replace("targets.cuda(async=True)", "print targets")
    c = classify(_content(log), CTX)
    assert c.cls == "critic"
    assert (c.params["repo_frame"]["file"], c.params["repo_frame"]["line"]) == ("cifar.py", 225)
    assert c.reason == "SyntaxError: invalid syntax at cifar.py:225"


def test_python310_shape_indentation_and_absolute_work_path() -> None:
    log = (
        "==> Preparing dataset cifar10\n"
        '  File "/work/models/__init__.py", line 3\n'
        "    print 'x'\n"
        "    ^^^^^^^^^\n"
        "SyntaxError: Missing parentheses in call to 'print'. Did you mean print(...)?\n"
    )
    tb = parse_last_traceback(log, 1)
    assert tb is not None and tb.repo_frame is not None
    assert (tb.repo_frame.file, tb.repo_frame.line) == ("/work/models/__init__.py", 3)
    assert tb.message.startswith("Missing parentheses")
    assert classify(_content(log), CTX).cls == "critic"
    indent = (
        '  File "cifar.py", line 12\n    return x\n    ^\nIndentationError: unexpected indent\n'
    )
    tb = parse_last_traceback(indent, 1)
    assert tb is not None and tb.exc_type == "IndentationError"
    assert classify(_content(indent), CTX).params["repo_frame"]["line"] == 12


def test_syntax_error_outside_the_repo_is_unfixable_not_critic() -> None:
    log = (
        '  File "/opt/conda/lib/python3.7/x.py", line 5\n'
        "    a b\n"
        "      ^\n"
        "SyntaxError: invalid syntax\n"
    )
    tb = parse_last_traceback(log, 1)
    assert tb is not None and tb.kind == "python" and tb.repo_frame is None
    c = classify(_content(log), CTX)
    assert c.cls == "unfixable" and c.pattern == "non_repo_syntax_error"
    assert c.reason == (
        "syntax error in non-repo file /opt/conda/lib/python3.7/x.py:5 "
        "(likely environment/version mismatch)"
    )
    # import-time, with a header: the repo frame is outer, the broken file is a library
    lib = (
        "Traceback (most recent call last):\n"
        '  File "cifar.py", line 9, in <module>\n'
        "    import torchvision\n"
        '  File "/opt/conda/lib/python3.7/site-packages/tv/io.py", line 7\n'
        "    x = f'{a=}'\n"
        "         ^\n"
        "SyntaxError: invalid syntax\n"
    )
    c = classify(_content(lib), CTX)
    assert c.cls == "unfixable"
    assert c.reason.startswith("syntax error in non-repo file /opt/conda/lib/python3.7/")
    # a relative path the clone does not have is not a repo file either
    gen = '  File "generated.py", line 2\n    a b\n      ^\nSyntaxError: invalid syntax\n'
    assert classify(_content(gen), CTX).cls == "unfixable"


def test_import_time_syntax_error_with_a_header_still_works() -> None:
    log = (
        "Traceback (most recent call last):\n"
        '  File "cifar.py", line 20, in <module>\n'
        "    import models.cifar as models\n"
        '  File "/work/models/cifar/resnet.py", line 41\n'
        "    x.cuda(async=True)\n"
        "               ^\n"
        "SyntaxError: invalid syntax\n"
    )
    tb = parse_last_traceback(log, 1)
    assert tb is not None and tb.repo_frame is not None
    assert (tb.repo_frame.file, tb.repo_frame.line) == ("/work/models/cifar/resnet.py", 41)
    c = classify(_content(log), CTX)
    where = ("known", "async_kwarg", "models/cifar/resnet.py")
    assert (c.cls, c.pattern, c.params["file"]) == where
    other = classify(_content(log.replace("x.cuda(async=True)", "print x")), CTX)
    assert other.cls == "critic"


def test_other_headerless_exits_are_unchanged() -> None:
    log = "epoch 1\nsomething went wrong\n"
    tb = parse_last_traceback(log, 2)
    assert tb is not None and (tb.exc_type, tb.kind) == ("SystemExit", "exit")
    assert classify(_content(log, 2), CTX).cls == "unfixable"
    # an error line printed by the program, not preceded by a File line: not this shape
    printed = "SyntaxError: invalid syntax\n"
    tb = parse_last_traceback(printed, 1)
    assert tb is not None and tb.kind == "exit"
