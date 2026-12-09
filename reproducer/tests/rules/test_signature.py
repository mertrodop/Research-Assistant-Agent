"""Traceback signature (rules/signature.py): exc type + innermost repo frame + normalized
message; run-to-run noise does not change it."""

from __future__ import annotations

from reproducer.domain.traceback_parse import parse_last_traceback
from reproducer.rules.signature import normalize_message, traceback_signature


def _tb(msg: str, *, line: int = 12, func: str = "train", exc: str = "RuntimeError",
        file: str = "/work/train.py") -> str:  # fmt: skip
    return (
        "Traceback (most recent call last):\n"
        '  File "/work/train.py", line 40, in <module>\n'
        "    main()\n"
        f'  File "{file}", line {line}, in {func}\n'
        "    out = model(x)\n"
        '  File "/usr/lib/python3.10/site-packages/torch/nn/module.py", line 1501, in _call\n'
        "    return forward(*args)\n"
        f"{exc}: {msg}\n"
    )


def _sig(log: str) -> str:
    tb = parse_last_traceback(log, 1)
    assert tb is not None
    return traceback_signature(tb)


def test_signature_fields() -> None:
    sig = _sig(_tb("boom"))
    assert sig == "RuntimeError|train.py:train:12|boom"  # repo frame, not the torch frame


def test_noise_in_the_message_does_not_change_the_signature() -> None:
    a = _sig(_tb("tensor at 0x7f3a2c001e40 in /tmp/pytest-of-x/run-c1-20261209-165436-o41iffbd"
                 "/work/out.pt failed, id 3f2b9c1e-8d4a-4b6e-9f0a-1c2d3e4f5a6b, "
                 "pid 1234567, digest 9256fc9cd79770bc"))  # fmt: skip
    b = _sig(_tb("tensor at 0xdeadbeef in /var/folders/ab/T/xyz/run-c1-20261210-090000-zzzz1111"
                 "/work/out.pt failed, id 0a0b0c0d-1111-2222-3333-444455556666, "
                 "pid 7654321, digest 0d8ab8d2bad36239"))  # fmt: skip
    assert a == b


def test_short_numbers_and_words_are_kept() -> None:
    assert normalize_message("expected 2, got 0") != normalize_message("expected 2, got 1")
    assert normalize_message("/work/data/cifar missing") == "data/cifar missing"


def test_different_exception_or_frame_gives_a_different_signature() -> None:
    base = _sig(_tb("boom"))
    assert _sig(_tb("boom", exc="ValueError")) != base
    assert _sig(_tb("boom", line=13)) != base
    assert _sig(_tb("boom", func="evaluate")) != base
    assert _sig(_tb("boom", file="/work/models/net.py")) != base
    assert _sig(_tb("bang")) != base


def test_no_repo_frame_is_marked() -> None:
    log = (
        'Traceback (most recent call last):\n  File "<string>", line 1, in <module>\nKeyError: 3\n'
    )
    assert _sig(log) == "KeyError|-|3"
