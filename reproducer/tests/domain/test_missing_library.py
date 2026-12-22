"""transformers' backend ImportError ("requires the SentencePiece library but it was not
found") -> known missing_module -> add_package (zero tokens)."""

from __future__ import annotations

from reproducer.rules.classify import ClassifyContext, classify
from reproducer.rules.known_fixes import FixState, fix_for

MSG = ("DebertaV2Tokenizer requires the SentencePiece library but it was not found in your "
       "environment. Checkout the instructions on the installation page of its repo")  # fmt: skip


def _smoke(msg: str) -> dict:
    return {"passed": False, "signal": "traceback", "command": "papermill nb.ipynb",
            "traceback": {"exc_type": "ImportError", "message": msg, "raw": msg,
                          "frames": [], "kind": "python", "repo_frame": None}}  # fmt: skip


def test_sentencepiece_message_adds_the_package() -> None:
    c = classify(_smoke(MSG), ClassifyContext(repo_files=frozenset({"model.py"})))
    assert (c.cls, c.pattern, c.params["package"]) == ("known", "missing_module", "sentencepiece")
    action = fix_for(c, FixState())
    assert action is not None and action.kind == "add_package"
    assert action.params["package"] == "sentencepiece"


def test_protobuf_and_tokenizers_but_never_a_framework() -> None:
    ctx = ClassifyContext(repo_files=frozenset())
    p = classify(_smoke("X requires the protobuf library but it was not found in your env"), ctx)
    t = classify(_smoke("X requires the 🤗 Tokenizers library but it was not found in your env"),
                 ctx)  # fmt: skip
    assert p.params["package"] == "protobuf" and t.params["package"] == "tokenizers"
    f = classify(_smoke("X requires the PyTorch library but it was not found in your env"), ctx)
    assert f.pattern != "missing_module"
