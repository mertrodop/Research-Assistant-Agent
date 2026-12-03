"""Parse repo Python source (pure: text in, ast out; nothing is executed or imported).

Old research repos often use names that became keywords later, e.g. `x.cuda(async=True)`
(async/await are keywords since Python 3.7), so ast.parse on our interpreter fails. One
retry with the Python 3.6 grammar reads them.
"""

from __future__ import annotations

import ast

LEGACY_FEATURE_VERSION = (3, 6)  # retry grammar after a SyntaxError (async/await as names)


def parse_python(text: str, filename: str = "<unknown>") -> tuple[ast.Module, bool]:
    """ast.parse(text); on SyntaxError retry once with the Python 3.6 grammar.

    Returns (tree, legacy): legacy is True iff the retry was needed. If both fail, the
    ORIGINAL SyntaxError is re-raised, so error messages (and evidence holding them) stay
    what plain ast.parse gave. Other errors (ValueError for null bytes, RecursionError,
    MemoryError) propagate from the first parse unchanged."""
    try:
        return ast.parse(text, filename=filename), False
    except SyntaxError as first:
        try:
            return ast.parse(text, filename=filename, feature_version=LEGACY_FEATURE_VERSION), True
        except SyntaxError:
            raise first from None
