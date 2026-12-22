"""Setup value normalisation (pure): a paper setup value as written -> the single value an
argument can take.

"0.05 (std of the Gaussian input noise)" -> 0.05; "128 images" -> 128 (unit images);
"5e-4" -> 5e-4; "95%" -> 95 (unit %). A range ("0.1-0.2", "0.1 to 0.2"), several numbers,
or text without a leading number has no single value: unparseable (the caller opens an
Unknown with reason unparseable_value instead of handing the raw text to argument parsing).
A compound field ("p=0.5, sl=0.02, sh=0.4": several key=value pairs) is not unparseable but
several values in one field: is_compound_setup_value; the mapping gate rejects it ("split
compound setup fields") so each part is mapped to its own flag. As an Unknown it would fall
back to the repo defaults (e.g. --p 0: no random erasing) and reproduce another method.
The full text stays the quote; only the value is normalised.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

UNPARSEABLE = "unparseable_value"
_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_LEAD_RE = re.compile(rf"^\s*({_NUM})\s*(%|[A-Za-z][A-Za-z\-]*(?:\s+[A-Za-z][A-Za-z\-]*)?)?")
_RANGE_RE = re.compile(rf"^\s*{_NUM}\s*(?:-|–|—|to|~|\.\.)\s*{_NUM}")
_ANY_NUM_RE = re.compile(_NUM)


_PAIR_RE = re.compile(r"[A-Za-z_][\w.]*\s*=\s*[^\s,;=]")


def is_compound_setup_value(text: str) -> bool:
    """Two or more key=value pairs ("p=0.5, sl=0.02, sh=0.4, r1=0.3")."""
    return len(_PAIR_RE.findall(str(text))) >= 2


@dataclass(frozen=True)
class SetupValue:
    text: str  # as written (the quote)
    value: str | None  # the normalised single value; None: unparseable
    unit: str | None = None
    reason: str | None = None  # UNPARSEABLE when value is None


def normalize_setup_value(text: str) -> SetupValue:
    raw = str(text).strip()
    m = _LEAD_RE.match(raw)
    if m is None:
        return SetupValue(raw, None, reason=UNPARSEABLE)
    if _RANGE_RE.match(raw):
        return SetupValue(raw, None, reason=UNPARSEABLE)
    rest = raw[m.end():]  # fmt: skip
    rest_no_paren = re.sub(r"\([^)]*\)", "", rest)  # a parenthetical is commentary
    if _ANY_NUM_RE.search(rest_no_paren):  # several values: no single one
        return SetupValue(raw, None, reason=UNPARSEABLE)
    unit = m.group(2)
    return SetupValue(raw, m.group(1), unit=unit.strip() if unit else None)
