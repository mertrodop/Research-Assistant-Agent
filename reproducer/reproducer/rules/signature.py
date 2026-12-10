"""Traceback signature of a failed smoke attempt (pure, code only).

traceback_signature(tb) -> "<exc_type>|<file>:<func>:<line>|<normalized message>"
  exc_type  the exception type as parsed
  frame     the innermost frame inside the repo (ParsedTraceback.repo_frame), its file made
            repo-relative (/work/ prefix dropped), function and line; "-" when no repo frame
  message   the first line of the message, normalized so that run-to-run noise does not
            count: memory addresses (0x...), temporary / per-run paths (/tmp, /var/tmp,
            /var/folders, /private/tmp; container /work/ prefix dropped), ids (UUIDs, hex
            digests of 8+ chars, run / container names with a date stamp) and long numbers
            (5+ digits) are masked; whitespace collapsed; at most 300 chars.
Two failures with equal signatures are "the same failure". The smoke loop uses it to detect
a critic patch that did not change the failure it was meant to fix (revert; a 2nd in a row
-> stop repeated_failure).

Two signature functions, two jobs: traceback_signature (here) = loop detection;
domain/patching.py error_signature = patch identity (critic_patch evidence, failed patches per
signature) and the critic's no-new-evidence skip.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from reproducer.domain.patching import repo_relative
from reproducer.domain.traceback_parse import ParsedTraceback

_ADDR_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_TMP_PATH_RE = re.compile(r"(?:/private)?/(?:tmp|var/tmp|var/folders)/[^\s'\":,)\]]*")
_WORK_RE = re.compile(r"(?<![\w/])/work/")
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_RUN_ID_RE = re.compile(r"\b[\w.-]*\d{8}-\d{6}[\w.-]*")  # run-<claim>-20261209-165436-abcd1234
_HEX_ID_RE = re.compile(r"\b(?=[0-9a-fA-F]*\d)(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{8,}\b")
_LONG_NUM_RE = re.compile(r"\d{5,}")
MAX_MESSAGE_CHARS = 300


def normalize_message(message: str) -> str:
    """The message's first line with addresses, tmp paths, ids and long numbers masked."""
    first = message.strip().split("\n", 1)[0]
    first = _ADDR_RE.sub("<addr>", first)
    first = _TMP_PATH_RE.sub("<tmp>", first)
    first = _WORK_RE.sub("", first)
    first = _UUID_RE.sub("<id>", first)
    first = _RUN_ID_RE.sub("<id>", first)
    first = _HEX_ID_RE.sub("<id>", first)
    first = _LONG_NUM_RE.sub("<num>", first)
    return " ".join(first.split())[:MAX_MESSAGE_CHARS]


def traceback_signature(tb: ParsedTraceback | Mapping[str, Any]) -> str:
    """exc_type | innermost repo frame file:func:line | normalized message."""
    d = tb.model_dump(mode="json") if isinstance(tb, ParsedTraceback) else tb
    frame = d.get("repo_frame") or {}
    where = "-"
    if frame:
        file = str(frame.get("file", ""))
        where = f"{repo_relative(file) or file}:{frame.get('func', '')}:{frame.get('line')}"
    return f"{d.get('exc_type', '')}|{where}|{normalize_message(str(d.get('message', '')))}"
