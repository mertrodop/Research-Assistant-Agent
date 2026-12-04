"""The repo's declared output dirs for a run (pure, no IO).

execute.copy_artifacts copies these from the per-run copy before it is deleted. Besides the
dirs a known fix created (prep_dirs), a script declares where it writes through argparse:
an option named like an output dir (-c/--checkpoint default 'checkpoint', --save_dir,
--output, --log_dir, ...) whose value is a relative path inside the repo. The value is the
one the command passes (`--checkpoint x`, `--checkpoint=x`), else the argparse default.
Absolute paths, `..`, the repo root itself and data / resume / pretrained inputs are never
output dirs.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

_OUTPUT_RE = re.compile(
    r"(?:^|[-_])(?:checkpoints?|ckpts?|save|saves|save_?dir|save_?path|out|outputs?|out_?dir|"
    r"output_?dir|logs?|log_?dir|logdir|results?|results?_?dir|exp|exp_?dir|work_?dir|"
    r"run_?dir|snapshots?)$"
)
_INPUT_RE = re.compile(r"data|root|resume|pretrain|load|weights|init|dataset|cache")


def _names(arg: Mapping[str, Any]) -> list[str]:
    names = [str(s).lstrip("-").lower() for s in arg.get("option_strings") or ()]
    if arg.get("dest"):
        names.append(str(arg["dest"]).lower())
    return names


def is_output_option(arg: Mapping[str, Any]) -> bool:
    names = _names(arg)
    if any(_INPUT_RE.search(n) for n in names):
        return False
    return any(_OUTPUT_RE.search(n) for n in names)


def relative_dir(value: Any) -> str | None:
    """A normalized repo-relative dir, or None for anything else (absolute, .., empty, '.')."""
    if not isinstance(value, str) or not value.strip():
        return None
    v = value.strip()
    if v.startswith(("/", "~", "$")) or "\\" in v:
        return None
    norm = posixpath.normpath(v)
    if norm in (".", "") or norm.startswith("..") or "/../" in f"/{norm}/":
        return None
    return norm


def passed_value(argv: Sequence[str], option_strings: Iterable[str]) -> str | None:
    """The last value the command passes to the option, or None."""
    opts = set(option_strings)
    found: str | None = None
    for i, tok in enumerate(argv):
        if tok in opts and i + 1 < len(argv):
            found = argv[i + 1]
        elif "=" in tok and tok.split("=", 1)[0] in opts:
            found = tok.split("=", 1)[1]
    return found


def declared_output_dirs(
    arguments: Iterable[Mapping[str, Any]], argv: Sequence[str]
) -> tuple[str, ...]:
    """The output dirs the entrypoint declares (module docstring), in argparse order."""
    out: list[str] = []
    for arg in arguments:
        if not is_output_option(arg) or arg.get("action") not in (None, "store"):
            continue
        value = passed_value(argv, arg.get("option_strings") or ())
        d = relative_dir(value if value is not None else arg.get("default"))
        if d is not None and d not in out:
            out.append(d)
    return tuple(out)
