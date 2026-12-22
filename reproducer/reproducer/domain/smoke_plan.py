"""Smoke test logic (pure): command plan, progress / timing detection, pass-fail signal.

- plan_smoke: the verified example command (shlex) plus budget overrides ONLY for argparse
  arguments that are an epoch count (epoch_args: named epoch / epochs / num_epochs /
  n_epochs / max_epochs / nb_epoch / total_epochs by dest or long option, type=int -> 1) or a
  step budget (dest in STEP_DESTS -> SMOKE_STEPS); an option already in the command gets its
  value replaced, otherwise it is appended. Nothing else in the command changes. The plan's
  budget mode records which applied: epoch_override | step_override | time_boxed (no budget
  argument: the runner bounds the run to TIME_BOX_S and progress without a traceback passes).
- progress: tqdm rates ("12.3it/s", "1.5s/it"), a line starting with the literal prefix of
  a code-found metric line (e.g. "test_acc:"), or an epoch boundary (epoch markers such as
  "Epoch: 3" with at least two distinct indices).
- timing: a run killed by its timeout gets a timing ONLY if an epoch boundary was observed.
  time_boxed: (boundaries seen) -> run wall time / epochs covered (errs high: start-up and
  the partial epoch are included). Otherwise the last tqdm bar with a total -> elapsed +
  remaining = seconds per bar (an epoch when the epoch budget was overridden); otherwise wall
  time of an exit-0 run with an epoch override; else unknown.
- decide_signal: the decision table (see its docstring).
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Iterable, Sequence
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from reproducer.domain.traceback_parse import ParsedTraceback

EPOCH_NAMES = frozenset(
    {"epoch", "epochs", "num_epochs", "n_epochs", "max_epochs", "nb_epoch", "total_epochs"}
)
STEP_DESTS = frozenset({"max_steps", "max_iters", "iterations"})
SMOKE_EPOCHS = 1
SMOKE_STEPS = 20
TIME_BOX_S = 180.0  # smoke run limit when the entrypoint has no epoch / step budget argument

BudgetMode = Literal["epoch_override", "step_override", "time_boxed"]

Signal = Literal[
    "passed_exit0",
    "passed_progress",
    "traceback",
    "oom",
    "timeout_no_progress",
    "infra",
    "import_error",
]
PASSING_SIGNALS = frozenset({"passed_exit0", "passed_progress"})


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BudgetArg(_Frozen):
    """The parts of an argparse ArgSpec the plan needs (avoids a graph -> domain import)."""

    option_strings: tuple[str, ...]
    dest: str | None
    action: str | None = None
    default: Any = None  # literal argparse default (None if absent / not a literal)
    type: str | None = None  # source name of type=, e.g. "int"


class Override(_Frozen):
    dest: str
    option: str
    value: str
    previous: str | None = None  # value in the example command, if it was there


class SmokePlan(_Frozen):
    argv: tuple[str, ...]
    command: str  # shlex.join(argv)
    overrides: tuple[Override, ...] = ()
    mode: BudgetMode = "time_boxed"  # which budget bounds the smoke run


class _ArgLike(Protocol):
    option_strings: Sequence[str]
    dest: str | None
    action: str | None
    type: str | None


def _arg_names(arg: _ArgLike) -> set[str]:
    """dest and long option names, normalized: '--num-epochs' -> 'num_epochs'."""
    names = {
        o.lstrip("-").replace("-", "_").lower() for o in arg.option_strings if o.startswith("--")
    }
    if arg.dest:
        names.add(arg.dest.lower())
    return names


def is_epoch_arg(arg: _ArgLike) -> bool:
    """An optional int argument named like an epoch count (EPOCH_NAMES, by dest or option)."""
    return (
        arg.type == "int"
        and arg.action in (None, "store")
        and any(o.startswith("-") for o in arg.option_strings)
        and bool(_arg_names(arg) & EPOCH_NAMES)
    )


def epoch_args(args: Iterable[_ArgLike]) -> list[Any]:
    """The epoch-count arguments of an argparse spec, in spec order."""
    return [a for a in args if is_epoch_arg(a)]


def _budget_value(arg: BudgetArg) -> tuple[str, BudgetMode] | None:
    if is_epoch_arg(arg):
        return str(SMOKE_EPOCHS), "epoch_override"
    if arg.dest in STEP_DESTS and arg.action in (None, "store"):
        return str(SMOKE_STEPS), "step_override"
    return None


def _set_option(
    argv: list[str], options: Sequence[str], option: str, value: str
) -> tuple[str, str | None]:
    """Replace the value of the first of `options` in argv (space or '=' form) in place, else
    append `option value`. Returns (option used, previous value or None)."""
    for i, tok in enumerate(argv):
        if tok in options and i + 1 < len(argv):
            previous = argv[i + 1]
            argv[i + 1] = value
            return tok, previous
        hit = next((o for o in options if tok.startswith(o + "=")), None)
        if hit is not None:
            previous = tok.split("=", 1)[1]
            argv[i] = f"{hit}={value}"
            return hit, previous
    argv += [option, value]
    return option, None


def plan_smoke(
    example: str, arguments: Iterable[BudgetArg], fixes: Sequence[Override] = ()
) -> SmokePlan:
    """Smoke argv from the verified example command line: budget overrides, then the known-fix
    overrides (e.g. a halved batch size), each replacing in place or appended. Raises
    ValueError if the command does not tokenize."""
    argv = shlex.split(example, comments=True)
    if not argv:
        raise ValueError("empty example command")
    overrides: list[Override] = []
    modes: set[BudgetMode] = set()
    for arg in arguments:
        budget = _budget_value(arg)
        if budget is None:
            continue
        value, mode = budget
        options = [o for o in arg.option_strings if o.startswith("-")]
        if not options:
            continue  # positional budget: never rewritten
        option = next((o for o in options if o.startswith("--")), options[0])
        option, previous = _set_option(argv, options, option, value)
        assert arg.dest is not None
        overrides.append(Override(dest=arg.dest, option=option, value=value, previous=previous))
        modes.add(mode)
    for fix in fixes:
        option, previous = _set_option(argv, (fix.option,), fix.option, fix.value)
        overrides.append(fix.model_copy(update={"option": option, "previous": previous}))
    plan_mode: BudgetMode = (
        "epoch_override"
        if "epoch_override" in modes
        else "step_override"
        if "step_override" in modes
        else "time_boxed"
    )
    return SmokePlan(
        argv=tuple(argv), command=shlex.join(argv), overrides=tuple(overrides), mode=plan_mode
    )


# --- progress / timing -----------------------------------------------------------------------

_RATE_RE = re.compile(r"\d(?:\.\d+)?\s?(?:it/s|s/it)\b")
_TQDM_BAR_RE = re.compile(
    r"(?P<n>\d+)/(?P<total>\d+)\s*\[(?P<elapsed>[\d:]+)<(?P<remaining>[\d:]+|\?)"
)
_LITERAL_RE = re.compile(
    r"""(?:print|write|info|debug|warning|log)\s*\(\s*[fbru]*(?P<q>['"])(?P<s>.*?)(?P=q)"""
)


def metric_prefixes(metric_lines: Iterable[str]) -> tuple[str, ...]:
    """Literal prefix of the first string in each code-found metric line, cut before the first
    format placeholder ('%' or '{'), stripped; kept if >= 3 chars with a letter."""
    out: list[str] = []
    for line in metric_lines:
        m = _LITERAL_RE.search(line)
        if not m:
            continue
        prefix = re.split(r"[%{]", m["s"], maxsplit=1)[0].strip()
        if len(prefix) >= 3 and re.search(r"[A-Za-z]", prefix) and prefix not in out:
            out.append(prefix)
    return tuple(out)


def _lines(log_text: str) -> list[str]:
    return log_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


# a line that starts with an epoch marker: "Epoch: 3", "epoch 3/200", "==> Epoch [3/200]"
_EPOCH_MARK_RE = re.compile(r"^[^A-Za-z0-9]*epoch\b[^A-Za-z0-9]*?(?P<k>\d+)", re.IGNORECASE)


def epoch_indices(log_text: str) -> list[int]:
    """Distinct epoch indices of the log's epoch-marker lines, in first-seen order."""
    seen: dict[int, None] = {}
    for line in _lines(log_text):
        m = _EPOCH_MARK_RE.match(line)
        if m:
            seen.setdefault(int(m["k"]), None)
    return list(seen)


def epoch_boundaries(log_text: str) -> int:
    """Epoch boundaries observed: distinct epoch markers - 1 (a new epoch started)."""
    return max(0, len(epoch_indices(log_text)) - 1)


def progress_seen(log_text: str, prefixes: Sequence[str] = ()) -> bool:
    if epoch_boundaries(log_text) > 0:
        return True
    for line in _lines(log_text):
        if _RATE_RE.search(line):
            return True
        s = line.strip()
        if prefixes and any(s.startswith(p) for p in prefixes):
            return True
    return False


def _seconds(clock: str) -> int:
    total = 0
    for part in clock.split(":"):
        total = total * 60 + int(part)
    return total


class Timing(_Frozen):
    sec_per_epoch: float | None
    method: Literal["tqdm", "wall", "markers", "none"]
    confidence: Literal["medium", "low", "none"]
    detail: str = ""


def estimate_timing(
    log_text: str,
    *,
    mode: BudgetMode,
    exit_code: int | None,
    duration_s: float,
    timed_out: bool = False,
) -> Timing:
    """See the module docstring. A timed-out run without an epoch boundary has no timing."""
    epoch_override = mode == "epoch_override"
    boundaries = epoch_boundaries(log_text)
    if timed_out and boundaries == 0:
        return Timing(
            sec_per_epoch=None,
            method="none",
            confidence="none",
            detail="killed by its timeout before any epoch boundary",
        )
    if mode == "time_boxed" and boundaries > 0:
        # epochs covered: all markers on a clean exit, else the completed ones (the last is
        # partial); wall time includes start-up and the partial epoch, so this errs high
        n_marks = boundaries + 1
        covered = n_marks if exit_code == 0 and not timed_out else boundaries
        return Timing(
            sec_per_epoch=round(duration_s / covered, 1),
            method="markers",
            confidence="low",
            detail=f"wall {duration_s:.1f}s / {covered} epoch(s) from {n_marks} epoch markers "
            "(time-boxed; includes start-up)",
        )
    last = None
    for line in _lines(log_text):
        for m in _TQDM_BAR_RE.finditer(line):
            if int(m["total"]) > 0:
                last = m
    if last is not None:
        n, total = int(last["n"]), int(last["total"])
        elapsed = _seconds(last["elapsed"])
        if n >= total or last["remaining"] != "?":
            remaining = 0 if n >= total else _seconds(last["remaining"])
            complete = n >= total
            return Timing(
                sec_per_epoch=float(elapsed + remaining),
                method="tqdm",
                confidence="medium" if complete and epoch_override else "low",
                detail=f"last bar {n}/{total} [{last['elapsed']}<{last['remaining']}]",
            )
    if exit_code == 0 and epoch_override:
        return Timing(
            sec_per_epoch=round(duration_s, 1),
            method="wall",
            confidence="low",
            detail="wall time of a 1-epoch run (includes startup and evaluation)",
        )
    return Timing(sec_per_epoch=None, method="none", confidence="none")


# --- decision --------------------------------------------------------------------------------


def decide_signal(
    *,
    exit_code: int | None,
    timed_out: bool,
    oom_killed: bool,
    progress: bool,
    traceback: ParsedTraceback | None,
) -> Signal:
    """Decision table for the repo run (infra / import_error are decided before it):
    container OOM-killed, or a CUDA out-of-memory traceback      -> oom
    exit 0 (not timed out)                                       -> passed_exit0
    timed out: progress and no traceback                         -> passed_progress
    timed out: a traceback                                       -> traceback
    timed out: no progress                                       -> timeout_no_progress
    no exit code reported (container never ran / vanished)      -> infra
    any other non-zero exit                                      -> traceback
    """
    if oom_killed or (traceback is not None and traceback.kind == "oom"):
        return "oom"
    if timed_out:
        if traceback is not None and traceback.kind != "killed":
            return "traceback"
        return "passed_progress" if progress else "timeout_no_progress"
    if exit_code == 0:
        return "passed_exit0"
    if exit_code is None:
        return "infra"
    return "traceback"


# --- notebooks (papermill) -------------------------------------------------------------------

NB_INPUT_DIR = ".reproducer"  # in the per-run copy: the (Colab-shimmed) notebook copy


def notebook_paths(path: str) -> tuple[str, str, str]:
    """(container input path of the run copy, container output path, container cwd) of a
    notebook entrypoint: the copy under /work/.reproducer/, the executed notebook in /out,
    the notebook's own folder as cwd (relative paths resolve as in Jupyter)."""
    name = path.rsplit("/", 1)[-1]
    folder = path.rsplit("/", 1)[0] if "/" in path else ""
    return (f"/work/{NB_INPUT_DIR}/{name}", "/out/executed.ipynb",
            f"/work/{folder}".rstrip("/") or "/work")  # fmt: skip


def plan_notebook_smoke(
    path: str, arguments: Iterable[BudgetArg], fixes: Sequence[Override] = (),
    budget: bool = True,
) -> tuple[SmokePlan, tuple[str, ...]]:  # fmt: skip
    """(papermill smoke plan, names a fix wants to set that the notebook's parameters cell does
    not declare). Values go only through `-p name value` for declared parameters (arguments
    are the parameters cell's literals); a budget parameter (epochs / steps) gets the smoke
    budget (not for a whole run: budget=False); a missing name is returned (an Unknown),
    never injected into a cell."""
    from reproducer.domain.notebook import NotebookParam, papermill_args, papermill_argv

    args = list(arguments)
    params = [NotebookParam(name=str(a.dest), default=None, type=a.type) for a in args if a.dest]
    wanted: dict[str, str] = {}
    overrides: list[Override] = []
    modes: set[BudgetMode] = set()
    for a in args:  # a parameter is an option for the budget rules (named like --epochs)
        if not budget:
            break
        cut = _budget_value(a.model_copy(update={"option_strings": (f"--{a.dest}",)}))
        if cut is not None and a.dest:
            wanted[a.dest] = cut[0]
            modes.add(cut[1])
            prev = None if a.default is None else str(a.default)
            overrides.append(Override(dest=a.dest, option=f"-p {a.dest}", value=cut[0],
                                      previous=prev))  # fmt: skip
    for f in fixes:
        wanted[f.dest] = f.value
        overrides.append(f.model_copy(update={"option": f"-p {f.dest}"}))
    param_args, missing = papermill_args(params, wanted)
    overrides = [o for o in overrides if o.dest not in missing]
    inp, outp, cwd = notebook_paths(path)
    argv = papermill_argv(inp, outp, cwd, param_args)
    mode: BudgetMode = "time_boxed"
    if modes:
        mode = "epoch_override" if "epoch_override" in modes else "step_override"
    plan = SmokePlan(argv=tuple(argv), command=shlex.join(argv), overrides=tuple(overrides),
                     mode=mode)  # fmt: skip
    return plan, tuple(missing)
