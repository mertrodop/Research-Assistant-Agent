"""Lesson index (IO): the current lessons of every run store under a root, read-only, for
cross-claim / cross-paper hints (domain/lesson_memory.py ranks them).

  root     $REPRODUCER_LESSONS_ROOT, else the `runs` folder holding the store (the nearest
           ancestor named runs); none -> no hints (a store elsewhere, e.g. a test folder)
  stores   the root's direct sub-folders with an evidence.jsonl, by name; archived folders
           (_archive_*) and unreadable stores are skipped. Nothing is written. Each document
           carries its store's repeat group (repeat.json): ranking drops other stores of the
           reflecting claim's paper or group (lesson_memory.same_source).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from reproducer.domain.lesson_memory import LessonDoc, lesson_docs
from reproducer.providers.repeats import repeat_group
from reproducer.providers.store import EVIDENCE_FILE, RunStore

LESSONS_ROOT_ENV = "REPRODUCER_LESSONS_ROOT"
ARCHIVE_PREFIX = "_archive_"


def lessons_root(store_root: Path, env: Mapping[str, str] | None = None) -> Path | None:
    env = os.environ if env is None else env
    if env.get(LESSONS_ROOT_ENV):
        return Path(env[LESSONS_ROOT_ENV])
    for p in Path(store_root).resolve().parents:
        if p.name == "runs":
            return p
    return None


def store_name(store_root: Path, root: Path) -> str:
    """The store's name in the index: its folder under the root, else its folder name."""
    try:
        return Path(store_root).resolve().relative_to(Path(root).resolve()).parts[0]
    except (ValueError, IndexError):
        return Path(store_root).name


def load_lesson_docs(root: Path) -> list[LessonDoc]:
    out: list[LessonDoc] = []
    if not Path(root).is_dir():
        return out
    for d in sorted(Path(root).iterdir(), key=lambda p: p.name):
        if not d.is_dir() or d.name.startswith(ARCHIVE_PREFIX):
            continue
        if not (d / EVIDENCE_FILE).is_file():
            continue
        try:
            evidence = RunStore(d, create=False).load_evidence()
        except (OSError, ValueError):
            continue  # an unreadable store gives no hints
        out.extend(lesson_docs(d.name, evidence, repeat_group(d)))
    return out
