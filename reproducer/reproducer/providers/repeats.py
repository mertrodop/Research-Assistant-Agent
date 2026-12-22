"""Repeat stores (`reproduce --until plan --repeat k`): <out>_r1 .. <out>_rk, fresh stores of the
same paper run through setup + plan only, to measure Pass@k / Pass^k per stage.

  marker   <store>/repeat.json {repeat_of, repeat_index}, written before the store is created;
           the configure node also records both in the inventory evidence
  group    a store's repeat group: the folder name of repeat_of, else its own folder name. The
           Docker image tag uses it, so the repeats reuse the image the first build made, and
           hint retrieval (lesson_index) never feeds a store hints from its own group
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPEAT_MARKER = "repeat.json"


def repeat_out(out: Path, index: int) -> Path:
    return Path(f"{Path(out)}_r{index}")


def write_repeat_marker(store: Path, repeat_of: Path, index: int) -> None:
    store.mkdir(parents=True, exist_ok=True)
    (store / REPEAT_MARKER).write_text(
        json.dumps({"repeat_of": str(repeat_of), "repeat_index": index}) + "\n", encoding="utf-8"
    )


def read_repeat_marker(store: Path) -> dict[str, Any] | None:
    path = Path(store) / REPEAT_MARKER
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not data.get("repeat_of"):
        return None
    return {"repeat_of": str(data["repeat_of"]), "repeat_index": data.get("repeat_index")}


def repeat_group(store: Path) -> str:
    m = read_repeat_marker(store)
    return Path(m["repeat_of"]).name if m is not None else Path(store).resolve().name
