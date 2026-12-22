"""The evaluation manifest (evals/manifest.json, pure model): the single list of papers the
eval report covers.

  {"papers": [{name, spec, note, agent, baseline, repeats, include_in_report}]}
    agent              the agent store (required)
    baseline           the rules-only baseline store, or null
    repeats            repeat stores (reproduce --until plan --repeat k), [] if none
    include_in_report  false: listed (e.g. not run yet), left out of the report
The older {"cases": [{name, spec, out, note}]} reads as agent = out, no baseline, no repeats,
included. missing_stores names every listed store of an included paper that is not a store.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ManifestPaper(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    spec: str = ""
    note: str = ""
    agent: str = Field(min_length=1)
    baseline: str | None = None
    repeats: tuple[str, ...] = ()
    include_in_report: bool = True

    def case(self) -> dict[str, str]:
        """The {name, spec, out, note} a PaperReport is built from (out = the agent store)."""
        return {"name": self.name, "spec": self.spec, "out": self.agent, "note": self.note}


def parse_manifest(data: Any, where: str = "manifest") -> list[ManifestPaper]:
    if isinstance(data, Mapping) and isinstance(data.get("papers"), list):
        items = data["papers"]
        return [ManifestPaper.model_validate(p) for p in items]
    if isinstance(data, Mapping) and isinstance(data.get("cases"), list):
        out = []
        for i, c in enumerate(data["cases"]):
            if not isinstance(c, Mapping) or not c.get("name") or not c.get("out"):
                raise ValueError(f"{where}: case {i} needs a name and an out")
            out.append(ManifestPaper(name=str(c["name"]), spec=str(c.get("spec") or ""),
                                     note=str(c.get("note") or ""),
                                     agent=str(c["out"])))  # fmt: skip
        return out
    raise ValueError(f'{where}: expected {{"papers": [...]}}')


def missing_stores(papers: Sequence[ManifestPaper], is_store: Callable[[str], bool]) -> list[str]:
    """ "<paper>: <role> <path>" for each listed store of an included paper that is missing."""
    out: list[str] = []
    for p in papers:
        if not p.include_in_report:
            continue
        roles = [("agent", p.agent), *([("baseline", p.baseline)] if p.baseline else []),
                 *(("repeat", r) for r in p.repeats)]  # fmt: skip
        out += [f"{p.name}: {role} {path}" for role, path in roles if not is_store(path)]
    return out
