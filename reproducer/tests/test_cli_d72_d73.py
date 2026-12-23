"""CLI: `answer selector_conflict_<id> --note '<nb>:<line> ...'` (D72) and `relabel-cpu` (D73)."""

from __future__ import annotations

from pathlib import Path

from reproducer import cli
from reproducer.domain.evidence import make_evidence
from reproducer.domain.unknowns import UnknownOpened, unknown_id_for
from reproducer.providers.store import RunStore


def test_answer_selector_conflict_records_a_human_citation(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    assert cli.main(["answer", "--out", str(tmp_path), "selector_conflict_c1",
                     "--note", "nb.ipynb:3 x"]) == 1  # no open Unknown  # fmt: skip
    name = "selector_conflict_c1"
    store.append_event(UnknownOpened(unknown_id=unknown_id_for(name), name=name,
                                     claim_ids=("c1",), evidence_id="x"))  # fmt: skip
    note = "Colab_Explainability_Evaluation.ipynb:212 computes e-SNLI accuracy"
    assert cli.main(["answer", "--out", str(tmp_path), "selector_conflict_c1",
                     "--note", note]) == 0  # fmt: skip
    ev, chk = RunStore(tmp_path, create=False).load_evidence().values()
    assert chk.kind == "selector_conflict_lift" and not chk.content["valid"]  # no notebook
    assert ev.kind == "human_input" and ev.source == "human:cli"
    assert (ev.content["lift"], ev.content["claim_ids"][0], ev.content["path"],
            ev.content["line"]) == ("selector_conflict", "c1",
                                    "Colab_Explainability_Evaluation.ipynb", 212)  # fmt: skip
    assert cli.main(["answer", "--out", str(tmp_path), "selector_conflict_c1",
                     "--note", "no citation"]) == 1  # fmt: skip


def test_relabel_cpu_appends_a_correction(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run = make_evidence(kind="notebook_run", source="repo:r", locator="notebook_run:a",
                        content={"run_id": "a", "gpu_hours": 1.362},
                        confidence="observed", authority="execution")  # fmt: skip
    store.append_evidence(run)
    args = ["relabel-cpu", "--out", str(tmp_path), "a", "--reason", "no CUDA"]
    assert cli.main(args) == 0 and cli.main(args) == 0  # idempotent
    evs = list(RunStore(tmp_path, create=False).load_evidence().values())
    assert [e.kind for e in evs] == ["notebook_run", "device_correction"]
    assert evs[1].content["cpu_hours"] == 1.362 and evs[0] == run
    assert cli.main(["relabel-cpu", "--out", str(tmp_path), "nope", "--reason", "x"]) == 1
