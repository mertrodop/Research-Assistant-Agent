"""Notebooks as entrypoints: code view, parameters cell, Colab shim, papermill overrides,
precomputed-results guard, smoke wiring (fake runner) and the frozen slice."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from reproducer.domain.notebook import (
    changed_cells,
    code_view,
    colab_lines,
    fresh_files,
    load_notebook,
    metric_text,
    parameters,
    shim_notebook,
    view_cells,
)
from reproducer.domain.smoke_plan import BudgetArg, Override, plan_notebook_smoke


def nb_json(cells: list[tuple[str, str, list[str]]], outputs: dict[int, list[Any]] | None = None
            ) -> str:  # fmt: skip
    out = []
    for i, (kind, src, tags) in enumerate(cells):
        c: dict[str, Any] = {"cell_type": kind, "metadata": {"tags": tags} if tags else {},
                             "source": src.splitlines(keepends=True)}  # fmt: skip
        if kind == "code":
            c["outputs"] = (outputs or {}).get(i, [])
            c["execution_count"] = None
        out.append(c)
    nb = {"cells": out, "metadata": {"kernelspec": {"name": "python3", "language": "python",
                                                    "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 5}  # fmt: skip
    return json.dumps(nb, indent=1)


FIXTURE = nb_json([
    ("markdown", "# Evaluate", []),
    ("code", "from google.colab import drive\ndrive.mount('/content/drive')\n!pip install lime\n"
             "import json", []),
    ("code", "epochs = 3\nlr = 0.01\nname = 'base'", ["parameters"]),
    ("code", "%matplotlib inline\nacc = 0.5 + 0.1 * epochs\nprint(f'test accuracy: {acc:.4f}')\n"
             "json.dump({'accuracy': acc}, open('metrics.json', 'w'))", []),
])  # fmt: skip
NO_PARAMS = nb_json([("code", "batch_size = 64\nprint('accuracy: 0.9')", [])])


def test_code_view_is_python_with_cell_headers_and_tags() -> None:
    view = code_view(FIXTURE)
    assert view is not None
    cells = view_cells(view)
    assert [c.index for c in cells] == [1, 2, 3]  # notebook cell indices (markdown skipped)
    assert cells[1].tags == ("parameters",)
    assert "pass  # !pip install lime" in view and "pass  # %matplotlib inline" in view
    assert "pass  # from google.colab import drive" in view  # no import for the scanners
    from reproducer.domain.import_scan import third_party_imports

    pkgs = {
        q.pip_name for q in third_party_imports({"eval.ipynb": view}, {"eval.ipynb": view}).packages
    }
    assert "google" not in pkgs
    compile(view, "view", "exec")  # valid Python for the ast scanners
    assert parameters(view)[0] == 2
    assert [(p.name, p.default, p.type) for p in parameters(view)[1]] == [
        ("epochs", 3, "int"),
        ("lr", 0.01, "float"),
        ("name", "base", "str"),
    ]
    assert parameters(code_view(NO_PARAMS) or "") == (None, ())


def test_notebook_is_a_candidate_and_script_candidate_ids_are_unchanged() -> None:
    from reproducer.graph.nodes.subtasks import (
        candidate_entrypoints,
        candidate_json,
        notebook_candidate,
    )

    c = notebook_candidate("eval.ipynb", code_view(FIXTURE) or "")
    assert c.notebook and c.parameters_cell == 2 and c.arg_names == ("--epochs", "--lr", "--name")
    (script,) = candidate_entrypoints({"t.py": "if __name__ == '__main__':\n    pass\n"}).candidates
    assert "notebook" not in candidate_json(script)  # script evidence content as before
    assert candidate_json(c)["notebook"] is True


def test_colab_lines_are_shimmed_and_nothing_else_changes() -> None:
    nb = load_notebook(FIXTURE)
    assert nb is not None
    found = colab_lines(nb)
    assert [(c.cell, c.line, c.pattern) for c in found] == [
        (1, 0, "google.colab import"),
        (1, 1, "drive.mount"),
        (1, 2, "pip install"),
    ]
    copy, applied, skipped = shim_notebook(nb)
    assert changed_cells(nb, copy) == [1] and len(applied) == 3 and skipped == []
    src = "".join(copy["cells"][1]["source"])
    assert src.splitlines()[3] == "import json" and src.count("pass  # reproducer colab_shim") == 3
    assert copy["cells"][3] == nb["cells"][3]
    # a cell of the frozen eval slice is never changed
    copy2, applied2, skipped2 = shim_notebook(nb, frozen_cells={1})
    assert changed_cells(nb, copy2) == [] and applied2 == [] and len(skipped2) == 3


def test_papermill_overrides_only_for_declared_parameters() -> None:
    args = [
        BudgetArg(option_strings=("epochs",), dest="epochs", type="int", default=3),
        BudgetArg(option_strings=("lr",), dest="lr", type="float", default=0.01),
    ]
    plan, missing = plan_notebook_smoke("nb/eval.ipynb", args)
    assert plan.argv[:2] == ("papermill", "/work/.reproducer/eval.ipynb")
    assert plan.argv[2] == "/out/executed.ipynb" and "/work/nb" in plan.argv
    assert plan.argv[-3:] == ("-p", "epochs", "1") and plan.mode == "epoch_override"
    assert missing == ()
    fix = Override(dest="batch_size", option="--batch_size", value="32", previous="64")
    plan2, missing2 = plan_notebook_smoke("nb/eval.ipynb", args, [fix])
    assert missing2 == ("batch_size",) and "batch_size" not in plan2.argv  # never injected


def test_stale_shipped_json_is_never_read_as_a_metric(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "results" / "json").mkdir(parents=True)
    shipped_file = repo / "results" / "json" / "results.json"
    shipped_file.write_text('{"accuracy": 0.878}')
    old = time.time() - 3600
    os.utime(shipped_file, (old, old))
    shipped = {"results/json/results.json": hashlib.sha256(shipped_file.read_bytes()).hexdigest()}
    work = tmp_path / "work"
    shutil.copytree(repo, work)  # the per-run copy keeps the shipped file's mtime
    start = time.time() - 0.5  # coarse file timestamps
    assert fresh_files(work, start, shipped) == []  # older than the run
    os.utime(work / "results" / "json" / "results.json")  # touched, same bytes: still stale
    assert fresh_files(work, start, shipped) == []
    (work / "metrics.json").write_text('{"accuracy": 0.91}')  # written by the run
    (work / "results" / "json" / "results.json").write_text('{"accuracy": 0.90}')  # rewritten
    got = dict(fresh_files(work, start, shipped))
    assert got == {
        "metrics.json": '{"accuracy": 0.91}',
        "results/json/results.json": '{"accuracy": 0.90}',
    }
    assert "0.878" not in metric_text(None, list(got.items()))


class _FakeRunner:
    """probe ok, imports ok; the run writes an executed notebook into /out."""

    def __init__(self, outputs: dict[int, list[Any]] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.outputs = outputs or {}

    def __call__(self, image: str, cmd: list[str], *, workdir: Path, out_dir: Path,
                 log_path: Path, **kw: Any) -> Any:  # fmt: skip
        from reproducer.graph.nodes.smoke import PROBE_OK
        from reproducer.providers.docker_runner import RunResult

        self.calls.append(list(cmd))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        if cmd[0] == "papermill":
            copy = json.loads((workdir / ".reproducer" / Path(cmd[1]).name).read_text())
            for i, outs in self.outputs.items():
                copy["cells"][i]["outputs"] = outs
            (out_dir / "executed.ipynb").write_text(json.dumps(copy))
            log_path.write_text("Executing notebook\n")
        else:
            log_path.write_text(PROBE_OK + "\n")
        return RunResult(exit_code=0, timed_out=False, oom_killed=False, duration_s=1.0,
                         log_path=log_path, name="x")  # fmt: skip


def _inputs(tmp_path: Path, nb_text: str, **kw: Any) -> Any:
    from reproducer.graph.nodes.smoke import NotebookExec, SmokeInputs

    clone = tmp_path / "clone"
    clone.mkdir()
    (clone / "eval.ipynb").write_text(nb_text)
    view = code_view(nb_text) or ""
    args = tuple(BudgetArg(option_strings=(p.name,), dest=p.name, type=p.type, default=p.default)
                 for p in parameters(view)[1])  # fmt: skip
    return clone, SmokeInputs(image="img", clone_dir=clone, example="papermill eval.ipynb",
                              arguments=args, third_party=(), local_modules=(),
                              run_root=tmp_path / "smoke", gpu=False,
                              notebook=NotebookExec(path="eval.ipynb"), **kw)  # fmt: skip


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_smoke_runs_the_shimmed_copy_and_reads_metrics_from_outputs(tmp_path: Path) -> None:
    from reproducer.graph.nodes.smoke import run_smoke

    stream = [{"output_type": "stream", "name": "stdout", "text": ["test accuracy: 0.8000\n"]}]
    clone, inp = _inputs(tmp_path, FIXTURE)
    before = _sha(clone / "eval.ipynb")
    res = run_smoke(inp, runner=_FakeRunner({3: stream}))
    assert res.passed and res.plan.argv[0] == "papermill"
    assert ("-p", "epochs", "1") == tuple(res.plan.argv[-3:])
    nb = res.notebook
    assert nb is not None and nb["executed"] is True and nb["unknown_params"] == []
    assert [c["cell"] for c in nb["colab_applied"]] == [1, 1, 1]
    assert "test accuracy: 0.8000" in (res.run_dir / "notebook_metrics.txt").read_text()
    assert _sha(clone / "eval.ipynb") == before == nb["notebook_sha256"]


def test_no_parameters_cell_needed_override_becomes_unknown_and_notebook_is_unchanged(
    tmp_path: Path,
) -> None:
    from reproducer.graph.nodes.smoke import run_smoke

    fix = Override(dest="batch_size", option="--batch_size", value="32", previous="64")
    clone, inp = _inputs(tmp_path, NO_PARAMS, fix_overrides=(fix,))
    before = _sha(clone / "eval.ipynb")
    runner = _FakeRunner()
    res = run_smoke(inp, runner=runner)
    assert res.notebook is not None and res.notebook["unknown_params"] == ["batch_size"]
    run_cmd = runner.calls[-1]
    assert "-p" not in run_cmd and "batch_size" not in " ".join(run_cmd)
    executed_copy = json.loads(NO_PARAMS)["cells"][0]["source"]
    assert "".join(executed_copy) == "batch_size = 64\nprint('accuracy: 0.9')"  # not edited
    assert _sha(clone / "eval.ipynb") == before


def test_record_iteration_logs_the_colab_shim_and_opens_the_param_unknown(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from reproducer.domain.evidence import make_evidence
    from reproducer.graph.nodes.smoke import Iteration, record_iteration, run_smoke
    from reproducer.providers.store import RunStore
    from reproducer.rules.known_fixes import FixState, fold_fix_state

    fix = Override(dest="batch_size", option="--batch_size", value="32", previous="64")
    _, inp = _inputs(tmp_path, FIXTURE, fix_overrides=(fix,))
    res = run_smoke(inp, runner=_FakeRunner())
    store = RunStore(tmp_path / "store")
    entry = make_evidence(
        kind="entrypoints",
        source="repo:x",
        locator="subtask:B",
        content={"entrypoints": []},
        confidence="derived",
        authority="llm",
    )
    setup = SimpleNamespace(source="repo:x", entry_evidence=entry, repo_dir=tmp_path)
    it = Iteration(result=res, image="img", state=FixState(), input_digest="d" * 64,
                   classification=None, action=None, capped=False)  # fmt: skip
    record_iteration(store, tmp_path, setup, it)  # type: ignore[arg-type]
    ev = list(store.load_evidence().values())
    (shim,) = [e for e in ev if e.kind == "known_fix"]
    assert shim.content["action"]["kind"] == "colab_shim"
    assert {ln["cell"] for ln in shim.content["action"]["params"]["lines"]} == {1}
    assert fold_fix_state(ev) == fold_fix_state([])  # recorded only: fix state unchanged
    names = [e.name for e in store.load_events()]
    assert names == ["notebook_param_batch_size"]


def test_notebook_metric_cell_is_frozen_in_the_manifest(tmp_path: Path) -> None:
    from reproducer.domain.notebook import cell_of_line
    from reproducer.rules.frozen import build_manifest

    view = code_view(FIXTURE) or ""
    quote = "print(f'test accuracy: {acc:.4f}')"
    built = build_manifest(train_scripts=["eval.ipynb"], eval_scripts=[],
                           metric_outputs=[("eval.ipynb", quote)], repo_files={"eval.ipynb"},
                           read=lambda p: view if p == "eval.ipynb" else None,
                           sha=lambda p: "0" * 64)  # fmt: skip
    region = built.manifest.region("eval.ipynb")
    assert region is not None and quote in region.seed_lines
    cells = {cell_of_line(view, n) for a, b in region.ranges for n in range(a, b + 1)}
    assert 3 in cells  # the cell computing and printing the metric


def test_papermill_cell_markers_are_a_notebooks_progress() -> None:
    from reproducer.domain.notebook import cells_ended
    from reproducer.domain.smoke_plan import decide_signal

    log = (
        "Executing Cell 1-----\nEnding Cell 1------\nExecuting Cell 2-----\n"
        "Ending Cell 2------\nExecuting Cell 3-----\n[reproducer] killed after 180s timeout\n"
    )
    assert cells_ended(log) == 2 and cells_ended("Executing Cell 1-----\n") == 0
    # time-boxed with finished cells and no traceback: the smoke passes on progress
    assert (
        decide_signal(
            exit_code=137,
            timed_out=True,
            oom_killed=False,
            progress=cells_ended(log) > 0,
            traceback=None,
        )
        == "passed_progress"
    )


def test_fresh_files_skip_home_and_caches(tmp_path: Path) -> None:
    import time

    from reproducer.domain.notebook import fresh_files

    for rel in ("results.json", "home/.cache/matplotlib/fontlist.json", "x/.cache/a.json"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text('{"a": 1}')
    assert [r for r, _ in fresh_files(tmp_path, time.time() - 60, {})] == ["results.json"]
