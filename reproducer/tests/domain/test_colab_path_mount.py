"""Known fix colab_path_mount: a dir a notebook writes to outside the workdir (Colab's
/content/drive/MyDrive/...) gets a fresh writable bind mount from the run workdir; no cell is
edited, and what the run writes there counts as run outputs for selectors."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from reproducer.domain.evidence import make_evidence
from reproducer.domain.notebook import write_mounts
from reproducer.domain.output_selector import run_outputs
from reproducer.providers.docker_runner import RunResult, run_args


def _nb(*cells: str) -> dict[str, Any]:
    return {"cells": [{"cell_type": "code", "metadata": {}, "outputs": [],
                       "execution_count": None, "source": c} for c in cells],
            "metadata": {}, "nbformat": 4, "nbformat_minor": 5}  # fmt: skip


WRITER = _nb(
    "import json, os\n",
    "os.makedirs('/content/drive/MyDrive', exist_ok=True)\n"
    "res = {'esnli': {'xsmall': {'accuracy': 0.9}}}\n"
    "with open('/content/drive/MyDrive/x.json', 'w') as f:\n"
    "    json.dump(res, f)\n",
)


def test_write_paths_outside_the_workdir_become_mounts() -> None:
    (m,) = write_mounts(WRITER)
    assert m.target == "/content" and m.host_rel == "_mounts/content"
    assert "/content/drive/MyDrive/x.json" in m.paths
    nb = _nb(
        "open('/data/out/r.csv', 'w').write('a')\n",  # written: its parent dir
        "pd.read_csv('/data/in/x.csv')\n",  # read only, not under /content: no mount
        "open('/etc/passwd', 'w')\n",  # a system dir: never mounted
        "# open('/content/x.json', 'w')\n",  # a comment
        "open('rel/out.json', 'w')\n",  # inside the workdir: nothing to do
    )
    assert [(x.target, x.paths) for x in write_mounts(nb)] == [("/data/out", ("/data/out/r.csv",))]
    shimmed = _nb("pass  # reproducer colab_shim: drive.mount('/content/drive')\n")
    assert write_mounts(shimmed) == ()  # a shimmed Colab line never runs


def test_rw_mount_must_come_from_the_workdir_and_never_hit_a_system_path(tmp_path: Path) -> None:
    work = tmp_path / "work"
    base = dict(name="x", workdir=str(work), out_dir=str(tmp_path / "out"), gpu=False,
                uid=1, gid=1)  # fmt: skip
    args = run_args("img", ["true"], rw_mounts=[(str(work / "_mounts/content"), "/content")],
                    **base)  # fmt: skip
    assert f"{work}/_mounts/content:/content:rw" in args
    with pytest.raises(ValueError, match="not inside the workdir"):
        run_args("img", ["true"], rw_mounts=[(str(tmp_path / "elsewhere"), "/content")], **base)
    for target in ("/usr/lib", "/work/x", "/out", "/tmp/a", "/"):
        with pytest.raises(ValueError):
            run_args("img", ["true"], rw_mounts=[(str(work / "_mounts/t"), target)], **base)


class _Runner:
    """probe + imports ok; the run 'writes' x.json where the container sees
    /content/drive/MyDrive/x.json, i.e. into the host dir of the /content rw mount."""

    def __init__(self) -> None:
        self.rw: list[Any] = []

    def __call__(self, image: str, cmd: list[str], *, workdir: Path, out_dir: Path,
                 log_path: Path, rw_mounts: Any = (), **kw: Any) -> RunResult:  # fmt: skip
        from reproducer.graph.nodes.smoke import PROBE_OK

        log_path.parent.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        if cmd[0] == "papermill":
            self.rw = list(rw_mounts)
            (host,) = [h for h, c in rw_mounts if c == "/content"]
            dest = Path(host) / "drive" / "MyDrive"
            dest.mkdir(parents=True)
            (dest / "x.json").write_text(json.dumps({"esnli": {"xsmall": {"accuracy": 0.9}}}))
            copy = json.loads((workdir / ".reproducer" / Path(cmd[1]).name).read_text())
            (out_dir / "executed.ipynb").write_text(json.dumps(copy))
            log_path.write_text("Ending Cell 1---\n")
        else:
            log_path.write_text(PROBE_OK + "\n")
        return RunResult(exit_code=0, timed_out=False, oom_killed=False, duration_s=1.0,
                         log_path=log_path, name="x")  # fmt: skip


def _inputs(tmp_path: Path, nb: dict[str, Any]) -> tuple[Path, Any]:
    from reproducer.graph.nodes.smoke import NotebookExec, SmokeInputs

    clone = tmp_path / "clone"
    clone.mkdir()
    (clone / "eval.ipynb").write_text(json.dumps(nb))
    return clone, SmokeInputs(image="img", clone_dir=clone, example="papermill eval.ipynb",
                              arguments=(), third_party=(), local_modules=(),
                              run_root=tmp_path / "smoke", gpu=False,
                              notebook=NotebookExec(path="eval.ipynb"))  # fmt: skip


def test_the_run_writes_through_the_mount_and_its_file_is_a_selector(tmp_path: Path) -> None:
    from reproducer.graph.nodes.smoke import Iteration, record_iteration, run_smoke
    from reproducer.providers.store import RunStore
    from reproducer.rules.known_fixes import FixState, fold_fix_state

    clone, inp = _inputs(tmp_path, WRITER)
    before = hashlib.sha256((clone / "eval.ipynb").read_bytes()).hexdigest()
    runner = _Runner()
    res = run_smoke(inp, runner=runner)
    assert [c for _, c in runner.rw] == ["/content"]
    assert "/_mounts/content" in runner.rw[0][0]  # a fresh dir of the run workdir
    nb = res.notebook
    assert nb is not None and nb["path_mounts"][0]["target"] == "/content"
    assert nb["metric_files"] == ["_mounts/content/drive/MyDrive/x.json"]
    text = (res.run_dir / "notebook_metrics.txt").read_text()
    sel = "file:_mounts/content/drive/MyDrive/x.json#esnli.xsmall.accuracy"
    assert run_outputs(text).selectors()[sel] == 0.9  # counts as a run output
    assert hashlib.sha256((clone / "eval.ipynb").read_bytes()).hexdigest() == before
    assert nb["colab_applied"] == []  # no cell edited
    # logged as known_fix colab_path_mount (a record only: fix state and cap unchanged)
    store = RunStore(tmp_path / "store")
    entry = make_evidence(kind="entrypoints", source="repo:x", locator="subtask:B",
                          content={"entrypoints": []}, confidence="derived",
                          authority="llm")  # fmt: skip
    setup = SimpleNamespace(source="repo:x", entry_evidence=entry, repo_dir=tmp_path)
    it = Iteration(result=res, image="img", state=FixState(), input_digest="d" * 64,
                   classification=None, action=None, capped=False)  # fmt: skip
    record_iteration(store, tmp_path, setup, it)  # type: ignore[arg-type]
    ev = list(store.load_evidence().values())
    (fix,) = [e for e in ev if e.kind == "known_fix"]
    assert fix.content["action"]["kind"] == "colab_path_mount"
    assert fix.content["action"]["params"]["mounts"][0]["target"] == "/content"
    assert fold_fix_state(ev) == fold_fix_state([])


def test_a_notebook_writing_only_inside_the_workdir_gets_no_mount(tmp_path: Path) -> None:
    from reproducer.graph.nodes.smoke import run_smoke

    seen: list[Any] = []

    class R(_Runner):
        def __call__(self, image: str, cmd: list[str], **kw: Any) -> RunResult:
            seen.append(kw.get("rw_mounts"))
            if cmd[0] == "papermill":
                kw["log_path"].parent.mkdir(parents=True, exist_ok=True)
                kw["out_dir"].mkdir(parents=True, exist_ok=True)
                kw["log_path"].write_text("")
                return RunResult(exit_code=0, timed_out=False, oom_killed=False,
                                 duration_s=1.0, log_path=kw["log_path"], name="x")  # fmt: skip
            return super().__call__(image, cmd, **kw)

    _, inp = _inputs(tmp_path, _nb("open('results.json', 'w').write('{}')\n"))
    res = run_smoke(inp, runner=R())
    assert seen[-1] is None and "path_mounts" not in (res.notebook or {})
