"""Run artifacts from the repo's declared output dirs (Random Erasing: -c/--checkpoint,
default 'checkpoint'), with large files listed instead of copied."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from test_execute import FakeRunner, _job, _repo

from reproducer.domain.run_outputs import declared_output_dirs
from reproducer.graph.nodes import execute as ex
from reproducer.graph.nodes.execute import copy_artifacts, execute_job
from reproducer.providers.store import RunStore

# runs/random_erasing cifar.py#parsed arguments (the relevant ones, as stored)
RE_ARGS: list[dict[str, Any]] = [
    {"option_strings": ["-d", "--dataset"], "dest": "dataset", "default": "cifar10",
     "action": None},
    {"option_strings": ["-c", "--checkpoint"], "dest": "checkpoint", "default": "checkpoint",
     "action": None},
    {"option_strings": ["--resume"], "dest": "resume", "default": "", "action": None},
    {"option_strings": ["--arch", "-a"], "dest": "arch", "default": "resnet", "action": None},
    {"option_strings": ["-e", "--evaluate"], "dest": "evaluate", "default": None,
     "action": "store_true"},
]  # fmt: skip
CMD = ["python", "cifar.py", "--dataset", "cifar10", "--arch", "resnet", "--depth", "20"]


def test_random_erasing_declares_its_checkpoint_dir() -> None:
    assert declared_output_dirs(RE_ARGS, CMD) == ("checkpoint",)
    assert declared_output_dirs(RE_ARGS, [*CMD, "-c", "out/c10"]) == ("out/c10",)
    assert declared_output_dirs(RE_ARGS, [*CMD, "--checkpoint=ckpt/run1/"]) == ("ckpt/run1",)


@pytest.mark.parametrize(
    ("arg", "argv_tail"),
    [
        ({"option_strings": ["--save_dir"], "dest": "save_dir", "default": "/abs/out"}, []),
        ({"option_strings": ["--out"], "dest": "out", "default": "../elsewhere"}, []),
        ({"option_strings": ["--out"], "dest": "out", "default": "."}, []),
        ({"option_strings": ["--data_dir"], "dest": "data_dir", "default": "data"}, []),
        ({"option_strings": ["--resume_checkpoint"], "dest": "resume_checkpoint",
          "default": "ckpt"}, []),
        ({"option_strings": ["--log"], "dest": "log", "default": None,
          "action": "store_true"}, []),
        ({"option_strings": ["--depth"], "dest": "depth", "default": 20}, []),
        ({"option_strings": ["--output"], "dest": "output", "default": "out"}, ["--output", "/x"]),
    ],
)  # fmt: skip
def test_not_output_dirs(arg: dict[str, Any], argv_tail: list[str]) -> None:
    assert declared_output_dirs([arg], [*CMD, *argv_tail]) == ()


def test_large_files_are_listed_not_copied(tmp_path: Path) -> None:
    work = tmp_path / "work"
    (work / "checkpoint").mkdir(parents=True)
    (work / "checkpoint" / "log.txt").write_text("Learning Rate\tValid Acc.\t\n0.1\t42.99\t\n")
    (work / "checkpoint" / "model_best.pth.tar").write_bytes(b"x" * 64)
    skipped: list[dict[str, Any]] = []
    got = copy_artifacts(work, tmp_path / "art", ["checkpoint"], no_checkpoints=False,
                         max_bytes=50, not_copied=skipped)  # fmt: skip
    assert got == ["checkpoint/log.txt"]
    assert skipped == [{"path": "checkpoint/model_best.pth.tar", "bytes": 64}]
    assert not (tmp_path / "art" / "checkpoint" / "model_best.pth.tar").exists()
    got = copy_artifacts(work, tmp_path / "art2", ["checkpoint"], no_checkpoints=True)
    assert got == ["checkpoint/log.txt"]  # .pth.tar is a checkpoint pattern too


class CheckpointRunner(FakeRunner):
    """cifar.py's outputs: checkpoint/log.txt, a small checkpoint and a large best model."""

    def __call__(self, image, cmd, *, workdir, log_path, name, **kw):  # type: ignore[no-untyped-def]
        res = super().__call__(image, cmd, workdir=workdir, log_path=log_path, name=name, **kw)
        ck = Path(workdir) / "checkpoint"
        ck.mkdir()
        (ck / "log.txt").write_text("Learning Rate\tValid Acc.\t\n0.100000\t42.990000\t\n")
        (ck / "checkpoint.pth.tar").write_bytes(b"w" * 10)
        (ck / "model_best.pth.tar").write_bytes(b"w" * 100)
        return res


def test_execute_job_copies_the_declared_checkpoint_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RunStore(tmp_path / "out")
    job = _job(_repo(tmp_path), output_dirs=("checkpoint",))
    orig = ex.copy_artifacts

    def small_limit(*a: Any, **kw: Any) -> list[str]:
        return orig(*a, **{**kw, "max_bytes": 50})

    monkeypatch.setattr(ex, "copy_artifacts", small_limit)
    rep = execute_job(job, tmp_path / "out", store, runner=CheckpointRunner(),
                      progress_every_s=0)  # fmt: skip
    ev = store.load_evidence()[rep.evidence.evidence_id]
    run = rep.run_dir.name
    assert ev.content["artifacts"] == [  # the declared dir next to the prep dirs
        f"runs/{run}/artifacts/checkpoint/checkpoint.pth.tar",
        f"runs/{run}/artifacts/checkpoint/log.txt",
        f"runs/{run}/artifacts/checkpoints/c10.pt",
        f"runs/{run}/artifacts/logs/c10.csv",
    ]
    assert ev.content["artifacts_not_copied"] == [
        {"path": "checkpoint/model_best.pth.tar", "bytes": 100}
    ]


def test_without_large_files_the_key_is_absent(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "out")
    rep = execute_job(_job(_repo(tmp_path)), tmp_path / "out", store, runner=FakeRunner(),
                      progress_every_s=0)  # fmt: skip
    assert "artifacts_not_copied" not in store.load_evidence()[rep.evidence.evidence_id].content
