"""Resume of an interrupted full run (graph/nodes/resume.py through execute.run_claims): fake
runners stand in for the container (no Docker, no training). Each scenario runs `reproduce`
twice: the first invocation is interrupted (Ctrl-C), the second resumes or restarts."""

from __future__ import annotations

import os
import signal
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

import reproducer.graph.nodes.execute as ex
from reproducer.domain.breaker import breaker_state
from reproducer.domain.contracts import ArgOption, ResultClaim
from reproducer.domain.evaluate import evaluate_claims
from reproducer.domain.evidence import make_evidence
from reproducer.domain.ledger import tolerance_evidence
from reproducer.domain.run_plan import parse_metric_line
from reproducer.graph.nodes.critic import CriticState
from reproducer.providers.docker_runner import RunResult
from reproducer.providers.store import RunStore
from reproducer.rules.frozen import Mismatch
from reproducer.rules.known_fixes import FixState

METRIC_LINE = "tqdm.write('test_acc: %.3f' % (test_acc))"
PATTERN = parse_metric_line(METRIC_LINE).pattern
SRC = "repo:x@0"

RE_TRAIN = """\
import argparse, os, shutil, torch
parser = argparse.ArgumentParser()
parser.add_argument('--epochs', default=3, type=int)
parser.add_argument('-c', '--checkpoint', default='checkpoint', type=str)
parser.add_argument('--resume', default='', type=str)
args = parser.parse_args()
def save_checkpoint(state, is_best, checkpoint='checkpoint', filename='checkpoint.pth.tar'):
    filepath = os.path.join(checkpoint, filename)
    torch.save(state, filepath)
    if is_best:
        shutil.copyfile(filepath, os.path.join(checkpoint, 'model_best.pth.tar'))
for epoch in range(args.epochs):
    save_checkpoint({'epoch': epoch + 1}, True, checkpoint=args.checkpoint)
"""
RE_SPEC = (
    ArgOption(option_strings=("--epochs",), dest="epochs", type="int", default=3,
              action="store"),
    ArgOption(option_strings=("-c", "--checkpoint"), dest="checkpoint", type="str",
              default="checkpoint", action="store"),
    ArgOption(option_strings=("--resume",), dest="resume", type="str", default="",
              action="store"),
)  # fmt: skip

MX_TRAIN = """\
import argparse, os, torch
parser = argparse.ArgumentParser()
parser.add_argument('--resume', '-r', action='store_true')
parser.add_argument('--name', default='0', type=str)
parser.add_argument('--seed', default=0, type=int)
parser.add_argument('--epochs', default=3, type=int)
args = parser.parse_args()
best_acc = 0
def checkpoint(acc, epoch):
    print('Saving..')
    torch.save({'epoch': epoch}, './checkpoint/ckpt.t7' + args.name + '_' + str(args.seed))
def test(epoch):
    global best_acc
    acc = 0.5
    if epoch == args.epochs - 1 or acc > best_acc:
        checkpoint(acc, epoch)
for epoch in range(args.epochs):
    test(epoch)
"""
MX_SPEC = (
    ArgOption(option_strings=("--resume", "-r"), dest="resume", default=False,
              action="store_true"),
    ArgOption(option_strings=("--name",), dest="name", type="str", default="0", action="store"),
    ArgOption(option_strings=("--seed",), dest="seed", type="int", default=0, action="store"),
    ArgOption(option_strings=("--epochs",), dest="epochs", type="int", default=3,
              action="store"),
)  # fmt: skip
NOFLAG_SPEC = (RE_SPEC[0], RE_SPEC[1])

CLAIM = ResultClaim(claim_id="c10", metric="test_error", value=30.0, unit="%",
                    dataset="CIFAR-10", split="test", setting=None, location="T1",
                    quote="30.0 ± 0.5")  # fmt: skip


@dataclass
class Harness:
    out: Path
    store: RunStore
    deps: dict[str, Any]

    def reproduce(self, runner: Any) -> list[ex.ClaimRun]:
        return ex.run_claims(self.out, self.store, {**self.deps, "runner": runner})

    def kinds(self, kind: str) -> list[Any]:
        return [e for e in self.store.load_evidence().values() if e.kind == kind]


def _harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, train: str,
             spec: tuple[ArgOption, ...], command: str) -> Harness:  # fmt: skip
    out = tmp_path / "out"
    store = RunStore(out)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "train.py").write_text(train)
    metric_ev = make_evidence(kind="repo_file", source=SRC, locator="train.py#metric_lines",
                              content={"result": [{"line": METRIC_LINE}]}, confidence="derived",
                              authority="repo")  # fmt: skip
    plan_ev = make_evidence(kind="run_plan", source=SRC, locator="run_plan:c10",
                            content={"claim_id": "c10"}, confidence="derived", authority="rule",
                            links=("m" * 64,))  # fmt: skip
    smoke_ev = make_evidence(kind="smoke_result", source=SRC, locator="smoke:1",
                             content={"passed": True, "attempts": 1, "capped": False,
                                      "sec_per_epoch": 600.0, "timing": {"method": "wall"},
                                      "duration_s": 600.0}, confidence="observed",
                             authority="execution")  # fmt: skip
    tol_ev = tolerance_evidence(CLAIM, claim_evidence_id="p" * 64, source="paper")
    for ev in (metric_ev, plan_ev, smoke_ev, tol_ev):
        store.append_evidence(ev)
    plan = types.SimpleNamespace(
        entrypoint="train.py", args=(), depends_on_unknowns=(),
        metric_source=types.SimpleNamespace(metric_line_evidence_id=metric_ev.evidence_id,
                                            pattern=PATTERN, which="last",
                                            conversion="accuracy_fraction_to_error_percent"),
        is_spec_faithful=lambda states: True,
    )  # fmt: skip
    planned = types.SimpleNamespace(claim=CLAIM, plan=plan, evidence=plan_ev, notes=(),
                                    deviations=(), assumptions=(), command=command)  # fmt: skip
    current = types.SimpleNamespace(target=types.SimpleNamespace(argparse_spec=spec),
                                    input_digest="I" * 64, plans=(planned,))  # fmt: skip

    @dataclass(frozen=True)
    class FakeSetup:
        example: str = ""
        source: str = SRC
        repo_dir: Path = repo
        fix_state0: FixState = FixState()
        critic_state0: CriticState = field(default_factory=CriticState)
        known_fixes0: int = 0
        cache: str = str(tmp_path / "cache")
        base_mounts: tuple[tuple[str, str], ...] = ()

    env_ev = make_evidence(kind="env_spec", source=SRC, locator="env_plan",
                           content={"plan": {}}, confidence="derived", authority="rule",
                           links=("e" * 64,))  # fmt: skip
    monkeypatch.setattr(ex, "load_current_plans", lambda store, repo_dir, partial=False: current)
    monkeypatch.setattr(ex, "prepare_smoke", lambda out, store, entrypoint: FakeSetup())
    monkeypatch.setattr(ex, "make_build", lambda setup, out, store, **kw: (
        lambda state: types.SimpleNamespace(image="img:tag", arguments=())))  # fmt: skip
    monkeypatch.setattr(ex, "_stored_smoke", lambda evidence, source, digest: smoke_ev)
    monkeypatch.setattr(ex, "env_plan_to_evidence", lambda *a, **kw: env_ev)
    plan_env = types.SimpleNamespace(
        plan=types.SimpleNamespace(deviations=()), gpu=None,
        spec_evidence=types.SimpleNamespace(source=SRC, evidence_id="s" * 64),
    )  # fmt: skip
    deps = {
        "plan_env": lambda out, cpu: plan_env,
        "image_exists": lambda image: True,
        "build_image": None,
        "unload": lambda: None,
        "make_critic": lambda setup: None,
        "env": {},
    }  # fmt: skip (default policy: estimates stay < 1 h)
    return Harness(out, store, deps)


class Interrupted:
    """The first segment: writes files into the working copy and a log, then Ctrl-C after
    `hours` of (fake) GPU time."""

    def __init__(self, files: dict[str, str], log: str, hours: float = 0.5,
                 exc: BaseException | None = None) -> None:  # fmt: skip
        self.files, self.log, self.hours = files, log, hours
        self.exc = exc or KeyboardInterrupt()
        self.workdir: Path | None = None

    def __call__(self, image, cmd, *, workdir, log_path, name, **kw):  # type: ignore[no-untyped-def]
        self.workdir = Path(workdir)
        for rel, text in self.files.items():
            p = self.workdir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        Path(log_path).write_text(self.log)
        _clock.advance(self.hours * 3600)
        raise self.exc


class Finishing:
    """A segment that finishes: records its command and working copy, prints the metric."""

    def __init__(self, log: str = "Epoch: 2\ntest_acc: 0.700\n", seconds: float = 36.0) -> None:
        self.log, self.seconds = log, seconds
        self.cmd: list[str] = []
        self.workdir: Path | None = None
        self.seen: list[str] = []
        self.name = ""

    def __call__(self, image, cmd, *, workdir, log_path, name, **kw):  # type: ignore[no-untyped-def]
        self.cmd, self.workdir, self.name = list(cmd), Path(workdir), name
        self.seen = sorted(str(p.relative_to(workdir)) for p in Path(workdir).rglob("*")
                           if p.is_file())  # fmt: skip
        Path(log_path).write_text(self.log)
        return RunResult(exit_code=0, timed_out=False, oom_killed=False,
                         duration_s=self.seconds, log_path=Path(log_path), name=name)  # fmt: skip


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def advance(self, s: float) -> None:
        self.t += s

    def monotonic(self) -> float:
        return self.t


_clock = _Clock()


@pytest.fixture(autouse=True)
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    global _clock
    _clock = _Clock()
    monkeypatch.setattr(ex, "time", types.SimpleNamespace(monotonic=_clock.monotonic))


RE_LOG1 = "Epoch: [1 | 3]\ntest_acc: 0.500\nEpoch: [2 | 3]\ntest_acc: 0.600\nEpoch: [3 | 3]\n"
MX_LOG1 = "Epoch: 0\ntest_acc: 0.500\nSaving..\nEpoch: 1\ntest_acc: 0.450\nEpoch: 2\n"


def _interrupt_first(h: Harness, runner: Interrupted) -> Path:
    with pytest.raises(KeyboardInterrupt):
        h.reproduce(runner)
    assert runner.workdir is not None and runner.workdir.is_dir()  # kept
    return runner.workdir


# --- scenarios -------------------------------------------------------------------------------


def test_random_erasing_shape_resumes_in_same_workdir_with_resume_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _harness(tmp_path, monkeypatch, RE_TRAIN, RE_SPEC, "python train.py --epochs 3")
    first = Interrupted({"checkpoint/checkpoint.pth.tar": "w2",
                         "checkpoint/model_best.pth.tar": "w1"}, RE_LOG1)  # fmt: skip
    work = _interrupt_first(h, first)
    support = h.kinds("resume_support")
    assert len(support) == 1 and support[0].content["checkpoint_kind"] == "last"
    assert support[0].links[0] == h.kinds("run_plan")[0].evidence_id  # linked to the RunPlan
    [intr] = h.kinds("run_interrupted")
    assert (intr.content["signal"], intr.content["last_epoch_seen"]) == ("SIGINT", 3)
    assert intr.content["workdir_kept"] is True

    second = Finishing()
    [run] = h.reproduce(second)
    assert run.status == "ran" and run.report is not None and run.report.completed
    assert second.workdir == work  # SAME working copy, not a fresh one
    assert "checkpoint/checkpoint.pth.tar" in second.seen
    assert second.cmd[-2:] == ["--resume", "checkpoint/checkpoint.pth.tar"]
    assert second.name.endswith("-r1")
    [res] = h.kinds("run_resumed")
    c = res.content
    assert (c["from_checkpoint"], c["checkpoint_kind"], c["epoch"]) == (
        "checkpoint/checkpoint.pth.tar", "last", 2)  # fmt: skip
    assert c["override"] == {"flag": "--resume", "value": "checkpoint/checkpoint.pth.tar",
                             "source": "repo", "reason": "resume"}  # fmt: skip
    [aborted] = [e for e in h.kinds("run_result") if e.content.get("status") == "aborted"]
    final = run.report.evidence
    assert final.content["run_id"] == aborted.content["run_id"]
    assert final.content["resumed_from"] == aborted.evidence_id
    assert final.content["run_total"] == {"duration": 1836.0, "gpu_hours": 0.51, "segments": 2}
    assert ex.spent_gpu_hours(h.store.load_evidence().values()) == pytest.approx(0.51)
    assert not work.exists()  # finished: working copy deleted after the artifacts were copied
    # the pre-flight of the resumed segment covered the remaining epochs only (3 - 2 = 1)
    pf = [e for e in h.kinds("preflight") if "resume" in e.content]
    assert pf and pf[-1].content["resume"]["remaining_epochs"] == 1
    assert pf[-1].content["estimate_h"] == pytest.approx(600 / 3600, abs=1e-3)


def test_mixup_shape_store_true_best_checkpoint_and_ledger_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _harness(tmp_path, monkeypatch, MX_TRAIN, MX_SPEC, "python train.py --seed 7")
    _interrupt_first(h, Interrupted({"checkpoint/ckpt.t70_7": "w"}, MX_LOG1))
    second = Finishing()
    [run] = h.reproduce(second)
    assert second.cmd == ["python", "train.py", "--seed", "7", "--resume"]  # -r's long form
    [res] = h.kinds("run_resumed")
    assert (res.content["checkpoint_kind"], res.content["epoch"]) == ("best", 0)
    assert res.content["override"]["value"] is None  # store_true
    e = evaluate_claims([CLAIM], h.store.load_evidence(), {})["c10"]
    assert (e.status, e.fidelity) == ("verified", "inferred")
    texts = [f"[{r.kind}] {r.text}" for r in e.inferred_reasons]
    assert "[protocol] resumed from checkpoint (epoch 0, kind best)" in texts
    assert "[protocol] resumed from best epoch, not last" in texts


def test_no_resume_flag_restarts_fresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    h = _harness(tmp_path, monkeypatch, RE_TRAIN, NOFLAG_SPEC, "python train.py --epochs 3")
    work = _interrupt_first(h, Interrupted({"checkpoint/checkpoint.pth.tar": "w"}, RE_LOG1))
    second = Finishing()
    h.reproduce(second)
    assert second.workdir != work and "--resume" not in second.cmd
    [rst] = h.kinds("run_restarted")
    assert rst.content["reason"] == "no_resume_flag"
    assert rst.content["run_id"] == work.parent.name
    assert not h.kinds("run_resumed")


def test_flag_but_no_checkpoint_file_restarts_fresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _harness(tmp_path, monkeypatch, RE_TRAIN, RE_SPEC, "python train.py --epochs 3")
    work = _interrupt_first(h, Interrupted({"logs/x.txt": "no checkpoint yet"}, "Epoch: [1 | 3]\n"))
    second = Finishing()
    h.reproduce(second)
    assert second.workdir != work and "--resume" not in second.cmd
    [rst] = h.kinds("run_restarted")
    assert rst.content["reason"] == "no_checkpoint_found"
    # a fresh run is a new attempt
    b = breaker_state(["c10"], h.store.load_evidence(), gpu_h_cap=10, token_budget=1,
                      tokens_used=0)  # fmt: skip
    assert b.per_claim["c10"].trials == 2


def test_integrity_failure_on_kept_workdir_is_never_resumed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _harness(tmp_path, monkeypatch, RE_TRAIN, RE_SPEC, "python train.py --epochs 3")
    _interrupt_first(h, Interrupted({"checkpoint/checkpoint.pth.tar": "w"}, RE_LOG1))
    bad = (Mismatch(path="train.py", kind="file", expected="a", actual="b",
                    reason="frozen_file_changed"),)  # fmt: skip
    monkeypatch.setattr(ex, "workdir_mismatches", lambda *a, **kw: bad)
    manifest = types.SimpleNamespace(frozen_paths=lambda: ())
    monkeypatch.setattr(ex, "stored_manifest", lambda evidence, source: (
        types.SimpleNamespace(evidence_id="f" * 64), manifest))  # fmt: skip
    monkeypatch.setattr(ex, "shared_touched", lambda manifest, patches: ())
    second = Finishing()
    with pytest.raises(ex.EvalIntegrityError):  # the existing fail path
        h.reproduce(second)
    assert second.cmd == []  # the container never started
    assert h.kinds("eval_integrity_fail") and not h.kinds("run_resumed")
    assert [e.content["stage"] for e in h.kinds("setup_failed")] == ["integrity_check"]
    # next invocation: that run is never resumed again -> fresh run, run_restarted
    monkeypatch.setattr(ex, "workdir_mismatches", lambda *a, **kw: ())
    third = Finishing()
    h.reproduce(third)
    assert "--resume" not in third.cmd
    assert [e.content["reason"] for e in h.kinds("run_restarted")] == ["eval_integrity_fail"]


def test_resumed_segment_is_not_an_attempt_and_caps_use_the_sum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _harness(tmp_path, monkeypatch, RE_TRAIN, RE_SPEC, "python train.py --epochs 3")
    _interrupt_first(h, Interrupted({"checkpoint/checkpoint.pth.tar": "w"}, RE_LOG1, hours=0.9))
    # per-run cap 1 h: 0.9 h spent + 1 remaining epoch (600 s = 0.167 h) > 1 h -> skip_cap
    h.deps["env"] = {**h.deps["env"], "REPRODUCER_RUN_GPU_HOURS": "1"}
    [run] = h.reproduce(Finishing())
    assert run.status == "skipped" and run.preflight is not None
    assert "0.90 h spent + estimate 0.17 h > per-run cap 1 h" in run.preflight.reason
    # with room: runs as the same attempt
    h.deps["env"] = {**h.deps["env"], "REPRODUCER_RUN_GPU_HOURS": "4"}
    [run] = h.reproduce(Finishing())
    assert run.status == "ran"
    b = breaker_state(["c10"], h.store.load_evidence(), gpu_h_cap=10, token_budget=1,
                      tokens_used=0, max_per_claim=1)  # fmt: skip
    assert b.per_claim["c10"].trials == 1  # the resume did not use a new trial
    assert b.gpu_h_spent == pytest.approx(0.91)  # both segments count toward the paper cap
    pf = [e for e in h.kinds("preflight") if "resume" in e.content][-1]
    assert pf.content["caps"]["spent_h"] == pytest.approx(0.9)


def test_sigterm_during_run_records_interrupt_and_keeps_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _harness(tmp_path, monkeypatch, RE_TRAIN, RE_SPEC, "python train.py --epochs 3")

    class Killed(Interrupted):
        def __call__(self, image, cmd, *, workdir, log_path, name, **kw):  # type: ignore[no-untyped-def]
            self.workdir = Path(workdir)
            Path(log_path).write_text("Epoch: [1 | 3]\ntest_acc: 0.5\nEpoch: [2 | 3]\n")
            os.kill(os.getpid(), signal.SIGTERM)  # the user stops the CLI
            raise AssertionError("SIGTERM did not interrupt the run")

    prev = signal.getsignal(signal.SIGTERM)
    runner = Killed({}, "")
    with pytest.raises(KeyboardInterrupt):
        h.reproduce(runner)
    assert signal.getsignal(signal.SIGTERM) == prev  # handler restored
    assert runner.workdir is not None and runner.workdir.is_dir()
    [intr] = h.kinds("run_interrupted")
    assert (intr.content["signal"], intr.content["last_epoch_seen"]) == ("SIGTERM", 2)
    [ab] = h.kinds("run_result")
    assert ab.content["status"] == "aborted" and "Terminated" in ab.content["abort_reason"]


def test_killed_cli_without_run_result_is_recorded_then_resumed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI died with the run (reboot, SIGKILL): no run_result was written. The next
    invocation records the segment as aborted (its GPU time counts) and resumes it."""
    h = _harness(tmp_path, monkeypatch, RE_TRAIN, RE_SPEC, "python train.py --epochs 3")
    first = Interrupted({"checkpoint/checkpoint.pth.tar": "w"}, RE_LOG1)
    _interrupt_first(h, first)
    # simulate the hard kill: drop what the finally block wrote
    lines = (h.out / "evidence.jsonl").read_text().splitlines()
    keep = [ln for ln in lines if '"run_result"' not in ln and '"run_interrupted"' not in ln]
    (h.out / "evidence.jsonl").write_text("\n".join(keep) + "\n")
    h.store = RunStore(h.out)
    second = Finishing()
    [run] = h.reproduce(second)
    assert second.cmd[-2:] == ["--resume", "checkpoint/checkpoint.pth.tar"]
    killed = [e for e in h.kinds("run_result") if e.content.get("status") == "aborted"]
    assert len(killed) == 1 and "killed" in killed[0].content["abort_reason"]
    assert run.report is not None
    assert run.report.evidence.content["resumed_from"] == killed[0].evidence_id
