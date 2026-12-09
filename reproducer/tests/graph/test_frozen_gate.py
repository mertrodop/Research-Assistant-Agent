"""Frozen eval code end to end: the manifest after subtask C, the critic's patch gate (frozen /
region / shared + approval), prepare_workdir, the pre-run integrity check and the ledger."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from reproducer.domain.approval import (
    ApprovalPolicy,
    approval_decision_evidence,
    request_warnings,
)
from reproducer.domain.contracts import ExperimentResult, ResultClaim
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.ledger import Tolerance, ToleranceConfig, compute_ledger, make_run_evidence
from reproducer.domain.patching import apply_unified_diff, unified_diff
from reproducer.domain.traceback_parse import Frame, ParsedTraceback
from reproducer.domain.unknowns import UnknownOpened
from reproducer.graph.nodes.critic import (
    CODE_REJECTED,
    fold_critic_state,
    make_critic_fn,
)
from reproducer.graph.nodes.execute import EvalIntegrityError, MetricSpec, RunJob, execute_job
from reproducer.graph.nodes.frozen import approved_eval_diffs, ensure_manifest, stored_manifest
from reproducer.graph.nodes.smoke import PROBE_OK, SmokeInputs, smoke_loop
from reproducer.providers.docker_runner import PatchError, RunResult, prepare_workdir
from reproducer.providers.llm import Budget, FakeLLM, MeteredLLM
from reproducer.providers.store import RunStore
from reproducer.rules.classify import ClassifyContext
from reproducer.rules.frozen import check_patch_paths

SRC = "repo:org/split@0"
METRIC_LINE = 'print("test_acc: %.2f" % (acc))'
SPLIT = {
    "eval.py": "import argparse\n\nfrom data import load_split\nfrom metrics import accuracy\n\n"
    'parser = argparse.ArgumentParser()\nparser.add_argument("--split", default="test")\n'
    f"args = parser.parse_args()\nxs, ys = load_split(args.split)\nacc = accuracy(xs, ys)\n"
    f"{METRIC_LINE}\n",
    "metrics.py": "def accuracy(xs, ys):\n    hits = sum(1 for a, b in zip(xs, ys) if a == b)\n"
    "    return 100.0 * hits / len(ys.items)\n",
    "data.py": "def load_split(name):\n    xs = [1, 2, 3]\n    ys = [1, 2, 0]\n"
    "    return xs, ys.copy_()\n",
    "model.py": "def fit(xs, ys):\n    w = sum(xs)\n    return w.item\n",
    "train.py": "from data import load_split\nfrom model import fit\n\n"
    'xs, ys = load_split("train")\nprint(fit(xs, ys))\n',
}
TOY = Path(__file__).resolve().parents[2] / "evals" / "toy_critic" / "toyrepo"
TOY_METRIC = 'print("test_acc: %.3f" % (test_acc), flush=True)  # noqa: UP031 (printf metric line)'
OFF = ApprovalPolicy(mode="off", unattended=False)  # attended explicitly: a human answers


# --- fixtures --------------------------------------------------------------------------------


def _ev(kind: str, locator: str, content: dict[str, Any], **kw: Any) -> Evidence:
    base: dict[str, Any] = {"confidence": "observed", "authority": "repo"}
    base.update(kw)
    return make_evidence(kind=kind, source=SRC, locator=locator, content=content,  # type: ignore[arg-type]
                         **base)  # fmt: skip


def _workflow(train: list[str], evals: list[str], outputs: list[tuple[str, str]]) -> Evidence:
    """subtask C's stored output (the SubtaskResult C fixture)."""
    return _ev("workflow", "subtask:C", {
        "train_scripts": train, "eval_scripts": evals, "configs": [], "datasets": [],
        "checkpoints": [], "unknowns": [],
        "metric_outputs": [{"path": p, "metric": "test_acc",
                            "citation": {"evidence_id": "m" * 64, "quote": q}}
                           for p, q in outputs],
    }, confidence="derived", authority="llm", links=("m" * 64,))  # fmt: skip


def _setup(
    tmp_path: Path,
    files: dict[str, str] | Path,
    train: list[str],
    evals: list[str],
    outputs: list[tuple[str, str]],
) -> tuple[Path, RunStore]:
    out = tmp_path / "out"
    repo = out / "repo"
    if isinstance(files, Path):
        shutil.copytree(files, repo, ignore=shutil.ignore_patterns("__pycache__"))
    else:
        for p, text in files.items():
            (repo / p).parent.mkdir(parents=True, exist_ok=True)
            (repo / p).write_text(text)
    store = RunStore(out)
    store.append_evidence(
        _ev("repo_file", "inventory", {"files": sorted(files) if isinstance(files, dict) else []})
    )
    store.append_evidence(_ev("paper_claim", "Table 1", {"claim_id": "c1"}, authority="paper"))
    store.append_evidence(_workflow(train, evals, outputs))
    return out, store


def _split(tmp_path: Path) -> tuple[Path, RunStore]:
    return _setup(tmp_path, SPLIT, ["train.py"], ["eval.py"], [("eval.py", METRIC_LINE)])


def _repo_files(out: Path) -> frozenset[str]:
    root = out / "repo"
    return frozenset(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def _tb(
    file: str, line: int, src: str, exc: str = "AttributeError", msg: str = "boom"
) -> ParsedTraceback:
    frame = Frame(file=file, line=line, func="<module>")
    raw = (f'Traceback (most recent call last):\n  File "{file}", line {line}, in <module>\n'
           f"    {src.strip()}\n{exc}: {msg}")  # fmt: skip
    return ParsedTraceback(exc_type=exc, message=msg, frames=(frame,), repo_frame=frame, raw=raw)


def _fix(file: str, line: int, original: str, replacement: str) -> str:
    return json.dumps({"file": file, "rationale": "fix the crash", "edits": [
        {"start_line": line, "end_line": line, "original": original, "replacement": replacement}
    ]})  # fmt: skip


def _critic(out: Path, store: RunStore, script: list[str], policy: ApprovalPolicy = OFF,
            metric: dict[str, list[str]] | None = None) -> tuple[Any, FakeLLM]:  # fmt: skip
    llm = FakeLLM(script)
    fn = make_critic_fn(lambda: MeteredLLM(llm, Budget(), "critic"), store,
                        clone_dir=out / "repo", repo_files=_repo_files(out),
                        metric_texts=metric or {"eval.py": [METRIC_LINE]}, approval=policy,
                        source=SRC, trigger_ids=("e" * 64,), mode="single")  # fmt: skip
    return fn, llm


def _kinds(store: RunStore, kind: str) -> list[Evidence]:
    return [e for e in store.load_evidence().values() if e.kind == kind]


METRICS_FIX = (_tb("metrics.py", 3, "    return 100.0 * hits / len(ys.items)"),
               _fix("metrics.py", 3, "    return 100.0 * hits / len(ys.items)",
                    "    return 100.0 * hits / len(ys)"))  # fmt: skip
DATA_FIX = (
    _tb("data.py", 4, "    return xs, ys.copy_()"),
    _fix("data.py", 4, "    return xs, ys.copy_()", "    return xs, ys.copy()"),
)
MODEL_FIX = (
    _tb("model.py", 3, "    return w.item"),
    _fix("model.py", 3, "    return w.item", "    return w"),
)


# --- manifest --------------------------------------------------------------------------------


def test_manifest_built_from_subtask_c(tmp_path: Path) -> None:
    out, store = _split(tmp_path)
    found = ensure_manifest(out, store)
    assert found is not None
    ev, m = found
    assert ev.kind == "frozen_manifest" and ev.links == (_kinds(store, "workflow")[0].evidence_id,)
    roles = {f.path: (f.role, f.sha256) for f in m.frozen}
    sha = {p: hashlib.sha256((out / "repo" / p).read_bytes()).hexdigest() for p in SPLIT}
    assert roles == {"eval.py": ("eval_script", sha["eval.py"]),
                     "metrics.py": ("metric_module", sha["metrics.py"])}  # fmt: skip
    assert [(f.path, f.sha256) for f in m.shared] == [("data.py", sha["data.py"])]
    # built once: a later call (even after the clone changed) returns the stored manifest
    (out / "repo" / "metrics.py").write_text("tampered\n")
    again = ensure_manifest(out, store)
    assert again is not None and again[0].evidence_id == ev.evidence_id
    assert len(_kinds(store, "frozen_manifest")) == 1


def test_unlocated_region_freezes_whole_file_no_unknown_before_claims(tmp_path: Path) -> None:
    """After subtask C no claim is mapped yet: the file is frozen whole, and the Unknown waits
    for the claim manifest, which scopes it to the claims reading a metric from the file."""
    out, store = _setup(tmp_path, {"t.py": "print('acc: 1')\n"}, ["t.py"], [],
                        [("t.py", "print('not in the file')")])  # fmt: skip
    found = ensure_manifest(out, store)
    assert found is not None and found[1].unlocated() == ("t.py",)
    assert "metric line not found" in found[0].content["unlocated"]["t.py"]
    assert not [e for e in store.load_events() if isinstance(e, UnknownOpened)]


# --- critic gate -----------------------------------------------------------------------------


def _frozen(store: RunStore) -> frozenset[str]:
    found = stored_manifest(store.load_evidence(), SRC)
    assert found is not None
    return found[1].frozen_paths()


def test_patch_to_frozen_file_rejected(tmp_path: Path) -> None:
    """Unattended (no approver): a frozen-file patch is rejected in code, counted, and fed
    back to the critic; no path can apply it."""
    out, store = _split(tmp_path)
    ensure_manifest(out, store)
    tb, fix = METRICS_FIX
    fn, llm = _critic(out, store, [fix, fix], ApprovalPolicy(mode="off", unattended=True))
    res = fn(tb, "python eval.py", (), None, ())
    assert res.status == "rejected" and res.patch is None
    (rej,) = _kinds(store, "patch_rejected")
    assert rej.content["reason"] == "frozen_eval_file" and rej.content["file"] == "metrics.py"
    assert "touches evaluation code" in rej.content["detail"]
    assert not _kinds(store, "approval_request") and not _kinds(store, "patch_approved")
    state = fold_critic_state(store.load_evidence().values())
    assert state.stack == () and state.attempts == 1  # a failed attempt, nothing applied
    # the next critic call sees the code rejection (and still cannot get it applied)
    again = fn(tb, "python eval.py", (), res.signature, ())
    assert again.status == "rejected"
    assert CODE_REJECTED in llm.prompts[-1][1]
    # nor can the patch be applied by any other path: no patch_approved record for it
    with pytest.raises(PatchError, match="without a patch_approved record"):
        prepare_workdir(out / "repo", [rej.content["diff"]], tmp_path / "w",
                        frozen=_frozen(store))  # fmt: skip
    assert not (tmp_path / "w").exists()


def _approve(store: RunStore, note: str = "ok") -> Evidence:
    (req,) = [r for r in _kinds(store, "approval_request")
              if not any(d.links[:1] == (r.evidence_id,)
                         for d in _kinds(store, "approval_decision"))]  # fmt: skip
    dec = approval_decision_evidence(req, "approved", note)
    store.append_evidence(dec)
    return req


def test_frozen_file_patch_approved_is_applied_and_capped(tmp_path: Path) -> None:
    out, store = _split(tmp_path)
    ensure_manifest(out, store)
    tb, fix = METRICS_FIX
    fn, _ = _critic(out, store, [fix])  # approvals off: eval code still needs a human
    res = fn(tb, "python eval.py", (), None, ())
    assert res.status == "awaiting_approval" and res.patch is None
    (req,) = _kinds(store, "approval_request")
    code = req.content["detail"]["eval_code"]
    assert code["files"] == ["metrics.py"] and code["reason"] == "frozen_eval_file"
    assert code["label"].startswith("touches evaluation code") and code["region"] is None
    assert code["traceback"]["raw"] == tb.raw and "len(ys)" in req.content["detail"]["diff"]
    assert any("touches evaluation code" in w for w in request_warnings(req.content))
    _approve(store)
    ok = fn(tb, "python eval.py", (), None, ())
    assert ok.status == "patched" and ok.patch is not None
    (appr,) = _kinds(store, "patch_approved")
    assert appr.content["eval_code"]["files"] == ["metrics.py"]
    assert appr.content["diff"] == ok.patch.diff and appr.content["claim_ids"] == ["c1"]

    approved = approved_eval_diffs(store.load_evidence(), SRC)
    assert approved == {ok.patch.diff: ("metrics.py",)}
    work = prepare_workdir(out / "repo", [ok.patch.diff], tmp_path / "w", frozen=_frozen(store),
                           approved=approved)  # fmt: skip
    assert "len(ys)\n" in (work / "metrics.py").read_text()
    rep = execute_job(_job(out, store, patches=(ok.patch.diff,),
                           approved_eval_diffs=(ok.patch.diff,),
                           eval_code_patched=("metrics.py",)),
                      out, store, runner=CountingRunner(), progress_every_s=0)  # fmt: skip
    assert rep.completed and rep.evidence.content["eval_code_patched"] == ["metrics.py"]
    assert not _kinds(store, "eval_integrity_fail")
    entry = _ledger(store)
    assert entry.status == "verified" and entry.fidelity == "inferred"


def test_frozen_file_patch_denied_is_rejected_with_its_reason(tmp_path: Path) -> None:
    out, store = _split(tmp_path)
    ensure_manifest(out, store)
    tb, fix = METRICS_FIX
    fn, _ = _critic(out, store, [fix])
    fn(tb, "python eval.py", (), None, ())
    (req,) = _kinds(store, "approval_request")
    store.append_evidence(approval_decision_evidence(req, "rejected", "metric code stays"))
    res = fn(tb, "python eval.py", (), None, ())
    assert res.status == "rejected" and res.patch is None
    (rej,) = _kinds(store, "patch_rejected")
    assert (rej.content["reason"], rej.content["origin"]) == ("frozen_eval_file", "approval")
    assert not _kinds(store, "patch_approved")
    assert fold_critic_state(store.load_evidence().values()).attempts == 1


def test_untouched_files_pass(tmp_path: Path) -> None:
    out, store = _split(tmp_path)
    ensure_manifest(out, store)
    tb, fix = MODEL_FIX
    fn, _ = _critic(out, store, [fix])
    res = fn(tb, "python train.py", (), None, ())
    assert res.status == "patched" and res.patch is not None and not res.patch.shared
    assert not _kinds(store, "patch_rejected") and not _kinds(store, "approval_request")
    frozen = stored_manifest(store.load_evidence(), SRC)[1].frozen_paths()  # type: ignore[index]
    work = prepare_workdir(out / "repo", [res.patch.diff], tmp_path / "w", frozen=frozen)
    assert (work / "model.py").read_text().endswith("    return w\n")


def test_shared_file_patch_without_approver_rejected(tmp_path: Path) -> None:
    out, store = _split(tmp_path)
    ensure_manifest(out, store)
    tb, fix = DATA_FIX
    fn, _ = _critic(out, store, [fix], ApprovalPolicy(mode="off", unattended=True))
    res = fn(tb, "python eval.py", (), None, ())
    assert res.status == "rejected" and res.patch is None
    (rej,) = _kinds(store, "patch_rejected")
    assert rej.content["reason"] == "shared_file_unsourced"
    assert "no approver available" in rej.content["detail"]
    assert not _kinds(store, "approval_request")
    assert fold_critic_state(store.load_evidence().values()).stack == ()


def test_shared_file_patch_goes_to_approval_then_approved(tmp_path: Path) -> None:
    out, store = _split(tmp_path)
    ensure_manifest(out, store)
    tb, fix = DATA_FIX
    fn, _ = _critic(out, store, [fix])  # approvals off: a shared file still needs a human
    res = fn(tb, "python eval.py", (), None, ())
    assert res.status == "awaiting_approval" and res.patch is None
    (req,) = _kinds(store, "approval_request")
    shared = req.content["detail"]["shared_files"]
    assert shared["files"] == ["data.py"] and shared["role"] == "used by train and eval"
    assert shared["traceback"]["raw"] == tb.raw and "ys.copy()" in req.content["detail"]["diff"]

    dec = approval_decision_evidence(req, "approved", "copy() is the intended call")
    store.append_evidence(dec)
    ok = fn(tb, "python eval.py", (), None, ())  # stored request: no LLM call
    assert ok.status == "patched" and ok.patch is not None
    assert ok.patch.shared["files"] == ["data.py"]
    (appr,) = _kinds(store, "patch_approved")
    assert appr.content["claim_ids"] == ["c1"] and appr.content["approver"] == dec.source
    assert appr.links == (req.evidence_id, dec.evidence_id)


def test_shared_file_patch_denied_is_rejected_and_counted(tmp_path: Path) -> None:
    out, store = _split(tmp_path)
    ensure_manifest(out, store)
    tb, fix = DATA_FIX
    fn, _ = _critic(out, store, [fix])
    fn(tb, "python eval.py", (), None, ())
    (req,) = _kinds(store, "approval_request")
    store.append_evidence(approval_decision_evidence(req, "rejected", "do not touch data.py"))
    res = fn(tb, "python eval.py", (), None, ())
    assert res.status == "rejected" and res.patch is None
    (rej,) = _kinds(store, "patch_rejected")
    assert rej.content["reason"] == "shared_file_unsourced" and rej.content["origin"] == "approval"
    state = fold_critic_state(store.load_evidence().values())
    assert state.stack == () and state.attempts == 1  # counts toward the critic cap


# --- toy_critic ------------------------------------------------------------------------------


def _toy(tmp_path: Path, *, fixed_keys: bool = False, crash: bool = False) -> tuple[Path, RunStore]:
    out, store = _setup(tmp_path, TOY, ["train.py"], [], [("train.py", TOY_METRIC)])
    train = out / "repo" / "train.py"
    text = train.read_text()
    if fixed_keys:  # the helper's v2 keys: no KeyError on the metric line
        text = text.replace('stats["correct"]', 'stats["num_correct"]').replace(
            'stats["total"]', 'stats["num_seen"]')  # fmt: skip
    if crash:  # a crash in the progress loop, outside the eval region
        text = text.replace("        sys.stderr.flush()", "        sys.stderr.flsh()")
    train.write_text(text)
    ensure_manifest(out, store)
    return out, store


def _line(out: Path, needle: str) -> tuple[int, str]:
    lines = (out / "repo" / "train.py").read_text().splitlines()
    n = next(i for i, ln in enumerate(lines, start=1) if needle in ln)
    return n, lines[n - 1]


def _demo(out: Path) -> tuple[int, str, str]:
    """The toy_critic demo fix: line 30 reads the v1 keys (KeyError 'correct')."""
    n, code = _line(out, 'stats["correct"]')
    new = code.replace('"correct"', '"num_correct"').replace('"total"', '"num_seen"')
    return n, code, new


class ToyRunner:
    """probe / imports pass; the run crashes while the per-run copy still has a bug: the v1
    keys (KeyError, the demo) or flsh() (a crash outside the region); else prints test_acc."""

    BUGS = (
        ('stats["correct"]', "KeyError", "'correct'"),
        ("flsh()", "AttributeError", "'_io.TextIOWrapper' object has no attribute 'flsh'"),
    )

    def __init__(self) -> None:
        self.texts: list[str] = []

    def __call__(self, image, cmd, *, workdir, log_path, name, **kw):  # type: ignore[no-untyped-def]
        stage = name.rsplit("-", 1)[1]
        code, log = 0, PROBE_OK if stage == "probe" else ""
        if stage == "run":
            text = (Path(workdir) / "train.py").read_text()
            self.texts.append(text)
            lines = text.split("\n")
            log = "test_acc: 50.000\n"
            for needle, exc, msg in self.BUGS:
                bad = [i for i, ln in enumerate(lines, 1) if needle in ln]
                if bad:
                    tb = _tb("train.py", bad[0], lines[bad[0] - 1], exc, msg)
                    code, log = 1, "33%|##| 1/3 [00:01<00:02, 1.00it/s]\n" + tb.raw + "\n"
                    break
        Path(log_path).write_text(log)
        return RunResult(exit_code=code, timed_out=False, oom_killed=False, duration_s=1.0,
                         log_path=Path(log_path), name=name)  # fmt: skip


def _smoke(out: Path, store: RunStore, fn: Any, runner: Any, tmp_path: Path,
           rule: Any = None) -> Any:  # fmt: skip
    """smoke_loop as the graph builds it: the stack and the approved eval diffs from the
    store at each iteration (smoke.make_build)."""
    manifest = stored_manifest(store.load_evidence(), SRC)[1]  # type: ignore[index]
    inputs = SmokeInputs(image="img:tag", clone_dir=out / "repo", example="python train.py",
                         arguments=(), third_party=(), local_modules=(),
                         run_root=tmp_path / "smoke", gpu=False, timeout_s=60.0,
                         probe_cmd=("python", "-c", f"print({PROBE_OK!r})"), mem="2g",
                         frozen=manifest.frozen_paths())  # fmt: skip

    def build(state: Any) -> SmokeInputs:
        ev = store.load_evidence()
        return replace(inputs, approved_eval=frozenset(approved_eval_diffs(ev, SRC)))

    return smoke_loop(build, ClassifyContext(repo_files=_repo_files(out)), runner=runner,
                      critic=fn, rule=rule)  # fmt: skip


def _toy_job(out: Path, store: RunStore, patches: tuple[str, ...]) -> RunJob:
    """The full run's job as run_claims builds it (approved eval diffs from patch_approved)."""
    approved = approved_eval_diffs(store.load_evidence(), SRC)
    eval_diffs = tuple(d for d in patches if d in approved)
    return _job(
        out,
        store,
        argv=("python", "train.py"),
        patches=patches,
        approved_eval_diffs=eval_diffs,
        eval_code_patched=tuple(sorted({f for d in eval_diffs for f in approved[d]})),
    )


def test_toy_critic_demo_patch_approved_smoke_passes_claim_inferred(tmp_path: Path) -> None:
    """The demo fix edits line 30 (computes test_acc): eval region. With an approver it goes
    to the queue, is applied once approved, the smoke passes, and the claim ends inferred."""
    out, store = _toy(tmp_path)
    n, code, new = _demo(out)
    fn, _ = _critic(out, store, [_fix("train.py", n, code, new)],
                    metric={"train.py": [TOY_METRIC]})  # fmt: skip
    runner = ToyRunner()
    first = _smoke(out, store, fn, runner, tmp_path / "s1")
    assert first.stop == "awaiting_approval", first.reason
    (req,) = _kinds(store, "approval_request")
    code_ = req.content["detail"]["eval_code"]
    assert code_["reason"] == "frozen_eval_region" and code_["files"] == ["train.py"]
    assert code_["region"]["path"] == "train.py" and f"L{n}" in code_["label"]
    assert any(a <= n <= z for a, z in code_["region"]["ranges"])

    _approve(store, "the v2 keys are the intended API")
    second = _smoke(out, store, fn, runner, tmp_path / "s2")
    assert second.stop == "passed", second.reason
    assert new.strip() in runner.texts[-1]
    (appr,) = _kinds(store, "patch_approved")
    assert appr.content["eval_code"]["region"]["path"] == "train.py"
    assert appr.content["claim_ids"] == ["c1"] and not _kinds(store, "patch_rejected")

    stack = tuple(p.diff for p in second.critic_state.stack)  # the loop's final stack
    assert len(stack) == 1 and stack[0] == appr.content["diff"]
    rep = execute_job(_toy_job(out, store, stack), out, store, runner=CountingRunner(),
                      progress_every_s=0)  # fmt: skip
    assert rep.completed and rep.evidence.content["eval_code_patched"] == ["train.py"]
    assert not _kinds(store, "eval_integrity_fail")
    claim = CLAIM.model_copy(update={"value": 66.67})
    entry = compute_ledger((claim,), store.load_evidence(), {}, TOL)["c1"]
    assert entry.status == "verified" and entry.fidelity == "inferred"  # never spec-faithful
    # the final status as the CLI prints it: verified with fidelity exactly "inferred"
    import contextlib
    import io

    from reproducer.cli import _print_ledger
    from reproducer.domain.contracts import ReproSpec

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _print_ledger(ReproSpec(code_links=["https://example.org/toy"], datasets=["toy"],
                                claims=[claim], setup=[]), store, TOL)  # fmt: skip
    (line,) = [ln for ln in buf.getvalue().splitlines() if ln.strip().startswith("c1 ")]
    assert "status=verified  fidelity=inferred " in line, line


def test_toy_critic_demo_patch_unattended_is_rejected_and_claim_stays_open(
    tmp_path: Path,
) -> None:
    out, store = _toy(tmp_path)
    n, code, new = _demo(out)
    fix = _fix("train.py", n, code, new)
    fn, llm = _critic(out, store, [fix] * 6, ApprovalPolicy(mode="off", unattended=True),
                      metric={"train.py": [TOY_METRIC]})  # fmt: skip
    res = _smoke(out, store, fn, ToyRunner(), tmp_path / "s")
    # it needs a human and none can answer: the loop ends after ONE attempt, one critic call
    assert res.stop == "needs_human_unattended", res.reason
    assert len(llm.prompts) == 1
    assert res.iterations[-1].capped and res.iterations[-1].stop_reason == res.stop
    (rejected,) = _kinds(store, "patch_rejected")
    assert rejected.content["reason"] == "frozen_eval_region"
    # the uniform no-approver record, next to the frozen-eval rejection
    (auto,) = _kinds(store, "approval_auto_rejected")
    assert (auto.content["reason"], auto.content["action"]) == ("no_approver", "critic_patch")
    assert auto.content["subject"] == "train.py" and auto.authority == "rule"
    assert not _kinds(store, "approval_request") and not _kinds(store, "patch_approved")
    state = fold_critic_state(store.load_evidence().values())
    assert state.stack == () and state.attempts == 1
    assert _ledger(store).status == "open"


def test_toy_critic_crash_outside_region_is_patched_and_smoke_passes(tmp_path: Path) -> None:
    out, store = _toy(tmp_path, fixed_keys=True, crash=True)
    n, code = _line(out, "flsh()")
    fn, _ = _critic(out, store, [_fix("train.py", n, code, code.replace("flsh", "flush"))],
                    metric={"train.py": [TOY_METRIC]})  # fmt: skip
    runner = ToyRunner()
    res = _smoke(out, store, fn, runner, tmp_path / "s")
    assert res.stop == "passed", res.reason
    first = res.iterations[0]
    assert first.critic is not None and first.critic.status == "patched"
    assert "sys.stderr.flush()" in runner.texts[-1]
    assert not _kinds(store, "patch_rejected") and not _kinds(store, "approval_request")


# --- integrity + ledger ----------------------------------------------------------------------

MS = MetricSpec(claim_metric="test_acc", pattern=r"test_acc: (?P<value>[0-9.]+)", which="last",
                conversion="identity", raw_name="test_acc")  # fmt: skip


def _job(out: Path, store: RunStore, **kw: Any) -> RunJob:
    found = stored_manifest(store.load_evidence(), SRC)
    assert found is not None
    base: dict[str, Any] = dict(
        claim_id="c1", source=SRC, image="img:tag", clone_dir=out / "repo",
        argv=("python", "eval.py"), patches=(), prep_dirs=(), data_mounts=(), metric=MS,
        run_digest="D" * 64, timeout_s=60.0, planned_epochs=None, spec_faithful=True,
        assumption_evidence_ids=(), gpu=False, mem="512m", manifest=found[1],
        manifest_evidence_id=found[0].evidence_id,
    )  # fmt: skip
    base.update(kw)
    return RunJob(**base)


class CountingRunner:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, image, cmd, *, log_path, name, **kw):  # type: ignore[no-untyped-def]
        self.calls += 1
        Path(log_path).write_text("test_acc: 66.67\n")
        return RunResult(exit_code=0, timed_out=False, oom_killed=False, duration_s=3.0,
                         log_path=Path(log_path), name=name)  # fmt: skip


def test_hash_mismatch_invalidates_run(tmp_path: Path) -> None:
    out, store = _split(tmp_path)
    ensure_manifest(out, store)
    (out / "repo" / "metrics.py").write_text(SPLIT["metrics.py"].replace("100.0", "101.0"))
    runner = CountingRunner()
    with pytest.raises(EvalIntegrityError, match="metrics.py"):
        execute_job(_job(out, store), out, store, runner=runner, progress_every_s=0)
    assert runner.calls == 0  # never started
    (fail,) = _kinds(store, "eval_integrity_fail")
    assert [(m["path"], m["kind"]) for m in fail.content["mismatches"]] == [("metrics.py", "file")]
    assert not _kinds(store, "run_result")
    (sf,) = _kinds(store, "setup_failed")
    assert sf.content["stage"] == "integrity_check"


def _approved_demo(out: Path, store: RunStore) -> str:
    """The demo region patch through the critic + a human approval; returns its diff."""
    n, code, new = _demo(out)
    fn, _ = _critic(out, store, [_fix("train.py", n, code, new)],
                    metric={"train.py": [TOY_METRIC]})  # fmt: skip
    tb = _tb("train.py", n, code, "KeyError", "'correct'")
    assert fn(tb, "python train.py", (), None, ()).status == "awaiting_approval"
    _approve(store)
    ok = fn(tb, "python train.py", (), None, ())
    assert ok.status == "patched" and ok.patch is not None
    return ok.patch.diff


def test_region_patch_on_the_stack_invalidates_run(tmp_path: Path) -> None:
    """A region edit with no patch_approved record, however it reached the stack: the
    pre-run check catches it."""
    out, store = _toy(tmp_path)
    n, code, new = _demo(out)
    text = (out / "repo" / "train.py").read_text()
    diff = unified_diff("train.py", text, text.replace(code, new))
    runner = CountingRunner()
    with pytest.raises(EvalIntegrityError, match="train.py"):
        execute_job(_toy_job(out, store, (diff,)), out, store, runner=runner,
                    progress_every_s=0)  # fmt: skip
    assert runner.calls == 0
    (fail,) = _kinds(store, "eval_integrity_fail")
    assert fail.content["mismatches"][0]["kind"] == "region"


def test_approved_region_patch_only_passes_integrity(tmp_path: Path) -> None:
    out, store = _toy(tmp_path)
    diff = _approved_demo(out, store)
    after = apply_unified_diff((out / "repo" / "train.py").read_text(), diff, "train.py")
    outside = unified_diff("train.py", after, after.replace("time.sleep(0.05)", "time.sleep(0)"))
    runner = CountingRunner()
    rep = execute_job(_toy_job(out, store, (diff, outside)), out, store, runner=runner,
                      progress_every_s=0)  # fmt: skip
    assert runner.calls == 1 and rep.completed and not _kinds(store, "eval_integrity_fail")


def test_approved_region_patch_plus_unapproved_region_edit_fails(tmp_path: Path) -> None:
    out, store = _toy(tmp_path)
    diff = _approved_demo(out, store)
    text = (out / "repo" / "train.py").read_text()
    after = apply_unified_diff(text, diff, "train.py")
    extra = unified_diff("train.py", after, after.replace("100.0 * correct", "101.0 * correct"))
    runner = CountingRunner()
    with pytest.raises(EvalIntegrityError, match="train.py"):
        execute_job(_toy_job(out, store, (diff, extra)), out, store, runner=runner,
                    progress_every_s=0)  # fmt: skip
    assert runner.calls == 0 and not _kinds(store, "run_result")
    (fail,) = _kinds(store, "eval_integrity_fail")
    assert [(m["path"], m["kind"]) for m in fail.content["mismatches"]] == [("train.py", "region")]


def test_clean_run_passes_integrity(tmp_path: Path) -> None:
    out, store = _split(tmp_path)
    ensure_manifest(out, store)
    runner = CountingRunner()
    rep = execute_job(_job(out, store), out, store, runner=runner, progress_every_s=0)
    assert runner.calls == 1 and rep.completed and not _kinds(store, "eval_integrity_fail")


CLAIM = ResultClaim(claim_id="c1", metric="test_acc", value=66.67, dataset="toy", split="test",
                    setting="", location="Table 1", quote="66.67")  # fmt: skip
TOL = ToleranceConfig(default=Tolerance(abs=0.5))


def _ledger(store: RunStore) -> Any:
    return compute_ledger((CLAIM,), store.load_evidence(), {}, TOL)["c1"]


def test_patch_to_shared_file_caps_status(tmp_path: Path) -> None:
    """An allowed shared-file patch (paper / repo source, or a human-approved critic patch)
    marks the run: a later passing run is inferred, not verified spec-faithful."""
    out, store = _split(tmp_path)
    ensure_manifest(out, store)
    m = stored_manifest(store.load_evidence(), SRC)[1]  # type: ignore[index]
    tb, fix = DATA_FIX
    diff = unified_diff("data.py", SPLIT["data.py"], SPLIT["data.py"].replace("copy_", "copy"))
    chk = check_patch_paths(m, ["data.py"], "repo")
    assert chk.verdict == "allowed" and chk.shared == ("data.py",)
    runner = CountingRunner()
    rep = execute_job(_job(out, store, patches=(diff,), shared_files_patched=chk.shared), out,
                      store, runner=runner, progress_every_s=0)  # fmt: skip
    assert rep.completed and rep.evidence.content["shared_files_patched"] == ["data.py"]
    entry = _ledger(store)
    assert entry.status == "verified" and entry.fidelity == "inferred"


def test_same_passing_run_without_shared_patch_is_spec_faithful(tmp_path: Path) -> None:
    out, store = _split(tmp_path)
    ensure_manifest(out, store)
    execute_job(_job(out, store), out, store, runner=CountingRunner(), progress_every_s=0)
    entry = _ledger(store)
    assert entry.status == "verified" and entry.fidelity == "spec_faithful"


def test_ledger_never_scores_an_integrity_failed_run(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "out")
    result = ExperimentResult(claim_id="c1", run_id="run-c1-x", exit_code=0,
                              metrics={"test_acc": 66.67}, log_ref="l", config_digest="D",
                              duration=1.0, gpu_hours=0.0)  # fmt: skip
    store.append_evidence(make_run_evidence(result, spec_faithful=True,
                                            assumption_evidence_ids=(), source=SRC))  # fmt: skip
    assert _ledger(store).status == "verified"
    store.append_evidence(_ev("eval_integrity_fail", "eval_integrity_fail:run-c1-x",
                              {"claim_id": "c1", "run_id": "run-c1-x", "run_digest": "D",
                               "mismatches": []}, authority="execution"))  # fmt: skip
    entry = _ledger(store)
    assert entry.status == "open" and entry.attempts == 0 and entry.best_run_evidence_id is None


def test_inferred_reason_names_the_eval_code_patch(tmp_path: Path) -> None:
    from reproducer.domain.evaluate import inferred_reasons

    store = RunStore(tmp_path / "out")
    result = ExperimentResult(claim_id="c1", run_id="run-c1-y", exit_code=0,
                              metrics={"test_acc": 66.67}, log_ref="l", config_digest="D",
                              duration=1.0, gpu_hours=0.0)  # fmt: skip
    run = make_run_evidence(result, spec_faithful=True, assumption_evidence_ids=(), source=SRC,
                            eval_code_patched=("train.py",))  # fmt: skip
    store.append_evidence(run)
    reasons = inferred_reasons(CLAIM, run, store.load_evidence(), {}, 1)
    (r,) = [r for r in reasons if r.kind == "eval_code_patched"]
    assert "train.py" in r.text and r.evidence_ids == (run.evidence_id,)
    entry = _ledger(store)
    assert entry.status == "verified" and entry.fidelity == "inferred"


# --- claim seeds (every line a claim's metric is read from) -----------------------------------

RE_TRAIN = """import argparse

import torch
from torchvision import datasets, transforms

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=2)
args = parser.parse_args()

best_acc = 0  # best test accuracy


def main():
    global best_acc
    transform_test = transforms.Compose([transforms.ToTensor()])
    testset = datasets.CIFAR10(root="data/", train=False, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False)
    trainset = datasets.CIFAR10(root="data/", train=True, transform=transforms.ToTensor())
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True)
    model = torch.nn.Linear(3072, 10)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for epoch in range(args.epochs):
        train_loss, train_acc = train(trainloader, model, optimizer)
        test_loss, test_acc = test(testloader, model)
        print(" Train Acc:  %.2f" % (train_acc))
        print(" Train Loss: %.4f | Test Acc: %.2f" % (train_loss, test_acc))
        print(" Test Loss:  %.8f, Test Acc:  %.2f" % (test_loss, test_acc))
        best_acc = max(test_acc, best_acc)
    print("Best acc:")
    print(best_acc)


def train(loader, model, optimizer):
    model.train()
    correct = 0.0
    total = 0.0
    loss_sum = 0.0
    for images, labels in loader:
        optimizer.zero_grad()
        out = model(images.flatten(1))
        loss = torch.nn.functional.cross_entropy(out, labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()
        correct += (out.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return loss_sum, 100.0 * correct / total


def test(loader, model):
    model.eval()
    correct = 0.0
    total = 0.0
    loss_sum = 0.0
    for images, labels in loader:
        out = model(images.flatten(1))
        loss_sum += torch.nn.functional.cross_entropy(out, labels).item()
        correct += (out.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return loss_sum, 100.0 * correct / total


if __name__ == "__main__":
    main()
"""
RE_C_LINE = 'print(" Test Loss:  %.8f, Test Acc:  %.2f" % (test_loss, test_acc))'
BEST = 'print("Best acc:")\nprint(best_acc)'  # the two-line metric the claims read
TRAIN_ACC = 'print(" Train Acc:  %.2f" % (train_acc))'
MIXED = 'print(" Train Loss: %.4f | Test Acc: %.2f" % (train_loss, test_acc))'


def _re_repo(tmp_path: Path) -> tuple[Path, RunStore, dict[str, str]]:
    """random_erasing's shape: cifar.py and fashion.py train, test() + print(best_acc)."""
    from reproducer.graph.nodes.subtasks import find_metric_lines

    files = {"cifar.py": RE_TRAIN, "fashion.py": RE_TRAIN}
    out, store = _setup(tmp_path, files, ["cifar.py", "fashion.py"], [],
                        [("cifar.py", RE_C_LINE), ("fashion.py", RE_C_LINE)])  # fmt: skip
    ids = {}
    for path, text in files.items():
        lines = find_metric_lines({path: text})
        ev = _ev("repo_file", f"{path}#metric_lines",
                 {"parser": "metric_lines", "result": [m.model_dump() for m in lines]},
                 confidence="derived")  # fmt: skip
        store.append_evidence(ev)
        ids[path] = ev.evidence_id
    ensure_manifest(out, store)
    return out, store, ids


def _claim(cid: str, path: str, ids: dict[str, str], line: str, index: int | None = None):  # type: ignore[no-untyped-def]
    from reproducer.domain.run_plan import parse_metric_line
    from reproducer.graph.nodes.frozen import ClaimMetric

    return ClaimMetric(claim_id=cid, entrypoint=path, metric_line_evidence_id=ids[path],
                       pattern=parse_metric_line(line, index).pattern)  # fmt: skip


def _line_no(text: str, needle: str) -> int:
    return next(i for i, ln in enumerate(text.splitlines(), 1) if needle in ln)


def _patch_check(out: Path, m: Any, path: str, old: str, new: str) -> Any:
    from reproducer.graph.nodes.frozen import clone_reader, repo_paths
    from reproducer.rules.frozen import check_file_patch

    text = (out / "repo" / path).read_text()
    n = _line_no(text, old)
    after = text.replace(old, new, 1)
    return check_file_patch(m, path, text, after, [(n, n)], "llm", clone_reader(out / "repo"),
                            repo_paths(out / "repo"))  # fmt: skip


def test_print_best_acc_claim_freezes_its_dependencies_and_test(tmp_path: Path) -> None:
    from reproducer.graph.nodes.frozen import ensure_claim_manifest

    out, store, ids = _re_repo(tmp_path)
    base = stored_manifest(store.load_evidence(), SRC)[1]  # type: ignore[index]
    init = _line_no(RE_TRAIN, "best_acc = 0")
    assert not any(a <= init <= z for a, z in base.region("cifar.py").ranges)  # type: ignore[union-attr]
    log: list[str] = []
    found = ensure_claim_manifest(out, store, [_claim("c_best", "cifar.py", ids, BEST)],
                                  log.append)  # fmt: skip
    assert found is not None
    ev, m = found
    assert ev.locator.startswith("frozen_manifest:claims:") and ev.links[0] == base_id(store)
    assert ev.content["seeds"] == {"cifar.py": {"print(best_acc)": ["c_best"]}}
    r = m.region("cifar.py")
    assert r is not None and "test" in r.functions and "print(best_acc)" in r.seed_lines
    for needle in (
        "best_acc = 0",
        "best_acc = max(test_acc, best_acc)",
        "print(best_acc)",
        "test_loss, test_acc = test(testloader, model)",
        "testloader = ",
    ):
        n = _line_no(RE_TRAIN, needle)
        assert any(a <= n <= z for a, z in r.ranges), needle  # fmt: skip
    chk = _patch_check(out, m, "cifar.py", "best_acc = 0", "best_acc = 100")
    assert chk.verdict == "needs_approval" and chk.reason == "frozen_eval_region"
    assert stored_manifest(store.load_evidence(), SRC)[0].evidence_id == ev.evidence_id  # type: ignore[index]
    again = ensure_claim_manifest(out, store, [_claim("c_best", "cifar.py", ids, BEST)])
    assert again is not None and again[0].evidence_id == ev.evidence_id  # stored once
    assert len(_kinds(store, "frozen_manifest")) == 2  # the base + one claim manifest


def base_id(store: RunStore) -> str:
    return next(e.evidence_id for e in _kinds(store, "frozen_manifest")
                if e.locator == "frozen_manifest")  # fmt: skip


def test_train_acc_logging_line_is_not_a_seed_and_train_stays_patchable(tmp_path: Path) -> None:
    from reproducer.graph.nodes.frozen import ensure_claim_manifest

    out, store, ids = _re_repo(tmp_path)
    log: list[str] = []
    found = ensure_claim_manifest(out, store, [
        _claim("c_best", "cifar.py", ids, BEST), _claim("c_train", "cifar.py", ids, TRAIN_ACC),
    ], log.append)  # fmt: skip
    assert found is not None
    ev, m = found
    (skip,) = ev.content["skipped"]
    assert skip["claim_id"] == "c_train" and skip["line"] == TRAIN_ACC
    assert "only training values" in skip["why"] and any("not a seed" in s for s in log)
    r = m.region("cifar.py")
    assert r is not None and "train" not in r.functions and TRAIN_ACC not in r.seed_lines
    assert m.unlocated() == ()  # the training line did not pull train() in
    for old, new in (
        ("optimizer.zero_grad()", "optimizer.zero_grad(set_to_none=True)"),
        ("loss_sum += loss.item()", "loss_sum += float(loss)"),
    ):
        assert _patch_check(out, m, "cifar.py", old, new).verdict == "allowed"  # fmt: skip


def _re_mixed(tmp_path: Path) -> tuple[Path, RunStore, Any, list[str]]:
    from reproducer.graph.nodes.frozen import ensure_claim_manifest

    out, store, ids = _re_repo(tmp_path)
    log: list[str] = []
    found = ensure_claim_manifest(out, store, [
        # reads train_loss (placeholder 0) of a line that also prints test_acc: the read
        # value's slice reaches training code
        _claim("c_mixed", "cifar.py", ids, MIXED, 0),
        _claim("c_fashion", "fashion.py", ids, BEST),
    ], log.append)  # fmt: skip
    assert found is not None
    return out, store, found, log


def test_seed_reaching_backward_freezes_the_file_and_opens_a_scoped_unknown(
    tmp_path: Path,
) -> None:
    out, store, (ev, m), log = _re_mixed(tmp_path)
    assert m.unlocated() == ("cifar.py",)
    assert "trains" in ev.content["unlocated"]["cifar.py"]
    assert m.region("fashion.py") is not None  # the other entrypoint keeps its region
    assert _patch_check(out, m, "cifar.py", "optimizer.zero_grad()", "optimizer.zero_grad(True)"
                        ).reason == "frozen_eval_file"  # fmt: skip
    opened = [e for e in store.load_events() if isinstance(e, UnknownOpened)]
    assert [(e.name, e.claim_ids, e.evidence_id) for e in opened] == [
        ("eval_region:cifar.py:c_mixed", ("c_mixed",), ev.evidence_id)
    ]
    assert any("cifar.py frozen whole" in s and "c_mixed" in s for s in log)


def test_eval_region_unknown_blocks_contradicted_only_for_its_claims(tmp_path: Path) -> None:
    from reproducer.domain.unknowns import fold_unknowns

    out, store, _, _ = _re_mixed(tmp_path)
    claims = tuple(CLAIM.model_copy(update={"claim_id": c}) for c in ("c_mixed", "c_fashion"))
    for cid in ("c_mixed", "c_fashion"):
        for i, v in enumerate((50.0, 51.0, 52.0)):  # three faithful runs, all far off
            res = ExperimentResult(claim_id=cid, run_id=f"run-{cid}-{i}", exit_code=0,
                                   metrics={"test_acc": v}, log_ref="l", config_digest="D",
                                   duration=1.0, gpu_hours=0.0)  # fmt: skip
            run = make_run_evidence(res, spec_faithful=True, assumption_evidence_ids=(),
                                    source=SRC)  # fmt: skip
            store.append_evidence(run)
    evidence = store.load_evidence()
    unknowns = fold_unknowns(store.load_events(), evidence)
    ledger = compute_ledger(claims, evidence, unknowns, TOL)
    assert ledger["c_mixed"].status == "open"
    assert ledger["c_mixed"].open_unknowns == ("unk:eval_region:cifar.py:c_mixed",)
    assert ledger["c_fashion"].status == "contradicted" and ledger["c_fashion"].open_unknowns == ()


def test_claim_manifest_not_built_from_a_modified_clone(tmp_path: Path) -> None:
    from reproducer.graph.nodes.frozen import ensure_claim_manifest

    out, store, ids = _re_repo(tmp_path)
    (out / "repo" / "cifar.py").write_text(RE_TRAIN.replace("100.0 * correct", "101.0 * correct"))
    log: list[str] = []
    found = ensure_claim_manifest(out, store, [_claim("c_best", "cifar.py", ids, BEST)],
                                  log.append)  # fmt: skip
    assert found is not None and found[0].locator == "frozen_manifest"  # the base, unchanged
    assert len(_kinds(store, "frozen_manifest")) == 1
    assert any("no longer matches the reference" in s for s in log)


# --- approver configuration ------------------------------------------------------------------


def test_no_approver_configured_critic_patch_is_rejected_and_logged(tmp_path: Path) -> None:
    from reproducer.domain.approval import NO_APPROVER, policy_from_env

    out, store = _split(tmp_path)
    ensure_manifest(out, store)
    tb, fix = MODEL_FIX  # a plain patch: default mode gates every critic patch
    fn, _ = _critic(out, store, [fix], policy_from_env({}))
    res = fn(tb, "python train.py", (), None, ())
    assert res.status == "rejected" and res.patch is None and NO_APPROVER in res.reason
    assert not _kinds(store, "approval_request") and not _kinds(store, "approval_decision")
    (auto,) = _kinds(store, "approval_auto_rejected")
    assert auto.content["action"] == "critic_patch" and NO_APPROVER in auto.content["detail"]
    state = fold_critic_state(store.load_evidence().values())
    assert state.stack == () and state.attempts == 1  # a failed attempt, fed back


def test_registered_handler_approves_an_eval_patch_and_ci_forces_rejection(
    tmp_path: Path,
) -> None:
    from reproducer.domain.approval import (
        policy_from_env,
        register_approval_handler,
        unregister_approval_handler,
    )

    asked: list[str] = []

    def reviewer(request: Evidence) -> tuple[str, str]:
        asked.append(request.content["detail"]["eval_code"]["label"])
        return "approved", "metrics fix reviewed"

    register_approval_handler("reviewer", reviewer, relays_human=True)
    try:
        out, store = _split(tmp_path / "a")
        ensure_manifest(out, store)
        tb, fix = METRICS_FIX
        fn, _ = _critic(out, store, [fix], policy_from_env({}))
        res = fn(tb, "python eval.py", (), None, ())
        assert res.status == "patched" and res.patch is not None and len(asked) == 1
        (dec,) = _kinds(store, "approval_decision")
        assert dec.source == "handler:reviewer" and dec.content["decision"] == "approved"
        (appr,) = _kinds(store, "patch_approved")
        assert appr.content["approver"] == "handler:reviewer"

        out, store = _split(tmp_path / "b")  # same handler, CI set: fail-closed
        ensure_manifest(out, store)
        fn, _ = _critic(out, store, [fix], policy_from_env({"CI": "true"}))
        res = fn(tb, "python eval.py", (), None, ())
        assert res.status == "rejected" and len(asked) == 1  # the handler was not asked
        (rej,) = _kinds(store, "patch_rejected")
        assert rej.content["reason"] == "frozen_eval_file" and "CI is set" in rej.content["detail"]
        assert not _kinds(store, "approval_decision") and not _kinds(store, "patch_approved")
    finally:
        unregister_approval_handler("reviewer")


# --- handler authority: only a human-relaying handler approves eval code ----------------------


def _with_handler(name: str, relays: bool, answer: str = "approved") -> Any:
    from reproducer.domain.approval import register_approval_handler

    asked: list[str] = []

    def handler(request: Evidence) -> tuple[str, str]:
        asked.append(request.evidence_id)
        return answer, f"{name} says {answer}"

    register_approval_handler(name, handler, relays_human=relays)
    return asked


def test_human_relaying_handler_approves_eval_patch_applied_and_capped(tmp_path: Path) -> None:
    from reproducer.domain.approval import policy_from_env, unregister_approval_handler

    asked = _with_handler("review-ui", relays=True)
    try:
        out, store = _split(tmp_path)
        ensure_manifest(out, store)
        tb, fix = METRICS_FIX
        fn, _ = _critic(out, store, [fix], policy_from_env({}))
        res = fn(tb, "python eval.py", (), None, ())
    finally:
        unregister_approval_handler("review-ui")
    assert res.status == "patched" and res.patch is not None and len(asked) == 1
    (dec,) = _kinds(store, "approval_decision")
    assert (dec.authority, dec.source) == ("human", "handler:review-ui")
    assert not _kinds(store, "approval_automated")
    (appr,) = _kinds(store, "patch_approved")
    approved = approved_eval_diffs(store.load_evidence(), SRC)
    assert approved == {res.patch.diff: ("metrics.py",)} and appr.content["eval_code"]
    rep = execute_job(_job(out, store, patches=(res.patch.diff,),
                           approved_eval_diffs=(res.patch.diff,),
                           eval_code_patched=("metrics.py",)),
                      out, store, runner=CountingRunner(), progress_every_s=0)  # fmt: skip
    assert rep.completed and not _kinds(store, "eval_integrity_fail")
    entry = _ledger(store)
    assert entry.status == "verified" and entry.fidelity == "inferred"


def test_automated_handler_cannot_approve_eval_patch(tmp_path: Path) -> None:
    from reproducer.domain.approval import policy_from_env, unregister_approval_handler

    asked = _with_handler("ci-bot", relays=False)
    try:
        out, store = _split(tmp_path)
        ensure_manifest(out, store)
        tb, fix = METRICS_FIX
        fn, llm = _critic(out, store, [fix, fix], policy_from_env({}))
        res = fn(tb, "python eval.py", (), None, ())
        assert res.status == "rejected" and res.patch is None and len(asked) == 1
        assert not _kinds(store, "approval_decision")  # code never writes a decision
        (auto,) = _kinds(store, "approval_automated")
        assert auto.authority == "rule" and auto.source == "handler:ci-bot"
        assert (auto.content["answered"], auto.content["decision"]) == ("approved", "rejected")
        (log,) = _kinds(store, "approval_auto_rejected")
        assert log.content["reason"] == "non_human_approver"
        assert "touches evaluation code" in log.content["detail"]
        (rej,) = _kinds(store, "patch_rejected")
        assert rej.content["reason"] == "frozen_eval_file" and "ci-bot" in rej.content["detail"]
        assert not _kinds(store, "patch_approved")
        state = fold_critic_state(store.load_evidence().values())
        assert state.stack == () and state.attempts == 1  # a failed critic attempt
        # fed back to the critic; the refusal holds on the next attempt too
        again = fn(tb, "python eval.py", (), res.signature, ())
        assert again.status == "rejected" and "non_human_approver" in llm.prompts[-1][1]
        assert fold_critic_state(store.load_evidence().values()).attempts == 2
    finally:
        unregister_approval_handler("ci-bot")
    with pytest.raises(PatchError, match="without a patch_approved record"):
        prepare_workdir(out / "repo", [rej.content["diff"]], tmp_path / "w",
                        frozen=_frozen(store))  # fmt: skip


def test_automated_handler_may_approve_a_plain_patch(tmp_path: Path) -> None:
    """A request that does not require a human (a plain critic patch, default mode) may be
    approved by code: approval_automated holds the decision, no approval_decision."""
    from reproducer.domain.approval import policy_from_env, unregister_approval_handler

    _with_handler("ci-bot", relays=False)
    try:
        out, store = _split(tmp_path)
        ensure_manifest(out, store)
        tb, fix = MODEL_FIX
        fn, _ = _critic(out, store, [fix], policy_from_env({}))
        res = fn(tb, "python train.py", (), None, ())
    finally:
        unregister_approval_handler("ci-bot")
    assert res.status == "patched" and res.patch is not None
    (auto,) = _kinds(store, "approval_automated")
    assert auto.content["decision"] == "approved" and not _kinds(store, "approval_decision")
    assert not _kinds(store, "approval_auto_rejected")


def test_directly_constructed_policy_fails_closed(tmp_path: Path) -> None:
    out, store = _split(tmp_path)
    ensure_manifest(out, store)
    policy = ApprovalPolicy()
    assert policy.unattended and policy.approver is None
    tb, fix = MODEL_FIX
    fn, _ = _critic(out, store, [fix], policy)
    res = fn(tb, "python train.py", (), None, ())
    assert res.status == "rejected" and not _kinds(store, "approval_request")
    (auto,) = _kinds(store, "approval_auto_rejected")
    assert auto.content["reason"] == "no_approver"


# --- smoke patches on lines only the claim manifest freezes ----------------------------------


def _smoke_patch(store: RunStore, out: Path, old: str, new: str, sig: str) -> str:
    """A critic patch already applied during smoke (as the smoke loop stores it)."""
    text = (out / "repo" / "cifar.py").read_text()
    diff = unified_diff("cifar.py", text, text.replace(old, new, 1))
    from reproducer.domain.patching import diff_sha256

    store.append_evidence(_ev("critic_patch", f"critic_patch:{sig}", {
        "ok": True, "file": "cifar.py", "error_signature": sig, "gate_attempts": 1,
        "gate_errors": [], "rationale": "smoke fix", "diff": diff,
        "patch_id": diff_sha256(diff), "edits": [],
    }, confidence="inferred", authority="llm"))  # fmt: skip
    return diff


def test_smoke_patch_in_claim_region_is_reported_when_the_claim_manifest_is_built(
    tmp_path: Path,
) -> None:
    from reproducer.domain.patching import diff_sha256
    from reproducer.graph.nodes.frozen import ensure_claim_manifest, workdir_mismatches

    out, store, ids = _re_repo(tmp_path)
    base = stored_manifest(store.load_evidence(), SRC)[1]  # type: ignore[index]
    init = _line_no(RE_TRAIN, "best_acc = 0")
    assert not any(a <= init <= z for a, z in base.region("cifar.py").ranges)  # type: ignore[union-attr]
    bad = _smoke_patch(store, out, "best_acc = 0", "best_acc = 0.0", "sigA")  # claim region
    ok = _smoke_patch(
        store, out, "        optimizer.step()\n", "        optimizer.step()  # stepped\n", "sigB"
    )  # train(): no conflict
    assert not _kinds(store, "eval_integrity_fail")
    log: list[str] = []
    found = ensure_claim_manifest(out, store, [_claim("c_best", "cifar.py", ids, BEST)],
                                  log.append)  # fmt: skip
    assert found is not None
    (fail,) = _kinds(store, "eval_integrity_fail")  # written now, with no run
    c = fail.content
    assert c["reason"] == "smoke_patch_in_claim_region" and "run_id" not in c
    assert (c["patch_id"], c["file"], c["lines"]) == (diff_sha256(bad), "cifar.py", [init])
    assert c["claim_ids"] == ["c_best"] and fail.links == (found[0].evidence_id,)
    assert diff_sha256(ok) != c["patch_id"]
    assert any("smoke_patch_in_claim_region" in s for s in log)
    # the run-time check agrees: a working copy with that patch fails integrity
    work = prepare_workdir(out / "repo", [bad, ok], tmp_path / "w")
    assert [(m.path, m.kind) for m in workdir_mismatches(found[1], work)] == [
        ("cifar.py", "region")
    ]
    # built once: no duplicate on the next call, and the ledger has no "None" run id
    ensure_claim_manifest(out, store, [_claim("c_best", "cifar.py", ids, BEST)])
    assert len(_kinds(store, "eval_integrity_fail")) == 1
    from reproducer.domain.ledger import integrity_failed_runs

    assert integrity_failed_runs(list(store.load_evidence().values())) == frozenset()


def test_no_conflict_when_the_base_already_froze_the_lines(tmp_path: Path) -> None:
    """A smoke patch inside test() (the region the base froze from C's cited line) went
    through the critic's gate when it was made: the claim manifest does not report it."""
    from reproducer.graph.nodes.frozen import ensure_claim_manifest

    out, store, ids = _re_repo(tmp_path)
    base = stored_manifest(store.load_evidence(), SRC)[1]  # type: ignore[index]
    line = "loss_sum += torch.nn.functional.cross_entropy(out, labels).item()"
    assert RE_TRAIN.count(line) == 1 and "test" in base.region("cifar.py").functions  # type: ignore[union-attr]
    _smoke_patch(store, out, line, line.replace(".item()", ".detach().item()"), "sigC")
    ensure_claim_manifest(out, store, [_claim("c_best", "cifar.py", ids, BEST)])
    assert not _kinds(store, "eval_integrity_fail")


# --- claim seeds freeze what the claim reads ----------------------------------------------------

MIXUP_TRAIN = """import torch
from torch.autograd import Variable

from utils import progress_bar

use_cuda = torch.cuda.is_available()
testset = torch.utils.data.TensorDataset(torch.zeros(4, 3), torch.zeros(4).long())
testloader = torch.utils.data.DataLoader(testset, batch_size=2)
net = torch.nn.Linear(3, 2)
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
best_acc = 0


def train(epoch):
    net.train()
    for inputs, targets in testloader:
        optimizer.zero_grad()
        loss = criterion(net(inputs), targets)
        loss.backward()
        optimizer.step()


def test(epoch):
    global best_acc
    net.eval()
    test_loss = 0
    correct = 0
    total = 0
    for batch_idx, (inputs, targets) in enumerate(testloader):
        if use_cuda:
            inputs, targets = inputs.cuda(), targets.cuda()
        inputs, targets = Variable(inputs, volatile=True), Variable(targets)
        outputs = net(inputs)
        loss = criterion(outputs, targets)

        test_loss += loss.data[0]
        _, predicted = torch.max(outputs.data, 1)
        total += targets.size(0)
        correct += predicted.eq(targets.data).cpu().sum()

        progress_bar(batch_idx, len(testloader),
                     'Loss: %.3f | Acc: %.3f%% (%d/%d)'
                     % (test_loss/(batch_idx+1), 100.*correct/total,
                        correct, total))
    acc = 100.*correct/total
    if acc > best_acc:
        best_acc = acc
    return (test_loss/batch_idx, 100.*correct/total)


for epoch in range(2):
    train(epoch)
    test(epoch)
"""
MIXUP_UTILS = """def progress_bar(current, total, msg=None):
    print(msg)
"""
MIXUP_LINE = (
    "progress_bar(batch_idx, len(testloader), 'Loss: %.3f | Acc: %.3f%% (%d/%d)' % "
    "(test_loss/(batch_idx+1), 100.*correct/total, correct, total))"
)


def _mixup(tmp_path: Path, text: str, line: str) -> tuple[Path, RunStore, str]:
    """mixup's shape: no metric line cited by C (nothing frozen at first)."""
    from reproducer.graph.nodes.subtasks import find_metric_lines

    out, store = _setup(tmp_path, {"train.py": text, "utils.py": MIXUP_UTILS}, ["train.py"],
                        [], [])  # fmt: skip
    files = {"train.py": text, "utils.py": MIXUP_UTILS}
    lines = find_metric_lines({"train.py": text}, files.get, files)  # a helper-written line
    assert any(m.line == line for m in lines)
    ev = _ev("repo_file", "train.py#metric_lines",
             {"parser": "metric_lines", "result": [m.model_dump() for m in lines]},
             confidence="derived")  # fmt: skip
    store.append_evidence(ev)
    ensure_manifest(out, store)
    return out, store, ev.evidence_id


def _mixup_manifest(tmp_path: Path, text: str = MIXUP_TRAIN, line: str = MIXUP_LINE) -> Any:
    """The claim reads the accuracy (placeholder 1) of test()'s progress_bar line."""
    from reproducer.graph.nodes.frozen import ensure_claim_manifest

    out, store, mid = _mixup(tmp_path, text, line)
    log: list[str] = []
    found = ensure_claim_manifest(out, store, [_claim("c_acc", "train.py", {"train.py": mid},
                                                      line, 1)], log.append)  # fmt: skip
    assert found is not None
    return out, store, found, log


def test_claim_reading_acc_freezes_the_accuracy_slice_not_test_loss(tmp_path: Path) -> None:
    out, store, (ev, m), log = _mixup_manifest(tmp_path)
    r = m.region("train.py")
    assert r is not None and r.functions == ()  # test() is not frozen whole
    assert [(x.holes, x.indices) for x in r.seed_reads] == [(4, (1,))]
    frozen = {n for a, z in r.ranges for n in range(a, z + 1)}
    for needle in (
        "correct += predicted",
        "total += targets",
        "_, predicted = torch.max",
        "outputs = net(inputs)",
        "for batch_idx",
        "correct = 0",
        "net.eval()",
        "progress_bar(batch_idx",
        "loss = criterion(outputs",
    ):  # a call taking a read value (outputs)
        assert _line_no(MIXUP_TRAIN, needle) in frozen, needle
    for needle in ("test_loss += loss.data[0]", "test_loss = 0", "loss.backward()"):
        assert _line_no(MIXUP_TRAIN, needle) not in frozen, needle
    # the crash fix to the test_loss line is allowed (no eval region edit)
    chk = _patch_check(out, m, "train.py", "test_loss += loss.data[0]",
                       "test_loss += loss.item()")  # fmt: skip
    assert not chk.rejected and chk.verdict == "allowed", chk
    assert not ev.content["whole_slice"] and not any("whole statement" in s for s in log)


def test_values_that_feed_the_read_value_stay_frozen(tmp_path: Path) -> None:
    out, _store, (_ev_, m), _ = _mixup_manifest(tmp_path)
    for old, new in [("total += targets.size(0)", "total += 1"),
                     ("correct += predicted.eq(targets.data).cpu().sum()", "correct += 1"),
                     ("_, predicted = torch.max(outputs.data, 1)", "predicted = outputs"),
                     ("net.eval()", "net.train()")]:  # fmt: skip
        chk = _patch_check(out, m, "train.py", old, new)
        assert chk.reason == "frozen_eval_region" and chk.verdict == "needs_approval", old
    # a new statement that rebinds a read value changes the region (located again)
    # (both inserted next to the unfrozen test_loss line: only the hash can catch them)
    old = "test_loss += loss.data[0]"
    chk = _patch_check(out, m, "train.py", old, old + "\n        correct = total")
    assert chk.reason == "frozen_eval_region" and "its ast" in chk.detail, chk
    # an early exit from the loop decides which samples are counted
    chk = _patch_check(out, m, "train.py", old,
                       old + "\n        if batch_idx > 0:\n            break")  # fmt: skip
    assert chk.reason == "frozen_eval_region" and "its ast" in chk.detail, chk
    chk = _patch_check(out, m, "train.py", old, "test_loss += loss.item()")  # the crash fix
    assert chk.verdict == "allowed"


def test_unmappable_read_falls_back_to_the_whole_statement_with_a_log(tmp_path: Path) -> None:
    """The line formats one value fewer than it has placeholders (a repo bug or a parse the
    regex and the ast disagree on): the claim's placeholder cannot be mapped to an
    expression, so the whole statement's slice is frozen (test() whole), and logged."""
    bad = MIXUP_TRAIN.replace(
        "100.*correct/total,\n                        correct, total))",
        "100.*correct/total,\n                        correct))",
    )
    line = MIXUP_LINE.replace("correct, total))", "correct))")
    out, _store, (ev, m), log = _mixup_manifest(tmp_path, bad, line)
    r = m.region("train.py")
    assert r is not None and r.functions == ("test",)  # every printed value followed
    assert any("4 placeholder(s) but 3 formatted value(s)" in s and "whole statement" in s
               for s in log), log  # fmt: skip
    assert "train.py" in ev.content["whole_slice"]
    chk = _patch_check(out, m, "train.py", "test_loss += loss.data[0]", "test_loss += loss.item()")
    assert chk.reason == "frozen_eval_region"


def test_claim_manifest_still_covers_every_base_region_line(tmp_path: Path) -> None:
    """C cited the same line (an ordinary seed): it stays whole-statement, test() whole."""
    from reproducer.graph.nodes.frozen import ensure_claim_manifest
    from reproducer.graph.nodes.subtasks import find_metric_lines
    from reproducer.rules.frozen import manifest_covers

    out, store = _setup(tmp_path, {"train.py": MIXUP_TRAIN, "utils.py": MIXUP_UTILS},
                        ["train.py"], [], [("train.py", MIXUP_LINE)])  # fmt: skip
    files = {"train.py": MIXUP_TRAIN, "utils.py": MIXUP_UTILS}
    lines = find_metric_lines({"train.py": MIXUP_TRAIN}, files.get, files)
    ev = _ev("repo_file", "train.py#metric_lines",
             {"parser": "metric_lines", "result": [x.model_dump() for x in lines]},
             confidence="derived")  # fmt: skip
    store.append_evidence(ev)
    base = ensure_manifest(out, store)[1]  # type: ignore[index]
    found = ensure_claim_manifest(out, store, [_claim("c_acc", "train.py",
                                                      {"train.py": ev.evidence_id},
                                                      MIXUP_LINE, 1)])  # fmt: skip
    assert found is not None and found[1] is not base
    r = found[1].region("train.py")
    assert r is not None and r.functions == ("test",) and r.seed_reads == ()
    assert manifest_covers(found[1], base) is None
    narrower = found[1].model_copy(update={"regions": (r.model_copy(update={
        "ranges": ((1, 2),)}),)})  # fmt: skip
    assert "lines" in (manifest_covers(narrower, base) or "")


# --- specific reason codes -------------------------------------------------------------------


def test_overlapping_approved_diff_is_approved_diff_not_applicable(tmp_path: Path) -> None:
    """Two approved diffs edit the same line of the clone: the second cannot be applied on
    its own after the first, so the expected state cannot be computed: the run is invalid,
    eval_integrity_fail reason approved_diff_not_applicable with that diff's patch id."""
    from reproducer.domain.patching import diff_sha256

    out, store = _toy(tmp_path)
    first = _approved_demo(out, store)
    n, code, _new = _demo(out)
    text = (out / "repo" / "train.py").read_text()
    other = unified_diff("train.py", text, text.replace(code, code.replace('"correct"',
                                                                          '"hits"')))  # fmt: skip
    runner = CountingRunner()
    with pytest.raises(EvalIntegrityError):
        execute_job(_job(out, store, argv=("python", "train.py"), patches=(first,),
                         approved_eval_diffs=(first, other), eval_code_patched=("train.py",)),
                    out, store, runner=runner, progress_every_s=0)  # fmt: skip
    assert runner.calls == 0
    (fail,) = _kinds(store, "eval_integrity_fail")
    assert fail.content["reason"] == "approved_diff_not_applicable"
    assert fail.content["patch_id"] == diff_sha256(other)
    (m,) = fail.content["mismatches"]
    assert (m["path"], m["reason"], m["patch_id"]) == ("train.py", "approved_diff_not_applicable",
                                                       diff_sha256(other))  # fmt: skip


def test_other_integrity_failures_carry_their_own_reason(tmp_path: Path) -> None:
    out, store = _toy(tmp_path)
    n, code, new = _demo(out)
    text = (out / "repo" / "train.py").read_text()
    diff = unified_diff("train.py", text, text.replace(code, new))
    with pytest.raises(EvalIntegrityError):
        execute_job(_toy_job(out, store, (diff,)), out, store, runner=CountingRunner(),
                    progress_every_s=0)  # fmt: skip
    (fail,) = _kinds(store, "eval_integrity_fail")
    assert fail.content["reason"] == "region_changed" and "patch_id" not in fail.content


def test_region_unlocatable_after_the_patch_is_rejected_region_unverifiable(
    tmp_path: Path,
) -> None:
    """random_erasing's shape: test() is the frozen eval function; a patch that makes it
    train (model.zero_grad() inside it) leaves no eval region to verify: patch_rejected with
    reason region_unverifiable, a failed attempt, nothing applied."""
    from reproducer.graph.nodes.critic import fold_critic_state

    out, store, _ids = _re_repo(tmp_path)
    line = "        loss_sum += torch.nn.functional.cross_entropy(out, labels).item()"
    n = _line_no(RE_TRAIN, line.strip())
    bad = line + "\n        model.zero_grad()"  # test() now trains: no eval region left
    fn, _ = _critic(out, store, [_fix("cifar.py", n, line, bad)], OFF,
                    metric={"cifar.py": [RE_C_LINE]})  # fmt: skip
    res = fn(_tb("cifar.py", n, line, "RuntimeError", "boom"), "python cifar.py", (), None, ())
    assert res.status == "rejected" and res.patch is None
    (rej,) = _kinds(store, "patch_rejected")
    assert rej.content["reason"] == "region_unverifiable"
    assert "not located after the patch" in rej.content["detail"]
    assert not _kinds(store, "approval_request")  # nothing a human could verify either
    assert fold_critic_state(store.load_evidence().values()).attempts == 1


# --- known fix async_kwarg (a rule patch: zero tokens, same checks as any patch) -------------

ASYNC_OUTSIDE = ("        sys.stderr.flush()", "        w = torch.zeros(1).cuda(async=True)")
ASYNC_INSIDE = ("output = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7], [0.6, 0.4]])",
                "output = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7], [0.6, 0.4]])"
                ".cuda(async=True)")  # fmt: skip


def _toy_async(tmp_path: Path, swap: tuple[str, str]) -> tuple[Path, RunStore]:
    """The toy repo (v2 keys: no KeyError) with an `async=True` .cuda() call (Python 3.7+:
    SyntaxError), outside the eval region or in it (line 20 feeds test_acc)."""
    out, store = _setup(tmp_path, TOY, ["train.py"], [], [("train.py", TOY_METRIC)])
    train = out / "repo" / "train.py"
    text = train.read_text().replace('stats["correct"]', 'stats["num_correct"]')
    text = text.replace('stats["total"]', 'stats["num_seen"]')
    assert text.count(swap[0]) == 1
    train.write_text(text.replace(swap[0], swap[1]))
    ensure_manifest(out, store)
    return out, store


class AsyncRunner:
    """Python 3.7: a file with `async=` in a call does not compile (SyntaxError, no header);
    else the run prints test_acc."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    def __call__(self, image, cmd, *, workdir, log_path, name, **kw):  # type: ignore[no-untyped-def]
        from reproducer.rules.classify import ASYNC_KWARG_RE

        stage = name.rsplit("-", 1)[1]
        code, log = 0, PROBE_OK if stage == "probe" else ""
        if stage == "run":
            text = (Path(workdir) / "train.py").read_text()
            self.texts.append(text)
            bad = [(i, ln) for i, ln in enumerate(text.split("\n"), 1) if ASYNC_KWARG_RE.search(ln)]
            if bad:
                i, ln = bad[0]
                code = 1
                log = (
                    f'  File "train.py", line {i}\n    {ln.strip()}\n    ^\n'
                    "SyntaxError: invalid syntax\n"
                )
            else:
                log = "test_acc: 50.000\n"
        Path(log_path).write_text(log)
        return RunResult(exit_code=code, timed_out=False, oom_killed=False, duration_s=1.0,
                         log_path=Path(log_path), name=name)  # fmt: skip


def _rule_fn(out: Path, store: RunStore, policy: ApprovalPolicy) -> Any:
    from reproducer.graph.nodes.critic import rule_patch

    def fn(it: Any, cstate: Any, action: Any) -> Any:
        return rule_patch(store, action.params, it.result.traceback, it.result.plan.command,
                          cstate.stack, policy, source=SRC, trigger_ids=("e" * 64,),
                          clone_dir=out / "repo", repo_files=_repo_files(out),
                          metric_texts={"train.py": [TOY_METRIC]})  # fmt: skip

    return fn


def test_async_kwarg_is_a_known_rule_patch_with_zero_tokens(tmp_path: Path) -> None:
    from reproducer.graph.nodes.critic import critic_patch_evidence

    out, store = _toy_async(tmp_path, ASYNC_OUTSIDE)
    fn, llm = _critic(out, store, [], ApprovalPolicy(),  # default mode, unattended
                      metric={"train.py": [TOY_METRIC]})  # fmt: skip
    runner = AsyncRunner()
    rule = _rule_fn(out, store, ApprovalPolicy())
    res = _smoke(out, store, fn, runner, tmp_path / "s", rule=rule)
    assert res.stop == "passed", res.reason
    assert llm.prompts == []  # zero tokens: the critic was never asked
    first = res.iterations[0]
    assert first.classification.pattern == "async_kwarg" and first.action.kind == "rule_patch"
    assert "torch.zeros(1).cuda(non_blocking=True)" in runner.texts[-1]
    assert "async=" not in runner.texts[-1]
    (patch,) = res.critic_state.stack
    assert patch.origin == "rule" and res.critic_state.attempts == 0  # not a critic attempt
    assert res.state.rule_patches == (f"train.py:{first.action.params['line']}",)
    # the optional critic-patch gate does not apply to a rule patch (no request, unattended)
    assert not _kinds(store, "approval_request") and not _kinds(store, "approval_auto_rejected")
    ev = critic_patch_evidence(first.critic, source=SRC, smoke_evidence_id="s" * 64)
    assert (ev.authority, ev.confidence, ev.content["origin"]) == ("rule", "derived", "rule")
    st = fold_critic_state([ev])
    assert len(st.stack) == 1 and st.attempts == 0


def test_async_kwarg_in_the_eval_region_still_needs_a_human(tmp_path: Path) -> None:
    out, store = _toy_async(tmp_path, ASYNC_INSIDE)
    fn, llm = _critic(out, store, [], OFF, metric={"train.py": [TOY_METRIC]})
    res = _smoke(out, store, fn, AsyncRunner(), tmp_path / "s", rule=_rule_fn(out, store, OFF))
    assert res.stop == "awaiting_approval", res.reason  # attended: a human decides
    (req,) = _kinds(store, "approval_request")
    d = req.content["detail"]
    assert d["origin"] == "rule" and d["eval_code"]["reason"] == "frozen_eval_region"
    assert "non_blocking=True" in d["diff"] and llm.prompts == []

    # unattended: rejected fail-closed with both records, the loop stops at once
    out2, store2 = _toy_async(tmp_path / "u", ASYNC_INSIDE)
    pol = ApprovalPolicy(mode="off")  # off: the region check still holds
    fn2, llm2 = _critic(out2, store2, [], pol, metric={"train.py": [TOY_METRIC]})
    res2 = _smoke(out2, store2, fn2, AsyncRunner(), tmp_path / "u" / "s",
                  rule=_rule_fn(out2, store2, pol))  # fmt: skip
    assert res2.stop == "needs_human_unattended", res2.reason
    (rej,) = _kinds(store2, "patch_rejected")
    (auto,) = _kinds(store2, "approval_auto_rejected")
    assert rej.content["reason"] == "frozen_eval_region" and auto.content["reason"] == "no_approver"
    assert llm2.prompts == [] and res2.critic_state.stack == ()
    assert fold_critic_state(store2.load_evidence().values()).attempts == 0  # a rule, not the LLM


# --- known fix no_tty: the "stty size" crash class, zero tokens, no repo patch ----------------


class TtyRunner:
    """Repo code that sizes itself from the terminal: without a pseudo-TTY `stty size` prints
    nothing and the unpack fails; with one (known fix no_tty) the run prints test_acc."""

    def __init__(self) -> None:
        self.ttys: list[bool] = []

    def __call__(self, image, cmd, *, workdir, log_path, name, **kw):  # type: ignore[no-untyped-def]
        stage = name.rsplit("-", 1)[1]
        code, log = 0, PROBE_OK if stage == "probe" else ""
        if stage == "run":
            self.ttys.append(bool(kw.get("tty")))
            if not kw.get("tty"):
                code = 1
                log = ('Traceback (most recent call last):\n'
                       '  File "train.py", line 2, in <module>\n'
                       "    _, w = os.popen('stty size', 'r').read().split()\n"
                       "ValueError: not enough values to unpack (expected 2, got 0)\n")  # fmt: skip
            else:
                log = "test_acc: 50.000\n"
        Path(log_path).write_text(log)
        return RunResult(exit_code=code, timed_out=False, oom_killed=False, duration_s=1.0,
                         log_path=Path(log_path), name=name)  # fmt: skip


def test_stty_no_tty_crash_is_a_known_fix_rerun_with_a_tty_and_no_critic(tmp_path: Path) -> None:
    from reproducer.providers.docker_runner import TTY_ENV, run_args

    out, store = _toy(tmp_path)
    fn, llm = _critic(out, store, [], ApprovalPolicy(), metric={"train.py": [TOY_METRIC]})
    manifest = stored_manifest(store.load_evidence(), SRC)[1]  # type: ignore[index]
    inputs = SmokeInputs(image="img:tag", clone_dir=out / "repo", example="python train.py",
                         arguments=(), third_party=(), local_modules=(),
                         run_root=tmp_path / "s", gpu=False, timeout_s=60.0,
                         probe_cmd=("python", "-c", f"print({PROBE_OK!r})"), mem="2g",
                         frozen=manifest.frozen_paths())  # fmt: skip
    runner = TtyRunner()
    res = smoke_loop(lambda st: replace(inputs, tty=st.tty),
                     ClassifyContext(repo_files=_repo_files(out)), runner=runner,
                     critic=fn)  # fmt: skip
    assert res.stop == "passed", res.reason
    assert runner.ttys == [False, True]  # rerun once, with the pseudo-TTY
    first = res.iterations[0]
    assert first.classification.pattern == "no_tty" and first.action.kind == "tty"
    assert res.state.tty
    assert llm.prompts == [] and res.critic_state.stack == ()  # zero tokens, no code patch
    assert not _kinds(store, "critic_patch")
    # the container then runs with -t and the terminal env (docker_runner TTY_ENV)
    args = run_args("img:tag", ["python", "train.py"], name="n", workdir="/w", out_dir="/o",
                    gpu=False, uid=1000, gid=1000, tty=True)  # fmt: skip
    assert "-t" in args and all(f"{k}={v}" in args for k, v in TTY_ENV)


class StubbornAsyncRunner(AsyncRunner):
    """The run fails with the first run's SyntaxError every time (the fix changes nothing)."""

    def __call__(self, image, cmd, *, workdir, log_path, name, **kw):  # type: ignore[no-untyped-def]
        res = super().__call__(image, cmd, workdir=workdir, log_path=log_path, name=name, **kw)
        if name.endswith("-run"):
            self.first = getattr(self, "first", Path(log_path).read_text())
            Path(log_path).write_text(self.first)
            return replace(res, exit_code=1)
        return res


def test_known_fix_rerun_with_an_unchanged_error_is_the_loop_guard_not_repeated_failure(
    tmp_path: Path,
) -> None:
    out, store = _toy_async(tmp_path, ASYNC_OUTSIDE)
    fn, llm = _critic(out, store, [], ApprovalPolicy(), metric={"train.py": [TOY_METRIC]})
    rule = _rule_fn(out, store, ApprovalPolicy())
    res = _smoke(out, store, fn, StubbornAsyncRunner(), tmp_path / "s", rule=rule)
    assert res.stop == "unfixable" and "fix already applied" in res.reason, res.reason
    first, second = res.iterations
    assert first.action.kind == "rule_patch" and second.signature == first.signature
    assert second.reverted is None and second.stop_reason == "unfixable"
    assert llm.prompts == [] and not _kinds(store, "loop_detected")


def test_no_tty_rerun_with_an_unchanged_error_is_the_loop_guard(tmp_path: Path) -> None:
    out, store = _toy(tmp_path)
    fn, llm = _critic(out, store, [], ApprovalPolicy(), metric={"train.py": [TOY_METRIC]})
    manifest = stored_manifest(store.load_evidence(), SRC)[1]  # type: ignore[index]
    inputs = SmokeInputs(image="img:tag", clone_dir=out / "repo", example="python train.py",
                         arguments=(), third_party=(), local_modules=(),
                         run_root=tmp_path / "s", gpu=False, timeout_s=60.0,
                         probe_cmd=("python", "-c", f"print({PROBE_OK!r})"), mem="2g",
                         frozen=manifest.frozen_paths())  # fmt: skip
    runner = TtyRunner()
    res = smoke_loop(lambda st: inputs,  # the tty never reaches the run: same error again
                     ClassifyContext(repo_files=_repo_files(out)), runner=runner,
                     critic=fn)  # fmt: skip
    assert res.stop == "unfixable" and runner.ttys == [False, False]
    assert res.iterations[0].signature == res.iterations[1].signature
    assert llm.prompts == []
