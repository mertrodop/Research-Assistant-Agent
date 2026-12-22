"""Evaluation harness (Task 7): `reproduce --until plan --repeat k` on fakes, Pass@k / Pass^k
and plan identity, repeat-group hint independence, the manifest, the baseline table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_baseline import _ok, fixture  # noqa: F401  (pytest fixture)

from reproducer import cli
from reproducer.domain.eval_report import (
    BaselineReport,
    BaselineRow,
    ClaimOutcome,
    PaperReport,
    build_report,
    render_markdown,
)
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.lesson_memory import HintQuery, LessonDoc, rank_hints
from reproducer.domain.manifest import ManifestPaper, missing_stores, parse_manifest
from reproducer.domain.repeat_stats import repeat_report
from reproducer.providers.lesson_index import load_lesson_docs
from reproducer.providers.repeats import read_repeat_marker, repeat_group, write_repeat_marker
from reproducer.providers.store import RunStore

SIG = "out_of_tolerance:worse"


def _install_fakes(monkeypatch: pytest.MonkeyPatch, fakes: Any) -> None:
    for name, fn in {"_plan_env": fakes.plan_env, "build_image": fakes.build_image,
                     "image_size_bytes": lambda tag: 1, "image_exists": fakes.image_exists,
                     "run_container": fakes.runner, "ensure_datasets": fakes.ensure_datasets,
                     "unload_ollama": fakes.unload}.items():  # fmt: skip
        monkeypatch.setattr(cli, name, fn)
    monkeypatch.delenv("REPRODUCER_VAULT", raising=False)


def _inventory(store: RunStore) -> dict[str, Any]:
    return next(ev.content for ev in store.load_evidence().values()
                if ev.kind == "repo_file" and ev.locator == "inventory")  # fmt: skip


def test_repeat_until_plan_creates_k_marked_stores_and_pass_at_k(
    fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    out, spec = fixture
    fakes = _ok()
    _install_fakes(monkeypatch, fakes)
    args = ["reproduce", "--spec", str(spec), "--out", str(out), "--baseline", "rules",
            "--until", "plan", "--repeat", "2"]  # fmt: skip
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert "=== repeat 1/2:" in text and "=== repeat 2/2:" in text
    outs = [Path(f"{out}_r{i}") for i in (1, 2)]
    for i, o in enumerate(outs, start=1):
        inv = _inventory(RunStore(o, create=False))
        assert (inv["repeat_of"], inv["repeat_index"]) == (str(out), i)
        assert read_repeat_marker(o) == {"repeat_of": str(out), "repeat_index": i}
        assert repeat_group(o) == out.name  # the image tag group: the repeats share it
        assert not [ev for ev in RunStore(o, create=False).load_evidence().values()
                    if ev.kind == "run_result"]  # never a full run  # fmt: skip
    rep = repeat_report([(str(o), RunStore(o, create=False).load_evidence()) for o in outs],
                        ["c1", "c2"])  # fmt: skip
    stages = {s.stage: (s.passed, s.pass_at_k, s.pass_hat_k) for s in rep.stages}
    assert stages["smoke"] == (2, True, True)
    assert stages["configure"] == (2, True, True)  # the rules write the three gate records
    c1 = next(p for p in rep.plans if p.claim_id == "c1")
    assert c1.planned == 2 and c1.identical and len(c1.identical_fields) == 6
    # fresh stores only: a second --repeat into the same folders is refused
    assert cli.main(args) == 2
    assert "needs fresh stores" in capsys.readouterr().err
    assert cli.main([*args[:-2], "--until", "run", "--repeat", "2"]) == 2


def _plan_store(args: list[tuple[str, str, str]], *, smoke: bool = True,
                plan: bool = True) -> dict[str, Evidence]:  # fmt: skip
    claim = make_evidence(kind="paper_claim", source="paper:x", locator="T1",
                          content={"claim_id": "c", "metric": "test_error", "value": 1.0},
                          confidence="observed", authority="paper")  # fmt: skip
    recs = [claim]
    recs += [make_evidence(kind=k, source="s", locator=loc, content={"ok": 1},
                           confidence="derived", authority="llm")
             for k, loc in (("env_spec", "subtask:A"), ("entrypoints", "subtask:B"),
                            ("workflow", "subtask:C"))]  # fmt: skip
    if smoke:
        recs.append(make_evidence(kind="smoke_result", source="s", locator="smoke",
                                  content={"passed": True}, confidence="observed",
                                  authority="execution"))  # fmt: skip
    if plan:
        body = {
            "entrypoint": "train.py",
            "config": None,
            "dataset": "cifar10",
            "metric": "test_error",
            "config_overrides": [],
            "args": [{"flag": f, "value": v, "source": src} for f, v, src in args],
        }
        recs.append(make_evidence(kind="run_plan", source="s", locator="run_plan:c",
                                  content={"claim_id": "c", "plan": body}, confidence="derived",
                                  authority="rule", links=(claim.evidence_id,)))  # fmt: skip
    return {ev.evidence_id: ev for ev in recs}


def test_plan_identity_is_counted_field_by_field() -> None:
    a = _plan_store([("--lr", "0.1", "paper")])
    b = _plan_store([("--lr", "0.1", "repo")])  # same value, other provenance
    c = _plan_store([], smoke=False, plan=False)
    rep = repeat_report([("r1", a), ("r2", a)], ["c"])
    assert rep.plans[0].identical and rep.plans[0].planned == 2
    rep = repeat_report([("r1", a), ("r2", b)], ["c"])
    (x,) = rep.plans
    assert x.differing_fields == ("args",) and len(x.identical_fields) == 5
    rep = repeat_report([("r1", a), ("r2", b), ("r3", c)], ["c"])
    st = {s.stage: (s.passed, s.k, s.pass_at_k, s.pass_hat_k) for s in rep.stages}
    assert st == {"configure": (3, 3, True, True), "smoke": (2, 3, True, False),
                  "plan": (2, 3, True, False)}  # fmt: skip
    assert rep.plans[0].planned == 2 and set(rep.plans[0].differing_fields) == {
        "entrypoint",
        "config",
        "args",
        "config_overrides",
        "dataset",
        "metric",
    }


def test_hints_ignore_stores_of_the_same_paper_or_repeat_group(tmp_path: Path) -> None:
    root = tmp_path / "runs"

    def store(name: str, paper: str, cid: str) -> None:
        s = RunStore(root / name)
        s.append_evidence(
            make_evidence(
                kind="paper_claim",
                source=paper,
                locator="T1",
                content={"claim_id": cid, "metric": "m", "value": 1.0},
                confidence="observed",
                authority="paper",
            )
        )
        s.append_evidence(
            make_evidence(
                kind="lesson",
                source="s",
                locator=f"lesson:{cid}:trial1",
                content={
                    "claim_id": cid,
                    "trial": 1,
                    "failure_signature": SIG,
                    "lesson": {"step": "eval_protocol", "text": "plateau final epoch"},
                },
                confidence="derived",
                authority="llm",
                links=("r" * 64,),
            )
        )

    store("proj", "paper:proj", "c1")  # the reflecting store (its other claim stays)
    store("proj_r1", "paper:proj_copy", "c1")  # a repeat of proj (group proj)
    write_repeat_marker(root / "proj_r1", root / "proj", 1)
    store("proj_old", "paper:proj", "c1")  # another store of the same paper
    store("other", "paper:other", "z9")  # another paper
    docs = load_lesson_docs(root)
    assert {d.store: d.group for d in docs}["proj_r1"] == "proj"
    q = HintQuery("proj", "c2", SIG, "plateau final epoch", paper="paper:proj", group="proj")
    hits = rank_hints(docs, q, k=10)
    assert {h.doc.store for h in hits} == {"proj", "other"}  # own store c1, other paper
    # a repeat store reflecting: neither its original nor any store of the paper
    q_r = HintQuery("proj_r1", "c1", SIG, "plateau", paper="paper:proj", group="proj")
    assert [h.doc.store for h in rank_hints(docs, q_r, k=10)] == ["other"]


def test_manifest_validation_names_missing_stores(tmp_path: Path) -> None:
    good = tmp_path / "a"
    RunStore(good)
    papers = parse_manifest({"papers": [
        {"name": "p1", "agent": str(good), "baseline": str(tmp_path / "nob"),
         "repeats": [str(tmp_path / "r1")]},
        {"name": "p2", "agent": str(tmp_path / "gone"), "include_in_report": False},
    ]})  # fmt: skip
    miss = missing_stores(papers, lambda p: (Path(p) / "evidence.jsonl").is_file())
    assert miss == [f"p1: baseline {tmp_path / 'nob'}", f"p1: repeat {tmp_path / 'r1'}"]
    old = parse_manifest({"cases": [{"name": "c", "out": "runs/x", "spec": "s"}]})
    assert old == [ManifestPaper(name="c", spec="s", agent="runs/x")]
    with pytest.raises(ValueError):
        parse_manifest({"papers": [{"name": "x"}]})


def test_real_manifest_lists_existing_stores() -> None:
    root = Path(__file__).resolve().parents[2]
    papers = cli.load_manifest(root / "evals" / "manifest.json")
    by = {p.name: p for p in papers}
    assert by["clip"].agent == "runs/clip" and not by["clip"].include_in_report
    assert all("not run yet" not in p.note for p in papers)
    assert by["random_erasing"].baseline == "runs/random_erasing_baseline2"


def test_baseline_table_and_report_sections() -> None:
    claim = ClaimOutcome(claim_id="c1", metric="test_error", unit="%", paper=4.0, ours=4.1,
                         abs_diff=0.1, tolerance=0.3, within_tolerance=True, status="verified",
                         fidelity="inferred", run_fidelity="inferred", inferred_reasons={},
                         decimals=2, open_reason=None, lessons=1, lessons_tried=1,
                         lessons_passed=1, gpu_hours=1.5, approvals_requested=1,
                         approvals_approved=1)  # fmt: skip
    base = BaselineReport(store="runs/x_baseline", status="ok", agent_calls=5, agent_tokens=900,
                          rows=(BaselineRow(claim_id="c1", agent_stop="verified",
                                            baseline_stop="open (no completed run)",
                                            plan="same values (provenance differs)",
                                            diffs=("args --length: agent 16 (paper) | "
                                                   "baseline 16 (repo)",)),))  # fmt: skip
    p = PaperReport(name="x", spec="s", out="runs/x", note="", status="ok", claims=(claim,),
                    unmapped=("re_sl=0.02: no flag; repo RandomErasing default 0.02 at "
                              "transforms.py:22",), baseline=base)  # fmt: skip
    report = build_report([p], missing=["y: agent runs/y"], excluded=["clip (runs/clip)"])
    assert report.totals.baseline_plans == {"same values (provenance differs)": 1}
    md = render_markdown(report)
    assert "Missing stores: y: agent runs/y" in md and "clip (runs/clip)" in md
    assert "Baseline vs agent plans over all claims: same values (provenance differs) 1" in md
    data = json.loads(report.model_dump_json())
    assert data["papers"][0]["baseline"]["rows"][0]["plan"] == "same values (provenance differs)"


def test_claims_table_and_baseline_section_render() -> None:
    from reproducer.domain.eval_report import _baseline_md

    base = BaselineReport(store="b", status="ok", agent_calls=5, agent_tokens=900,
                          baseline_calls=0, baseline_tokens=0,
                          rows=(BaselineRow(claim_id="c1", agent_stop="verified",
                                            baseline_stop="not planned (no_rule_fix)",
                                            plan="baseline not planned"),))  # fmt: skip
    md = "\n".join(_baseline_md(base))
    assert "LLM calls: agent 5 (900 tokens), baseline 0 (0 tokens)" in md
    assert "| c1 | verified | not planned (no_rule_fix) | baseline not planned | - |" in md


def _repeat_doc(store: str, group: str) -> LessonDoc:
    return LessonDoc(store, "paper:p", "c", 1, "eval_protocol", SIG, "t", f"id-{store}", group)


def test_dry_baseline_store_shows_plan_only() -> None:
    from reproducer.domain.eval_report import baseline_stop_text

    def outcome(**kw: Any) -> ClaimOutcome:
        base = dict(claim_id="c1", metric="m", unit="%", paper=4.0, ours=None, abs_diff=None,
                    tolerance=0.3, within_tolerance=None, status="open", fidelity=None,
                    run_fidelity=None, inferred_reasons={}, decimals=2)  # fmt: skip
        return ClaimOutcome(**{**base, **kw})

    no_run = outcome()
    assert baseline_stop_text(no_run, dry=True) == "dry (plan only)"
    assert baseline_stop_text(no_run, dry=False) == "open (no completed run)"
    not_planned = outcome(status_reason="not_planned: no_rule_fix")
    assert baseline_stop_text(not_planned, dry=True) == "open (not_planned: no_rule_fix)"
    ran = outcome(ours=4.1, abs_diff=0.1, within_tolerance=True, status="verified")
    assert baseline_stop_text(ran, dry=True) == "verified"
