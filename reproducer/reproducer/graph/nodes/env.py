"""env node: plan the Docker environment from stored facts and build its image (no LLM).

plan_env: stored EnvSpec (subtask A) + live GPU (nvidia-smi) + static import scan of the
entrypoints + packages added by add_package known fixes -> EnvPlan and image tag
reproducer/<run name>:<plan hash>. prepare_env stores the plan as env_plan evidence (authority
rule), the plan's assumptions as Assumption events for OPEN unknowns, and writes
<out>/env/<hash>.Dockerfile. build_env_image builds it (cached if the tag exists).
Repo code never runs on the host. The CLI `env` command and the setup graph both use these.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reproducer.domain.contracts import EnvSpec
from reproducer.domain.env_rules import (
    Deviation,
    EnvPlan,
    GpuInfo,
    env_plan_to_evidence,
    exact_pins,
    freeze_date,
    plan_environment,
    render_dockerfile,
    resolver_pip_for,
)
from reproducer.domain.evidence import Evidence, canonical_json, make_evidence
from reproducer.domain.import_scan import (
    ImportedPackage,
    ImportScan,
    normalize_pip_name,
    third_party_imports,
)
from reproducer.domain.pins import (
    canonical,
    file_pins,
    merge_pins,
    pin_conflict_evidence,
)
from reproducer.domain.unknowns import (
    Assumption,
    UnknownState,
    fold_unknowns,
    unknown_id_for,
)
from reproducer.graph.nodes.subtasks import (
    SUBTASK_META_KEYS,
    citable_text,
    subtask_code_version,
)
from reproducer.providers.docker_runner import (
    BuildResult,
    build_image,
    image_size_bytes,
    image_tag,
    installed_packages,
    pip_check,
)
from reproducer.providers.git import CloneError, commit_date_utc, list_files, read_text
from reproducer.providers.gpu import query_gpu
from reproducer.providers.pypi import release_upload_time, release_url
from reproducer.providers.repeats import repeat_group
from reproducer.providers.store import RunStore, UnknownEventT
from reproducer.rules.known_fixes import fold_fix_state


@dataclass(frozen=True)
class PlannedEnv:
    plan: EnvPlan
    gpu: GpuInfo | None
    spec_evidence: Evidence
    scan: ImportScan
    tag: str
    # pin_conflict evidence (subtask A vs a requirement file; the file won), written by
    # prepare_env; ids of the '#parsed' / env_deviation evidence the plan used (env_plan links)
    pin_conflicts: tuple[Evidence, ...] = ()
    used_ids: tuple[str, ...] = ()

    @property
    def digest(self) -> str:
        return self.tag.rsplit(":", 1)[1]


PlanEnvFn = Callable[[Path, bool], PlannedEnv]


def stored_env_spec(store: RunStore) -> Evidence:
    evidence = store.load_evidence()
    specs = [e for e in evidence.values() if e.kind == "env_spec" and e.locator == "subtask:A"]
    if not specs:
        raise ValueError(f"no EnvSpec (subtask A) in {store.root}; run `configure` first")
    # records made by other env-rules / pin code are stale (subtask_code_version): when one
    # by the current code exists, only those count and the newest of them is used (this
    # run's subtask A); records without a version (older stores) count only if none has one
    current = subtask_code_version("A")
    versions = {e.content.get("code_version") for e in specs}
    if current in versions:
        specs = [e for e in specs if e.content.get("code_version") == current]
        newest = canonical_json({k: v for k, v in specs[-1].content.items()
                                 if k not in SUBTASK_META_KEYS})  # fmt: skip
        specs = [
            e
            for e in specs
            if canonical_json({k: v for k, v in e.content.items() if k not in SUBTASK_META_KEYS})
            == newest
        ]
    elif versions - {None}:
        raise ValueError(f"subtask A output in {store.root} is stale (made by other env / pin "
                         f"rules: {sorted(str(v) for v in versions - {None})} != {current}); "
                         "run `configure` again")  # fmt: skip
    # the same EnvSpec stored again with other node metadata (gate_attempts, evicted) is one
    # spec, as an identical record is (content-hash dedupe): the first stored one is used
    unique: dict[tuple[str, str], Evidence] = {}
    for e in specs:
        data = {k: v for k, v in e.content.items() if k not in SUBTASK_META_KEYS}
        unique.setdefault((e.source, canonical_json(data)), e)
    specs = list(unique.values())
    sources = {e.source for e in specs}
    if len(sources) > 1 or len(specs) > 1:
        raise ValueError(f"{len(specs)} EnvSpecs stored ({sorted(sources)}); expected exactly one")
    return specs[0]


_EXACT_VERSION = re.compile(r"^\d+(?:\.\d+)*(?:[a-z]+\d*)?(?:\.post\d+)?$")


def stated_exact(env: EnvSpec, pip_packages: Sequence[str]) -> list[tuple[str, str]]:
    """(name, version) of every exact version the repo states: the env spec's packages with
    a plain version (torch included, though the base image provides it), then the exact pins
    of the pip install (env deviations, known fixes), each once."""
    out: dict[str, tuple[str, str]] = {}
    for f in env.packages:
        if f.version and _EXACT_VERSION.match(f.version.strip().lstrip("=")):
            out.setdefault(canonical(f.name), (f.name, f.version.strip().lstrip("=")))
    for name, version in exact_pins(pip_packages):
        out[canonical(name)] = (name, version)
    return list(out.values())


# the PyPI date fetcher plan_env uses by default (tests replace it: no network in unit tests)
RELEASE_DATE: Callable[[str, str], str | None] = release_upload_time


def pin_release_dates(
    store: RunStore,
    evidence: Mapping[str, Evidence],
    pins: Sequence[tuple[str, str]],
    source: str,
    fetch: Callable[[str, str], str | None],
) -> dict[str, str | None]:
    """ "<name>==<version>" -> PyPI upload date of each exact pin: the stored pypi_release
    evidence, else fetched (our host code) and stored; None when PyPI cannot say."""
    stored = {
        (canonical(str(ev.content.get("package"))), str(ev.content.get("version"))): ev
        for ev in evidence.values() if ev.kind == "pypi_release"
    }  # fmt: skip
    out: dict[str, str | None] = {}
    for name, version in pins:
        ev = stored.get((canonical(name), version))
        if ev is None:
            when = fetch(name, version)
            if when is not None:
                ev = make_evidence(
                    kind="pypi_release", source=source, locator=f"pypi:{name}=={version}",
                    content={"package": name, "version": version, "upload_time": when,
                             "url": release_url(name, version)},
                    confidence="observed", authority="execution",
                )  # fmt: skip
                store.append_evidence(ev)
        out[f"{name}=={version}"] = None if ev is None else str(ev.content["upload_time"])
    return out


def plan_env(
    out: Path,
    cpu_only: bool,
    *,
    gpu_query: Callable[[], GpuInfo | None] = query_gpu,
    release_date: Callable[[str, str], str | None] | None = None,
) -> PlannedEnv:
    """Deterministic: stored EnvSpec + live GPU + import scan of <out>/repo -> plan and tag
    (+ the stored PyPI upload dates of the exact pins; a missing one is fetched once by
    release_date, default providers/pypi.release_upload_time, and stored)."""
    release_date = release_date or globals()["RELEASE_DATE"]
    store = RunStore(out)
    evidence = store.load_evidence()
    spec_ev = stored_env_spec(store)
    # the same source text subtask A was validated against (py files are digests: "head")
    texts = {i: citable_text(evidence[i]) for i in spec_ev.links if i in evidence}
    env = EnvSpec.model_validate(
        {k: v for k, v in spec_ev.content.items() if k not in SUBTASK_META_KEYS},
        context={
            "texts": texts,
            "evidence_ids": frozenset(texts),
            "aliases": {},
            "evidence_kinds": {i: evidence[i].kind for i in texts},
            "allowed_unknowns": frozenset(u["name"] for u in spec_ev.content["unknowns"]),
        },
    )
    # code-parsed requirement pins win over subtask A (domain/pins.py)
    pins = file_pins(evidence.values(), spec_ev.source)
    env, conflicts = merge_pins(env, pins)
    conflict_ev = tuple(pin_conflict_evidence(c, source=spec_ev.source,
                                              spec_evidence_id=spec_ev.evidence_id)
                        for c in conflicts)  # fmt: skip
    # package versions changed after an observed failure (env_deviation, data stage)
    devs = env_deviations(evidence.values(), spec_ev.source)
    if devs:
        by_key = {canonical(f.name): f for f in env.packages}
        packages = list(env.packages)
        for key, dev in devs.items():
            used = str(dev.content["used"])
            if key in by_key:
                packages[packages.index(by_key[key])] = by_key[key].model_copy(
                    update={"version": used}
                )
            else:
                packages.append(_fact(str(dev.content["package"]), used))
            # the probe-tested versions of packages the repo leaves unpinned (pyarrow, ...)
            for name, version in dict(dev.content.get("resolved") or {}).items():
                k = canonical(name)
                pin = pins.get(k)
                if pin is not None and pin.exact:
                    continue  # the repo's own pin is kept
                cur = next((f for f in packages if canonical(f.name) == k), None)
                if cur is None:
                    packages.append(_fact(name, str(version)))
                else:
                    packages[packages.index(cur)] = cur.model_copy(update={"version": str(version)})
        env = env.model_copy(update={"packages": tuple(packages)})
    repo_dir = out / "repo"
    files = {
        f.path: (read_text(repo_dir, f.path)[0] if f.path.endswith((".py", ".ipynb")) else "")
        for f in list_files(repo_dir)
        if not f.is_symlink
    }
    entry_paths = sorted(
        {
            str(ep["path"])
            for e in evidence.values()
            if e.kind == "entrypoints" and e.source == spec_ev.source
            for ep in e.content.get("entrypoints", [])
        }
    )
    scan = third_party_imports({p: files[p] for p in entry_paths if p in files}, files)
    # packages added by known fixes (add_package), in the order they were written
    fixes = fold_fix_state(e for e in evidence.values() if e.source == spec_ev.source)
    extra = tuple(
        ImportedPackage(pip_name=pkg, module=pkg, path="known_fix")
        for pkg in fixes.packages
        if normalize_pip_name(pkg) not in {normalize_pip_name(p.pip_name) for p in scan.packages}
    )
    if extra:
        scan = scan.model_copy(update={"packages": (*scan.packages, *extra)})
    gpu = gpu_query()
    plan = plan_environment(env, gpu, cpu_only=cpu_only, imports=scan.packages)
    if devs:
        plan = plan.model_copy(update={"deviations": (*plan.deviations, *(
            Deviation(field=f"package:{d.content['package']}", stated=str(d.content["pinned"]),
                      chosen=str(d.content["used"]), reason=str(d.content["reason"]),
                      rule_source=(f"evidence:{d.evidence_id}",))
            for d in devs.values()))})  # fmt: skip
    # date-matched resolution: the freeze date = the newest exact pin's PyPI upload date,
    # capped at the commit date (UTC); each pin's date is pypi_release evidence
    pip_for = resolver_pip_for(plan.python)
    if pip_for is not None and plan.pip_packages:
        try:
            commit = commit_date_utc(repo_dir)
        except CloneError:
            commit = None  # not a git checkout (tests, odd stores): plain resolution
        if commit is not None:
            dates = pin_release_dates(store, evidence, stated_exact(env, plan.pip_packages),
                                      spec_ev.source, release_date)  # fmt: skip
            cutoff, source = freeze_date(dates, commit)
            plan = plan.model_copy(update={
                "resolve_cutoff": cutoff, "resolver_pip": pip_for, "freeze_source": source,
                "freeze_cap": commit,
            })  # fmt: skip
    if any(p.endswith(".ipynb") for p in entry_paths):  # papermill + ipykernel, ours
        plan = plan.model_copy(update={"notebook_runner": True})
    # a repeat store builds under its group's name: the repeats reuse the same image
    used = tuple(dict.fromkeys([*(p.evidence_id for p in pins.values()),
                                *(d.evidence_id for d in devs.values())]))  # fmt: skip
    return PlannedEnv(
        plan, gpu, spec_ev, scan, image_tag(plan, repeat_group(out).lower()), conflict_ev, used
    )


def _fact(name: str, version: str) -> Any:
    from reproducer.domain.contracts import PackageFact

    return PackageFact.model_construct(
        name=name, version=version, citation=None, source="repo_file"
    )


def env_deviations(evidence: Any, source: str) -> dict[str, Evidence]:
    """canonical package -> the newest env_deviation evidence of `source`."""
    out: dict[str, Evidence] = {}
    for ev in evidence:
        if ev.kind == "env_deviation" and ev.source == source:
            out[canonical(str(ev.content.get("package")))] = ev
    return out


def env_assumption_events(
    plan: EnvPlan,
    plan_evidence_id: str,
    events: Sequence[UnknownEventT],
    unknowns: Mapping[str, UnknownState],
) -> list[Assumption]:
    """One Assumption (evidence_id = the env_plan evidence) per plan assumption whose name is an
    OPEN unknown. Names never opened (or already resolved) and value-less assumptions
    ("unpinned:<pkg>") are skipped; an identical Assumption already in events is not repeated.
    Never resolves anything."""
    seen = {(e.unknown_id, e.value, e.evidence_id) for e in events if isinstance(e, Assumption)}
    out: list[Assumption] = []
    for a in plan.assumptions:
        uid = unknown_id_for(a.name)
        state = unknowns.get(uid)
        if a.value is None or state is None or state.status != "open":
            continue
        if (uid, a.value, plan_evidence_id) in seen:
            continue
        seen.add((uid, a.value, plan_evidence_id))
        out.append(Assumption(unknown_id=uid, value=a.value, evidence_id=plan_evidence_id))
    return out


@dataclass(frozen=True)
class PreparedEnv:
    planned: PlannedEnv
    evidence: Evidence  # env_plan
    written: bool  # False: the same env_plan evidence was already stored
    assumed: tuple[Assumption, ...]  # Assumption events written now
    assumed_names: tuple[str, ...]  # unknown name of each assumed event
    dockerfile: str
    dockerfile_path: Path


def prepare_env(
    out: Path, store: RunStore, pe: PlannedEnv, *, assumptions: bool = True
) -> PreparedEnv:
    """Store the env_plan evidence (+ Assumption events for open unknowns unless
    assumptions=False) and write <out>/env/<hash>.Dockerfile."""
    ev = env_plan_to_evidence(
        pe.plan,
        pe.spec_evidence.source,
        links=(pe.spec_evidence.evidence_id, *pe.used_ids),
        gpu=pe.gpu,
    )
    for c in pe.pin_conflicts:
        store.append_evidence(c)
    written = store.append_evidence(ev)
    assumed: list[Assumption] = []
    names: list[str] = []
    if assumptions:
        events = store.load_events()
        unknowns = fold_unknowns(events, store.load_evidence())
        assumed = env_assumption_events(pe.plan, ev.evidence_id, events, unknowns)
        for event in assumed:
            store.append_event(event)
            names.append(unknowns[event.unknown_id].name)
    dockerfile = render_dockerfile(pe.plan)
    env_dir = out / "env"
    env_dir.mkdir(parents=True, exist_ok=True)
    path = env_dir / f"{pe.digest}.Dockerfile"
    path.write_text(dockerfile)
    return PreparedEnv(pe, ev, written, tuple(assumed), tuple(names), dockerfile, path)


def build_env_image(
    out: Path,
    prep: PreparedEnv,
    *,
    build_timeout: float,
    builder: Callable[..., BuildResult] = build_image,
    size_of: Callable[[str], int | None] = image_size_bytes,
) -> tuple[BuildResult, int | None]:
    """Build the prepared Dockerfile (cached if the tag exists); (result, size or None)."""
    pe = prep.planned
    result = builder(
        prep.dockerfile,
        pe.tag,
        timeout_s=build_timeout,
        log_path=out / "env" / f"build-{pe.digest}.log",
    )
    return result, (size_of(pe.tag) if result.ok else None)


def new_pip_problems(output: str, base_output: str) -> list[str]:
    """pip check lines of the image that the base image does not already have."""
    base = {ln.strip() for ln in base_output.splitlines()}
    return [ln.strip() for ln in output.splitlines()
            if ln.strip() and ln.strip() not in base
            and not ln.lower().startswith("no broken requirements")]  # fmt: skip


def freeze_content(plan: EnvPlan) -> dict[str, Any]:
    """The freeze date's provenance for env_resolution records."""
    src = plan.freeze_source
    return {"freeze_date": plan.resolve_cutoff,
            "freeze_pin": src[4:] if src and src.startswith("pin:") else None,
            "date_source": "pin" if src and src.startswith("pin:") else src,
            "freeze_cap": plan.freeze_cap}  # fmt: skip


def env_resolution_evidence(pe: PlannedEnv, plan_id: str, packages: Mapping[str, str],
                            pip_check: Mapping[str, Any] | None = None) -> Evidence:  # fmt: skip
    return make_evidence(
        kind="env_resolution", source=pe.spec_evidence.source, locator=f"env_resolution:{pe.tag}",
        content={"image": pe.tag, "cutoff": pe.plan.resolve_cutoff, "date_matched": True,
                 **freeze_content(pe.plan),
                 "resolver_pip": pe.plan.resolver_pip, "pip": packages.get("pip"),
                 "packages": dict(sorted(packages.items())),
                 "pip_check": dict(pip_check or {})},
        confidence="observed", authority="execution", links=(plan_id,),
    )  # fmt: skip


def cleanup_workdir(workdir: Path, *, keep: bool) -> None:
    """Delete a per-run working copy after its container run unless keep (--keep-workdir).
    Only the copy is removed: run logs and the /out dir live next to it and are always kept."""
    if not keep:
        shutil.rmtree(workdir, ignore_errors=True)


# --- graph node ------------------------------------------------------------------------------


@dataclass(frozen=True)
class EnvSummary:
    """One env node run, for the reproduce summary."""

    image: str
    base_image: str
    torch: str | None
    python: str | None
    cuda: str | None
    pip: tuple[str, ...]
    deviations: tuple[str, ...]
    assumptions: tuple[str, ...]
    cached: bool
    ok: bool
    build_s: float
    log: str | None
    packages_from_fixes: tuple[str, ...] = ()
    unpinned: tuple[str, ...] = ()  # packages left unpinned (value-less "unpinned:<pkg>")


def _unpinned(a: Any) -> bool:
    return a.value is None and a.name.startswith("unpinned:")


def env_node(state: Mapping[str, Any], deps: Mapping[str, Any]) -> dict[str, Any]:
    """Plan + store + build. deps: store, plan_env(out, cpu_only), build_image, image_size.
    Failure (no EnvSpec, build failed) -> env_ok False, setup_status env_failed.
    env_builds counts the passes that reached the image builder (a planning failure
    builds nothing and leaves it unchanged)."""
    out = Path(state["out_dir"])
    store = deps["store"]
    try:
        pe = deps["plan_env"](out, bool(state.get("cpu_only", False)))
    except (ValueError, OSError) as e:
        return {"env_ok": False, "env_builds": state.get("env_builds", 0),
                "setup_status": "env_failed", "stop_reason": "env_failed",
                "stop_detail": str(e)}  # fmt: skip
    builds = state.get("env_builds", 0) + 1
    prep = prepare_env(out, store, pe)
    result, _ = build_env_image(
        out,
        prep,
        build_timeout=float(state.get("build_timeout_s", 3600)),
        builder=deps["build_image"],
        size_of=deps["image_size"],
    )
    plan = pe.plan
    check_failed: str | None = None
    if result.ok and plan.resolve_cutoff is not None:  # what the cutoff resolved to
        pkgs = dict(deps.get("image_packages", installed_packages)(pe.tag))
        check = deps.get("pip_check", pip_check)
        ok, out_ = check(pe.tag)
        base_check = deps.get("pip_check", lambda image: pip_check(image, pull=True))
        base_ok, base_out = (True, "") if ok else base_check(plan.base_image)
        new = new_pip_problems(out_, base_out) if not ok else []
        store.append_evidence(env_resolution_evidence(
            pe, prep.evidence.evidence_id, pkgs,
            pip_check={"ok": not new, "output": out_, "base_image_output": base_out,
                       "new_problems": new}))  # fmt: skip
        if new:  # a broken resolution is a failed build, with the evidence above
            check_failed = "pip check: " + "; ".join(new)[:500]
    summary = EnvSummary(
        image=pe.tag,
        base_image=plan.base_image,
        torch=plan.torch,
        python=plan.python,
        cuda=plan.cuda,
        pip=tuple(plan.pip_packages),
        deviations=tuple(
            f"{d.field} {d.stated} -> {d.chosen}: {d.reason}" for d in plan.deviations
        ),
        assumptions=tuple(
            f"{a.name} = {a.value}: {a.reason}" for a in plan.assumptions if not _unpinned(a)
        ),
        unpinned=tuple(a.name.split(":", 1)[1] for a in plan.assumptions if _unpinned(a)),
        cached=result.cached,
        ok=result.ok,
        build_s=result.duration_s,
        log=str(result.log_path) if result.log_path is not None else None,
        packages_from_fixes=tuple(p.pip_name for p in pe.scan.packages if p.path == "known_fix"),
    )
    update: dict[str, Any] = {
        "env_plan": plan,
        "image_tag": pe.tag,
        "env_builds": builds,
        "env_log": [summary],
        "env_ok": result.ok,
    }
    if not result.ok:
        update.update(setup_status="env_failed", stop_reason="env_failed",
                      stop_detail=f"image build failed (see {result.log_path})")  # fmt: skip
    elif check_failed is not None:
        update.update(env_ok=False, setup_status="env_failed", stop_reason="env_failed",
                      stop_detail=f"image built but {check_failed}")  # fmt: skip
    return update
