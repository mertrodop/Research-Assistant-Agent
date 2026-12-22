"""data node: provision the spec datasets and prove the read-only mount (no LLM, no repo code).

scan_data: torchvision dataset calls of the repo (ast; stored as '<path>#dataset_calls'),
selected = spec datasets that the scan also found and the registry knows. provision: makes
sure they are in the shared cache (check with --network none; download only by our trusted
script in the env image) and stores dataset_cache evidence. resolve_mounts: the read-only
mount plan and the dataset_source Unknown (resolved only with verified cache evidence).
sandbox_proof: our own read-back script in a network-none sandbox with the mount.
The CLI `data` command and the setup graph both use these.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reproducer.domain.contracts import ReproSpec
from reproducer.domain.data_plan import (
    DATASET_SOURCE_UNKNOWN,
    KNOWN_DATASETS,
    DataMount,
    DataMountPlan,
    DatasetSelection,
    DatasetSourceDecision,
    container_root,
    dataset_cache_evidence,
    decide_dataset_source,
    plan_data_mounts,
    registry_name_for_class,
    select_datasets,
)
from reproducer.domain.data_scan import (
    DatasetCallScan,
    dataset_calls_evidence,
    find_dataset_calls,
    load_dataset_calls,
)
from reproducer.domain.env_rules import EnvPlan
from reproducer.domain.evidence import Evidence, make_evidence
from reproducer.domain.hf_assets import (
    HF_DATASET_UNKNOWN,
    HF_MODEL_UNKNOWN,
    HfAsset,
    assets_of,
    hf_asset_evidence,
    pinned_revisions,
    processed_dirs,
    stored_scan,
)
from reproducer.domain.pins import file_pins
from reproducer.domain.unknowns import UnknownOpened, fold_unknowns, resolve, unknown_id_for
from reproducer.graph.nodes.env import cleanup_workdir, freeze_content
from reproducer.providers.datasets import DatasetStatus, data_cache_dir, ensure_datasets
from reproducer.providers.docker_runner import (
    HF_HOME_CONTAINER,
    RunResult,
    installed_packages,
    new_run_dir,
    run_container,
)
from reproducer.providers.git import list_files, read_text
from reproducer.providers.hf import (
    DATASETS_OFFLINE_CANDIDATES,
    HUB_DIR,
    PARQUET_REF,
    HfDownload,
    Prepared,
    Probe,
    download_asset,
    ensure_prepare_image,
    has_loading_script,
    hf_cache_dir,
    image_versions,
    parquet_conversion,
    prepare_dataset,
    probe_offline,
)
from reproducer.providers.store import RunStore

Warn = Callable[[str], None]


def _no_warn(msg: str) -> None:
    pass


def latest_repo_evidence(store: RunStore) -> tuple[str, dict[str, Evidence]]:
    """Evidence of the most recently stored inventory's source (repo@commit) only."""
    evidence = store.load_evidence()
    invs = [ev for ev in evidence.values() if ev.kind == "repo_file" and ev.locator == "inventory"]
    if not invs:
        raise ValueError(f"no inventory evidence in {store.evidence_path}; run `inventory` first")
    source = invs[-1].source
    return source, {k: ev for k, ev in evidence.items() if ev.source == source}


def scan_dataset_calls(
    out: Path,
    store: RunStore,
    source: str,
    evidence: Mapping[str, Evidence],
    warn: Warn = _no_warn,
) -> tuple[DatasetCallScan, str]:
    """Scan the clone's .py files (full text) when the clone exists: deterministic for its
    commit (patches never touch the clone), so a scanner fix reaches stored runs; the same
    result has the same evidence ids (nothing new is appended). Without a clone: the stored
    '#dataset_calls' evidence if any, else the stored .py heads. New scan evidence is
    appended to the store (load_dataset_calls reads the newest record per path)."""
    repo_dir = out / "repo"
    if not repo_dir.is_dir():
        stored = load_dataset_calls(evidence, source)
        if stored is not None:
            return stored, "stored evidence"
    observed = {
        str(ev.content.get("path", ev.locator)): ev
        for ev in evidence.values()
        if ev.kind == "repo_file" and ev.confidence == "observed" and "#" not in ev.locator
    }
    texts: dict[str, str] = {}
    if repo_dir.is_dir():
        origin = "clone"
        for f in list_files(repo_dir):
            if f.path.endswith(".py") and not f.is_symlink:
                try:
                    texts[f.path] = read_text(repo_dir, f.path)[0]
                except (ValueError, OSError) as e:
                    warn(f"warning: skipped {f.path}: {e}")
    else:
        origin = "stored heads"
        texts = {
            p: ev.content["head"]
            for p, ev in observed.items()
            if p.endswith(".py") and isinstance(ev.content.get("head"), str)
        }
    scan = find_dataset_calls(texts)
    links = {p: observed[p].evidence_id for p in texts if p in observed}
    for ev in dataset_calls_evidence(scan, source, links):
        store.append_evidence(ev)
    return scan, origin


def spec_datasets(store: RunStore, spec_path: str | None) -> list[str]:
    if spec_path is not None:
        spec = ReproSpec.model_validate_json(Path(spec_path).read_text(encoding="utf-8"))
        return list(spec.datasets)
    claims = [ev for ev in store.load_evidence().values() if ev.kind == "paper_claim"]
    if not claims:
        raise ValueError(f"no paper_claim evidence in {store.root}; pass --spec")
    return list(dict.fromkeys(str(ev.content["dataset"]) for ev in claims))


def sandbox_proof_code(names: Sequence[str], root: str) -> str:
    """Our own read-back script: test-split length of each dataset (download=False), then a
    write attempt on the read-only mount. No repo code or strings."""
    lens = ", ".join(
        f"len(d.{KNOWN_DATASETS[n].cls}({root!r}, "
        + ", ".join(f"{k}={v!r}" for k, v in KNOWN_DATASETS[n].splits[-1].items())
        + ", download=False))"
        for n in names
    )
    return (
        f"import torchvision.datasets as d; print({lens})\n"
        "try:\n"
        f"    open({(root + '/reproducer_write_probe')!r}, 'w'); print('DATA_WRITABLE')\n"
        "except OSError as e:\n"
        "    print('DATA_RO', type(e).__name__)\n"
    )


def update_dataset_source(
    store: RunStore,
    decision: DatasetSourceDecision,
    plan: DataMountPlan,
    scan_evidence: Sequence[Evidence],
) -> str:
    """Resolve the dataset_source Unknown (via resolve(), resolver = the dataset_cache
    evidence) iff decision.value is set; otherwise it stays open (opened here, linked to the
    scan evidence, if a root is unresolved and it never was). Returns a status line."""
    events = store.load_events()
    evidence = store.load_evidence()
    uid = unknown_id_for(DATASET_SOURCE_UNKNOWN)
    unknowns = fold_unknowns(events, evidence)
    state = unknowns.get(uid)
    if decision.value is None:
        why = "; ".join(decision.reasons)
        if state is None and plan.unresolved:
            bad = {u.call.split(":", 1)[0] for u in plan.unresolved}
            ev = next(e for e in scan_evidence if e.locator.split("#", 1)[0] in bad)
            store.append_event(
                UnknownOpened(
                    unknown_id=uid, name=DATASET_SOURCE_UNKNOWN, evidence_id=ev.evidence_id
                )
            )
            return f"opened ({why})"
        return f"{'not opened' if state is None else state.status} ({why})"
    if state is None:
        return "not opened (nothing to resolve)"
    if state.status == "resolved":
        return f"resolved = {state.value!r} (already)"
    opened = next(e for e in events if isinstance(e, UnknownOpened) and e.unknown_id == uid)
    assert decision.resolver is not None
    store.append_event(resolve(opened, evidence[decision.resolver], decision.value))
    return f"resolved = {decision.value!r} by {decision.resolver[:12]}"


def disk_usage(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())


# --- phases (the CLI prints between them) ----------------------------------------------------


@dataclass(frozen=True)
class DataScan:
    source: str
    scan: DatasetCallScan
    origin: str
    spec_datasets: tuple[str, ...]
    selection: DatasetSelection


def scan_data(
    out: Path, store: RunStore, datasets: Sequence[str], warn: Warn = _no_warn
) -> DataScan:
    source, evidence = latest_repo_evidence(store)
    scan, origin = scan_dataset_calls(out, store, source, evidence, warn)
    return DataScan(source, scan, origin, tuple(datasets), select_datasets(datasets, scan.calls))


DataCheck = str  # scan | image | provision | verify | sandbox_proof | hf


def data_stage_failed_evidence(
    *,
    source: str,
    check: DataCheck,
    detail: str,
    datasets: Sequence[str] = (),
    missing: bool = False,
    pattern: str | None = None,
    models: Sequence[str] = (),
) -> Evidence:
    """data_stage_failed (authority execution, observed): the check that failed, the datasets
    it concerns and, when a dataset is missing or unverified (missing), failure_pattern
    missing_data_path (a missing external resource: the ledger blocks its claims). `at` makes
    each failure its own record (file order decides the newest stage outcome)."""
    content: dict[str, Any] = {
        "check": check, "datasets": list(datasets), "detail": detail[:500],
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }  # fmt: skip
    if missing:
        content["failure_pattern"] = "missing_data_path"
    if pattern is not None:  # e.g. gated_model_access (a missing external resource: blocks)
        content["failure_pattern"] = pattern
    if models:
        content["models"] = list(models)
    return make_evidence(kind="data_stage_failed", source=source,
                         locator=f"data_stage_failed:{check}", content=content,
                         confidence="observed", authority="execution")  # fmt: skip


def unverified(prov: Sequence[Provisioned]) -> tuple[list[str], str]:
    """(names, detail) of the provisioned datasets that are missing / not verified."""
    bad = [p for p in prov if not p.status.verified]
    return [p.name for p in bad], "; ".join(
        f"{p.name} {p.status.state} verified=False" + (f" error={p.status.error}"
                                                        if p.status.error else "")
        for p in bad
    )  # fmt: skip


@dataclass(frozen=True)
class Provisioned:
    name: str
    status: DatasetStatus
    evidence: Evidence | None  # dataset_cache (verified only)
    written: bool


def provision(
    store: RunStore,
    selected: Sequence[str],
    image: str,
    *,
    log_dir: Path,
    timeout_s: float,
    ensure: Callable[..., dict[str, DatasetStatus]] = ensure_datasets,
) -> list[Provisioned]:
    """ensure_datasets + dataset_cache evidence for each verified dataset. ValueError for
    names outside the registry."""
    statuses = ensure(selected, image, log_dir=log_dir, timeout_s=timeout_s)
    out: list[Provisioned] = []
    for n, st in statuses.items():
        if not st.verified:
            out.append(Provisioned(n, st, None, False))
            continue
        ev = dataset_cache_evidence(
            name=n, files=st.files, verified=True, split_sizes=st.split_sizes,
            source=f"data-cache@{image}",
        )  # fmt: skip
        out.append(Provisioned(n, st, ev, store.append_evidence(ev)))
    return out


def resolve_mounts(
    store: RunStore, ds: DataScan, provisioned: Sequence[Provisioned], cache: Path
) -> tuple[DataMountPlan, str]:
    """(mount plan of the verified selected datasets, dataset_source status line)."""
    verified = {p.name for p in provisioned if p.status.verified}
    plan = plan_data_mounts(
        ds.scan.calls, [n for n in ds.selection.selected if n in verified], str(cache)
    )
    scan_ev = [
        e for e in store.load_evidence().values()
        if e.source == ds.source and e.locator.endswith("#dataset_calls")
    ]  # fmt: skip
    decision = decide_dataset_source(
        ds.spec_datasets,
        ds.scan.calls,
        (e for e in store.load_evidence().values() if e.kind == "dataset_cache"),
    )
    return plan, update_dataset_source(store, decision, plan, scan_ev)


@dataclass(frozen=True)
class ProofResult:
    result: RunResult
    log: str
    target: str
    passed: bool


def sandbox_proof(
    image: str,
    names: Sequence[str],
    plan: DataMountPlan,
    cache: Path,
    *,
    data_dir: Path,
    timeout_s: float,
    runner: Callable[..., RunResult] = run_container,
) -> ProofResult:
    """Our read-back script, network none, cache mounted read-only at the first target, in a
    fresh EMPTY workdir (no repo code). Passed iff exit 0 and the mount is read-only."""
    target = plan.mounts[0].container
    run_dir = new_run_dir(data_dir, "proof")  # unique, created once, by us
    workdir = run_dir / "work"
    workdir.mkdir()  # empty: no repo code in the proof
    try:
        result = runner(
            image,
            ["python", "-I", "-c", sandbox_proof_code(names, target)],
            workdir=workdir,
            out_dir=run_dir / "out",
            data_mounts={str(cache): target},
            gpu=False,
            timeout_s=timeout_s,
            log_path=run_dir / "run.log",
            name=f"reproducer-data-{run_dir.name}",
        )
    finally:
        cleanup_workdir(workdir, keep=False)
    log = result.log_path.read_text(errors="replace").rstrip()
    return ProofResult(result, log, target, result.exit_code == 0 and "DATA_RO" in log)


# --- mount plan / roots for smoke ------------------------------------------------------------


HF_HUB_CONTAINER = HF_HOME_CONTAINER + "/hub"  # the host HF cache's hub/, read-only


def hf_mounts(store: RunStore, env: Mapping[str, str] | None = None) -> list[DataMount]:
    """Read-only mounts of the host HF cache when the store holds hf_asset evidence (assets
    downloaded by our code, pinned): hub/ at HF_HUB_CONTAINER and each prepared dataset's
    processed dir at HF_HOME/datasets/<dir> (the datasets/ dir itself stays writable in the
    run's HOME: `datasets` writes lock files there)."""
    evidence = store.load_evidence().values()
    revs = pinned_revisions(evidence)
    if not revs:
        return []
    cache = hf_cache_dir(store.root, env)
    calls = tuple(f"hf {k}@{v[:12]}" for k, v in revs.items())
    out = [DataMount(container=HF_HUB_CONTAINER, host=str(cache / HUB_DIR), calls=calls)]
    for d in processed_dirs(evidence):
        out.append(DataMount(container=f"{HF_HOME_CONTAINER}/datasets/{d}",
                             host=str(cache / "datasets" / d),
                             calls=(f"hf dataset {d}",)))  # fmt: skip
    return out


def with_hf(
    plan: DataMountPlan, store: RunStore, env: Mapping[str, str] | None = None
) -> DataMountPlan:
    ms = hf_mounts(store, env)
    return plan if not ms else plan.model_copy(update={"mounts": (*plan.mounts, *ms)})


def answered_hf_ids(store: RunStore) -> dict[str, str]:
    """hf_model_id / hf_dataset_id values a human answered (resolved Unknowns)."""
    states = fold_unknowns(store.load_events(), store.load_evidence())
    return {st.name: str(st.value) for st in states.values()
            if st.name in (HF_MODEL_UNKNOWN, HF_DATASET_UNKNOWN) and st.status == "resolved"
            and st.value}  # fmt: skip


@dataclass(frozen=True)
class HfProvisioned:
    downloads: tuple[HfDownload, ...]
    reused: tuple[str, ...]  # "<kind>:<id>@<sha>" already in the cache (downloaded once)
    deviations: tuple[Evidence, ...] = ()  # env_deviation written now: the image is rebuilt

    @property
    def gated(self) -> list[HfDownload]:
        return [d for d in self.downloads if d.status == "gated"]

    @property
    def failed(self) -> list[HfDownload]:
        return [d for d in self.downloads if d.status in ("not_found", "failed")]


def _version_tuple(v: str) -> tuple[int, ...]:
    out = []
    for part in v.split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def offline_probe_evidence(a: HfAsset, revision: str, image: str, versions: Mapping[str, str],
                           probe: Probe, source: str) -> Evidence:  # fmt: skip
    return make_evidence(
        kind="dataset_offline_probe", source=source,
        locator=f"hf:{a.repo_id}@{revision[:12]}#offline:datasets-{versions.get('datasets')}",
        content={"repo_id": a.repo_id, "config": a.config, "revision": revision,
                 "datasets_version": probe.datasets_version or versions.get("datasets"),
                 "image": image, "ok": probe.ok, "error": probe.error},
        confidence="observed", authority="execution",
    )  # fmt: skip


def env_deviation_evidence(package: str, pinned: str, used: str, reason: str,
                           error_evidence_id: str, tried: Sequence[str],
                           source: str, resolved: Mapping[str, str] | None = None
                           ) -> Evidence:  # fmt: skip
    """resolved: versions of the packages the repo leaves unpinned (pyarrow, fsspec, ...) in
    the image whose probe passed; the env plan pins those it does not pin itself."""
    content: dict[str, Any] = {"package": package, "pinned": pinned, "used": used,
                               "reason": reason, "error_evidence_id": error_evidence_id,
                               "tried": list(tried)}  # fmt: skip
    if resolved:
        content["resolved"] = dict(sorted(resolved.items()))
    return make_evidence(
        kind="env_deviation", source=source, locator=f"env_deviation:{package}",
        content=content,
        confidence="derived", authority="rule", links=(error_evidence_id,),
    )  # fmt: skip


def provision_hf(
    store: RunStore, source: str, cache: Path, download: Callable[..., HfDownload],
    env: Mapping[str, str] | None = None, prepare: Callable[..., Prepared] | None = None,
    image: str | None = None, log_dir: Path | None = None,
    versions: Callable[[str], Mapping[str, str]] | None = None,
    prepare_image: Callable[[Mapping[str, str]], str] | None = None,
    parquet: Callable[[str], str | None] | None = None,
    probe: Callable[..., Probe] | None = None,
    pins: Mapping[str, str] | None = None,
    candidates: Sequence[str] = DATASETS_OFFLINE_CANDIDATES,
) -> HfProvisioned:  # fmt: skip
    """Download every HF asset the repo (or a human answer) names, once: an asset with an
    hf_asset record whose snapshot (and processed dirs) are still in the cache is reused.
    A dataset is then prepared (processed cache, our script, no token) when `prepare` is
    given - in the CLEAN prepare image built from the repo image's datasets / pyarrow /
    huggingface_hub / fsspec versions (`versions(image)`, `prepare_image(versions)`), never in
    the repo image - and loaded offline there as the repo would (`probe`; dataset_offline_probe
    evidence, observed). Only when that offline load FAILS (a failed prepare is not a reason:
    it stops the dataset with its error): datasets versions from `candidates` above
    the repo's pin are tried in ascending order (prepare image with that datasets and the
    repo's huggingface-hub (its pin, else the repo image's resolved version), dropped only
    if the image does not resolve with it); the lowest that loads -> env_deviation evidence
    (the env plan then uses it; the data node rebuilds the repo image). hf_asset evidence for
    each new asset (pinned commit sha; never the token) once its prepare + probe passed. A
    dataset whose prepare failed with the pinned datasets before a later dataset chose a
    deviation is prepared and probed again with the deviated version.
    Failed (no evidence): a loading-script dataset without a Hub parquet conversion
    (`parquet(repo_id)` -> sha of refs/convert/parquet), a failed prepare, or no tried
    version loads offline."""
    evidence = store.load_evidence()
    found = stored_scan(evidence.values(), source)
    if found is None:
        return HfProvisioned((), ())
    assets = assets_of(found[0], answered_hf_ids(store))
    have = {f"{e.content.get('kind')}:{e.content.get('repo_id')}": e
            for e in evidence.values() if e.kind == "hf_asset"}  # fmt: skip
    pins = dict(pins or {})
    downloads: list[HfDownload] = []
    reused: list[str] = []
    deviations: list[Evidence] = []
    prep: dict[str, Any] = {}  # versions / tag / error of the repo image, computed once
    chosen: dict[str, Any] = {}  # the deviation in force: tag, versions
    retry: list[tuple[int, HfAsset, HfDownload, str | None, Path]] = []

    def prepare_tag() -> str:
        if "tag" not in prep and "error" not in prep:
            try:
                vs = dict(versions(image)) if versions is not None and image else {}
                if "datasets" not in vs:
                    raise ValueError(f"no datasets package in the repo image {image}")
                prep["versions"] = vs
                prep["tag"] = prepare_image(vs) if prepare_image is not None else image
            except ValueError as e:
                prep["error"] = str(e)
        if "error" in prep:
            raise ValueError(prep["error"])
        return str(prep["tag"])

    def run(a: HfAsset, rev: str, tag: str, vs: Mapping[str, str], log: Path
            ) -> tuple[Prepared, Evidence | None]:  # fmt: skip
        assert prepare is not None
        pr = prepare(a, rev, cache, tag, log_path=log)
        if not pr.ok or probe is None:
            return pr, None
        pb = probe(a, cache, tag, log_path=log.with_name(log.stem + "-offline.log"))
        ev = offline_probe_evidence(a, rev, tag, vs, pb, source)
        store.append_evidence(ev)
        return pr, ev

    def deviate(a: HfAsset, rev: str, failure: Evidence, log: Path
                ) -> tuple[Prepared, str, dict[str, str]] | str:  # fmt: skip
        """The lowest candidate that loads offline (env_deviation recorded) or why none."""
        assert prepare_image is not None
        pinned = pins.get("datasets") or str(prep["versions"]["datasets"])
        tried: list[str] = []
        errors: list[str] = []  # 3 identical failures in a row: not a version problem, stop
        for c in candidates:
            if _version_tuple(c) <= _version_tuple(pinned):
                continue
            if len(errors) >= 3 and len(set(errors[-3:])) == 1:
                tried.append(f"stopped: the same failure with {len(errors)} versions")
                break
            # the repo's hub: its own pin, else the version its other pins resolved in the repo
            # image (e.g. transformers==4.30.2 -> hub < 1.0); dropped only if it does not resolve
            hub = pins.get("huggingface-hub") or prep["versions"].get("huggingface-hub")
            vs = {"datasets": c, **({"huggingface-hub": hub} if hub else {})}
            try:
                tag = prepare_image(vs)
            except ValueError as e:
                if not hub:
                    tried.append(f"{c}: {e}")
                    continue
                vs = {"datasets": c}  # the repo's hub pin does not resolve with this datasets
                try:
                    tag = prepare_image(vs)
                except ValueError as e2:
                    tried.append(f"{c}: {e2}")
                    continue
            pr, ev = run(a, rev, tag, vs, log.with_name(f"{log.stem}-datasets-{c}.log"))
            if pr.ok and ev is not None and ev.content.get("ok") is True:
                tried.append(f"{c}: ok")
                err = failure.content.get("error")
                why = (f"datasets {pinned} cannot load {a.repo_id} offline ({err}); "
                       f"{c} is the lowest tried that does")  # fmt: skip
                got = dict(versions(tag)) if versions is not None else {}
                resolved = {k: v for k, v in got.items() if k != "datasets" and k not in pins}
                dev = env_deviation_evidence("datasets", pinned, c, why, failure.evidence_id,
                                             tried, source, resolved)  # fmt: skip
                store.append_evidence(dev)
                deviations.append(dev)
                if hub and "huggingface-hub" not in vs:
                    used = (dict(versions(tag)) if versions is not None else {}).get(
                        "huggingface-hub", "unpinned"
                    )
                    hub_dev = env_deviation_evidence(
                        "huggingface-hub", hub, used, f"huggingface-hub {hub} does not resolve "
                        f"with datasets {c}", failure.evidence_id, [f"{c}: hub pin dropped"],
                        source)  # fmt: skip
                    store.append_evidence(hub_dev)
                    deviations.append(hub_dev)
                return pr, tag, vs
            err_c = str(pr.error if not pr.ok else (ev.content.get("error") if ev else ""))
            errors.append(err_c)
            tried.append(f"{c}: {err_c}")
        return (
            f"offline load fails with datasets {pinned} ({failure.content.get('error')}) "
            f"and with every tried version: {'; '.join(tried) or 'none above the pin'}"
        )

    for a in assets:
        prev = have.get(f"{a.kind}:{a.repo_id}")
        if prev is not None and _reusable(cache, a, prev, prepare is not None):
            reused.append(f"{a.kind}:{a.repo_id}@{str(prev.content['revision'])[:12]}")
            continue
        d = download(a, cache, env)
        prepared: dict[str, Any] | None = None
        requested: str | None = None
        if d.status == "ok" and d.revision is not None and a.kind == "dataset" and prepare:
            if has_loading_script(d.files):  # never run: the Hub's parquet conversion instead
                sha = parquet(a.repo_id) if parquet is not None else None
                if sha is None:
                    d = replace(d, status="failed", error="the dataset repo has a loading "
                                "script (*.py, third-party code: never run) and no parquet "
                                "conversion (refs/convert/parquet)")  # fmt: skip
                else:
                    d = download(a, cache, env, revision=sha)
                    requested = PARQUET_REF
            if d.status == "ok" and d.revision is not None:
                log = (log_dir or cache) / f"prepare-{a.repo_id.replace('/', '--')}.log"
                try:
                    tag = chosen.get("tag") or prepare_tag()
                except ValueError as e:
                    d = replace(d, status="failed", error=f"prepare: {e}")
                else:
                    vs = chosen.get("versions") or prep.get("versions", {})
                    pinned_tag = not chosen
                    pr, probe_ev = run(a, d.revision, tag, vs, log)
                    if pr.ok and probe_ev is not None and probe_ev.content.get("ok") is not True:
                        got = deviate(a, d.revision, probe_ev, log)
                        if isinstance(got, str):
                            pr = Prepared(False, error=got)
                        else:
                            pr, tag, vs = got
                            chosen.update(tag=tag, versions=vs)
                    if not pr.ok:
                        if pinned_tag and not chosen:  # retried if a later deviation is found
                            retry.append((len(downloads), a, d, requested, log))
                        d = replace(d, status="failed", error=f"prepare: {pr.error}")
                    else:
                        prepared = {"dirs": list(pr.dirs), "splits": dict(pr.splits),
                                    "datasets_version": pr.datasets_version,
                                    "image": tag, "versions": dict(vs)}  # fmt: skip
        downloads.append(d)
        if d.status == "ok" and d.revision is not None:
            store.append_evidence(hf_asset_evidence(
                a, revision=d.revision, requested=requested, files=d.files,
                source=f"hf-cache@{found[1].source}", prepared=prepared))  # fmt: skip
    # a dataset whose prepare failed with the pinned datasets before a later dataset's
    # observed offline failure chose a deviation: the repo image gets the deviated version,
    # so it is prepared (and probed) again with that one
    for idx, a, d, requested, log in retry if chosen else ():
        assert d.revision is not None
        tag, vs = str(chosen["tag"]), dict(chosen["versions"])
        pr, probe_ev = run(a, d.revision, tag, vs, log.with_name(f"{log.stem}-deviated.log"))
        if not pr.ok or probe_ev is None or probe_ev.content.get("ok") is not True:
            why = pr.error if not pr.ok else (probe_ev.content.get("error") if probe_ev else "")
            downloads[idx] = replace(downloads[idx], error=f"{downloads[idx].error}; with the "
                                     f"deviated datasets {vs.get('datasets')}: {why}")  # fmt: skip
            continue
        downloads[idx] = d
        store.append_evidence(hf_asset_evidence(
            a, revision=d.revision, requested=requested, files=d.files,
            source=f"hf-cache@{found[1].source}",
            prepared={"dirs": list(pr.dirs), "splits": dict(pr.splits),
                      "datasets_version": pr.datasets_version, "image": tag, "versions": vs},
        ))  # fmt: skip
    return HfProvisioned(tuple(downloads), tuple(reused), tuple(deviations))


def dated_prepare_image(versions: Mapping[str, str], log_path: Path, cutoff: str | None,
                        record: Callable[[Mapping[str, Any]], None] | None = None,
                        build: Callable[..., str] = ensure_prepare_image) -> str:  # fmt: skip
    """The clean prepare image with the repo image's date cutoff (its unpinned dependencies
    resolved as of the commit date); without the cutoff only if pip cannot resolve with it
    (e.g. a deviated datasets newer than the commit). `record` gets {image, cutoff,
    date_matched, reason, versions}: a fallback is never silent (env_resolution)."""
    if cutoff is None:
        tag = build(versions, log_path=log_path)
        info = {"date_matched": False, "reason": "no cutoff (the repo image has none)"}
    else:
        try:
            tag = build(versions, log_path=log_path, cutoff=cutoff)
            info = {"date_matched": True, "reason": None}
        except ValueError as e:
            tag = build(versions, log_path=log_path.with_name(log_path.stem + "-nocutoff.log"))
            info = {"date_matched": False,
                    "reason": f"pip cannot resolve {dict(versions)} with --uploaded-prior-to "
                              f"{cutoff} ({e}); resolved without the cutoff"}  # fmt: skip
    if record is not None:
        record({"image": tag, "cutoff": cutoff, "versions": dict(versions), **info})
    return tag


def prepare_cutoff(
    store: RunStore, plan: Any, versions: Mapping[str, str], source: str,
    fetch: Callable[[str, str], str | None] | None = None,
) -> tuple[str | None, dict[str, Any]]:  # fmt: skip
    """(cutoff, freeze provenance) of a prepare image: the repo image's freeze date, unless a
    version the image installs is newer (a deviation candidate, e.g. datasets 2.16.0): then
    that version is the newest exact pin and its PyPI upload date is the cutoff, capped at the
    commit date (the same single-cutoff rule as the repo image)."""
    if not isinstance(plan, EnvPlan) or plan.resolve_cutoff is None:
        return None, {}
    import reproducer.graph.nodes.env as env_mod

    dates = env_mod.pin_release_dates(store, store.load_evidence(), list(versions.items()),
                                      source, fetch or env_mod.RELEASE_DATE)  # fmt: skip
    newer = {p: d for p, d in dates.items() if d is not None and d > plan.resolve_cutoff}
    if not newer:
        return plan.resolve_cutoff, freeze_content(plan)
    pin, when = max(newer.items(), key=lambda kv: kv[1])
    cap = plan.freeze_cap or plan.resolve_cutoff
    cutoff = min(when, cap)
    source_ = "pin" if when < cap else "commit"
    return cutoff, {"freeze_date": cutoff, "freeze_pin": pin, "date_source": source_,
                    "freeze_cap": cap}  # fmt: skip


def _prepare_image(store: RunStore, plan: Any, versions: Mapping[str, str], source: str,
                   log_path: Path) -> str:  # fmt: skip
    cutoff, freeze = prepare_cutoff(store, plan, versions, source)
    return dated_prepare_image(
        versions, log_path, cutoff,
        record=lambda info: store.append_evidence(prepare_resolution_evidence(
            {**info, **freeze}, source, installed_packages(str(info["image"])))),
    )  # fmt: skip


def prepare_resolution_evidence(info: Mapping[str, Any], source: str,
                                packages: Mapping[str, str]) -> Evidence:  # fmt: skip
    return make_evidence(
        kind="env_resolution", source=source, locator=f"env_resolution:{info['image']}",
        content={**dict(info), "pip": packages.get("pip"),
                 "packages": dict(sorted(packages.items()))},
        confidence="observed", authority="execution",
    )  # fmt: skip


def exact_pins(store: RunStore, source: str) -> dict[str, str]:
    """canonical package -> version of the repo's exact requirement pins (domain/pins.py)."""
    pins = file_pins(store.load_evidence().values(), source)
    return {k: str(p.version) for k, p in pins.items() if p.exact and p.version}


def _reusable(cache: Path, a: HfAsset, prev: Evidence, prepare: bool) -> bool:
    if not _snapshot_dir(cache, a, str(prev.content["revision"])).is_dir():
        return False
    if a.kind != "dataset" or not prepare:
        return True
    prep = prev.content.get("prepared")
    dirs = prep.get("dirs") if isinstance(prep, Mapping) else None
    return bool(dirs) and all((cache / "datasets" / str(d)).is_dir() for d in dirs)


def _snapshot_dir(cache: Path, a: HfAsset, sha: str) -> Path:
    kind = "models" if a.kind == "model" else "datasets"
    return cache / HUB_DIR / f"{kind}--{a.repo_id.replace('/', '--')}" / "snapshots" / sha


def stored_mount_plan(store: RunStore, source: str) -> DataMountPlan:
    """Mount plan from stored '#dataset_calls' and verified dataset_cache evidence, plus the
    read-only HF cache mount when HF assets were downloaded."""
    evidence = store.load_evidence()
    scan = load_dataset_calls(evidence, source)
    verified = sorted(
        {
            str(ev.content["name"])
            for ev in evidence.values()
            if ev.kind == "dataset_cache" and ev.content.get("verified") is True
        }
    )
    if scan is None:
        return with_hf(DataMountPlan(), store)
    return with_hf(plan_data_mounts(scan.calls, verified, str(data_cache_dir().resolve())), store)


def dataset_roots(store: RunStore, source: str) -> dict[str, str | None]:
    """Container root -> registry dataset name, for every scanned dataset call with a literal,
    mountable root (all classes, not only the selected ones)."""
    scan = load_dataset_calls(store.load_evidence(), source)
    roots: dict[str, str | None] = {}
    for c in scan.calls if scan is not None else ():
        target, _ = container_root(c.root, c.reason)
        if target is not None:
            roots.setdefault(target, registry_name_for_class(c.cls))
    return roots


# --- graph node ------------------------------------------------------------------------------


@dataclass(frozen=True)
class DataSummary:
    selected: tuple[str, ...]
    warnings: tuple[str, ...]
    datasets: tuple[str, ...]  # "<name> <state> verified=<bool>"
    mounts: tuple[str, ...]  # "host -> container (ro)"
    unresolved: tuple[str, ...]
    dataset_source: str  # status line of the dataset_source Unknown
    proof: str  # passed | failed | skipped
    ok: bool
    errors: tuple[str, ...] = field(default=())


def data_node(state: Mapping[str, Any], deps: Mapping[str, Any]) -> dict[str, Any]:
    """Scan -> provision -> mount plan + dataset_source -> sandbox proof. deps: store,
    image_exists, ensure_datasets, runner, unload, data_cache_dir. data_ok iff every selected
    dataset is verified and the proof passed (or there is nothing to mount)."""
    out = Path(state["out_dir"])
    store = deps["store"]
    image = state["image_tag"]
    datasets: list[str] = []
    try:
        source = latest_repo_evidence(store)[0]
    except ValueError:
        source = "data"

    def failed(msg: str, check: DataCheck, names: Sequence[str] = (),
               missing: bool = False, pattern: str | None = None,
               models: Sequence[str] = ()) -> dict[str, Any]:  # fmt: skip
        store.append_evidence(
            data_stage_failed_evidence(
                source=source,
                check=check,
                detail=msg,
                datasets=names or datasets,
                missing=missing,
                pattern=pattern,
                models=models,
            )
        )
        return {"data_ok": False, "setup_status": "data_failed", "stop_reason": "data_failed",
                "stop_detail": msg}  # fmt: skip

    try:
        datasets = list(state["spec"].datasets) if "spec" in state else spec_datasets(store, None)
        ds = scan_data(out, store, datasets, deps.get("warn", _no_warn))
    except (ValueError, OSError) as e:
        return failed(str(e), "scan")
    if not deps["image_exists"](image):
        return failed(f"image {image} not built", "image")
    cache = Path(deps["data_cache_dir"]()).resolve()
    deps["unload"]()
    timeout = float(state.get("data_timeout_s", 3600))
    try:
        prov = provision(
            store, ds.selection.selected, image, log_dir=out / "data", timeout_s=timeout,
            ensure=deps["ensure_datasets"],
        )  # fmt: skip
    except ValueError as e:
        return failed(str(e), "provision", ds.selection.selected)
    plan, source_status = resolve_mounts(store, ds, prov, cache)
    hf = provision_hf(store, ds.source, hf_cache_dir(out, deps.get("env")),
                      deps.get("hf_download", download_asset), deps.get("env"),
                      prepare=deps.get("hf_prepare", prepare_dataset), image=image,
                      log_dir=out / "data", versions=deps.get("hf_versions", image_versions),
                      prepare_image=deps.get("hf_prepare_image", lambda vs: _prepare_image(
                          store, state.get("env_plan"), vs, ds.source,
                          out / "data" / "hf-prepare-image.log")),
                      parquet=deps.get("hf_parquet", parquet_conversion),
                      probe=deps.get("hf_probe", probe_offline),
                      pins=exact_pins(store, ds.source))  # fmt: skip
    env_update: dict[str, Any] = {}
    if hf.deviations:  # the repo image must carry the deviated version: plan + build again
        from reproducer.graph.nodes.env import env_node

        env_update = env_node(state, deps)
        if not env_update.get("env_ok"):
            out_ = failed("image rebuild for env_deviation failed: "
                          f"{env_update.get('stop_detail')}", "hf")  # fmt: skip
            return {**env_update, **out_}
        image = str(env_update["image_tag"])
    if hf.gated:  # a missing external resource: blocks the claims (ledger), no crash
        ids = [d.asset.repo_id for d in hf.gated]
        return failed(f"gated_model_access: {', '.join(ids)}: {hf.gated[0].error}", "hf",
                      pattern="gated_model_access", models=ids)  # fmt: skip
    if hf.failed:
        return failed("hf download failed: " + "; ".join(
            f"{d.asset.repo_id} {d.status}: {d.error}" for d in hf.failed), "hf")  # fmt: skip
    all_verified = all(p.status.verified for p in prov)
    proof = "skipped"
    if all_verified and plan.mounts:  # the torchvision mounts (the HF mount is added below)
        names = [p.name for p in prov if p.status.verified]
        pr = sandbox_proof(
            image, names, plan, cache, data_dir=out / "data", timeout_s=timeout,
            runner=deps["runner"],
        )  # fmt: skip
        proof = "passed" if pr.passed else "failed"
    plan = with_hf(plan, store, deps.get("env"))
    ok = all_verified and proof != "failed"
    summary = DataSummary(
        selected=tuple(ds.selection.selected),
        warnings=tuple(ds.selection.warnings),
        datasets=tuple(
            f"{p.name} {p.status.state} verified={p.status.verified}"
            + (f" error={p.status.error}" if p.status.error else "")
            for p in prov
        ),
        mounts=tuple(
            f"{m.host} -> {m.container} (ro)" + "".join(f"; {how}" for how in m.resolved)
            for m in plan.mounts
        ),
        unresolved=tuple(f"{u.call}: {u.reason}" for u in plan.unresolved),
        dataset_source=source_status,
        proof=proof,
        ok=ok,
    )
    update: dict[str, Any] = {**env_update, "data": summary, "data_ok": ok, "mount_plan": plan}
    if not ok:
        if not all_verified:
            names, why = unverified(prov)
            stop = failed(f"dataset not verified: {why}", "verify", names, missing=True)
            update.update(stop, stop_detail="dataset not verified")
        else:
            stop = failed("sandbox proof failed", "sandbox_proof", ds.selection.selected)
            update.update(stop)
        update.update(data=summary, mount_plan=plan)
    return update
