"""Triage (D59): reasons a claim or paper cannot be reproduced, decided by code only. Pure: no IO.

Reasons, in pipeline order (the ledger's primary reason is the first that applies):

    no_reproducible_claims  spec claims=[]                                  (before configure)
    no_code_link            spec code_links=[]                              (before configure)
    api_model_required      a claim setting / setup value names a closed API model and the
                            repo has no local alternative (no repo: none)   (before configure)
    dataset_not_public      the claim dataset is unnamed, or the authors' own with no link, or
                            the setup's dataset field is an Unknown         (before configure)
    repo_mismatch           subtask B/C evidence mentions none of the claim's metric terms
                                                                            (after configure)
    compute_out_of_reach    params x bytes x factor exceeds the GPU memory  (before execute)

Every finding that applies is recorded (one `triage` evidence per finding, locator = the spec
field it was read from). Nothing is guessed: a check that cannot decide (no specific metric
terms, unknown params) records no block (repo_mismatch) or an unknown verdict (compute).

The same vocabulary labels the eval set's gold outcomes (evals/<paper>/expected.json).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator
from typing_extensions import Self

from reproducer.domain.contracts import ReproSpec, ResultClaim, SetupField
from reproducer.domain.evidence import Evidence, make_evidence

TriageReason = Literal[
    "no_code_link",
    "api_model_required",
    "dataset_not_public",
    "repo_mismatch",
    "compute_out_of_reach",
    "no_reproducible_claims",
    "runnable",
]
PaperOutcome = Literal["runnable", "blocked", "no_reproducible_claims"]
PIPELINE_ORDER: tuple[TriageReason, ...] = (
    "no_reproducible_claims", "no_code_link", "api_model_required", "dataset_not_public",
    "repo_mismatch", "compute_out_of_reach",
)  # fmt: skip
OUTCOME_LOCATOR = "paper_outcome"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Finding(_Frozen):
    reason: TriageReason
    claim_ids: tuple[str, ...]  # () = the whole paper (every claim)
    field: str  # the spec field (or evidence kinds) it was read from, e.g. "claims[].setting"
    text: str
    links: tuple[str, ...] = ()  # evidence ids it was decided from (searched / computed)


class Triage(_Frozen):
    outcome: PaperOutcome
    reasons: tuple[TriageReason, ...]
    text: str
    findings: tuple[Finding, ...] = ()


def ordered(reasons: Iterable[str]) -> tuple[TriageReason, ...]:
    got = set(reasons)
    return tuple(r for r in PIPELINE_ORDER if r in got)


def applies_to(f: Finding, claim_id: str) -> bool:
    return not f.claim_ids or claim_id in f.claim_ids


def claim_reasons(findings: Iterable[Finding], claim_id: str) -> tuple[TriageReason, ...]:
    """The claim's triage reasons in pipeline order (the first is the primary)."""
    return ordered(f.reason for f in findings if applies_to(f, claim_id))


def status_reason(reasons: Sequence[str]) -> str:
    """Ledger status_reason of a triaged claim: 'triage: <primary> (also: <others>)'."""
    rest = f" (also: {', '.join(reasons[1:])})" if len(reasons) > 1 else ""
    return f"triage: {reasons[0]}{rest}"


# --- api_model_required --------------------------------------------------------------------

API_MODEL_RE = re.compile(r"(?<![a-z0-9])(?:gpt-?3\.5|gpt-?4|gpt-?5|chatgpt|claude|gemini)"
                          r"[\w.\-]*", re.IGNORECASE)  # fmt: skip
# an import that runs open-weight language models locally: the repo has a local alternative
LOCAL_LM_PACKAGES = frozenset({"transformers", "vllm", "llama_cpp", "ollama", "fairseq",
                               "sentence_transformers", "mlx_lm", "exllamav2"})  # fmt: skip


def api_model_named(text: str | None) -> str | None:
    m = API_MODEL_RE.search(text or "")
    return m.group(0) if m else None


def api_findings(claims: Sequence[ResultClaim], setup: Iterable[SetupField],
                 repo_packages: Iterable[str] | None) -> list[Finding]:  # fmt: skip
    """api_model_required. repo_packages None: no repo (so no local alternative); otherwise the
    repo's packages (subtask A env_spec + README versions): a LOCAL_LM_PACKAGES package is a
    local alternative (no finding)."""
    if repo_packages is not None and LOCAL_LM_PACKAGES & {
        p.lower().replace("-", "_") for p in repo_packages
    }:
        return []
    why = "no repository" if repo_packages is None else "the repo has no local LM package"
    out: list[Finding] = []
    named = [(c.claim_id, m) for c in claims if (m := api_model_named(c.setting))]
    if named:
        models = sorted({m for _, m in named})
        out.append(
            Finding(
                reason="api_model_required",
                claim_ids=tuple(c for c, _ in named),
                field="claims[].setting",
                text=f"claim setting names closed API model(s) {models}; {why}",
            )
        )
    for f in setup:
        if (m := api_model_named(f.value)) is not None:
            out.append(
                Finding(
                    reason="api_model_required",
                    claim_ids=(),
                    field=f"setup.{f.name}",
                    text=f"setup {f.name} names closed API model {m!r}; {why}",
                )
            )
    return out


# --- dataset_not_public --------------------------------------------------------------------

UNNAMED_RE = re.compile(r"\b(?:not named|unnamed|unspecified|not specified|not stated)\b", re.I)
OWN_RE = re.compile(r"\b(?:self-built|self-collected|our own|authors'? own|own dataset|"
                    r"not released|unreleased|proprietary|in-house)\b", re.I)  # fmt: skip
URL_RE = re.compile(r"https?://\S+")
DATASET_FIELDS = ("dataset", "datasets")


def dataset_findings(spec: ReproSpec) -> list[Finding]:
    """dataset_not_public: a claim dataset that is unnamed, or the authors' own with no link;
    a setup dataset field that is an Unknown (the paper never says which dataset)."""
    out: list[Finding] = []
    by_text: dict[str, list[str]] = {}
    for c in spec.claims:
        own = OWN_RE.search(c.dataset) and not URL_RE.search(c.dataset)
        if UNNAMED_RE.search(c.dataset) or own:
            by_text.setdefault(c.dataset, []).append(c.claim_id)
    for ds, ids in by_text.items():
        what = "unnamed" if UNNAMED_RE.search(ds) else "the authors' own, no link"
        out.append(
            Finding(
                reason="dataset_not_public",
                claim_ids=tuple(ids),
                field="claims[].dataset",
                text=f"dataset {ds!r}: {what}",
            )
        )
    for f in spec.setup:
        if f.name.lower() in DATASET_FIELDS and f.value is None:
            out.append(
                Finding(
                    reason="dataset_not_public",
                    claim_ids=(),
                    field=f"setup.{f.name}",
                    text="the paper does not name its dataset (setup Unknown)",
                )
            )
    return out


# --- before configure ----------------------------------------------------------------------


def triage_spec(spec: ReproSpec) -> Triage | None:
    """The code-decided triage stop for a spec before configure, or None when it may go on.
    Without a repo the API check runs here too (no repo = no local alternative); with a repo
    it needs the repo's imports (`api_findings` after configure)."""
    findings: list[Finding] = []
    if not spec.claims:
        findings.append(
            Finding(
                reason="no_reproducible_claims",
                claim_ids=(),
                field="claims",
                text="the spec has no result claim to reproduce",
            )
        )
    if not spec.code_links:
        findings.append(
            Finding(
                reason="no_code_link",
                claim_ids=(),
                field="code_links",
                text="the paper gives no code link: nothing to run",
            )
        )
        findings += api_findings(spec.claims, spec.setup, None)
    findings += dataset_findings(spec)
    if not findings:
        return None
    reasons = ordered(f.reason for f in findings)
    outcome: PaperOutcome = "no_reproducible_claims" if not spec.claims else "blocked"
    text = "; ".join(dict.fromkeys(f.text for f in findings if f.reason == reasons[0]))
    return Triage(outcome=outcome, reasons=reasons, text=text, findings=tuple(findings))


# --- repo_mismatch (after configure) -------------------------------------------------------

GENERIC_TERMS = frozenset({"test", "train", "valid", "validation", "mean", "average", "score",
                           "rate", "total", "metric", "value", "percent", "samples", "sample",
                           "instances", "pct", "top1", "top5"})  # fmt: skip
METRIC_SYNONYMS: tuple[frozenset[str], ...] = (
    frozenset({"error", "err", "accuracy", "acc", "correct"}),
    frozenset({"faithfulness", "faithful", "faith", "unfaith", "unfaithfulness"}),
    frozenset({"comprehensiveness", "comprehensive", "comp"}),
    frozenset({"iou", "jaccard", "intersection"}),
    frozenset({"bleu", "sacrebleu"}),
    frozenset({"rouge", "rougel"}),
)
MIN_TERM = 4
SEARCHED_KINDS = ("entrypoints", "workflow")  # subtask B / C


def metric_terms(claim: ResultClaim) -> frozenset[str]:
    """The claim metric's specific terms (>= 4 letters, not generic), with known synonyms."""
    raw = {t for t in re.split(r"[^a-z0-9]+", claim.metric.lower()) if t}
    terms = {t for t in raw if len(t) >= MIN_TERM and t not in GENERIC_TERMS}
    for group in METRIC_SYNONYMS:
        if raw & group:
            terms |= group
    return frozenset(terms)


def repo_mismatch(claim: ResultClaim, searched: Sequence[tuple[str, Mapping]]) -> Finding | None:
    """repo_mismatch when none of the claim's metric terms occurs in any searched evidence
    (subtask B/C: (evidence_id, content)). Undecided (None) without specific terms or without
    anything searched: never a block on no information."""
    terms = metric_terms(claim)
    if not terms or not searched:
        return None
    for _, content in searched:
        text = json.dumps(content, ensure_ascii=False).lower()
        if any(t in text for t in terms):
            return None
    return Finding(reason="repo_mismatch", claim_ids=(claim.claim_id,),
                   field="evidence:" + ",".join(SEARCHED_KINDS),
                   text=f"no entrypoint/workflow evidence mentions the claim metric "
                        f"{claim.metric!r} (searched terms {sorted(terms)})",
                   links=tuple(i for i, _ in searched))  # fmt: skip


# --- compute_out_of_reach (before execute) -------------------------------------------------

BYTES_PER_PARAM = {"fp32": 4, "float32": 4, "bf16": 2, "bfloat16": 2, "fp16": 2, "float16": 2}
FACTOR = {"inference": 1.2, "full_finetune": 4.0}
PARTIAL_STATE = 3  # gradient + two Adam moments per trainable parameter
Regime = Literal["inference", "full_finetune", "partial_grad"]
Verdict = Literal["in_reach", "out_of_reach", "unknown"]
MIB = 1024 * 1024
_SIZE_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*([BM])\b")
PRECISION_FIELDS = ("precision", "dtype", "torch_dtype")
TRAIN_FIELDS = ("epochs", "learning_rate", "lr", "optimizer", "finetune_epochs",
                "finetune_learning_rate")  # fmt: skip
PARTIAL_FIELDS = ("trainable_parameters", "unlearned_parameters", "trainable_layers")


class ComputeEstimate(_Frozen):
    claim_id: str
    params: int | None
    bytes_per_param: int | None
    regime: Regime | None
    factor: float | None
    trainable_params: int | None
    need_bytes: int | None
    gpu_memory_bytes: int
    verdict: Verdict
    arithmetic: str


def params_of(text: str | None) -> int | None:
    """The model size named in a claim setting ('LLaMA-3 (8B)' -> 8e9, '184M' -> 1.84e8);
    None unless exactly one size is named."""
    sizes = {float(n) * (1e9 if u == "B" else 1e6) for n, u in _SIZE_RE.findall(text or "")}
    return int(sizes.pop()) if len(sizes) == 1 else None


def need_bytes(params: int, bpp: int, regime: Regime, trainable: int | None = None) -> int | None:
    """Memory needed: inference params x bytes x 1.2; full finetune params x bytes x 4;
    partial-grad: weights (params x bytes) + gradient and optimizer state of the trainable part
    only (trainable x bytes x 3); None when the trainable part is unknown."""
    if regime == "partial_grad":
        return None if trainable is None else params * bpp + trainable * bpp * PARTIAL_STATE
    return int(params * bpp * FACTOR[regime])


def _gb(n: float) -> str:
    return f"{n / 1e9:.2f} GB"


def compute_check(claim_id: str, params: int | None, bpp: int | None, regime: Regime | None,
                  gpu_memory_mb: int | None, trainable: int | None = None
                  ) -> ComputeEstimate:  # fmt: skip
    """Out of reach when even the smallest footprint (inference at the stated precision, else
    at 2 bytes) exceeds the GPU memory; otherwise the regime's need decides; anything unknown
    (params, GPU memory, precision, regime, trainable part) -> verdict unknown (never a block)."""
    mem = (gpu_memory_mb or 0) * MIB
    base = dict(claim_id=claim_id, params=params, bytes_per_param=bpp, regime=regime,
                trainable_params=trainable, gpu_memory_bytes=mem)  # fmt: skip
    if gpu_memory_mb is None:
        return ComputeEstimate(**base, factor=None, need_bytes=None, verdict="unknown",
                               arithmetic="GPU memory unknown (no env plan)")  # fmt: skip
    if params is None:
        return ComputeEstimate(**base, factor=None, need_bytes=None, verdict="unknown",
                               arithmetic="model parameter count unknown")  # fmt: skip
    low_b = bpp or 2
    low = int(params * low_b * FACTOR["inference"])
    if low > mem:
        arith = (
            f"{params:.3g} params x {low_b} B x {FACTOR['inference']} (inference, the "
            f"smallest footprint) = {_gb(low)} > {gpu_memory_mb} MiB = {_gb(mem)}"
        )
        return ComputeEstimate(**base, factor=FACTOR["inference"], need_bytes=low,
                               verdict="out_of_reach", arithmetic=arith)  # fmt: skip
    if bpp is None or regime is None:
        missing = "precision" if bpp is None else "training regime"
        return ComputeEstimate(**base, factor=None, need_bytes=None, verdict="unknown",
                               arithmetic=f"{missing} unknown; inference lower bound "
                                          f"{_gb(low)} <= {_gb(mem)}")  # fmt: skip
    need = need_bytes(params, bpp, regime, trainable)
    if need is None:
        return ComputeEstimate(
            **base,
            factor=None,
            need_bytes=None,
            verdict="unknown",
            arithmetic="trainable parameter count unknown (partial-grad)",
        )
    if regime == "partial_grad":
        arith = f"{params:.3g} x {bpp} B + {trainable:.3g} trainable x {bpp} B x {PARTIAL_STATE}"
        factor = None
    else:
        factor = FACTOR[regime]
        arith = f"{params:.3g} params x {bpp} B x {factor} ({regime})"
    ok = need <= mem
    arith += f" = {_gb(need)} {'<=' if ok else '>'} {gpu_memory_mb} MiB = {_gb(mem)}"
    return ComputeEstimate(
        **base,
        factor=factor,
        need_bytes=need,
        verdict="in_reach" if ok else "out_of_reach",
        arithmetic=arith,
    )


def compute_inputs(claim: ResultClaim, setup: Iterable[SetupField]
                   ) -> tuple[int | None, int | None, Regime | None]:  # fmt: skip
    """(params, bytes per param, regime) from the paper: the size named in the claim setting;
    a stated precision field; partial-grad when a trainable-part field is stated, full
    finetune when a training field is, else unknown."""
    fields = {f.name.lower(): f.value for f in setup}
    bpp = next((BYTES_PER_PARAM[v.lower()] for n in PRECISION_FIELDS
                if (v := fields.get(n)) and v.lower() in BYTES_PER_PARAM), None)  # fmt: skip
    regime: Regime | None = None
    if any(fields.get(n) for n in PARTIAL_FIELDS):
        regime = "partial_grad"
    elif any(fields.get(n) for n in TRAIN_FIELDS):
        regime = "full_finetune"
    return params_of(claim.setting), bpp, regime


def compute_finding(est: ComputeEstimate, estimate_id: str) -> Finding | None:
    if est.verdict != "out_of_reach":
        return None
    return Finding(
        reason="compute_out_of_reach",
        claim_ids=(est.claim_id,),
        field="claims[].setting",
        text=est.arithmetic,
        links=(estimate_id,),
    )


# --- gold labels ---------------------------------------------------------------------------


class ExpectedOutcome(_Frozen):
    """Gold labels of an eval paper (evals/<paper>/expected.json). per_claim: the claim's
    primary (first in pipeline order) reason, or runnable."""

    paper_outcome: PaperOutcome
    reasons: tuple[TriageReason, ...]
    per_claim: dict[str, TriageReason]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.paper_outcome == "runnable" and set(self.reasons) - {"runnable"}:
            raise ValueError(f"runnable paper with blocking reasons {list(self.reasons)}")
        if self.paper_outcome == "blocked" and not set(self.reasons) - {"runnable"}:
            raise ValueError("blocked paper needs at least one blocking reason")
        if self.paper_outcome == "no_reproducible_claims" and self.per_claim:
            raise ValueError("no_reproducible_claims paper must list no claims")
        return self

    def check_spec(self, spec: ReproSpec) -> list[str]:
        """Problems between these labels and the paper's spec: claim ids must match exactly;
        a spec that triage stops before configure must give exactly these reasons and, per
        claim, this primary reason."""
        ids = {c.claim_id for c in spec.claims}
        out = []
        if missing := sorted(ids - set(self.per_claim)):
            out.append(f"spec claims without an expected outcome: {missing}")
        if extra := sorted(set(self.per_claim) - ids):
            out.append(f"expected outcomes for claims not in the spec: {extra}")
        t = triage_spec(spec)
        if t is None:
            return out
        if t.outcome != self.paper_outcome:
            out.append(f"triage says {t.outcome} ({', '.join(t.reasons)}), "
                       f"expected {self.paper_outcome}")  # fmt: skip
        if set(t.reasons) != set(self.reasons):
            out.append(f"triage reasons {list(t.reasons)} != expected {list(self.reasons)}")
        for cid, want in self.per_claim.items():
            got = claim_reasons(t.findings, cid)
            if got and got[0] != want:
                out.append(f"{cid}: triage primary {got[0]} != expected {want}")
        return out


# --- evidence ------------------------------------------------------------------------------


def finding_evidence(f: Finding, source: str, claim_evidence: Mapping[str, str]) -> Evidence:
    """One triage record (rule, derived; locator = the spec field it was read from); links: the
    evidence it was decided from + the paper_claim of each claim it names (claim_evidence:
    claim_id -> paper_claim id)."""
    links = tuple(dict.fromkeys((*f.links, *(claim_evidence[c] for c in f.claim_ids
                                             if c in claim_evidence))))  # fmt: skip
    return make_evidence(kind="triage", source=source, locator=f.field,
                         content={"reason": f.reason, "claim_ids": list(f.claim_ids),
                                  "field": f.field, "text": f.text},
                         confidence="derived", authority="rule", links=links)  # fmt: skip


def outcome_evidence(t: Triage, source: str, finding_ids: Sequence[str]) -> Evidence:
    """The paper-level triage outcome (locator paper_outcome): {outcome, reasons, text}."""
    return make_evidence(kind="triage", source=source, locator=OUTCOME_LOCATOR,
                         content={"outcome": t.outcome, "reasons": list(t.reasons),
                                  "text": t.text},
                         confidence="derived", authority="rule",
                         links=tuple(finding_ids))  # fmt: skip


def triage_evidence(t: Triage, source: str, claim_evidence: Mapping[str, str]) -> list[Evidence]:
    """Every finding's record, then the paper outcome record linking them."""
    found = [finding_evidence(f, source, claim_evidence) for f in t.findings]
    return [*found, outcome_evidence(t, source, [e.evidence_id for e in found])]


def stored_findings(records: Iterable[Evidence]) -> list[tuple[str, Finding]]:
    """(evidence id, finding) of every stored triage finding (file order)."""
    out = []
    for ev in records:
        if ev.kind == "triage" and ev.locator != OUTCOME_LOCATOR:
            c = ev.content
            out.append((ev.evidence_id, Finding(reason=c["reason"],
                                                claim_ids=tuple(c.get("claim_ids") or ()),
                                                field=str(c.get("field", ev.locator)),
                                                text=str(c.get("text", "")),
                                                links=ev.links)))  # fmt: skip
    return out


def stored_claim_triage(records: Iterable[Evidence], claim_id: str
                        ) -> tuple[tuple[TriageReason, ...], tuple[str, ...]]:  # fmt: skip
    """(reasons in pipeline order, triage evidence ids) of a claim."""
    hits = [(i, f) for i, f in stored_findings(records) if applies_to(f, claim_id)]
    return ordered(f.reason for _, f in hits), tuple(i for i, _ in hits)


def stored_outcome(records: Iterable[Evidence]) -> Evidence | None:
    """The latest paper-level triage outcome record."""
    last = None
    for ev in records:
        if ev.kind == "triage" and ev.locator == OUTCOME_LOCATOR:
            last = ev
    return last
