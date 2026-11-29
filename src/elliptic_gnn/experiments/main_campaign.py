"""Main-development campaigns (amendment v1.0.3; MAIN_CAMPAIGN_EXECUTION_GUIDE.md).

A main campaign kind (``campaign_kinds.CAMPAIGN_KINDS``, e.g. ``FAZ_7B``) names plan experiments whose
training jobs
use ``selected:<model>`` configurations and whose seed-42 F3 slots reuse historical HPO checkpoints. This
module
adds, on top of the unchanged campaign engine (``campaign_runner.execute_authorized_job`` and
``launch_job_process``):

* **configuration resolution** from the immutable HPO selection manifest; only the input dimension, the
  feature-set
  identity and the seed may differ from the selected configuration (``adapt_selected_config``);
* **dependency resolution**: ``selection:<model>`` is satisfied only by an authentic manifest with a SELECTED,
  eligible candidate whose configuration reproduces its hash and whose feature and proxy scalers exist for
  every
  authorised feature set; ``hpo_checkpoint:<model>:...`` only by a verified reuse source;
* **authorisation** lifecycle for ``main-campaign-authorization/v1`` and job execution through the guard;
* **reuse registration**: a write-once record per seed-42 F3 slot after every reuse condition is re-
  verified; no
  training attempt and no copy of historical artifacts;
* **aggregation** of every logical slot into immutable checkpoint, threshold and summary manifests (seed-level
  metrics first; mean, sample SD, median, min, max; paired seed-level differences; feature-set summaries with
  Kendall's tau of the model rankings; time-step AP; profiling; gate diagnostics);
* readiness (dry run), status, audit and closure.

Nothing here changes models, training, metrics, thresholds or the numerical validation policy.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.experiments.campaign_kinds import CAMPAIGN_KINDS, CampaignKind
from elliptic_gnn.experiments.campaign_runner import (
    AUTH_DIR,
    CAMPAIGNS_ROOT,
    LEDGER_FILE,
    CampaignJobSpec,
    attempt_dir,
    campaign_dir,
    campaign_hashes,
    execute_authorized_job,
    launch_job_process,
    run_identity,
    runtime_paths,
)
from elliptic_gnn.experiments.pilot_runner import EXIT_COMPLETED, EXIT_SYSTEMIC
from elliptic_gnn.experiments.plan import Job
from elliptic_gnn.infrastructure.ledger import Ledger, RunStatus
from elliptic_gnn.training.campaign_authorization import CampaignAuthorizationError
from elliptic_gnn.training.main_authorization import (
    VALIDATION_OPERATIONS,
    MainCampaignAuthorization,
    MainCampaignContext,
    MainCampaignGuard,
    seal_main,
)

__all__ = [
    "ADAPTABLE_FIELDS",
    "ReuseSpec",
    "adapt_selected_config",
    "aggregate_main",
    "audit_main",
    "close_main_authorization",
    "create_main_authorization",
    "execute_main",
    "load_main_authorization",
    "load_selection",
    "main_context",
    "main_hashes",
    "main_plan_readiness",
    "main_specs",
    "main_status",
    "register_reuse",
    "reuse_specs",
    "run_main_job",
    "satisfied_dependencies",
    "verify_adaptation",
    "verify_reuse_source",
    "write_main_manifests",
]

SELECTION_DIR = Path("artifacts") / "manifests" / "hpo"
MAIN_MANIFEST_DIR = Path("artifacts") / "manifests" / "main"
#: The only fields a selected configuration may change in a main campaign (FAZ 7B §5): the feature-dependent
#: input dimension, the feature-set identity of directional models, and the seed of the seed policy.
ADAPTABLE_FIELDS = frozenset({"in_dim", "feature_set", "seed"})
MAIN_METRICS = ("pooled_ap", "macro_snapshot_ap", "roc_auc")
THRESHOLD_METRICS = (
    "f1_illicit",
    "precision",
    "recall",
    "mcc",
    "balanced_accuracy",
    "fpr",
    "fp_per_1000_licit",
)
RA = "ra_dirsage"
COMPARATORS = ("sage", "dirsage", "dirsage_g", "rf", "xgb", "mlp")
FS_PAIRS = (("TX", "LOCAL"), ("TX", "FULL"), ("LOCAL", "FULL"))


def _kind(phase: str) -> CampaignKind:
    kind = CAMPAIGN_KINDS.get(phase)
    if kind is None or kind.config_source != "selection_manifest" or not kind.active:
        raise IntegrityError(f"{phase} is not an active main-campaign kind")
    return kind


# ---------------------------------------------------------------- selection manifest and configurations
def selection_path(root: Path, selection_campaign: str) -> Path:
    return Path(root) / SELECTION_DIR / f"hpo_selection_{selection_campaign}.json"


def load_selection(root: Path, selection_campaign: str) -> dict[str, Any]:
    """The immutable HPO selection manifest, refused unless its self-hash verifies."""
    path = selection_path(root, selection_campaign)
    if not path.is_file():
        raise IntegrityError(f"selection manifest missing: {path.name}")
    body = json.loads(path.read_text(encoding="utf-8"))
    if body.get("schema_id") != "hpo-selection/v1":
        raise IntegrityError("selection manifest has an unknown schema")
    if config_hash({k: v for k, v in body.items() if k != "manifest_sha256"}) != body.get("manifest_sha256"):
        raise IntegrityError("selection manifest self-hash mismatch (edited or corrupted)")
    return dict(body)


def _file_sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _build_config(model_id: str, fields: dict[str, Any]) -> Any:
    from elliptic_gnn.models.config import config_for

    return config_for(model_id, **{k: v for k, v in fields.items() if k != "model_id"})


def verify_adaptation(
    model_id: str, base: dict[str, Any], proposed: dict[str, Any], feature_set: str
) -> None:
    """Refuse every difference from the selected configuration except the permitted adaptations."""
    from elliptic_gnn.models.config import FEATURE_DIMS

    changed = sorted(k for k in set(base) | set(proposed) if base.get(k) != proposed.get(k))
    illegal = [k for k in changed if k not in ADAPTABLE_FIELDS]
    if illegal:
        raise IntegrityError(f"{model_id}: unauthorised configuration change {illegal}")
    if "in_dim" in proposed and proposed["in_dim"] != FEATURE_DIMS[feature_set]:
        raise IntegrityError(
            f"{model_id}: input dimension {proposed['in_dim']} is not the {feature_set} dimension"
        )
    if "feature_set" in proposed and proposed["feature_set"] != feature_set:
        raise IntegrityError(f"{model_id}: feature set {proposed['feature_set']} is not {feature_set}")


def adapt_selected_config(model_id: str, entry: dict[str, Any], feature_set: str, seed: int) -> Any:
    """The selected configuration of ``entry`` for one feature set and seed (nothing else changes)."""
    from elliptic_gnn.models.config import FEATURE_DIMS

    if entry.get("status") != "SELECTED" or not entry.get("selected_candidate"):
        raise IntegrityError(f"{model_id}: no selected configuration")
    base = dict(entry["selected_config"])
    if _build_config(model_id, base).config_hash() != entry["selected_configuration_hash"]:
        raise IntegrityError(f"{model_id}: selected configuration does not reproduce its hash")
    new = dict(base) | {"seed": seed}
    if "in_dim" in base:
        new["in_dim"] = FEATURE_DIMS[feature_set]
    if "feature_set" in base:
        new["feature_set"] = feature_set
    cfg = _build_config(model_id, new)
    verify_adaptation(model_id, base, cfg.model_dump(mode="json"), feature_set)
    return cfg


def main_jobs(root: Path, kind: CampaignKind, operation: str = "train") -> list[Job]:
    from elliptic_gnn.experiments.plan import load_plan

    return [
        j
        for j in load_plan(root).jobs
        if j.stage == kind.stage and j.operation == operation and j.experiment_id in kind.experiments
    ]


def main_specs(root: Path, campaign_id: str, phase: str = "FAZ_7B") -> list[CampaignJobSpec]:
    """Training specs in frozen plan order (numbers M001..); models without a SELECTED entry are left out."""
    kind = _kind(phase)
    assert kind.selection_campaign is not None
    sel = load_selection(root, kind.selection_campaign)
    specs = []
    for i, j in enumerate(main_jobs(root, kind), start=1):
        entry = sel["models"].get(j.model_id)
        if not entry or entry.get("status") != "SELECTED":
            continue
        cfg = adapt_selected_config(j.model_id, entry, j.feature_set, j.seed)
        specs.append(CampaignJobSpec(campaign_id, f"M{i:03d}", j, entry["selected_candidate"], cfg))
    return specs


def destination(spec: CampaignJobSpec) -> str:
    return f"{CAMPAIGNS_ROOT.as_posix()}/{spec.campaign_id}/{spec.slug}"


@dataclass(frozen=True)
class ReuseSpec:
    slot_id: str
    job: Job
    candidate_id: str
    config_hash: str
    source_campaign_id: str
    source_job_id: str
    source_attempt_id: str | None
    source_run_dir: str | None

    @property
    def model_id(self) -> str:
        return self.job.model_id

    @property
    def feature_set(self) -> str:
        return self.job.feature_set

    @property
    def fold(self) -> str:
        return self.job.fold

    @property
    def seed(self) -> int:
        return self.job.seed

    @property
    def safe_id(self) -> str:
        return self.slot_id.replace(":", "_")


def reuse_specs(root: Path, phase: str = "FAZ_7B") -> list[ReuseSpec]:
    kind = _kind(phase)
    assert kind.selection_campaign is not None
    if not kind.reuse:
        return []
    sel = load_selection(root, kind.selection_campaign)
    out = []
    for j in main_jobs(root, kind, "reuse_checkpoint"):
        entry = sel["models"].get(j.model_id)
        if not entry or entry.get("status") != "SELECTED":
            continue
        f3 = entry["f3_checkpoint"]
        out.append(
            ReuseSpec(
                j.job_id,
                j,
                entry["selected_candidate"],
                entry["selected_configuration_hash"],
                sel["campaign_id"],
                f3["job_id"],
                f3.get("attempt_id"),
                f3.get("run_dir"),
            )
        )
    return out


# ---------------------------------------------------------------- live identity and dependencies
def _scaler_tables(root: Path) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], str], str, str]:
    from elliptic_gnn.config.freeze import BOUND_FILES

    sp, pp = Path(root) / BOUND_FILES["scaler_manifest"], Path(root) / BOUND_FILES["proxy_scaler_manifest"]
    scal = json.loads(sp.read_text(encoding="utf-8"))["scalers"]
    prox = json.loads(pp.read_text(encoding="utf-8"))["proxy_scalers"]
    return (
        {(s["fold"], s["feature_set"]): s["scaler_hash"] for s in scal},
        {(p["fold"], p["feature_set"]): p["proxy_scaler_hash"] for p in prox},
        str(_file_sha(sp)),
        str(_file_sha(pp)),
    )


def main_hashes(root: Path, phase: str = "FAZ_7B", *, require_freeze: bool = True) -> dict[str, Any]:
    from elliptic_gnn.experiments.cross_version import compatibility_chain

    kind = _kind(phase)
    assert kind.selection_campaign is not None
    h: dict[str, Any] = dict(campaign_hashes(root, require_freeze=require_freeze))
    _, _, h["scaler_manifest_sha256"], h["proxy_scaler_manifest_sha256"] = _scaler_tables(root)
    try:
        sel = load_selection(root, kind.selection_campaign)
        h["selection_manifest_sha256"] = sel["manifest_sha256"]
        h["selected_config_hashes"] = {
            m: e["selected_configuration_hash"]
            for m, e in sel["models"].items()
            if e.get("status") == "SELECTED"
        }
    except IntegrityError:
        h["selection_manifest_sha256"] = None
        h["selected_config_hashes"] = {}
    h["selection_manifest_file_sha256"] = _file_sha(selection_path(root, kind.selection_campaign))
    from elliptic_gnn.config.freeze import FREEZE_MANIFEST
    from elliptic_gnn.experiments.cross_version import previous_freeze_path

    pending = not require_freeze and not (Path(root) / FREEZE_MANIFEST).is_file()
    chain = compatibility_chain(root, head=previous_freeze_path() if pending else None)
    h["compatibility_chain_head_sha256"] = chain["head_record_sha256"] if chain["passed"] else None
    h["chain_accepted_freezes"] = (
        chain["accepted_freezes"] if chain["passed"] else [h["protocol_freeze_sha256"]]
    )
    return h


def verify_reuse_source(
    root: Path, rs: ReuseSpec, h: dict[str, Any]
) -> tuple[dict[str, Any] | None, list[str]]:
    """Every reuse condition for one historical seed-42 F3 checkpoint (no training, no copy)."""
    from elliptic_gnn.experiments.cross_version import job_provenance, load_authorities
    from elliptic_gnn.experiments.hpo_campaign import _verified_record

    reasons: list[str] = []
    if not rs.source_run_dir or not rs.source_attempt_id:
        return None, ["the source is not a completed training attempt with a run record"]
    run_dir = Path(root) / rs.source_run_dir
    rec, why = _verified_record(Path(root), run_dir)
    if rec is None or why:
        return rec, [why or "source run record missing"]
    scal, prox, _, _ = _scaler_tables(root)
    ident = (rec["model_id"], rec["feature_set"], rec["fold"], rec["seed"])
    if ident != (rs.model_id, rs.feature_set, rs.fold, rs.seed):
        reasons.append(f"source identity {ident} differs from the slot")
    if rec["config_hash"] != rs.config_hash:
        reasons.append("source configuration differs from the selected configuration")
    if rec.get("status") != "COMPLETED" or rec.get("attempt_id") != rs.source_attempt_id:
        reasons.append("source record is not the selected completed attempt")
    if (rec["dataset_manifest_sha256"], rec["graph_artifact_root"]) != (
        h["dataset_manifest_sha256"],
        h["graph_artifact_root"],
    ):
        reasons.append("dataset or graph artifacts differ")
    if rec["feature_scaler_hash"] != scal.get((rs.fold, rs.feature_set)):
        reasons.append("feature scaler differs from the frozen scaler manifest")
    if rec.get("proxy_scaler_hash") is not None and rec["proxy_scaler_hash"] != prox.get(
        (rs.fold, rs.feature_set)
    ):
        reasons.append("proxy scaler differs from the frozen proxy-scaler manifest")
    if not all(v for k, v in rec["prediction_alignment"].items() if k != "rows"):
        reasons.append("prediction alignment failed")
    meta = json.loads((run_dir / rec["checkpoint"]["meta_file"]).read_text(encoding="utf-8"))
    if meta.get("training_population_sha256") != rec["training_population_sha256"]:
        reasons.append("checkpoint training population differs from the run record")
    ctx = rec["header"]["context"]
    ok, why_prov, _ = job_provenance(load_authorities(Path(root)), ctx, rec["header"]["start_time"], 1)
    if not ok:
        reasons.append("original authorisation provenance: " + "; ".join(why_prov))
    if ctx["freeze_record_sha256"] not in h["chain_accepted_freezes"]:
        reasons.append("source freeze record is not in the verified compatibility chain")
    return rec, reasons


def satisfied_dependencies(
    root: Path, phase: str, h: dict[str, Any], feature_sets: set[str]
) -> tuple[frozenset[str], list[str]]:
    """Dependencies that verify now (``selection:<model>``, ``hpo_checkpoint:<model>:F3:s42:selected``)."""
    from elliptic_gnn.models.config import DIRECTIONAL_IDS

    kind = _kind(phase)
    assert kind.selection_campaign is not None
    problems: list[str] = []
    try:
        sel = load_selection(root, kind.selection_campaign)
    except IntegrityError as exc:
        return frozenset(), [str(exc)]
    scal, prox, _, _ = _scaler_tables(root)
    ok: set[str] = set()
    for model, e in sorted(sel["models"].items()):
        if e.get("status") != "SELECTED":
            problems.append(f"{model}: selection status {e.get('status')}")
            continue
        cand = next((c for c in e["candidates"] if c["candidate_id"] == e["selected_candidate"]), None)
        if cand is None or not cand.get("eligible"):
            problems.append(f"{model}: selected candidate is not eligible")
            continue
        try:
            adapt_selected_config(model, e, "TX", 42)
        except IntegrityError as exc:
            problems.append(str(exc))
            continue
        uses_proxies = model in DIRECTIONAL_IDS and bool(
            getattr(adapt_selected_config(model, e, "TX", 42), "uses_proxies", False)
        )
        missing = [
            fs
            for fs in sorted(feature_sets)
            if ("F3", fs) not in scal or (uses_proxies and ("F3", fs) not in prox)
        ]
        if missing:
            problems.append(f"{model}: no frozen feature/proxy scaler for F3 {missing}")
            continue
        ok.add(f"selection:{model}")
    for rs in reuse_specs(root, phase):
        _, reasons = verify_reuse_source(root, rs, h)
        if reasons:
            problems.append(f"{rs.slot_id}: {reasons}")
        else:
            ok.add(f"hpo_checkpoint:{rs.model_id}:{rs.fold}:s{rs.seed}:selected")
    return frozenset(ok), problems


# ---------------------------------------------------------------- authorisation lifecycle
def authorization_path(root: Path, campaign_id: str) -> Path:
    return Path(root) / AUTH_DIR / f"{campaign_id}.json"


def load_main_authorization(root: Path, campaign_id: str) -> MainCampaignAuthorization | None:
    path = authorization_path(root, campaign_id)
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("schema_id") != "main-campaign-authorization/v1":
        raise CampaignAuthorizationError(
            "CAMPAIGN_TYPE", f"{campaign_id} is not a main-campaign authorisation"
        )
    return MainCampaignAuthorization.model_validate(raw)


def reuse_record_path(root: Path, campaign_id: str, rs: ReuseSpec) -> Path:
    return campaign_dir(root, campaign_id) / "reuse" / f"{rs.safe_id}.json"


def _registered(root: Path, campaign_id: str, slots: list[ReuseSpec]) -> frozenset[str]:
    return frozenset(s.slot_id for s in slots if reuse_record_path(root, campaign_id, s).is_file())


def main_context(
    root: Path,
    ledger: Ledger,
    auth: MainCampaignAuthorization,
    specs: list[CampaignJobSpec],
    h: dict[str, Any],
    deps: frozenset[str],
    slots: list[ReuseSpec],
) -> MainCampaignContext:
    from elliptic_gnn.experiments.hpo_continuation import _context_event

    keys = {run_identity(s, h).run_key(): s for s in specs}
    attempted: set[str] = set()
    completed: set[str] = set()
    consumed = 0
    issued = auth.issued_hash()
    own = set(
        _kind(auth.approved_phase).experiments
    )  # v1.0.4: other DEV campaigns (FAZ 8) are audited separately
    for rec in ledger.attempts():
        if rec.identity.stage.value != "dev" or rec.identity.experiment_id not in own:
            continue
        spec = keys.get(rec.run_key)
        if spec is None:
            raise IntegrityError(
                f"ledger attempt {rec.attempt_id} is not a job of main campaign {auth.campaign_id}"
            )
        attempted.add(spec.job.job_id)
        if rec.status == RunStatus.COMPLETED:
            completed.add(spec.job.job_id)
        if (_context_event(ledger, rec.attempt_id) or {}).get("authorization_sha256") == issued:
            consumed += 1
    return MainCampaignContext(
        protocol_freeze_sha256=h["protocol_freeze_sha256"],
        compatibility_chain_head_sha256=h["compatibility_chain_head_sha256"],
        plan_sha256=h["plan_sha256"],
        matrix_sha256=h["matrix_sha256"],
        selection_manifest_sha256=h["selection_manifest_sha256"],
        selection_manifest_file_sha256=h["selection_manifest_file_sha256"],
        source_fingerprint=h["source_fingerprint"],
        environment_fingerprint=h["environment_fingerprint"],
        dataset_manifest_sha256=h["dataset_manifest_sha256"],
        graph_artifact_root=h["graph_artifact_root"],
        graph_index_sha256=h["graph_index_sha256"],
        scaler_manifest_sha256=h["scaler_manifest_sha256"],
        proxy_scaler_manifest_sha256=h["proxy_scaler_manifest_sha256"],
        satisfied_dependencies=deps,
        attempted_job_ids=frozenset(attempted),
        completed_job_ids=frozenset(completed),
        registered_reuse_slots=_registered(root, auth.campaign_id, slots),
        consumed_training_runs=consumed,
        selected_config_hashes=dict(h["selected_config_hashes"]),
    )


def _require_versions(root: Path) -> None:
    from elliptic_gnn.config.freeze import verify_freeze_manifest
    from elliptic_gnn.experiments.cross_version import compatibility_chain

    v = verify_freeze_manifest(root)
    if not v["passed"]:
        raise IntegrityError(f"protocol freeze record does not verify: {v['mismatches']}")
    c = compatibility_chain(root)
    if not c["passed"]:
        raise IntegrityError(f"compatibility chain does not verify: {c['problems']}")


def create_main_authorization(
    root: Path,
    campaign_id: str,
    phase: str = "FAZ_7B",
    *,
    approval_statement: str,
    approval_reference: str,
    job_ids: list[str] | None = None,
    reuse_slot_ids: list[str] | None = None,
    valid_hours: float = 72.0,
    now: datetime | None = None,
) -> Path:
    """Seal a main-campaign authorisation once every dependency and reuse source verifies (never
    overwrites)."""
    from elliptic_gnn.infrastructure.provenance import require_clean_for_campaign

    root = Path(root).resolve()
    kind = _kind(phase)
    path = authorization_path(root, campaign_id)
    if path.exists():
        raise IntegrityError(f"{path.name} exists; an authorisation is never overwritten")
    _require_versions(root)
    require_clean_for_campaign(root, runtime_paths(campaign_id))
    specs = main_specs(root, campaign_id, phase)
    by_id = {s.job.job_id: s for s in specs}
    chosen = [by_id[j] for j in job_ids] if job_ids is not None else specs
    if job_ids is not None and len(chosen) != len(set(job_ids)):
        raise IntegrityError("duplicate jobs in the campaign")
    slots_all = {s.slot_id: s for s in reuse_specs(root, phase)}
    slots = [slots_all[s] for s in reuse_slot_ids] if reuse_slot_ids is not None else list(slots_all.values())
    h = main_hashes(root, phase)
    deps, problems = satisfied_dependencies(root, phase, h, {s.job.feature_set for s in chosen} | {"TX"})
    unmet = sorted({d for s in chosen for d in s.job.depends_on if d not in deps})
    unmet += sorted({f"selection:{s.model_id}" for s in slots if f"selection:{s.model_id}" not in deps})
    bad_reuse = []
    sources: dict[str, dict[str, Any]] = {}
    for s in slots:
        rec, reasons = verify_reuse_source(root, s, h)
        if reasons or rec is None:
            bad_reuse.append(f"{s.slot_id}: {reasons}")
        else:
            sources[s.slot_id] = rec
    if unmet or bad_reuse:
        raise IntegrityError(
            f"dependencies not satisfied: {unmet}; ineligible reuses: {bad_reuse}; {problems[:5]}"
        )
    issued = (now or datetime.now(tz=UTC)).replace(microsecond=0)
    auth = seal_main(
        {
            "campaign_id": campaign_id,
            "approved_phase": phase,
            "scope": kind.scope,
            "protocol_freeze_sha256": h["protocol_freeze_sha256"],
            "compatibility_chain_head_sha256": h["compatibility_chain_head_sha256"],
            "plan_sha256": h["plan_sha256"],
            "matrix_sha256": h["matrix_sha256"],
            "selection_campaign_id": kind.selection_campaign,
            "selection_manifest_sha256": h["selection_manifest_sha256"],
            "selection_manifest_file_sha256": h["selection_manifest_file_sha256"],
            "selected_config_hashes": dict(h["selected_config_hashes"]),
            "source_fingerprint": h["source_fingerprint"],
            "environment_fingerprint": h["environment_fingerprint"],
            "dataset_manifest_sha256": h["dataset_manifest_sha256"],
            "graph_artifact_root": h["graph_artifact_root"],
            "graph_index_sha256": h["graph_index_sha256"],
            "scaler_manifest_sha256": h["scaler_manifest_sha256"],
            "proxy_scaler_manifest_sha256": h["proxy_scaler_manifest_sha256"],
            "allowed_job_ids": [s.job.job_id for s in chosen],
            "job_config_hashes": {s.job.job_id: s.config_hash for s in chosen},
            "job_devices": {s.job.job_id: s.job.device for s in chosen},
            "job_models": {s.job.job_id: s.job.model_id for s in chosen},
            "job_folds": {s.job.job_id: s.job.fold for s in chosen},
            "job_feature_sets": {s.job.job_id: s.job.feature_set for s in chosen},
            "job_seeds": {s.job.job_id: s.job.seed for s in chosen},
            "job_destinations": {s.job.job_id: destination(s) for s in chosen},
            "reuse_slots": [
                {
                    "slot_id": s.slot_id,
                    "model_id": s.model_id,
                    "feature_set": s.feature_set,
                    "fold": s.fold,
                    "seed": s.seed,
                    "config_hash": s.config_hash,
                    "source_campaign_id": s.source_campaign_id,
                    "source_job_id": s.source_job_id,
                    "source_attempt_id": s.source_attempt_id,
                    "source_checkpoint_sha256": sources[s.slot_id]["checkpoint"]["sha256"],
                    "source_predictions_sha256": sources[s.slot_id]["predictions"]["sha256"],
                    "source_freeze_record_sha256": sources[s.slot_id]["header"]["context"][
                        "freeze_record_sha256"
                    ],
                    "source_authorization_sha256": sources[s.slot_id]["header"]["context"][
                        "authorization_sha256"
                    ],
                }
                for s in slots
            ],
            "validation_operations": list(VALIDATION_OPERATIONS),
            "max_training_runs": len(chosen),
            "max_reuse_registrations": len(slots),
            "issued_at": issued,
            "expires_at": issued + timedelta(hours=valid_hours),
            "approved_by_user": True,
            "approval_statement": approval_statement,
            "approval_reference": approval_reference,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(auth.model_dump(mode="json"), indent=2, sort_keys=True) + "\n")
    return path


def close_main_authorization(root: Path, campaign_id: str) -> MainCampaignAuthorization:
    auth = load_main_authorization(root, campaign_id)
    if auth is None:
        raise IntegrityError(f"no main-campaign authorisation {campaign_id}")
    if auth.body_hash() != auth.authorization_sha256:
        raise IntegrityError("main-campaign authorisation was edited without re-sealing")
    closed = seal_main(
        auth.model_dump(mode="python")
        | {"revoked": True, "closed_at": datetime.now(tz=UTC)}
    )
    authorization_path(root, campaign_id).write_text(
        json.dumps(closed.model_dump(mode="json"), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return closed


def _setup(
    root: Path, campaign_id: str
) -> tuple[MainCampaignAuthorization, list[CampaignJobSpec], list[ReuseSpec], dict[str, Any], frozenset[str]]:
    auth = load_main_authorization(root, campaign_id)
    if auth is None:
        raise CampaignAuthorizationError(
            "NO_CAMPAIGN_AUTHORIZATION", f"no main-campaign authorisation {campaign_id}"
        )
    specs = main_specs(root, campaign_id, auth.approved_phase)
    slots = reuse_specs(root, auth.approved_phase)
    h = main_hashes(root, auth.approved_phase)
    fsets = set(auth.job_feature_sets.values()) | {s.feature_set for s in auth.reuse_slots}
    deps, _ = satisfied_dependencies(root, auth.approved_phase, h, fsets)
    return auth, specs, slots, h, deps


def guard_for(
    root: Path, campaign_id: str
) -> tuple[
    MainCampaignGuard, MainCampaignAuthorization, list[CampaignJobSpec], list[ReuseSpec], dict[str, Any]
]:
    auth, specs, slots, h, deps = _setup(root, campaign_id)
    with Ledger(Path(root) / LEDGER_FILE) as ledger:
        ctx = main_context(root, ledger, auth, specs, h, deps, slots)
    return MainCampaignGuard(auth, ctx), auth, specs, slots, h


# ---------------------------------------------------------------- execution
def run_main_job(
    root: Path,
    campaign_id: str,
    job_id: str,
    body: Callable[..., tuple[dict[str, Any], list[str]]] | None = None,
) -> tuple[int, dict[str, Any]]:
    root = Path(root).resolve()
    try:
        auth, specs, slots, h, deps = _setup(root, campaign_id)
    except CampaignAuthorizationError as exc:
        return EXIT_SYSTEMIC, {"job": job_id, "status": "DENIED", "code": exc.code, "reason": str(exc)}
    spec = next((s for s in specs if s.job.job_id == job_id), None)
    if spec is None:
        return EXIT_SYSTEMIC, {
            "job": job_id,
            "status": "DENIED",
            "code": "JOB",
            "reason": "not a main-campaign job",
        }
    with Ledger(root / LEDGER_FILE) as ledger:
        guard = MainCampaignGuard(auth, main_context(root, ledger, auth, specs, h, deps, slots))
        try:
            grant = guard.authorize_train(spec.job, spec.config_hash, destination(spec))
        except CampaignAuthorizationError as exc:
            return EXIT_SYSTEMIC, {"job": job_id, "status": "DENIED", "code": exc.code, "reason": str(exc)}
        return execute_authorized_job(
            root,
            ledger,
            spec,
            grant,
            h,
            authorization_sha256=auth.issued_hash(),
            paths_campaign=campaign_id,
            job_dir=root / destination(spec),
            extra_context={
                "campaign_kind": auth.approved_phase,
                "selection_manifest_sha256": auth.selection_manifest_sha256,
                "compatibility_chain_head_sha256": auth.compatibility_chain_head_sha256,
                "feature_set": spec.job.feature_set,
                "seed": spec.job.seed,
            },
            body=body,
        )


def register_reuse(root: Path, campaign_id: str, slot_id: str) -> tuple[int, dict[str, Any]]:
    """Register one authorised reuse slot (write-once record; no training attempt, no artifact copy)."""
    from elliptic_gnn.infrastructure.atomic import atomic_write_json

    root = Path(root).resolve()
    try:
        guard, auth, _, slots, h = guard_for(root, campaign_id)
        bound, grant = guard.authorize_reuse(slot_id)
    except CampaignAuthorizationError as exc:
        return EXIT_SYSTEMIC, {"slot": slot_id, "status": "DENIED", "code": exc.code, "reason": str(exc)}
    rs = next(s for s in slots if s.slot_id == slot_id)
    rec, reasons = verify_reuse_source(root, rs, h)
    if (
        rec is not None
        and not reasons
        and (rec["checkpoint"]["sha256"], rec["predictions"]["sha256"], rec["attempt_id"])
        != (bound.source_checkpoint_sha256, bound.source_predictions_sha256, bound.source_attempt_id)
    ):
        reasons.append("source artifacts differ from the authorised reuse slot")
    if rec is None or reasons:
        return EXIT_SYSTEMIC, {"slot": slot_id, "status": "REUSE_INELIGIBLE", "reasons": reasons}
    assert rs.source_run_dir is not None
    thr = rec["metrics"]["thresholds"]
    body: dict[str, Any] = {
        "schema_id": "main-reuse-record/v1",
        "campaign_id": campaign_id,
        "slot_id": slot_id,
        "model_id": rs.model_id,
        "feature_set": rs.feature_set,
        "fold": rs.fold,
        "seed": rs.seed,
        "candidate_id": rs.candidate_id,
        "config_hash": rs.config_hash,
        "source_campaign_id": rs.source_campaign_id,
        "source_job_id": rs.source_job_id,
        "source_attempt_id": rs.source_attempt_id,
        "source_run_dir": rs.source_run_dir,
        "source_checkpoint_sha256": rec["checkpoint"]["sha256"],
        "source_predictions_sha256": rec["predictions"]["sha256"],
        "original_training_provenance": {
            "freeze_record_sha256": rec["header"]["context"]["freeze_record_sha256"],
            "source_fingerprint": rec["header"]["context"]["source_fingerprint"],
            "authorization_sha256": rec["header"]["context"]["authorization_sha256"],
            "start_time": rec["header"]["start_time"],
            "git_commit": rec["header"]["git"].get("commit"),
        },
        "current_authorization_sha256": auth.issued_hash(),
        "compatibility_chain_head_sha256": h["compatibility_chain_head_sha256"],
        "chain_accepted_freezes": list(h["chain_accepted_freezes"]),
        "validation_artifacts": {
            "predictions_file": f"{rs.source_run_dir}/{rec['predictions']['file']}",
            "predictions_sha256": rec["predictions"]["sha256"],
            "thresholds": thr,
        },
        "grant_operation": grant.operation,
        "counts_as_training_fit": False,
        "registered_at": datetime.now(tz=UTC).isoformat(),
    }
    body["record_sha256"] = config_hash(body)
    path = reuse_record_path(root, campaign_id, rs)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, body, overwrite=False)
    return EXIT_COMPLETED, {"slot": slot_id, "status": "REGISTERED", "record_sha256": body["record_sha256"]}


def execute_main(
    root: Path,
    campaign_id: str,
    *,
    timeout_s: float = 7200.0,
    command: list[str] | None = None,
    progress_every: int = 12,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Register the authorised reuses, then run the training jobs in allowlist order, one process each."""
    import time

    from elliptic_gnn.experiments.numerical_validation import MAX_NUMERICAL_FAILURES
    from elliptic_gnn.infrastructure.provenance import require_clean_for_campaign

    root = Path(root).resolve()
    _require_versions(root)
    require_clean_for_campaign(root, runtime_paths(campaign_id))
    auth, specs, slots, h, _ = _setup(root, campaign_id)
    results: list[dict[str, Any]] = []
    registered = _registered(root, campaign_id, slots)
    for slot in auth.reuse_slots:
        if slot.slot_id in registered:
            results.append({"slot": slot.slot_id, "status": "ALREADY_REGISTERED"})
            continue
        code, out = register_reuse(root, campaign_id, slot.slot_id)
        results.append(out)
        if code != EXIT_COMPLETED:
            log(f"reuse registration failed for {slot.slot_id}: campaign stopped")
            return results
    by_id = {s.job.job_id: s for s in specs}
    executed = numerical = 0
    t0 = time.perf_counter()
    for jid in auth.allowed_job_ids:
        spec = by_id[jid]
        with Ledger(root / LEDGER_FILE) as ledger:
            atts = ledger.attempts(run_identity(spec, h).run_key())
        if atts:
            done = any(a.status == RunStatus.COMPLETED for a in atts)
            results.append(
                {"job": spec.number, "job_id": jid, "status": "ALREADY_COMPLETED" if done else "NOT_RETRIED"}
            )
            continue
        entry = launch_job_process(
            root,
            campaign_id,
            spec,
            h,
            ["main-run", "--campaign", campaign_id, "--job", jid],
            timeout_s=timeout_s,
            command=command,
        )
        executed += 1
        results.append(entry)
        if executed % progress_every == 0:
            ok = sum(r.get("status") in ("COMPLETED", "ALREADY_COMPLETED") for r in results)
            log(f"progress: {executed} executed, {ok} completed, {time.perf_counter() - t0:.0f} s elapsed")
        if entry["status"] in ("FAILED_SYSTEMIC", "FAILED_TIMEOUT"):
            log(f"{entry['status']} at {jid}: campaign stopped")
            break
        numerical += entry["numerical_failure"]
        if numerical >= MAX_NUMERICAL_FAILURES:
            log(f"{numerical} numerical failures: campaign stopped for review")
            results.append({"status": "REVIEW_REQUIRED", "numerical_failures": numerical})
            break
    return results


def main_status(root: Path, campaign_id: str) -> dict[str, Any]:
    root = Path(root).resolve()
    auth, specs, slots, h, _ = _setup(root, campaign_id)
    by_id = {s.job.job_id: s for s in specs}
    counts = {
        "authorized": len(auth.allowed_job_ids),
        "completed": 0,
        "failed": 0,
        "aborted": 0,
        "never_attempted": 0,
    }
    with Ledger(root / LEDGER_FILE) as ledger:
        for jid in auth.allowed_job_ids:
            atts = ledger.attempts(run_identity(by_id[jid], h).run_key())
            if not atts:
                counts["never_attempted"] += 1
            for a in atts:
                key = {"COMPLETED": "completed", "FAILED": "failed", "ABORTED": "aborted"}.get(a.status.value)
                if key:
                    counts[key] += 1
    reg = _registered(root, campaign_id, slots)
    return {
        "campaign_id": campaign_id,
        "counts": counts,
        "reuse_authorized": len(auth.reuse_slots),
        "reuse_registered": len([s for s in auth.reuse_slots if s.slot_id in reg]),
        "revoked": auth.revoked,
        "closed_at": str(auth.closed_at) if auth.closed_at else None,
    }


# ---------------------------------------------------------------- aggregation
def _finite(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _finite(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_finite(v) for v in obj]
    return obj


def _threshold_check(run_dir: Path, rec: dict[str, Any]) -> list[str]:
    """Threshold provenance: bound to this checkpoint and to the canonical validation predictions."""
    from elliptic_gnn.evaluation.predictions import load_predictions
    from elliptic_gnn.evaluation.thresholds import _prediction_hash

    thr = rec["metrics"]["thresholds"]
    reasons = []
    if thr.get("checkpoint_sha256") != rec["checkpoint"]["sha256"]:
        reasons.append("threshold record is not bound to this checkpoint")
    pred, _ = load_predictions(
        run_dir / rec["predictions"]["file"], expected_sha256=rec["predictions"]["sha256"]
    )
    if thr.get("validation_predictions_sha256") != _prediction_hash(pred):
        reasons.append("threshold record is not bound to the canonical validation predictions")
    return reasons


def _slot_metrics(rec: dict[str, Any]) -> dict[str, Any]:
    m = rec["metrics"]
    at = m["at_threshold"]
    return {
        "pooled_ap": m["pooled_ap"],
        "macro_snapshot_ap": m["macro_snapshot_ap"],
        "roc_auc": m["roc_auc"],
        "per_snapshot_ap": m["per_snapshot_ap"],
        "excluded_snapshots": m["excluded_snapshots"],
        "n_labelled": m["n_labelled"],
        "n_unknown_excluded": m["n_unknown_excluded"],
        "at_threshold": {
            name: {k: at[name].get(k) for k in (*THRESHOLD_METRICS, "tn", "fp", "fn", "tp")} for name in at
        },
    }


def aggregate_main(root: Path, campaign_id: str) -> dict[str, Any]:
    """Every logical slot (trained or reused) with exactly one eligible result, and the summaries."""
    from elliptic_gnn.experiments.cross_version import job_provenance, load_authorities
    from elliptic_gnn.experiments.hpo_campaign import _verified_record

    root = Path(root).resolve()
    auth, specs, slots, h, _ = _setup(root, campaign_id)
    authorities = load_authorities(root)
    by_id = {s.job.job_id: s for s in specs}
    rows: list[dict[str, Any]] = []
    with Ledger(root / LEDGER_FILE) as ledger:
        for jid in auth.allowed_job_ids:
            s = by_id[jid]
            atts = ledger.attempts(run_identity(s, h).run_key())
            row: dict[str, Any] = {
                "slot_id": jid,
                "kind": "trained",
                "number": s.number,
                "model_id": s.job.model_id,
                "feature_set": s.job.feature_set,
                "fold": s.job.fold,
                "seed": s.job.seed,
                "candidate_id": s.candidate_id,
                "config_hash": s.config_hash,
                "historical_attempts": [a.status.value for a in atts],
                "eligible": False,
                "reasons": [],
            }
            completed = [a for a in atts if a.status == RunStatus.COMPLETED]
            if not atts:
                row["status"] = "NEVER_ATTEMPTED"
            elif len(completed) > 1:
                row["status"], row["reasons"] = "INTEGRITY_FAILED", ["more than one completed attempt"]
            elif not completed:
                row["status"] = atts[-1].status.value
            else:
                a = completed[0]
                run_dir = attempt_dir(root, campaign_id, s, a)
                rec, why = _verified_record(root, run_dir)
                reasons = [why] if why else []
                if rec is not None and not why:
                    ok, pwhy, _ = job_provenance(
                        authorities, rec["header"]["context"], a.start_time or a.planned_at, 1
                    )
                    reasons += [] if ok else ["provenance: " + "; ".join(pwhy)]
                    reasons += _threshold_check(run_dir, rec)
                row["status"] = "COMPLETED" if not reasons else "INTEGRITY_FAILED"
                row["reasons"] = reasons
                if rec is not None:
                    row |= _row_from_record(root, rec, run_dir, a.attempt_id)
                row["eligible"] = not reasons
            rows.append(row)
    for slot in auth.reuse_slots:
        rs = next(x for x in slots if x.slot_id == slot.slot_id)
        row = {
            "slot_id": slot.slot_id,
            "kind": "reused",
            "model_id": slot.model_id,
            "feature_set": slot.feature_set,
            "fold": slot.fold,
            "seed": slot.seed,
            "candidate_id": rs.candidate_id,
            "config_hash": slot.config_hash,
            "eligible": False,
            "reasons": [],
        }
        path = reuse_record_path(root, campaign_id, rs)
        if not path.is_file():
            row["status"] = "NOT_REGISTERED"
        else:
            rr = json.loads(path.read_text(encoding="utf-8"))
            reasons = []
            if config_hash({k: v for k, v in rr.items() if k != "record_sha256"}) != rr.get("record_sha256"):
                reasons.append("reuse record self-hash mismatch")
            run_dir = root / rr["source_run_dir"]
            rec, why = _verified_record(root, run_dir)
            if why or rec is None:
                reasons.append(why or "source record missing")
            elif (rec["checkpoint"]["sha256"], rec["predictions"]["sha256"]) != (
                slot.source_checkpoint_sha256,
                slot.source_predictions_sha256,
            ):
                reasons.append("source artifacts differ from the authorised reuse slot")
            else:
                reasons += _threshold_check(run_dir, rec)
                row |= _row_from_record(root, rec, run_dir, rr["source_attempt_id"])
                row["source_job_id"] = rr["source_job_id"]
            row["status"] = "REUSED" if not reasons else "INTEGRITY_FAILED"
            row["reasons"] = reasons
            row["eligible"] = not reasons
        rows.append(row)
    return {
        "campaign_id": campaign_id,
        "rows": rows,
        "summary": summarize(rows),
        "hashes": h,
        "authorization": auth,
    }


def _row_from_record(root: Path, rec: dict[str, Any], run_dir: Path, attempt_id: str) -> dict[str, Any]:
    from elliptic_gnn.config.freeze import FREEZE_MANIFEST

    pol = json.loads((Path(root) / FREEZE_MANIFEST).read_text(encoding="utf-8"))["policy_section_hashes"]
    thr = rec["metrics"]["thresholds"]
    t = rec["training"]
    res = rec["resources"]
    return {
        "attempt_id": attempt_id,
        "run_dir": run_dir.relative_to(root).as_posix(),
        "checkpoint_sha256": rec["checkpoint"]["sha256"],
        "checkpoint_bytes": rec["checkpoint"]["bytes"],
        "predictions_sha256": rec["predictions"]["sha256"],
        "predictions_bytes": rec["predictions"]["bytes"],
        "freeze_record_sha256": rec["header"]["context"]["freeze_record_sha256"],
        "device_actual": rec["device_actual"],
        "n_params": rec["complexity"].get("total"),
        "metrics": _slot_metrics(rec),
        "thresholds": {
            "policy_section_sha256": pol.get("threshold_policy"),
            "default": thr["default"],
            "f1_opt": thr["f1_opt"],
            "low_fpr": thr["low_fpr"],
            "low_fpr_status": thr["low_fpr_status"],
            "target_fpr": thr["target_fpr"],
            "validation_fpr_at_low_fpr": thr["validation_fpr_at_low_fpr"],
            "validation_recall_at_low_fpr": thr["validation_recall_at_low_fpr"],
            "validation_predictions_sha256": thr["validation_predictions_sha256"],
            "bound_checkpoint_sha256": thr.get("checkpoint_sha256"),
        },
        "training": {
            k: t.get(k)
            for k in (
                "best_epoch",
                "best_iteration",
                "best_val_ap",
                "epochs_run",
                "boosting_rounds_run",
                "stopped_early",
                "stopping_epoch",
                "early_stopping_reason",
                "initial_parameter_sha256",
                "initial_train_loss",
                "final_train_loss",
                "seconds_per_epoch",
                "seconds_per_round",
            )
            if k in t
        }
        | {"history_length": len(t.get("val_ap_trajectory") or [])},
        "resources": {
            k: res.get(k)
            for k in (
                "data_loading_s",
                "graph_preparation_s",
                "proxy_preparation_s",
                "fold_construction_s",
                "training_wall_s",
                "training_cpu_s",
                "process_os_peak_rss_bytes",
                "gpu_peak_allocated_bytes",
                "gpu_peak_reserved_bytes",
                "validation_predict_wall_s",
                "checkpoint_serialization_s",
                "end_to_end_job_wall_s",
                "inference_benchmark",
            )
        },
        "roundtrip": {
            k: rec["roundtrip"].get(k) for k in ("max_abs_score_diff", "tolerance", "policy", "decision")
        },
        "gates": rec.get("gates"),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Seed-level metrics first, then per (model, feature set) summaries, paired differences, RQ6, steps."""
    from scipy.stats import kendalltau  # type: ignore[import-untyped]  # SAP 8a Kendall tau

    from elliptic_gnn.statistics.effects import paired_effect, seed_summary

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["model_id"], r["feature_set"]), []).append(r)
    per_group: dict[str, Any] = {}
    seed_ap: dict[tuple[str, str], dict[int, float]] = {}
    for (m, fs), rs in sorted(groups.items()):
        ok = [r for r in rs if r["eligible"]]
        complete = len(ok) == len(rs)
        stats: dict[str, Any] = {}
        for metric in MAIN_METRICS:
            vals = _defined({r["seed"]: r["metrics"][metric] for r in ok})
            stats[metric] = _summary(seed_summary, vals)
        for metric in THRESHOLD_METRICS:
            vals = _defined({r["seed"]: r["metrics"]["at_threshold"]["f1_opt"].get(metric) for r in ok})
            stats[f"f1_opt_{metric}"] = _summary(seed_summary, vals)
        steps: dict[str, list[float]] = {}
        for r in ok:
            for st, v in r["metrics"]["per_snapshot_ap"].items():
                if v is not None and np.isfinite(float(v)):  # undefined steps are not estimable
                    steps.setdefault(str(st), []).append(float(v))
        per_group[f"{m}/{fs}"] = {
            "model_id": m,
            "feature_set": fs,
            "seeds_expected": sorted(r["seed"] for r in rs),
            "seeds_eligible": sorted(r["seed"] for r in ok),
            "complete": complete,
            "seed_metrics": {str(r["seed"]): r["metrics"]["pooled_ap"] for r in ok},
            "summary": stats,
            "time_step_ap": {
                st: {"mean": float(np.mean(v)), "n": len(v)}
                for st, v in sorted(steps.items(), key=lambda x: int(x[0]))
            },
        }
        if complete:
            seed_ap[(m, fs)] = {r["seed"]: float(r["metrics"]["pooled_ap"]) for r in ok}
    paired: dict[str, Any] = {}
    for fs in ("TX", "LOCAL", "FULL"):
        for other in COMPARATORS:
            paired[f"{fs}/{RA}-{other}"] = _paired(
                paired_effect, seed_ap.get((RA, fs)), seed_ap.get((other, fs))
            )
    rq6: dict[str, Any] = {"model_differences": {}, "rankings": {}, "kendall_tau": {}}
    models = sorted({m for m, _ in groups})
    for m in models:
        for a, b in FS_PAIRS:
            rq6["model_differences"][f"{m}/{a}-{b}"] = _paired(
                paired_effect, seed_ap.get((m, a)), seed_ap.get((m, b))
            )
    means = {
        fs: {m: float(np.mean(list(v.values()))) for (m, f), v in seed_ap.items() if f == fs}
        for fs in ("TX", "LOCAL", "FULL")
    }
    for fs, mv in means.items():
        rq6["rankings"][fs] = [m for m, _ in sorted(mv.items(), key=lambda x: -x[1])]
    for a, b in FS_PAIRS:
        common = sorted(set(means[a]) & set(means[b]))
        if len(common) >= 2:
            tau = kendalltau([means[a][m] for m in common], [means[b][m] for m in common])
            rq6["kendall_tau"][f"{a}-{b}"] = {
                "tau": float(tau.statistic),
                "models": common,
                "note": "descriptive point estimate; the time-step bootstrap of tau belongs to the final "
                "analysis (SAP 8a)",
            }
        else:
            rq6["kendall_tau"][f"{a}-{b}"] = {
                "tau": None,
                "models": common,
                "note": "NOT_ESTIMABLE: fewer than two complete models",
            }
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {
        "label": "DEVELOPMENT / VALIDATION (F3 validation steps 29-34; not test evidence)",
        "slot_status_counts": counts,
        "slots": len(rows),
        "eligible_slots": sum(r["eligible"] for r in rows),
        "per_group": per_group,
        "paired_ra_dirsage": paired,
        "feature_set_sensitivity": rq6,
    }


def _defined(values: dict[int, Any]) -> dict[int, float]:
    """Seed values that are defined (frozen undefined-metric policy: NOT_ESTIMABLE values are left out)."""
    return {k: float(v) for k, v in values.items() if v is not None and np.isfinite(float(v))}


def _summary(fn: Any, vals: dict[int, float]) -> dict[str, Any] | None:
    if not vals:
        return None
    s = fn(vals)
    return {"n": s.n, "mean": s.mean, "sd": s.sd, "median": s.median, "min": s.minimum, "max": s.maximum}


def _paired(fn: Any, a: dict[int, float] | None, b: dict[int, float] | None) -> dict[str, Any]:
    if not a or not b or sorted(a) != sorted(b):
        return {"status": "NOT_ESTIMABLE", "reason": "both sides need the same complete seed set"}
    e = fn(a, b)
    return {
        "status": "OK",
        "per_seed": {str(k): v for k, v in e.per_seed.items()},
        "mean": e.mean,
        "sd": e.sd,
        "median": e.median,
        "sign_agreement": e.sign_agreement,
        "note": "descriptive seed-paired differences; no hypothesis test",
    }


def write_main_manifests(root: Path, campaign_id: str) -> dict[str, Path]:
    """Write the immutable checkpoint, threshold and summary manifests (once each)."""
    from elliptic_gnn.infrastructure.atomic import atomic_write_json

    root = Path(root).resolve()
    agg = aggregate_main(root, campaign_id)
    auth: MainCampaignAuthorization = agg["authorization"]
    rows = agg["rows"]
    common = {
        "campaign_id": campaign_id,
        "development_only": True,
        "label": "DEVELOPMENT / VALIDATION",
        "freeze_record_sha256": agg["hashes"]["protocol_freeze_sha256"],
        "authorization_sha256": auth.issued_hash(),
        "selection_manifest_sha256": auth.selection_manifest_sha256,
        "exactly_one_result_per_logical_slot": all(
            len([a for a in r.get("historical_attempts", []) if a == "COMPLETED"]) <= 1 for r in rows
        ),
    }
    checkpoints = common | {
        "schema_id": "main-checkpoint-manifest/v1",
        "slots": [
            {
                k: r.get(k)
                for k in (
                    "slot_id",
                    "kind",
                    "status",
                    "eligible",
                    "reasons",
                    "model_id",
                    "feature_set",
                    "fold",
                    "seed",
                    "candidate_id",
                    "config_hash",
                    "attempt_id",
                    "run_dir",
                    "source_job_id",
                    "checkpoint_sha256",
                    "checkpoint_bytes",
                    "predictions_sha256",
                    "predictions_bytes",
                    "freeze_record_sha256",
                    "device_actual",
                    "n_params",
                    "historical_attempts",
                )
            }
            for r in rows
        ],
    }
    thresholds = common | {
        "schema_id": "validation-threshold-manifest/v1",
        "policy": "default 0.5; f1_opt largest maximiser; low_fpr target 0.01, max recall, ties -> largest; "
        "none feasible -> +inf",
        "slots": [
            {
                "slot_id": r["slot_id"],
                "model_id": r["model_id"],
                "feature_set": r["feature_set"],
                "fold": r["fold"],
                "seed": r["seed"],
                "eligible": r["eligible"],
                "checkpoint_sha256": r.get("checkpoint_sha256"),
                "predictions_sha256": r.get("predictions_sha256"),
                **(r.get("thresholds") or {}),
            }
            for r in rows
        ],
    }
    summary = common | {"schema_id": "main-development-summary/v1", "summary": agg["summary"], "slots": rows}
    out = {}
    d = root / MAIN_MANIFEST_DIR
    d.mkdir(parents=True, exist_ok=True)
    for name, body in (
        ("main_checkpoint_manifest", checkpoints),
        ("validation_threshold_manifest", thresholds),
        ("main_development_summary", summary),
    ):
        path = d / f"{name}_{campaign_id}.json"
        if path.exists():
            raise IntegrityError(f"{path.name} exists; a main manifest is never overwritten")
        body = _finite(json.loads(json.dumps(body, default=str)))
        body["manifest_sha256"] = config_hash(body)
        atomic_write_json(path, body, overwrite=False)
        out[name] = path
    return out


# ---------------------------------------------------------------- readiness and audit
def main_plan_readiness(root: Path, campaign_id: str = "FAZ7B-MAIN", phase: str = "FAZ_7B") -> dict[str, Any]:
    """Executable resolution of the whole main plan without loading data or running a model."""
    from elliptic_gnn.experiments.hpo_continuation import _context_event  # noqa: F401 - import check

    root = Path(root)
    kind = _kind(phase)
    jobs = main_jobs(root, kind)
    specs = main_specs(root, campaign_id, phase)
    slots = reuse_specs(root, phase)
    h = main_hashes(root, phase, require_freeze=False)
    fsets = {j.feature_set for j in jobs}
    deps, dep_problems = satisfied_dependencies(root, phase, h, fsets)
    problems = list(dep_problems)
    if len(specs) != len(jobs):
        problems.append(f"{len(jobs) - len(specs)} training jobs without a resolvable selected configuration")
    dests = {destination(s) for s in specs}
    keys = {run_identity(s, h).run_key() for s in specs}
    if len(dests) != len(specs) or len(keys) != len(specs):
        problems.append("artifact destinations or ledger run keys are not unique")
    for s in specs:
        j = s.job
        if j.device != ("cpu" if j.model_id in ("rf", "xgb") else "cuda") or j.fold != "F3":
            problems.append(f"{j.job_id}: device or fold outside the frozen policy")
        missing = [d for d in j.depends_on if d not in deps]
        if missing:
            problems.append(f"{j.job_id}: unmet {missing}")
    reuse_ok = 0
    for rs in slots:
        _, reasons = verify_reuse_source(root, rs, h)
        if reasons:
            problems.append(f"{rs.slot_id}: {reasons}")
        else:
            reuse_ok += 1
    now = datetime.now(tz=UTC).replace(microsecond=0)
    try:  # every operation must be representable in the authorisation schema
        seal_main(
            {
                "campaign_id": campaign_id,
                "approved_phase": phase,
                "scope": kind.scope,
                "protocol_freeze_sha256": h["protocol_freeze_sha256"],
                "compatibility_chain_head_sha256": h["compatibility_chain_head_sha256"],
                "plan_sha256": h["plan_sha256"],
                "matrix_sha256": h["matrix_sha256"],
                "selection_campaign_id": kind.selection_campaign,
                "selection_manifest_sha256": h["selection_manifest_sha256"] or "0" * 64,
                "selection_manifest_file_sha256": h["selection_manifest_file_sha256"] or "0" * 64,
                "selected_config_hashes": h["selected_config_hashes"],
                "source_fingerprint": h["source_fingerprint"],
                "environment_fingerprint": h["environment_fingerprint"],
                "dataset_manifest_sha256": h["dataset_manifest_sha256"],
                "graph_artifact_root": h["graph_artifact_root"],
                "graph_index_sha256": h["graph_index_sha256"],
                "scaler_manifest_sha256": h["scaler_manifest_sha256"],
                "proxy_scaler_manifest_sha256": h["proxy_scaler_manifest_sha256"],
                "allowed_job_ids": [s.job.job_id for s in specs],
                "job_config_hashes": {s.job.job_id: s.config_hash for s in specs},
                "job_devices": {s.job.job_id: s.job.device for s in specs},
                "job_models": {s.job.job_id: s.job.model_id for s in specs},
                "job_folds": {s.job.job_id: s.job.fold for s in specs},
                "job_feature_sets": {s.job.job_id: s.job.feature_set for s in specs},
                "job_seeds": {s.job.job_id: s.job.seed for s in specs},
                "job_destinations": {s.job.job_id: destination(s) for s in specs},
                "reuse_slots": [
                    {
                        "slot_id": s.slot_id,
                        "model_id": s.model_id,
                        "feature_set": s.feature_set,
                        "fold": s.fold,
                        "seed": s.seed,
                        "config_hash": s.config_hash,
                        "source_campaign_id": s.source_campaign_id,
                        "source_job_id": s.source_job_id,
                        "source_attempt_id": s.source_attempt_id or "",
                        "source_checkpoint_sha256": "0" * 64,
                        "source_predictions_sha256": "0" * 64,
                        "source_freeze_record_sha256": "0" * 64,
                        "source_authorization_sha256": "0" * 64,
                    }
                    for s in slots
                ],
                "validation_operations": list(VALIDATION_OPERATIONS),
                "max_training_runs": len(specs),
                "max_reuse_registrations": len(slots),
                "issued_at": now,
                "expires_at": now + timedelta(hours=1),
                "approved_by_user": True,
                "approval_statement": "IN-MEMORY READINESS CHECK - never written, grants nothing",
                "approval_reference": "readiness check",
            }
        )
        schema_ok = True
    except ValueError as exc:
        schema_ok = False
        problems.append(f"authorisation schema cannot represent the plan: {exc}")
    by_model: dict[str, int] = {}
    by_fs: dict[str, int] = {}
    for s in specs:
        by_model[s.job.model_id] = by_model.get(s.job.model_id, 0) + 1
        by_fs[s.job.feature_set] = by_fs.get(s.job.feature_set, 0) + 1
    slots_total = len(specs) + len(slots)
    return {
        "training_specs": len(specs),
        "plan_training_jobs": len(jobs),
        "reuse_specs": len(slots),
        "reuse_eligible": reuse_ok,
        "logical_slots": slots_total,
        "by_model": by_model,
        "by_feature_set": by_fs,
        "dependencies_satisfied": sorted(deps),
        "schema_representable": schema_ok,
        "unique_destinations": len(dests),
        "selected_configs": {s.job.model_id: s.candidate_id for s in specs},
        "input_dims": sorted(
            {(s.job.feature_set, getattr(s.config, "in_dim", None)) for s in specs}, key=str
        ),
        "problems": problems,
        "passed": not problems and schema_ok,
        "model_execution": "none",
    }


def audit_main(root: Path, campaign_id: str) -> dict[str, Any]:
    from elliptic_gnn.config.freeze import verify_freeze_manifest
    from elliptic_gnn.config.loader import load_research_config
    from elliptic_gnn.experiments.cross_version import compatibility_chain, job_provenance, load_authorities
    from elliptic_gnn.experiments.hpo_continuation import _context_event
    from elliptic_gnn.infrastructure.paths import audit_log_path
    from elliptic_gnn.infrastructure.test_access import TestAccessGuard

    root = Path(root).resolve()
    checks: dict[str, dict[str, Any]] = {}
    auth, specs, slots, h, _ = _setup(root, campaign_id)
    sealed = auth.body_hash() == auth.authorization_sha256
    same_inputs = (
        auth.selection_manifest_sha256 == h["selection_manifest_sha256"]
        and auth.plan_sha256 == h["plan_sha256"]
        and auth.matrix_sha256 == h["matrix_sha256"]
    )
    if auth.revoked and auth.protocol_freeze_sha256 != h["protocol_freeze_sha256"]:
        # v1.0.5 (ERRATA E-16): a completed, revoked campaign is audited against its original freeze record
        from elliptic_gnn.experiments.historical_audit import historical_binding

        hist = historical_binding(
            root,
            sealed=sealed,
            protocol_freeze_sha256=auth.protocol_freeze_sha256,
            source_fingerprint=auth.source_fingerprint,
            environment_fingerprint=auth.environment_fingerprint,
            compatibility_chain_head_sha256=auth.compatibility_chain_head_sha256,
            revoked=auth.revoked,
            closed_at=auth.closed_at,
        )
        checks["authorization"] = {"passed": hist["passed"] and same_inputs, "detail": hist}
    else:
        bound = (
            auth.protocol_freeze_sha256 == h["protocol_freeze_sha256"]
            and auth.compatibility_chain_head_sha256 == h["compatibility_chain_head_sha256"]
            and same_inputs
        )
        checks["authorization"] = {
            "passed": sealed and bound,
            "detail": {"revoked": auth.revoked, "closed_at": str(auth.closed_at)},
        }
    authorities = load_authorities(root)
    by_id = {s.job.job_id: s for s in specs}
    with Ledger(root / LEDGER_FILE) as ledger:
        per_job = {j: ledger.attempts(run_identity(by_id[j], h).run_key()) for j in auth.allowed_job_ids}
        open_ = sum(a.status in (RunStatus.PLANNED, RunStatus.RUNNING) for a in ledger.attempts())
        own = set(_kind(auth.approved_phase).experiments)
        dev = [
            a
            for a in ledger.attempts()
            if a.identity.stage.value == "dev" and a.identity.experiment_id in own
        ]
        unbacked = []
        for a in dev:
            ctx = _context_event(ledger, a.attempt_id)
            if (
                ctx is None
                or not job_provenance(authorities, ctx, a.start_time or a.planned_at, a.attempt_no)[0]
            ):
                unbacked.append(a.attempt_id)
        test_attempts = sum(a.identity.stage.value == "test" for a in ledger.attempts())
    if test_attempts:  # v1.0.5: test attempts are legitimate only when backed by a final-test authority
        from elliptic_gnn.experiments.cross_version import classify_ledger_attempts

        test_attempts -= classify_ledger_attempts(root)["counts"].get("AUTHORIZED_TEST", 0)
    total = sum(len(v) for v in per_job.values())
    checks["ledger"] = {
        "passed": all(len(v) <= 1 for v in per_job.values())
        and open_ == 0
        and total <= auth.max_training_runs
        and len(dev) == total,
        "detail": {
            "attempts": total,
            "limit": auth.max_training_runs,
            "open": open_,
            "dev_attempts": len(dev),
        },
    }
    checks["attempt_provenance"] = {
        "passed": not unbacked,
        "detail": f"{len(dev) - len(unbacked)} backed; unbacked {unbacked[:5]}",
    }
    checks["no_test_attempts"] = {"passed": test_attempts == 0, "detail": test_attempts}
    agg = aggregate_main(root, campaign_id)
    bad = [r["slot_id"] for r in agg["rows"] if r["status"] == "INTEGRITY_FAILED"]
    checks["artifacts_and_thresholds"] = {
        "passed": not bad,
        "detail": f"{len(bad)} integrity failures {bad[:3]}",
    }
    reg = _registered(root, campaign_id, slots)
    checks["reuse_records"] = {
        "passed": not bad,
        "detail": f"{len([s for s in auth.reuse_slots if s.slot_id in reg])}/{len(auth.reuse_slots)} "
        "registered",
    }
    v = verify_freeze_manifest(root)
    checks["freeze_record"] = {"passed": v["passed"], "detail": v["mismatches"]}
    c = compatibility_chain(root)
    checks["compatibility_chain"] = {
        "passed": c["passed"],
        "detail": {"links": len(c["links"]), "problems": c["problems"][:3]},
    }
    cfg = load_research_config(root / "configs" / "project.yaml")
    st = TestAccessGuard(
        root,
        audit_log_path(root, cfg.test_access.audit_log),
        root / cfg.test_access.campaign_registry,
        campaigns_allowed=cfg.test_access.campaigns_allowed,
    ).status()
    from elliptic_gnn.experiments.historical_audit import lock_consistent

    checks["final_test_lock"] = {
        "passed": lock_consistent(root, st),  # v1.0.5: LOCKED 0/1 or an authorised final campaign
        "detail": f"{st['state']} {st['campaigns_executed']}/{st['campaigns_allowed']}",
    }
    return {
        "passed": all(x["passed"] for x in checks.values()),
        "checks": checks,
        "slot_status_counts": agg["summary"]["slot_status_counts"],
    }
