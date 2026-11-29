"""Generic authorised campaign execution (amendment v1.0.1; CAMPAIGN_EXECUTION_GUIDE.md).

A campaign is a list of plan jobs bound by one sealed ``campaign-authorization/v2`` file
(``configs/authorizations/<campaign_id>.json``). The authorisation's allowlist order is the execution order
and is fixed before the first job. Every job:

1. is checked by :class:`CampaignGuard` against the authorisation and the live context: freeze record hash,
   plan hash, frozen matrix hash, source and environment fingerprints, dataset and graph hashes, job binding
   (model / fold / feature set / seed / device / configuration hash), counts and attempts from the ledger;
2. requires a clean source and configuration state (``require_clean_for_campaign``; approved runtime paths:
   the audit log, the ledger export and the campaign output directory);
3. passes the resource preflight; runs in its own process with the 7,200 s limit, strictly sequentially;
4. loads development artifacts for its own fold through the audited adapter only inside ``active_grant``
   (the adapter's grant-gated purpose, historically named ``pilot``);
5. records PLANNED -> RUNNING -> COMPLETED | FAILED in the research ledger plus an append-only
   campaign-context event; never retried, never re-batched, never moved to another device.

The job body is fold-parametrised (any development fold, any feature set built for it); training itself is the
frozen model code (``model.fit``). The historical pilot runner is not changed. Which campaign kinds exist is
decided by :data:`SPEC_BUILDERS`; building specs grants nothing.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from elliptic_gnn.config.schema import Stage
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.experiments.campaign_kinds import spec_builders
from elliptic_gnn.experiments.numerical_validation import (
    MAX_NUMERICAL_FAILURES,
    NumericalToleranceError,
    inputs_sha256,
    roundtrip_validation,
)
from elliptic_gnn.experiments.pilot_runner import (
    EXIT_COMPLETED,
    EXIT_JOB_FAILURE,
    EXIT_SYSTEMIC,
    TARGET_FPR,
    TimedSource,
    _alignment,
    _classify,
    _gate_extras,
    _git,
    _Lock,
    _write,
    preflight,
    state_sha256,
)
from elliptic_gnn.experiments.plan import Job
from elliptic_gnn.infrastructure.ledger import Ledger, RunIdentity, RunStatus
from elliptic_gnn.training.campaign_authorization import (
    CampaignAuthorization,
    CampaignAuthorizationError,
    CampaignContext,
    CampaignGuard,
    seal_campaign,
)

__all__ = [
    "CAMPAIGNS_ROOT",
    "SPEC_BUILDERS",
    "CampaignJobSpec",
    "attempt_dir",
    "authorization_path",
    "campaign_context",
    "campaign_hashes",
    "campaign_status",
    "close_campaign_authorization",
    "create_campaign_authorization",
    "execute_authorized_job",
    "execute_campaign",
    "launch_job_process",
    "load_campaign_authorization",
    "load_specs",
    "run_campaign_job",
    "run_identity",
    "train_job_body",
]

CAMPAIGNS_ROOT = Path("artifacts") / "campaigns"
AUTH_DIR = Path("configs") / "authorizations"
LEDGER_FILE = Path("artifacts") / "manifests" / "ledger.sqlite"
STAGES = {"hpo": Stage.HPO, "dev": Stage.DEV}
#: Campaign kinds with an implemented spec builder (phase -> "module:function").
#: Building specs authorises nothing.
#: Derived from the campaign-kind registry (amendment v1.0.3): only active kinds have an executable builder.
SPEC_BUILDERS = spec_builders()


@dataclass(frozen=True)
class CampaignJobSpec:
    """One validated campaign job: plan job, candidate identity and the exact model configuration."""

    campaign_id: str
    number: str  # execution position, e.g. J001
    job: Job
    candidate_id: str | None
    config: Any

    @property
    def slug(self) -> str:
        cand = self.candidate_id or "none"
        return f"{self.number}_{self.job.model_id}_{self.job.fold}_{cand}"

    @property
    def config_hash(self) -> str:
        return str(self.config.config_hash())


def authorization_path(root: Path, campaign_id: str) -> Path:
    return Path(root) / AUTH_DIR / f"{campaign_id}.json"


def campaign_dir(root: Path, campaign_id: str) -> Path:
    return Path(root) / CAMPAIGNS_ROOT / campaign_id


def load_campaign_authorization(root: Path, campaign_id: str) -> CampaignAuthorization | None:
    path = authorization_path(root, campaign_id)
    if not path.is_file():
        return None
    return CampaignAuthorization.model_validate_json(path.read_text(encoding="utf-8"))


def load_specs(
    root: Path, phase: str, campaign_id: str, job_ids: list[str] | None = None
) -> list[CampaignJobSpec]:
    """Specs of a campaign kind, optionally restricted (and ordered) by ``job_ids``."""
    target = SPEC_BUILDERS.get(phase)
    if target is None:
        raise IntegrityError(f"no campaign runner is implemented for {phase}")
    mod, fn = target.split(":")
    specs: list[CampaignJobSpec] = getattr(importlib.import_module(mod), fn)(root, campaign_id)
    if job_ids is None:
        return specs
    by_id = {s.job.job_id: s for s in specs}
    unknown = [j for j in job_ids if j not in by_id]
    if unknown:
        raise IntegrityError(f"jobs not in the {phase} plan: {unknown[:3]}")
    return [replace_number(by_id[j], f"J{i:03d}") for i, j in enumerate(job_ids, start=1)]


def replace_number(spec: CampaignJobSpec, number: str) -> CampaignJobSpec:
    return CampaignJobSpec(spec.campaign_id, number, spec.job, spec.candidate_id, spec.config)


#: Placeholder used only by the in-memory readiness check before a freeze record exists (never authorises).
PENDING_FREEZE = "0" * 64


def campaign_hashes(root: Path, *, require_freeze: bool = True) -> dict[str, str]:
    """Live identity the authorisation must match (freeze record, plan, matrix, code, environment, data)."""
    from elliptic_gnn.config.freeze import FREEZE_MANIFEST, file_sha256
    from elliptic_gnn.config.loader import load_research_config
    from elliptic_gnn.experiments.plan import load_plan
    from elliptic_gnn.graphs.pipeline import GraphPipeline
    from elliptic_gnn.infrastructure.artifacts import sha256_file
    from elliptic_gnn.infrastructure.environment import environment_fingerprint
    from elliptic_gnn.infrastructure.provenance import tree_fingerprint

    root = Path(root)
    freeze = root / FREEZE_MANIFEST
    if not freeze.is_file() and require_freeze:
        raise IntegrityError("no authoritative protocol freeze record")
    cfg = load_research_config(root / "configs" / "project.yaml")
    pipe = GraphPipeline(root)
    return {
        "protocol_freeze_sha256": (
            str(json.loads(freeze.read_text(encoding="utf-8"))["manifest_sha256"])
            if freeze.is_file()
            else PENDING_FREEZE
        ),
        "plan_sha256": load_plan(root).plan_sha256,
        "matrix_sha256": file_sha256(root / cfg.experiment_matrix_file),
        "source_fingerprint": tree_fingerprint(root, "src"),
        "environment_fingerprint": str(environment_fingerprint()["fingerprint"]),
        "dataset_manifest_sha256": str(pipe.upstream["dataset_manifest_sha256"]),
        "graph_artifact_root": f"artifacts/graphs/{pipe.store.root_hash}",
        "graph_index_sha256": sha256_file(pipe.store.index_path),
        "partition_manifest_sha256": str(pipe.upstream["partition_manifest_sha256"]),
    }


def run_identity(spec: CampaignJobSpec, h: dict[str, str]) -> RunIdentity:
    return RunIdentity(
        experiment_id=spec.job.experiment_id,
        stage=STAGES[spec.job.stage],
        model_id=spec.job.model_id,
        feature_set=spec.job.feature_set,
        fold=spec.job.fold,
        seed=spec.job.seed,
        config_hash=spec.config_hash,
        dataset_hash=h["dataset_manifest_sha256"],
        split_manifest_hash=h["partition_manifest_sha256"],
        graph_variant=spec.job.graph_variant.replace("_", "-"),
    )


def campaign_context(
    root: Path, ledger: Ledger, specs: list[CampaignJobSpec], h: dict[str, str]
) -> CampaignContext:
    """Consumed budget, completed and attempted jobs of this campaign, from the research ledger."""
    keys = {run_identity(s, h).run_key(): s for s in specs}
    stages = {STAGES[s.job.stage] for s in specs}
    train = inference = 0
    completed: set[str] = set()
    attempted: set[str] = set()
    for rec in ledger.attempts():
        if rec.identity.stage not in stages:
            continue
        spec = keys.get(rec.run_key)
        if spec is None:
            raise IntegrityError(
                f"ledger attempt {rec.attempt_id} ({rec.identity.stage}) is not a job of this campaign"
            )
        attempted.add(spec.job.job_id)
        if spec.job.operation == "train":
            train += 1
        else:
            inference += 1
        if rec.status == RunStatus.COMPLETED:
            completed.add(spec.job.job_id)
    return CampaignContext(
        protocol_freeze_sha256=h["protocol_freeze_sha256"],
        plan_sha256=h["plan_sha256"],
        dataset_manifest_sha256=h["dataset_manifest_sha256"],
        graph_artifact_root=h["graph_artifact_root"],
        graph_index_sha256=h["graph_index_sha256"],
        consumed_training_runs=train,
        consumed_inference_evals=inference,
        completed_job_ids=frozenset(completed),
        attempted_job_ids=frozenset(attempted),
        matrix_sha256=h["matrix_sha256"],
        source_fingerprint=h["source_fingerprint"],
        environment_fingerprint=h["environment_fingerprint"],
    )


def runtime_paths(campaign_id: str) -> tuple[str, ...]:
    return (
        "artifacts/manifests/test_access_audit.jsonl",
        "artifacts/manifests/ledger.jsonl",
        "artifacts/manifests/test_campaigns.json",  # v1.0.5: single-campaign lock registry
        f"{CAMPAIGNS_ROOT.as_posix()}/{campaign_id}/",
    )


# ---------------------------------------------------------------- authorisation lifecycle
def create_campaign_authorization(
    root: Path,
    campaign_id: str,
    phase: str,
    *,
    approval_statement: str,
    approval_reference: str,
    job_ids: list[str] | None = None,
    valid_hours: float = 72.0,
    now: datetime | None = None,
) -> Path:
    """Seal a v2 authorisation for exactly ``job_ids`` (default: every job of the campaign kind).

    Refused unless the freeze record verifies and source and configuration are clean. Never overwrites.
    """
    from elliptic_gnn.config.freeze import verify_freeze_manifest
    from elliptic_gnn.infrastructure.provenance import require_clean_for_campaign
    from elliptic_gnn.training.campaign_authorization import PHASE_SCOPE

    root = Path(root)
    path = authorization_path(root, campaign_id)
    if path.exists():
        raise IntegrityError(f"{path.name} exists; an authorisation is never overwritten")
    v = verify_freeze_manifest(root)
    if not v["passed"]:
        raise IntegrityError(f"protocol freeze record does not verify: {v['mismatches']}")
    require_clean_for_campaign(root, runtime_paths(campaign_id))
    specs = load_specs(root, phase, campaign_id, job_ids)
    if len({s.job.job_id for s in specs}) != len(specs):
        raise IntegrityError("duplicate jobs in the campaign")
    h = campaign_hashes(root)
    scope, _ = PHASE_SCOPE[phase]
    issued = (now or datetime.now(tz=UTC)).replace(microsecond=0)
    ids = [s.job.job_id for s in specs]
    auth = seal_campaign(
        {
            "schema_id": "campaign-authorization/v2",
            "approved_phase": phase,
            "scope": scope,
            "protocol_freeze_sha256": h["protocol_freeze_sha256"],
            "plan_sha256": h["plan_sha256"],
            "allowed_job_ids": ids,
            "job_config_hashes": {s.job.job_id: s.config_hash for s in specs},
            "job_devices": {s.job.job_id: s.job.device for s in specs},
            "allowed_folds": sorted({s.job.fold for s in specs}),
            "allowed_feature_sets": sorted({s.job.feature_set for s in specs}),
            "allowed_models": sorted({s.job.model_id for s in specs}),
            "allowed_seeds": sorted({s.job.seed for s in specs}),
            "max_training_runs": sum(s.job.operation == "train" for s in specs),
            "max_inference_evals": sum(s.job.operation == "inference" for s in specs),
            "dataset_manifest_sha256": h["dataset_manifest_sha256"],
            "graph_artifact_root": h["graph_artifact_root"],
            "graph_index_sha256": h["graph_index_sha256"],
            "issued_at": issued,
            "expires_at": issued + timedelta(hours=valid_hours),
            "approved_by_user": True,
            "approval_statement": approval_statement,
            "campaign_id": campaign_id,
            "matrix_sha256": h["matrix_sha256"],
            "source_fingerprint": h["source_fingerprint"],
            "environment_fingerprint": h["environment_fingerprint"],
            "approval_reference": approval_reference,
            "job_models": {s.job.job_id: s.job.model_id for s in specs},
            "job_folds": {s.job.job_id: s.job.fold for s in specs},
            "job_feature_sets": {s.job.job_id: s.job.feature_set for s in specs},
            "job_seeds": {s.job.job_id: s.job.seed for s in specs},
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(auth.model_dump(mode="json"), indent=2, sort_keys=True) + "\n")
    return path


def close_campaign_authorization(root: Path, campaign_id: str, reason: str) -> CampaignAuthorization:
    auth = load_campaign_authorization(root, campaign_id)
    if auth is None:
        raise IntegrityError(f"no authorisation for campaign {campaign_id}")
    if auth.body_hash() != auth.authorization_sha256:
        raise IntegrityError("campaign authorisation was edited without re-sealing")
    body = auth.model_dump(mode="python") | {
        "revoked": True,
        "closed_at": datetime.now(tz=UTC),
    }
    closed = seal_campaign(body)
    authorization_path(root, campaign_id).write_text(
        json.dumps(closed.model_dump(mode="json"), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return closed


def _authorized_specs(root: Path, campaign_id: str) -> tuple[CampaignAuthorization, list[CampaignJobSpec]]:
    auth = load_campaign_authorization(root, campaign_id)
    if auth is None:
        raise CampaignAuthorizationError("NO_CAMPAIGN_AUTHORIZATION", f"no authorisation for {campaign_id}")
    if auth.campaign_id not in (None, campaign_id):
        raise CampaignAuthorizationError("CAMPAIGN_ID", "authorisation belongs to another campaign")
    return auth, load_specs(root, auth.approved_phase, campaign_id, list(auth.allowed_job_ids))


# ---------------------------------------------------------------- job body (fold-parametrised)
def _policy_folds(root: Path) -> dict[str, Any]:
    from elliptic_gnn.config.freeze import BOUND_FILES

    pol = yaml.safe_load((Path(root) / BOUND_FILES["protocol_policies"]).read_text(encoding="utf-8"))
    return dict(pol["hpo_selection"]["folds"])


def _expected_identity(root: Path, source: Any, fold: str, fs: str, with_proxies: bool) -> Any:
    from elliptic_gnn.models.adapter import ExpectedIdentity

    dm = json.loads((Path(root) / "data" / "manifests" / "dataset_manifest.json").read_text(encoding="utf-8"))
    return ExpectedIdentity(
        dm["manifest_sha256"],
        source.feature_scaler_hash(fold, fs),
        source._proxy_scalers[(fold, fs)]["proxy_scaler_hash"] if with_proxies else None,
    )


def _fold_checks(root: Path, source: Any, fold_data: Any, spec: CampaignJobSpec) -> dict[str, Any]:
    fold, fs = spec.job.fold, spec.job.feature_set
    pol = _policy_folds(root).get(fold)
    fm = json.loads((Path(root) / "data" / "manifests" / "feature_mapping.json").read_text(encoding="utf-8"))
    approved = next(list(f["included_csv_columns"]) for f in fm["feature_sets"] if f["name"] == fs)
    sc = source.feature_scaler(fold, fs)
    train, val = fold_data.split("train"), fold_data.split("val")
    tr_steps, va_steps = [s.step for s in train], [s.step for s in val]
    ytr = np.concatenate([s.labels for s in train])
    yva = np.concatenate([s.labels for s in val])
    tr_ids = {(s.step, int(t)) for s in train for t in s.tx_ids}
    va_ids = {(s.step, int(t)) for s in val for t in s.tx_ids}
    out: dict[str, Any] = {
        "fold": fold,
        "feature_set": fs,
        "feature_dim": fold_data.in_dim,
        "columns_equal_approved_mapping": list(sc.columns) == approved,
        "no_txid_or_time_step_column": 0 not in sc.columns and 1 not in sc.columns,
        "train_steps": tr_steps,
        "val_steps": va_steps,
        "steps_match_frozen_policy": pol is not None
        and tr_steps == list(range(pol["train"][0], pol["train"][1] + 1))
        and va_steps == list(range(pol["validation"][0], pol["validation"][1] + 1)),
        "max_step_below_35": max(tr_steps + va_steps) < 35,
        "train_val_disjoint": not (set(tr_steps) & set(va_steps)) and not (tr_ids & va_ids),
        "feature_scaler_train_steps": list(sc.train_steps),
        "feature_scaler_fitted_on_training_snapshots_only": list(sc.train_steps)
        == [tr_steps[0], tr_steps[-1]],
        "train_labels_illicit_licit_unknown": [
            int((ytr == 1).sum()),
            int((ytr == 0).sum()),
            int((ytr < 0).sum()),
        ],
        "val_labels_illicit_licit_unknown": [
            int((yva == 1).sum()),
            int((yva == 0).sum()),
            int((yva < 0).sum()),
        ],
    }
    if fold_data.proxy_scaler is not None:
        out["proxy_scaler_train_steps"] = list(fold_data.proxy_scaler.train_steps)
        out["proxy_scaler_fitted_on_training_snapshots_only"] = list(fold_data.proxy_scaler.train_steps) == [
            tr_steps[0],
            tr_steps[-1],
        ]
    flags = [k for k, v in out.items() if isinstance(v, bool) and not v]
    if flags:
        raise IntegrityError(f"{spec.job.job_id}: fold integrity checks failed: {flags}")
    return out


def _actual_device(model: Any) -> str:
    from elliptic_gnn.models.baselines import NeuralBaseline, XGBBaseline, booster_device

    if isinstance(model, NeuralBaseline):
        return str(next(model.net.parameters()).device.type)
    if isinstance(model, XGBBaseline) and model.model is not None:
        return "cuda" if booster_device(model.model).startswith("cuda") else "cpu"
    return "cpu"


def train_job_body(
    root: Path,
    spec: CampaignJobSpec,
    run_dir: Path,
    attempt_id: str,
    env: dict[str, Any],
    git: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    import torch

    from elliptic_gnn.evaluation.metrics import evaluate
    from elliptic_gnn.evaluation.predictions import PredictionArtifactMeta, save_predictions
    from elliptic_gnn.evaluation.thresholds import select_thresholds
    from elliptic_gnn.infrastructure.resources import ResourceMonitor
    from elliptic_gnn.models.adapter import AdapterRequest, build_fold
    from elliptic_gnn.models.baselines import (
        NeuralBaseline,
        XGBBaseline,
        make_baseline,
        xgb_iteration_diagnostics,
    )
    from elliptic_gnn.models.pipeline_source import PipelineArtifactSource
    from elliptic_gnn.models.proposed import DirectionalModel
    from elliptic_gnn.training.checkpoints import load_checkpoint, save_checkpoint
    from elliptic_gnn.training.runner import benchmark_inference

    cfg = spec.config
    fold_id, fs = spec.job.fold, spec.job.feature_set
    uses_proxies = bool(getattr(cfg, "uses_proxies", False))
    # amendment v1.0.4: SP-DirSAGE uses the frozen per-snapshot permutations (verified against the SP
    # manifest); E2-TOPO jobs train and validate on the verified rewired graphs (no clean-graph fallback)
    sp = getattr(cfg, "proxy_mode", None) == "gate_shuffled"
    e2 = spec.job.graph_variant == "p2_max_rewired"
    if spec.job.graph_variant not in ("clean", "p2_max_rewired"):
        raise IntegrityError(
            f"{spec.job.job_id}: graph variant {spec.job.graph_variant} has no training path"
        )
    t_all = time.perf_counter()
    inner = PipelineArtifactSource(root, purpose=f"campaign {spec.campaign_id} {spec.job.job_id}")
    t_src = time.perf_counter() - t_all
    source = TimedSource(inner)
    try:
        t0 = time.perf_counter()
        fold = build_fold(
            source,
            AdapterRequest(  # grant-gated purpose
                fold_id,
                fs,
                with_proxies=uses_proxies,
                purpose="pilot",
                sp_model_seed=cfg.seed if sp else None,
            ),
            _expected_identity(root, inner, fold_id, fs, uses_proxies),
        )
        fold_s = time.perf_counter() - t0
        checks = _fold_checks(root, inner, fold, spec)
        graph_treatment = None
        if e2:
            from elliptic_gnn.experiments.e2_topo import apply_e2_topology

            fold, graph_treatment = apply_e2_topology(root, fold)
        model: Any = make_baseline(cfg)
    finally:
        inner.close()
    timings = dict(source.timings)
    timings["data_loading_s"] += t_src
    timings["adapter_checks_s"] = max(0.0, fold_s - sum(source.timings.values()))
    neural = isinstance(model, NeuralBaseline)
    init_hash = state_sha256(model.net.state_dict()) if neural else None
    mon_device = "cuda" if (neural and cfg.training.device == "cuda") else None
    with ResourceMonitor(device=mon_device, sample_interval_s=0.05) as mon:
        info = model.fit(fold)
    fit_rep = mon.report
    actual = _actual_device(model)
    if actual != spec.job.device:
        raise IntegrityError(f"{spec.job.job_id}: requested {spec.job.device}, ran on {actual} (no fallback)")
    inputs_first = inputs_sha256(fold.split("val"))
    with ResourceMonitor(device=mon_device, sample_interval_s=0.02) as pmon:
        val = model.predict(fold, "val")
    sp_check = (
        sp_manifest_check(root, model, cfg.seed, fold_id, fs, [s.step for s in fold.snapshots])
        if sp
        else None
    )
    t0 = time.perf_counter()
    meta_path = save_checkpoint(
        model,
        run_dir,
        "model",
        feature_set=fs,
        fold=fold_id,
        synthetic=False,
        preprocessing_hash=fold.preprocessing_hash,
        git_commit=git.get("commit"),
        environment_fingerprint=env["fingerprint"],
    )
    ckpt_s = time.perf_counter() - t0
    ck = json.loads(meta_path.read_text(encoding="utf-8"))
    thr = select_thresholds(val, target_fpr=TARGET_FPR, checkpoint_sha256=ck["artifact_sha256"])
    report = evaluate(val, thr.as_dict())
    pred_sha = save_predictions(
        run_dir / "predictions_val.npz",
        val,
        PredictionArtifactMeta(
            experiment_id=spec.job.experiment_id,
            run_id=attempt_id,
            model_id=model.model_id,
            model_seed=cfg.seed,
            fold=fold_id,
            feature_set=fs,
            split="val",
            score_type=val.score_type,
            threshold_reference="f1_opt",
            checkpoint_sha256=ck["artifact_sha256"],
            dataset_manifest_sha256=fold.dataset_manifest_sha256,
            graph_artifact_sha256=fold.graph_artifact_root,
            preprocessing_hash=fold.preprocessing_hash,
            perturbation=spec.job.graph_variant,
            synthetic=False,
            n_rows=int(val.node_ids.size),
        ),
    )
    reloaded: Any
    reloaded, _ = load_checkpoint(
        meta_path,
        expected={
            "model_id": model.model_id,
            "feature_set": fs,
            "fold": fold_id,
            "config_hash": spec.config_hash,
            "seed": cfg.seed,
        },
    )
    val2 = reloaded.predict(fold, "val")
    # amendment v1.0.2: integrity violations stay systemic (IntegrityError); an isolated tolerance breach with
    # every integrity check passing is job-level (NumericalToleranceError); `val` stays the canonical
    # prediction
    roundtrip = roundtrip_validation(
        job_id=spec.job.job_id,
        model=model,
        reloaded=reloaded,
        expected_config_hash=spec.config_hash,
        checkpoint_file=run_dir / ck["artifact_file"],
        checkpoint_sha256=ck["artifact_sha256"],
        device=spec.job.device,
        first=val,
        second=val2,
        first_inputs_sha256=inputs_first,
        second_inputs_sha256=inputs_sha256(fold.split("val")),
        thresholds=thr.as_dict(),
    )
    alignment = _alignment(val, fold)
    if not all(v for k, v in alignment.items() if k != "rows"):
        raise IntegrityError(f"{spec.job.job_id}: prediction alignment failed {alignment}")
    if val.score_type != "probability" or val.meta.get("positive_column", "1") not in ("1", None):
        raise IntegrityError(f"{spec.job.job_id}: positive-class score convention violated")
    extra: dict[str, Any] = {}
    if isinstance(model, XGBBaseline):
        xv, yv = fold.labeled_xy("val")
        extra["xgb"] = xgb_iteration_diagnostics(model, xv, yv, reloaded)
        if not extra["xgb"]["passed"]:
            raise IntegrityError(f"{spec.job.job_id}: XGBoost iteration diagnostics failed")
    if model.model_id == "rf":
        assert model.model is not None
        extra["rf"] = {"fitted_trees": len(model.model.estimators_)}
    bench = benchmark_inference(model, fold)
    gates = None
    if isinstance(model, DirectionalModel) and model.config.fusion != "sum":
        diag = model.gate_diagnostics(fold, "val")
        gates = {"validation": diag.validate(), "summary": diag.summary(), "extras": _gate_extras(diag, fold)}
    training: dict[str, Any] = {k: v for k, v in info.items() if k != "history"}
    if neural:
        hist = info["history"]
        tc = cfg.training
        training |= {
            "train_loss_trajectory": [h["train_loss"] for h in hist],
            "val_ap_trajectory": [h["val_ap"] for h in hist],
            "initial_train_loss": hist[0]["train_loss"],
            "final_train_loss": hist[-1]["train_loss"],
            "stopping_epoch": info["epochs_run"],
            "early_stopping_reason": (
                f"no validation-AP improvement for {tc.patience} epochs"
                if info["stopped_early"]
                else f"maximum epochs ({tc.max_epochs})"
            ),
            "initial_parameter_sha256": init_hash,
            "seconds_per_epoch": fit_rep.wall_time_s / max(1, info["epochs_run"]),
        }
    if model.model_id == "xgb":
        training["seconds_per_round"] = fit_rep.wall_time_s / max(1, int(info["boosting_rounds_run"]))
    record = {
        "status": "COMPLETED",
        "campaign_id": spec.campaign_id,
        "job_number": spec.number,
        "job_id": spec.job.job_id,
        "experiment_id": spec.job.experiment_id,
        "candidate_id": spec.candidate_id,
        "attempt_id": attempt_id,
        "model_id": model.model_id,
        "fold": fold_id,
        "feature_set": fs,
        "seed": cfg.seed,
        "device_requested": spec.job.device,
        "device_actual": actual,
        "config": cfg.model_dump(mode="json"),
        "config_hash": spec.config_hash,
        "dataset_manifest_sha256": fold.dataset_manifest_sha256,
        "graph_artifact_root": fold.graph_artifact_root,
        "feature_scaler_hash": fold.preprocessing_hash,
        "proxy_scaler_hash": fold.proxy_scaler_hash,
        "training_population_sha256": fold.population_hash("train"),
        "validation_population_sha256": fold.population_hash("val"),
        "fold_checks": checks,
        "prediction_alignment": alignment,
        "training": training,
        "metrics": {
            "pooled_ap": report.pooled_ap,
            "macro_snapshot_ap": report.macro_ap,
            "roc_auc": report.pooled_roc_auc,
            "per_snapshot_ap": report.per_snapshot_ap,
            "excluded_snapshots": report.excluded_snapshots,
            "n_labelled": report.n_labelled,
            "n_unknown_excluded": report.n_unknown_excluded,
            "thresholds": thr.record(),
            "at_threshold": report.threshold_metrics,
            "note": "development diagnostics; thresholds selected and evaluated on the same validation data",
        },
        "checkpoint": {
            "meta_file": meta_path.name,
            "artifact_file": ck["artifact_file"],
            "sha256": ck["artifact_sha256"],
            "bytes": ck["size_bytes"],
            "format": ck["format"],
        },
        "predictions": {
            "file": "predictions_val.npz",
            "sha256": pred_sha,
            "bytes": (run_dir / "predictions_val.npz").stat().st_size,
        },
        "roundtrip": roundtrip,
        "complexity": model.complexity(),
        "gates": gates,
        "extra": extra,
        "graph_variant": spec.job.graph_variant,
        "graph_treatment": graph_treatment,
        "sp_permutations": sp_check,
        "resources": {
            **timings,
            "fold_construction_s": fold_s + t_src,
            "training_wall_s": fit_rep.wall_time_s,
            "training_cpu_s": fit_rep.cpu_process_time_s,
            "process_os_peak_rss_bytes": fit_rep.os_peak_rss_bytes,
            "gpu_peak_allocated_bytes": fit_rep.gpu_peak_allocated_bytes,
            "gpu_peak_reserved_bytes": fit_rep.gpu_peak_reserved_bytes,
            "validation_predict_wall_s": pmon.report.wall_time_s,
            "checkpoint_serialization_s": ckpt_s,
            "inference_benchmark": bench,
            "checkpoint_bytes": ck["size_bytes"],
            "end_to_end_job_wall_s": time.perf_counter() - t_all,
        },
        "cuda_process_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()) if mon_device else None,
    }
    return record, [ck["artifact_file"], meta_path.name, "predictions_val.npz", "run_record.json"]


def sp_manifest_check(
    root: Path, model: Any, seed: int, fold: str, feature_set: str, steps: list[int]
) -> dict[str, Any]:
    """SP-DirSAGE: every step's permutation equals the frozen SP manifest entry (amendment v1.0.4)."""
    from elliptic_gnn.config.freeze import BOUND_FILES

    body = json.loads((Path(root) / BOUND_FILES["sp_permutation_manifest"]).read_text(encoding="utf-8"))
    want = {
        e["snapshot"]: e["permutation_sha256"]
        for e in body["entries"]
        if e["model_seed"] == seed and e["fold"] == fold and e["feature_set"] == feature_set
    }
    got = dict(getattr(model, "permutation_hashes", {}))
    bad = [t for t in steps if t not in want or got.get(t) != want[t]]
    if bad:
        raise IntegrityError(f"SP permutations differ from the SP manifest at steps {bad[:5]}")
    return {"steps": len(steps), "matches_sp_manifest": True, "model_seed": seed}


# ---------------------------------------------------------------- one job (child process)
def attempt_dir(root: Path, campaign_id: str, spec: CampaignJobSpec, attempt: Any) -> Path:
    """Directory of one ledger attempt: from its artifact references, else the job's directories."""
    refs = list(getattr(attempt, "artifact_refs", None) or [])
    if refs:
        return Path(root, str(refs[0])).parent
    cdir = campaign_dir(root, campaign_id)
    found = sorted(cdir.glob(f"{spec.slug}*/{attempt.attempt_id}"))
    return found[0] if found else cdir / spec.slug / attempt.attempt_id


def _classify_campaign(exc: BaseException) -> tuple[str, int]:
    """Pilot classes plus the amendment v1.0.2 job-level class for an isolated tolerance breach."""
    if isinstance(exc, NumericalToleranceError):
        return "NUMERICAL_TOLERANCE", EXIT_JOB_FAILURE
    return _classify(exc)


def execute_authorized_job(
    root: Path,
    ledger: Ledger,
    spec: CampaignJobSpec,
    grant: Any,
    h: dict[str, Any],
    *,
    authorization_sha256: str,
    paths_campaign: str,
    job_dir: Path,
    extra_context: dict[str, Any] | None = None,
    plan_kwargs: dict[str, Any] | None = None,
    body: Callable[..., tuple[dict[str, Any], list[str]]] | None = None,
    identity: RunIdentity | None = None,
) -> tuple[int, dict[str, Any]]:
    """Provenance, preflight, ledger, context event and the job body for one already-authorised job.

    ``identity`` (amendment v1.0.4): the ledger identity of an operation whose identity is not derived from
    its plan job alone (FAZ 8 inference on perturbed graphs); default: :func:`run_identity`."""
    from elliptic_gnn.experiments.executor import gpu_diagnostics
    from elliptic_gnn.infrastructure.environment import environment_fingerprint
    from elliptic_gnn.infrastructure.provenance import collect_provenance, require_clean_for_campaign
    from elliptic_gnn.training.authorization import active_grant

    body = body or train_job_body
    job_id = spec.job.job_id
    identity = identity or run_identity(spec, h)
    cdir = campaign_dir(root, paths_campaign)
    with _Lock(cdir / ".execution.lock"):
        require_clean_for_campaign(root, runtime_paths(paths_campaign))
        pre = preflight(root, spec, job_dir)  # type: ignore[arg-type]  # uses only .job.device
        if not pre["passed"]:
            return EXIT_SYSTEMIC, {"job": job_id, "status": "PREFLIGHT_FAILED", "preflight": pre}
        env = environment_fingerprint()
        git = _git(root)
        prov = collect_provenance(root, runtime_paths(paths_campaign)).to_dict()
        attempt = ledger.plan(
            identity,
            git_commit=git.get("commit"),
            git_dirty=git.get("dirty"),
            environment_fingerprint=env["fingerprint"],
            **(plan_kwargs or {}),
        )
        context = {
            "campaign_id": spec.campaign_id,
            "authorization_sha256": authorization_sha256,
            "freeze_record_sha256": h["protocol_freeze_sha256"],
            "job_id": job_id,
            "candidate_id": spec.candidate_id,
            "device_requested": spec.job.device,
            "config_hash": spec.config_hash,
            "source_fingerprint": h["source_fingerprint"],
            "environment_fingerprint": h["environment_fingerprint"],
            "dataset_manifest_sha256": h["dataset_manifest_sha256"],
            "partition_manifest_sha256": h["partition_manifest_sha256"],
            "graph_artifact_root": h["graph_artifact_root"],
            "graph_index_sha256": h["graph_index_sha256"],
            "source_clean": prov["source_clean"],
            "configuration_clean": prov["configuration_clean"],
            "runtime_changes": prov["runtime_changes"],
            **(extra_context or {}),
        }
        ledger.record_context(attempt.attempt_id, context)
        run_dir = job_dir / attempt.attempt_id
        run_dir.mkdir(parents=True, exist_ok=False)
        ledger.start(attempt.attempt_id)
        header = {
            "context": context,
            "identity": identity.model_dump(mode="json"),
            "git": git,
            "provenance": prov,
            "preflight": pre,
            "start_time": datetime.now(tz=UTC).isoformat(),
        }
        _write(run_dir / "job_header.json", header)
        try:
            with active_grant(grant):
                record, refs = body(root, spec, run_dir, attempt.attempt_id, env, git)
            record |= {"header": header, "end_time": datetime.now(tz=UTC).isoformat()}
            _write(run_dir / "run_record.json", record)
            rel = run_dir.relative_to(root).as_posix()
            ledger.complete(attempt.attempt_id, [f"{rel}/{r}" for r in refs])
            return EXIT_COMPLETED, {
                "job": job_id,
                "status": "COMPLETED",
                "attempt_id": attempt.attempt_id,
            }
        except Exception as exc:  # recorded, never retried
            kind, code = _classify_campaign(exc)
            _write(
                run_dir / "failure.json",
                {
                    "status": "FAILED",
                    "failure_kind": kind,
                    "systemic": code == EXIT_SYSTEMIC,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-4000:],
                    "gpu": gpu_diagnostics(),
                    "numerical_diagnostics": getattr(exc, "diagnostics", None),
                    "retried": False,
                    "end_time": datetime.now(tz=UTC).isoformat(),
                },
            )
            ledger.fail(
                attempt.attempt_id,
                f"{kind}: {type(exc).__name__}: {str(exc)[:300]} | "
                f"partial artifacts in {run_dir.relative_to(root).as_posix()}",
            )
            return code, {
                "job": job_id,
                "status": "FAILED",
                "kind": kind,
                "attempt_id": attempt.attempt_id,
            }


def run_campaign_job(
    root: Path,
    campaign_id: str,
    job_id: str,
    body: Callable[..., tuple[dict[str, Any], list[str]]] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Authorise, check provenance, preflight and execute one job; returns (exit code, summary)."""
    root = Path(root).resolve()
    try:
        auth, specs = _authorized_specs(root, campaign_id)
    except CampaignAuthorizationError as exc:
        return EXIT_SYSTEMIC, {"job": job_id, "status": "DENIED", "code": exc.code, "reason": str(exc)}
    spec = next((s for s in specs if s.job.job_id == job_id), None)
    if spec is None:
        return EXIT_SYSTEMIC, {
            "job": job_id,
            "status": "DENIED",
            "code": "JOB",
            "reason": "not in the allowlist",
        }
    h = campaign_hashes(root)
    with Ledger(root / LEDGER_FILE) as ledger:
        guard = CampaignGuard(auth, campaign_context(root, ledger, specs, h))
        try:
            grant = guard.authorize_job(spec.job, spec.config_hash)
        except CampaignAuthorizationError as exc:
            return EXIT_SYSTEMIC, {"job": job_id, "status": "DENIED", "code": exc.code, "reason": str(exc)}
        return execute_authorized_job(
            root,
            ledger,
            spec,
            grant,
            h,
            authorization_sha256=auth.authorization_sha256,
            paths_campaign=campaign_id,
            job_dir=campaign_dir(root, campaign_id) / spec.slug,
            body=body,
        )


# ---------------------------------------------------------------- campaign (parent process)
def launch_job_process(
    root: Path,
    campaign_id: str,
    spec: CampaignJobSpec,
    h: dict[str, Any],
    args: list[str],
    *,
    timeout_s: float = 7200.0,
    command: list[str] | None = None,
    identity: RunIdentity | None = None,
) -> dict[str, Any]:
    """Run one ``research <args>`` child process; map its exit code, cross-checked with the ledger."""
    run_key = (identity or run_identity(spec, h)).run_key()
    base = command or [sys.executable, "-m", "elliptic_gnn.cli.main"]
    cdir = campaign_dir(root, campaign_id)
    logs = cdir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    logfile = logs / f"{spec.slug}_{datetime.now(tz=UTC):%Y%m%dT%H%M%S%fZ}.log"
    with logfile.open("x", encoding="utf-8") as fh:
        try:
            proc = subprocess.run(
                [*base, "--root", str(root), "research", *args],
                stdout=fh,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
                check=False,
                cwd=root,
            )
            rc: int | str = proc.returncode
        except subprocess.TimeoutExpired:
            rc = "TIMEOUT"
    wall = time.perf_counter() - t0
    numerical = False
    if rc == "TIMEOUT":
        (cdir / ".execution.lock").unlink(missing_ok=True)
        with Ledger(root / LEDGER_FILE) as ledger:
            for rec in ledger.attempts(run_key):
                if rec.status == RunStatus.RUNNING:
                    ledger.fail(rec.attempt_id, f"TIMEOUT: wall-clock limit {timeout_s:.0f} s exceeded")
                elif rec.status == RunStatus.PLANNED:
                    ledger.abort(rec.attempt_id, f"TIMEOUT before start ({timeout_s:.0f} s)")
        status = "FAILED_TIMEOUT"
    else:
        status = {EXIT_COMPLETED: "COMPLETED", EXIT_JOB_FAILURE: "FAILED_JOB"}.get(int(rc), "FAILED_SYSTEMIC")
        with Ledger(root / LEDGER_FILE) as ledger:
            atts = ledger.attempts(run_key)
        if status == "COMPLETED" and not (atts and atts[-1].status == RunStatus.COMPLETED):
            status = "FAILED_SYSTEMIC"  # exit code and ledger disagree: never trust the exit code alone
        if status == "FAILED_JOB":
            numerical = bool(atts and (atts[-1].failure_reason or "").startswith("NUMERICAL_TOLERANCE"))
    entry = {
        "job": spec.number,
        "job_id": spec.job.job_id,
        "status": status,
        "exit_code": rc,
        "wall_s": wall,
        "log": logfile.relative_to(root).as_posix(),
        "finished_at": datetime.now(tz=UTC).isoformat(),
        "numerical_failure": numerical,
    }
    with (cdir / "progress.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


def execute_campaign(
    root: Path,
    campaign_id: str,
    *,
    timeout_s: float = 7200.0,
    command: list[str] | None = None,
    progress_every: int = 12,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Run the authorised jobs in allowlist order, one process each; never-attempted jobs only.

    Stops at a systemic failure, and for review at the second isolated numerical failure (v1.0.2)."""
    from elliptic_gnn.config.freeze import verify_freeze_manifest
    from elliptic_gnn.infrastructure.provenance import require_clean_for_campaign

    root = Path(root).resolve()
    v = verify_freeze_manifest(root)
    if not v["passed"]:
        raise IntegrityError(f"protocol freeze record does not verify: {v['mismatches']}")
    require_clean_for_campaign(root, runtime_paths(campaign_id))
    _, specs = _authorized_specs(root, campaign_id)
    h = campaign_hashes(root)
    results: list[dict[str, Any]] = []
    t_campaign = time.perf_counter()
    executed = numerical = 0
    for spec in specs:
        with Ledger(root / LEDGER_FILE) as ledger:
            ctx = campaign_context(root, ledger, specs, h)
        if spec.job.job_id in ctx.attempted_job_ids:
            status = "ALREADY_COMPLETED" if spec.job.job_id in ctx.completed_job_ids else "NOT_RETRIED"
            results.append({"job": spec.number, "job_id": spec.job.job_id, "status": status})
            continue
        entry = launch_job_process(
            root,
            campaign_id,
            spec,
            h,
            ["campaign-run", "--campaign", campaign_id, "--job", spec.job.job_id],
            timeout_s=timeout_s,
            command=command,
        )
        executed += 1
        results.append(entry)
        if executed % progress_every == 0:
            done = sum(r["status"] in ("COMPLETED", "ALREADY_COMPLETED") for r in results)
            log(
                f"progress: {len(results)}/{len(specs)} processed, {done} completed, "
                f"{time.perf_counter() - t_campaign:.0f} s elapsed"
            )
        if entry["status"] == "FAILED_SYSTEMIC":
            log(f"systemic failure at {spec.job.job_id}: campaign stopped")
            break
        numerical += entry["numerical_failure"]
        if numerical >= MAX_NUMERICAL_FAILURES:
            log(f"{numerical} numerical failures: campaign stopped for review")
            results.append({"status": "REVIEW_REQUIRED", "numerical_failures": numerical})
            break
    return results


def campaign_status(root: Path, campaign_id: str) -> dict[str, Any]:
    root = Path(root).resolve()
    auth, specs = _authorized_specs(root, campaign_id)
    h = campaign_hashes(root)
    rows: list[dict[str, Any]] = []
    with Ledger(root / LEDGER_FILE) as ledger:
        ctx = campaign_context(root, ledger, specs, h)
        for s in specs:
            atts = ledger.attempts(run_identity(s, h).run_key())
            rows.append(
                {
                    "job": s.number,
                    "job_id": s.job.job_id,
                    "candidate_id": s.candidate_id,
                    "attempts": [a.status.value for a in atts],
                }
            )
    counts = {
        "authorized": len(specs),
        "attempted": len(ctx.attempted_job_ids),
        "completed": len(ctx.completed_job_ids),
    }
    flat: list[str] = [a for r in rows for a in r["attempts"]]
    counts |= {
        "failed": flat.count("FAILED"),
        "aborted": flat.count("ABORTED"),
        "never_attempted": sum(not r["attempts"] for r in rows),
    }
    return {
        "campaign_id": campaign_id,
        "counts": counts,
        "jobs": rows,
        "revoked": auth.revoked,
        "closed_at": str(auth.closed_at) if auth.closed_at else None,
    }
