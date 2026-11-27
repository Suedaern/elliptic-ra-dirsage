"""Continuation of a partially executed HPO campaign under protocol v1.0.2 (amendment v1.0.2;
CAMPAIGN_EXECUTION_GUIDE.md §continuation; J125_RECOVERY_REPORT.md).

Lifecycle (every step refuses unless the current freeze record and the compatibility record verify and the
source and configuration are clean):

1. ``create_continuation_authorization``: a sealed ``campaign-continuation/v1`` record for the parent's
   never-attempted jobs, at most one artifact-recovery assessment of one historical FAILED attempt and at most
   one conditional replacement attempt. The parent authorisation must already be revoked.
2. ``assess_recovery``: validation inference on the preserved artifacts of the FAILED attempt (no training,
   not a training fit). Writes a write-once recovery record and an append-only ledger event on the original
   attempt; the FAILED status itself is never changed. Outcomes: ``RECOVERED_VALIDATED`` (the original saved
   predictions become the canonical HPO result), ``RECOVERY_FAILED`` (incomplete artifacts or a tolerance
   breach with every integrity check passing; a replacement becomes possible) or
   ``RECOVERY_SYSTEMIC_FAILURE`` (stop; no replacement).
3. ``execute_continuation``: the replacement attempt (only after ``RECOVERY_FAILED``), then the
   never-attempted jobs in their original relative order, one process each, never retried; a systemic failure
   stops the run, and so does a second numerical failure (review required).
4. ``close_continuation``: revoke and close.
"""

from __future__ import annotations

import hashlib
import json
import time
import traceback
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.experiments.campaign_runner import (
    AUTH_DIR,
    LEDGER_FILE,
    CampaignJobSpec,
    _authorized_specs,
    attempt_dir,
    campaign_dir,
    campaign_hashes,
    execute_authorized_job,
    launch_job_process,
    run_identity,
    runtime_paths,
)
from elliptic_gnn.experiments.pilot_runner import EXIT_COMPLETED, EXIT_JOB_FAILURE, EXIT_SYSTEMIC, TARGET_FPR
from elliptic_gnn.infrastructure.ledger import Ledger, RunStatus
from elliptic_gnn.training.campaign_authorization import CampaignAuthorizationError
from elliptic_gnn.training.continuation_authorization import (
    ContinuationAuthorization,
    ContinuationContext,
    ContinuationGuard,
    seal_continuation,
)

__all__ = [
    "assess_recovery",
    "close_continuation",
    "continuation_context",
    "continuation_dry_run",
    "continuation_status",
    "continuations_for",
    "create_continuation_authorization",
    "execute_continuation",
    "live_hashes",
    "load_continuation",
    "recovery_record_path",
    "run_continuation_job",
    "validated_recovery",
]

RECOVERY_SCHEMA = "hpo-recovery/v1"
REPLACEMENT_SUFFIX = "_replacement1"


# ---------------------------------------------------------------- records and lookups
def continuation_path(root: Path, continuation_id: str) -> Path:
    return Path(root) / AUTH_DIR / f"{continuation_id}.json"


def load_continuation(root: Path, continuation_id: str) -> ContinuationAuthorization | None:
    path = continuation_path(root, continuation_id)
    if not path.is_file():
        return None
    return ContinuationAuthorization.model_validate_json(path.read_text(encoding="utf-8"))


def continuations_for(root: Path, campaign_id: str) -> list[ContinuationAuthorization]:
    folder = Path(root) / AUTH_DIR
    out = []
    for p in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if (
            raw.get("schema_id") == "campaign-continuation/v1"
            and raw.get("parent_campaign_id") == campaign_id
        ):
            out.append(ContinuationAuthorization.model_validate(raw))
    return out


def recovery_record_path(root: Path, campaign_id: str, spec: CampaignJobSpec) -> Path:
    return campaign_dir(root, campaign_id) / "recoveries" / f"{spec.slug}.recovery.json"


def _execution_order_sha256(parent_job_ids: list[str]) -> str:
    return config_hash(list(parent_job_ids))


def live_hashes(root: Path, parent_campaign_id: str) -> dict[str, Any]:
    """Live identity a continuation binds (campaign hashes plus candidates, order and compatibility)."""
    from elliptic_gnn.experiments.cross_version import compatibility_sha256
    from elliptic_gnn.experiments.hpo_candidates import final_candidate_lists

    root = Path(root)
    h: dict[str, Any] = dict(campaign_hashes(root))
    parent, _ = _authorized_specs(root, parent_campaign_id)
    h["candidates_sha256"] = final_candidate_lists()["candidates_sha256"]
    h["execution_order_sha256"] = _execution_order_sha256(list(parent.allowed_job_ids))
    h["compatibility_record_sha256"] = compatibility_sha256(root)
    h["parent_issued_sha256"] = _issued_parent(parent)
    h["parent_current_sha256"] = parent.authorization_sha256
    h["parent_revoked"] = bool(parent.revoked and parent.closed_at is not None)
    h["parent_protocol_freeze_sha256"] = parent.protocol_freeze_sha256
    return h


def _issued_parent(parent: Any) -> str:
    from elliptic_gnn.training.campaign_authorization import seal_campaign

    return seal_campaign(
        parent.model_dump(mode="python") | {"revoked": False, "closed_at": None}
    ).authorization_sha256


def _context_event(ledger: Ledger, attempt_id: str) -> dict[str, Any] | None:
    return next(
        (
            e["detail"]["campaign_context"]
            for e in ledger.events(attempt_id)
            if "campaign_context" in e["detail"]
        ),
        None,
    )


def continuation_context(
    root: Path,
    ledger: Ledger,
    auth: ContinuationAuthorization,
    specs: list[CampaignJobSpec],
    h: dict[str, Any],
) -> ContinuationContext:
    keys = {run_identity(s, h).run_key(): s for s in specs}
    attempts: dict[str, list[tuple[str, str]]] = {}
    consumed = replacements = 0
    issued = auth.issued_hash()
    for rec in ledger.attempts():
        if rec.identity.stage.value != "hpo":
            continue
        spec = keys.get(rec.run_key)
        if spec is None:
            raise IntegrityError(
                f"ledger attempt {rec.attempt_id} is not a job of campaign {auth.parent_campaign_id}"
            )
        attempts.setdefault(spec.job.job_id, []).append((rec.attempt_id, rec.status.value))
        ctx = _context_event(ledger, rec.attempt_id) or {}
        if ctx.get("authorization_sha256") == issued:
            consumed += 1
            replacements += ctx.get("attempt_kind") == "replacement"
    status = None
    if auth.recovery is not None:
        spec = next(s for s in specs if s.job.job_id == auth.recovery.job_id)
        path = recovery_record_path(root, auth.parent_campaign_id, spec)
        if path.is_file():
            status = str(json.loads(path.read_text(encoding="utf-8"))["status"])
    return ContinuationContext(
        protocol_freeze_sha256=h["protocol_freeze_sha256"],
        compatibility_record_sha256=h["compatibility_record_sha256"],
        plan_sha256=h["plan_sha256"],
        matrix_sha256=h["matrix_sha256"],
        candidates_sha256=h["candidates_sha256"],
        execution_order_sha256=h["execution_order_sha256"],
        source_fingerprint=h["source_fingerprint"],
        environment_fingerprint=h["environment_fingerprint"],
        dataset_manifest_sha256=h["dataset_manifest_sha256"],
        graph_artifact_root=h["graph_artifact_root"],
        graph_index_sha256=h["graph_index_sha256"],
        parent_issued_sha256=h["parent_issued_sha256"],
        parent_current_sha256=h["parent_current_sha256"],
        parent_revoked=h["parent_revoked"],
        job_attempts={k: tuple(v) for k, v in attempts.items()},
        consumed_training_runs=consumed,
        replacement_attempts=replacements,
        recovery_status=status,
    )


def _require_versions(root: Path) -> None:
    from elliptic_gnn.config.freeze import verify_freeze_manifest
    from elliptic_gnn.experiments.cross_version import verify_compatibility

    v = verify_freeze_manifest(root)
    if not v["passed"]:
        raise IntegrityError(f"protocol freeze record does not verify: {v['mismatches']}")
    c = verify_compatibility(root)
    if not c["passed"]:
        raise IntegrityError(f"cross-version compatibility does not verify: {c['mismatches']}")


# ---------------------------------------------------------------- authorisation lifecycle
def create_continuation_authorization(
    root: Path,
    parent_campaign_id: str,
    continuation_id: str,
    *,
    approval_statement: str,
    approval_reference: str,
    recovery_job_id: str | None,
    allow_replacement: bool = True,
    valid_hours: float = 72.0,
    now: datetime | None = None,
) -> Path:
    """Seal a continuation for the parent's never-attempted jobs (+ one recovery / one replacement)."""
    from elliptic_gnn.infrastructure.provenance import require_clean_for_campaign

    root = Path(root).resolve()
    path = continuation_path(root, continuation_id)
    if path.exists():
        raise IntegrityError(f"{path.name} exists; an authorisation is never overwritten")
    _require_versions(root)
    require_clean_for_campaign(root, runtime_paths(parent_campaign_id))
    parent, specs = _authorized_specs(root, parent_campaign_id)
    if not (parent.revoked and parent.closed_at is not None):
        raise IntegrityError("the parent authorisation must be revoked before a continuation is issued")
    if parent.body_hash() != parent.authorization_sha256:
        raise IntegrityError("the parent authorisation was edited without re-sealing")
    order = root / "artifacts" / "metrics" / "phase7a" / "hpo_job_order.json"
    if order.is_file() and parent_campaign_id == "FAZ7A-HPO":
        recorded = [j["job_id"] for j in json.loads(order.read_text(encoding="utf-8"))["jobs"]]
        if recorded != list(parent.allowed_job_ids):
            raise IntegrityError("the recorded execution order differs from the parent allowlist")
    h = live_hashes(root, parent_campaign_id)
    if h["compatibility_record_sha256"] is None:
        raise IntegrityError("no cross-version compatibility record")
    with Ledger(root / LEDGER_FILE) as ledger:
        attempts = {s.job.job_id: ledger.attempts(run_identity(s, h).run_key()) for s in specs}
    never = [s for s in specs if not attempts[s.job.job_id]]
    recovery = replacement = None
    bound = list(never)
    if recovery_job_id is not None:
        rspec = next((s for s in specs if s.job.job_id == recovery_job_id), None)
        if rspec is None:
            raise IntegrityError(f"{recovery_job_id} is not a job of {parent_campaign_id}")
        atts = attempts[recovery_job_id]
        if [a.status for a in atts] != [RunStatus.FAILED]:
            raise IntegrityError(f"{recovery_job_id}: recovery needs exactly one FAILED attempt")
        orig = atts[0]
        d = attempt_dir(root, parent_campaign_id, rspec, orig)
        meta = d / "model.meta.json"
        ck_sha = (
            json.loads(meta.read_text(encoding="utf-8"))["artifact_sha256"] if meta.is_file() else "0" * 64
        )
        pred = d / "predictions_val.npz"
        recovery = {
            "job_id": recovery_job_id,
            "original_attempt_id": orig.attempt_id,
            "checkpoint_sha256": ck_sha,
            "predictions_sha256": hashlib.sha256(pred.read_bytes()).hexdigest()
            if pred.is_file()
            else "0" * 64,
            "config_hash": rspec.config_hash,
            "original_failure_reason": orig.failure_reason or "unknown",
        }
        if allow_replacement:
            replacement = {
                "job_id": recovery_job_id,
                "original_attempt_id": orig.attempt_id,
                "condition": "only after a recovery assessment that failed without a systemic finding "
                "(incomplete artifacts or a tolerance breach with every integrity check passing)",
            }
        bound.append(rspec)
    issued = (now or datetime.now(tz=UTC)).replace(microsecond=0)
    auth = seal_continuation(
        {
            "continuation_id": continuation_id,
            "parent_campaign_id": parent_campaign_id,
            "approved_phase": parent.approved_phase,
            "scope": "hpo",
            "parent_authorization_sha256": h["parent_issued_sha256"],
            "parent_revoked_authorization_sha256": h["parent_current_sha256"],
            "parent_protocol_freeze_sha256": parent.protocol_freeze_sha256,
            "protocol_freeze_sha256": h["protocol_freeze_sha256"],
            "compatibility_record_sha256": h["compatibility_record_sha256"],
            "plan_sha256": h["plan_sha256"],
            "matrix_sha256": h["matrix_sha256"],
            "candidates_sha256": h["candidates_sha256"],
            "execution_order_sha256": h["execution_order_sha256"],
            "source_fingerprint": h["source_fingerprint"],
            "environment_fingerprint": h["environment_fingerprint"],
            "dataset_manifest_sha256": h["dataset_manifest_sha256"],
            "graph_artifact_root": h["graph_artifact_root"],
            "graph_index_sha256": h["graph_index_sha256"],
            "allowed_job_ids": [s.job.job_id for s in never],
            "job_config_hashes": {s.job.job_id: s.config_hash for s in bound},
            "job_devices": {s.job.job_id: s.job.device for s in bound},
            "job_models": {s.job.job_id: s.job.model_id for s in bound},
            "job_folds": {s.job.job_id: s.job.fold for s in bound},
            "job_feature_sets": {s.job.job_id: s.job.feature_set for s in bound},
            "job_seeds": {s.job.job_id: s.job.seed for s in bound},
            "recovery": recovery,
            "replacement": replacement,
            "max_training_runs": len(never) + (1 if replacement else 0),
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


def close_continuation(root: Path, continuation_id: str) -> ContinuationAuthorization:
    auth = load_continuation(root, continuation_id)
    if auth is None:
        raise IntegrityError(f"no continuation authorisation {continuation_id}")
    if auth.body_hash() != auth.authorization_sha256:
        raise IntegrityError("continuation authorisation was edited without re-sealing")
    closed = seal_continuation(
        auth.model_dump(mode="python")
        | {"revoked": True, "closed_at": datetime.now(tz=UTC).replace(microsecond=0)}
    )
    continuation_path(root, continuation_id).write_text(
        json.dumps(closed.model_dump(mode="json"), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return closed


def _setup(
    root: Path, continuation_id: str
) -> tuple[ContinuationAuthorization, list[CampaignJobSpec], dict[str, Any]]:
    auth = load_continuation(root, continuation_id)
    if auth is None:
        raise CampaignAuthorizationError("NO_CAMPAIGN_AUTHORIZATION", f"no continuation {continuation_id}")
    _, specs = _authorized_specs(root, auth.parent_campaign_id)
    return auth, specs, live_hashes(root, auth.parent_campaign_id)


def _guard(
    root: Path, auth: ContinuationAuthorization, specs: list[CampaignJobSpec], h: dict[str, Any]
) -> ContinuationGuard:
    with Ledger(Path(root) / LEDGER_FILE) as ledger:
        return ContinuationGuard(auth, continuation_context(root, ledger, auth, specs, h))


def continuation_dry_run(root: Path, continuation_id: str) -> dict[str, Any]:
    """Guard decision for the recovery, the replacement and every never-attempted job; executes nothing."""
    root = Path(root).resolve()
    auth, specs, h = _setup(root, continuation_id)
    by_id = {s.job.job_id: s for s in specs}
    guard = _guard(root, auth, specs, h)
    decisions: dict[str, str] = {}

    def decide(key: str, fn: Callable[[], Any]) -> None:
        try:
            fn()
            decisions[key] = "WOULD_EXECUTE"
        except CampaignAuthorizationError as exc:
            decisions[key] = exc.code

    if auth.recovery is not None:
        s = by_id[auth.recovery.job_id]
        decide(f"recovery:{s.number}", partial(guard.authorize_recovery, s.job, s.config_hash))
    if auth.replacement is not None:
        s = by_id[auth.replacement.job_id]
        decide(f"replacement:{s.number}", partial(guard.authorize_replacement, s.job, s.config_hash))
    for jid in auth.allowed_job_ids:
        s = by_id[jid]
        decide(f"train:{s.number}", partial(guard.authorize_train, s.job, s.config_hash))
    for s in specs:  # every other job of the campaign must be refused
        if s.job.job_id not in auth.allowed_job_ids:
            try:
                guard.authorize_train(s.job, s.config_hash)
                decisions[f"other:{s.number}"] = "WOULD_EXECUTE"
            except CampaignAuthorizationError as exc:
                decisions.setdefault("refused_other_jobs", "")
                decisions[f"other:{s.number}"] = exc.code
    others = {k: v for k, v in decisions.items() if k.startswith("other:")}
    return {
        "continuation_id": continuation_id,
        "decisions": {
            k: v for k, v in decisions.items() if not k.startswith("other:") and k != "refused_other_jobs"
        },
        "other_jobs_refused": sum(v != "WOULD_EXECUTE" for v in others.values()),
        "other_jobs": len(others),
        "executes": "nothing",
    }


# ---------------------------------------------------------------- recovery assessment
def _load_original(d: Path) -> tuple[dict[str, Any], list[str]]:
    missing = [
        n
        for n in ("model.meta.json", "predictions_val.npz", "failure.json", "job_header.json")
        if not (d / n).is_file()
    ]
    meta = (
        json.loads((d / "model.meta.json").read_text(encoding="utf-8"))
        if (d / "model.meta.json").is_file()
        else {}
    )
    if meta and not (d / meta.get("artifact_file", "model.pt")).is_file():
        missing.append(meta.get("artifact_file", "model.pt"))
    return meta, missing


def _recovery_body(
    root: Path,
    auth: ContinuationAuthorization,
    spec: CampaignJobSpec,
    d: Path,
) -> dict[str, Any]:
    """Validation inference on preserved artifacts; never trains; never writes into the original directory."""
    from elliptic_gnn.evaluation.metrics import evaluate
    from elliptic_gnn.evaluation.predictions import load_predictions
    from elliptic_gnn.evaluation.thresholds import select_thresholds
    from elliptic_gnn.experiments.campaign_runner import _expected_identity, _fold_checks
    from elliptic_gnn.experiments.numerical_validation import (
        inputs_sha256,
        integrity_checks,
        prediction_diagnostics,
        tolerance_for,
    )
    from elliptic_gnn.experiments.pilot_runner import _alignment, _gate_extras
    from elliptic_gnn.models.adapter import AdapterRequest, build_fold
    from elliptic_gnn.models.pipeline_source import PipelineArtifactSource
    from elliptic_gnn.models.proposed import DirectionalModel
    from elliptic_gnn.training.checkpoints import CheckpointMismatchError, load_checkpoint

    assert auth.recovery is not None
    rec = auth.recovery
    meta, missing = _load_original(d)
    out: dict[str, Any] = {"artifacts_present": not missing, "missing_artifacts": missing}
    if missing:
        out |= {"status": "RECOVERY_FAILED", "reason": f"incomplete artifacts: {missing}"}
        return out
    ck_file = d / meta["artifact_file"]
    ck_sha = hashlib.sha256(ck_file.read_bytes()).hexdigest()
    pred_sha = hashlib.sha256((d / "predictions_val.npz").read_bytes()).hexdigest()
    systemic: list[str] = []
    if ck_sha != meta["artifact_sha256"] or ck_sha != rec.checkpoint_sha256:
        systemic.append("checkpoint hash mismatch")
    if pred_sha != rec.predictions_sha256:
        systemic.append("prediction artifact differs from the hash bound at authorisation")
    if (
        meta.get("config_hash"),
        meta.get("model_id"),
        meta.get("fold"),
        meta.get("feature_set"),
        meta.get("seed"),
    ) != (
        spec.config_hash,
        spec.job.model_id,
        spec.job.fold,
        spec.job.feature_set,
        spec.job.seed,
    ):
        systemic.append("checkpoint metadata differs from the frozen job")
    out["hashes"] = {"checkpoint_sha256": ck_sha, "predictions_sha256": pred_sha}
    if systemic:
        out |= {"status": "RECOVERY_SYSTEMIC_FAILURE", "reason": systemic}
        return out
    canonical, pmeta = load_predictions(d / "predictions_val.npz", expected_sha256=pred_sha)
    fold_id, fs = spec.job.fold, spec.job.feature_set
    uses_proxies = bool(getattr(spec.config, "uses_proxies", False))
    inner = PipelineArtifactSource(root, purpose=f"recovery {auth.continuation_id} {spec.job.job_id}")
    try:
        fold = build_fold(
            inner,
            AdapterRequest(fold_id, fs, with_proxies=uses_proxies, purpose="pilot"),  # grant-gated purpose
            _expected_identity(root, inner, fold_id, fs, uses_proxies),
        )
        fold_checks = _fold_checks(root, inner, fold, spec)
    finally:
        inner.close()
    expected = {
        "model_id": spec.job.model_id,
        "feature_set": fs,
        "fold": fold_id,
        "config_hash": spec.config_hash,
        "seed": spec.job.seed,
    }
    try:
        a, _ = load_checkpoint(d / "model.meta.json", expected=expected)
        b, _ = load_checkpoint(d / "model.meta.json", expected=expected)
    except CheckpointMismatchError as exc:
        out |= {"status": "RECOVERY_SYSTEMIC_FAILURE", "reason": [f"checkpoint does not load: {exc}"]}
        return out
    inp1 = inputs_sha256(fold.split("val"))
    p1 = a.predict(fold, "val")
    p2 = a.predict(fold, "val")
    inp2 = inputs_sha256(fold.split("val"))
    p3 = b.predict(fold, "val")
    meta_inputs = {
        "prediction_meta_links_checkpoint": pmeta.checkpoint_sha256 == ck_sha,
        "prediction_meta_names_original_attempt": pmeta.run_id == rec.original_attempt_id,
        "prediction_meta_job_identity": (
            pmeta.model_id,
            pmeta.fold,
            pmeta.feature_set,
            pmeta.model_seed,
            pmeta.split,
        )
        == (spec.job.model_id, fold_id, fs, spec.job.seed, "val"),
        "prediction_meta_not_synthetic": pmeta.synthetic is False,
        "original_inputs_equal_current": (
            pmeta.dataset_manifest_sha256,
            pmeta.graph_artifact_sha256,
            pmeta.preprocessing_hash,
        )
        == (fold.dataset_manifest_sha256, fold.graph_artifact_root, fold.preprocessing_hash),
        "checkpoint_meta_preprocessing_equal": meta.get("preprocessing_hash") == fold.preprocessing_hash,
        "checkpoint_meta_training_population_equal": meta.get("training_population_sha256")
        == fold.population_hash("train"),
        "row_count": pmeta.n_rows == canonical.node_ids.size == p1.node_ids.size,
        "inputs_identical_across_inferences": inp1 == inp2,
    }
    checks, detail = integrity_checks(
        model=a,
        reloaded=b,
        expected_config_hash=spec.config_hash,
        checkpoint_file=ck_file,
        checkpoint_sha256=ck_sha,
        device=spec.job.device,
        first=canonical,
        second=p3,
        first_inputs_sha256=inp1,
        second_inputs_sha256=inp2,
    )
    alignment = _alignment(canonical, fold)
    checks |= meta_inputs
    checks["canonical_alignment_with_fold"] = all(v for k, v in alignment.items() if k != "rows")
    checks["positive_class_convention"] = canonical.score_type == "probability"
    gates = None
    if isinstance(a, DirectionalModel) and a.config.fusion != "sum":
        diag = a.gate_diagnostics(fold, "val")
        gates = {"validation": diag.validate(), "summary": diag.summary(), "extras": _gate_extras(diag, fold)}
    thr = select_thresholds(canonical, target_fpr=TARGET_FPR, checkpoint_sha256=ck_sha)
    tdict = thr.as_dict()
    comparisons = (
        {
            "canonical_vs_reloaded": prediction_diagnostics(
                canonical.scores, p3.scores, canonical.labels, tdict
            ),
            "canonical_vs_first_load": prediction_diagnostics(
                canonical.scores, p1.scores, canonical.labels, tdict
            ),
            "repeat_without_reload": prediction_diagnostics(p1.scores, p2.scores, p1.labels, tdict),
            "first_load_vs_second_load": prediction_diagnostics(p1.scores, p3.scores, p1.labels, tdict),
        }
        if checks["alignment_equal"]
        else {}
    )
    tol, policy = tolerance_for(spec.job.model_id, spec.job.device)
    max_diff = max((c["max_abs_diff"] for c in comparisons.values()), default=float("inf"))
    report = evaluate(canonical, tdict)
    report_reloaded = evaluate(p3, tdict)
    failed = [k for k, v in checks.items() if not v]
    reason: list[str] | str | None
    if failed:
        status, reason = "RECOVERY_SYSTEMIC_FAILURE", failed
    elif max_diff > tol:
        status, reason = (
            "RECOVERY_FAILED",
            f"prediction difference {max_diff:.3e} exceeds {tol:.0e} ({policy})",
        )
    else:
        status, reason = "RECOVERED_VALIDATED", None
    out |= {
        "status": status,
        "reason": reason,
        "integrity_checks": checks,
        "integrity_detail": detail,
        "fold_checks": fold_checks,
        "prediction_alignment": alignment,
        "gates": gates,
        "tolerance": tol,
        "policy": policy,
        "max_abs_diff_any_comparison": max_diff,
        "comparisons": comparisons,
        "metrics_from_canonical_predictions": {
            "pooled_ap": report.pooled_ap,
            "macro_snapshot_ap": report.macro_ap,
            "roc_auc": report.pooled_roc_auc,
            "per_snapshot_ap": {str(k): v for k, v in report.per_snapshot_ap.items()},
            "excluded_snapshots": {str(k): v for k, v in report.excluded_snapshots.items()},
            "n_labelled": report.n_labelled,
            "n_unknown_excluded": report.n_unknown_excluded,
            "thresholds": thr.record(),
            "at_threshold": report.threshold_metrics,
        },
        "metrics_from_reloaded_inference_for_comparison_only": {
            "pooled_ap": report_reloaded.pooled_ap,
            "macro_snapshot_ap": report_reloaded.macro_ap,
            "at_threshold": report_reloaded.threshold_metrics,
        },
        "complexity": a.complexity(),
    }
    return out


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def _finite(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_finite(v) for v in obj]
    return obj


def assess_recovery(root: Path, continuation_id: str) -> tuple[int, dict[str, Any]]:
    """The single authorised recovery assessment; returns (exit code, recovery record)."""
    from elliptic_gnn.experiments.numerical_validation import tolerance_for
    from elliptic_gnn.infrastructure.atomic import atomic_write_json
    from elliptic_gnn.infrastructure.provenance import require_clean_for_campaign
    from elliptic_gnn.training.authorization import active_grant

    root = Path(root).resolve()
    _require_versions(root)
    try:
        auth, specs, h = _setup(root, continuation_id)
    except CampaignAuthorizationError as exc:
        return EXIT_SYSTEMIC, {"status": "DENIED", "code": exc.code, "reason": str(exc)}
    if auth.recovery is None:
        return EXIT_SYSTEMIC, {
            "status": "DENIED",
            "code": "RECOVERY_SCOPE",
            "reason": "no recovery authorised",
        }
    spec = next(s for s in specs if s.job.job_id == auth.recovery.job_id)
    try:
        grant = _guard(root, auth, specs, h).authorize_recovery(spec.job, spec.config_hash)
    except CampaignAuthorizationError as exc:
        return EXIT_SYSTEMIC, {"status": "DENIED", "code": exc.code, "reason": str(exc)}
    require_clean_for_campaign(root, runtime_paths(auth.parent_campaign_id))
    path = recovery_record_path(root, auth.parent_campaign_id, spec)
    if path.exists():
        return EXIT_SYSTEMIC, {"status": "DENIED", "code": "DUPLICATE_RECOVERY", "reason": path.name}
    with Ledger(root / LEDGER_FILE) as ledger:
        orig = ledger.get(auth.recovery.original_attempt_id)
        d = attempt_dir(root, auth.parent_campaign_id, spec, orig)
        header = (
            json.loads((d / "job_header.json").read_text(encoding="utf-8"))
            if (d / "job_header.json").is_file()
            else None
        )
        failure = (
            json.loads((d / "failure.json").read_text(encoding="utf-8"))
            if (d / "failure.json").is_file()
            else None
        )
        meta = (
            json.loads((d / "model.meta.json").read_text(encoding="utf-8"))
            if (d / "model.meta.json").is_file()
            else {}
        )
        t0 = time.perf_counter()
        try:
            with active_grant(grant):
                result = _recovery_body(root, auth, spec, d)
        except Exception as exc:  # recorded as a systemic finding, never retried
            result = {
                "status": "RECOVERY_SYSTEMIC_FAILURE",
                "reason": [f"{type(exc).__name__}: {str(exc)[:300]}"],
                "traceback": traceback.format_exc()[-3000:],
            }
        tol, policy = tolerance_for(spec.job.model_id, spec.job.device)
        cfg = spec.config
        epochs_inferred = None
        if meta.get("best_epoch") is not None and hasattr(cfg, "training"):
            be, tc = int(meta["best_epoch"]), cfg.training
            epochs_inferred = min(tc.max_epochs, be + tc.patience)
        body: dict[str, Any] = {
            "schema_id": RECOVERY_SCHEMA,
            "campaign_id": auth.parent_campaign_id,
            "continuation_id": continuation_id,
            "recovery_authorization_sha256": auth.authorization_sha256,
            "job_id": spec.job.job_id,
            "job_number": spec.number,
            "candidate_id": spec.candidate_id,
            "original_attempt_id": orig.attempt_id,
            "original_attempt_status": orig.status.value,
            "original_checkpoint_sha256": auth.recovery.checkpoint_sha256,
            "original_predictions_sha256": auth.recovery.predictions_sha256,
            "original_configuration": {
                "config_hash": spec.config_hash,
                "config": cfg.model_dump(mode="json"),
            },
            "original_training_provenance": {
                "context": header["context"] if header else None,
                "git_commit": (header or {}).get("git", {}).get("commit"),
                "ledger_start_time": orig.start_time,
                "ledger_end_time": orig.end_time,
                "checkpoint_best_epoch": meta.get("best_epoch"),
                "training_population_sha256": meta.get("training_population_sha256"),
                "epochs_run_inferred": epochs_inferred,
                "training_history": "not available: the run record is written only after a successful round "
                "trip, so the loss / validation-AP trajectories of the original attempt were not persisted",
            },
            "original_failure_reason": {
                "ledger": orig.failure_reason,
                "failure_record": {
                    k: failure.get(k) for k in ("failure_kind", "systemic", "error", "retried")
                }
                if failure
                else None,
            },
            "new_validation_policy": {"tolerance": tol, "policy": policy, "amendment": "v1.0.2 (D-100)"},
            "validation": result,
            "status": result["status"],
            "counts_as_training_fit": False,
            "assessment_wall_s": time.perf_counter() - t0,
            "assessed_at": datetime.now(tz=UTC).isoformat(),
        }
        # string keys and plain numbers; undefined metrics (NaN) are recorded as null so the record can be
        # hashed canonically
        body = _finite(json.loads(json.dumps(body, default=_json_default)))
        body["record_sha256"] = config_hash(body)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, body, overwrite=False)
        ledger.record_recovery(
            orig.attempt_id,
            {
                "continuation_id": continuation_id,
                "recovery_authorization_sha256": auth.authorization_sha256,
                "status": body["status"],
                "record": path.relative_to(root).as_posix(),
                "record_sha256": body["record_sha256"],
            },
        )
    code = {"RECOVERED_VALIDATED": EXIT_COMPLETED, "RECOVERY_FAILED": EXIT_JOB_FAILURE}.get(
        body["status"], EXIT_SYSTEMIC
    )
    return code, body


def validated_recovery(
    root: Path, campaign_id: str, spec: CampaignJobSpec
) -> tuple[dict[str, Any] | None, str | None]:
    """A RECOVERED_VALIDATED record for ``spec`` that still verifies, or (None, reason)."""
    from elliptic_gnn.evaluation.metrics import evaluate
    from elliptic_gnn.evaluation.predictions import load_predictions

    path = recovery_record_path(root, campaign_id, spec)
    if not path.is_file():
        return None, None
    rec = json.loads(path.read_text(encoding="utf-8"))
    if config_hash({k: v for k, v in rec.items() if k != "record_sha256"}) != rec.get("record_sha256"):
        return None, "recovery record self-hash mismatch"
    if rec["status"] != "RECOVERED_VALIDATED":
        return None, f"recovery status {rec['status']}"
    cont = load_continuation(root, rec["continuation_id"])
    if (
        cont is None
        or cont.recovery is None
        or cont.recovery.original_attempt_id != rec["original_attempt_id"]
    ):
        return None, "recovery is not backed by its continuation authorisation"
    if rec["recovery_authorization_sha256"] not in (cont.authorization_sha256, cont.issued_hash()):
        return None, "recovery authorisation hash differs"
    with Ledger(Path(root) / LEDGER_FILE) as ledger:
        orig = ledger.get(rec["original_attempt_id"])
        events = [
            e["detail"]["recovery_record"]
            for e in ledger.events(orig.attempt_id)
            if "recovery_record" in e["detail"]
        ]
    if orig.status != RunStatus.FAILED or [e["record_sha256"] for e in events] != [rec["record_sha256"]]:
        return None, "ledger does not hold exactly this recovery for a FAILED attempt"
    d = attempt_dir(root, campaign_id, spec, orig)
    try:
        pred, _ = load_predictions(
            d / "predictions_val.npz", expected_sha256=rec["original_predictions_sha256"]
        )
    except (IntegrityError, OSError) as exc:
        return None, f"canonical predictions do not verify: {exc}"
    ck = d / "model.pt"
    if not ck.is_file() or hashlib.sha256(ck.read_bytes()).hexdigest() != rec["original_checkpoint_sha256"]:
        return None, "checkpoint hash mismatch"
    ap = evaluate(pred).pooled_ap
    if not np.isclose(
        ap, rec["validation"]["metrics_from_canonical_predictions"]["pooled_ap"], rtol=0, atol=1e-12
    ):
        return None, "pooled AP recomputed from the canonical predictions differs from the record"
    return rec, None


# ---------------------------------------------------------------- execution
def run_continuation_job(
    root: Path,
    continuation_id: str,
    job_id: str,
    *,
    replacement: bool = False,
    body: Callable[..., tuple[dict[str, Any], list[str]]] | None = None,
) -> tuple[int, dict[str, Any]]:
    root = Path(root).resolve()
    try:
        auth, specs, h = _setup(root, continuation_id)
    except CampaignAuthorizationError as exc:
        return EXIT_SYSTEMIC, {"job": job_id, "status": "DENIED", "code": exc.code, "reason": str(exc)}
    spec = next((s for s in specs if s.job.job_id == job_id), None)
    if spec is None:
        return EXIT_SYSTEMIC, {
            "job": job_id,
            "status": "DENIED",
            "code": "JOB",
            "reason": "not a campaign job",
        }
    with Ledger(root / LEDGER_FILE) as ledger:
        guard = ContinuationGuard(auth, continuation_context(root, ledger, auth, specs, h))
        try:
            if replacement:
                grant = guard.authorize_replacement(spec.job, spec.config_hash)
            else:
                grant = guard.authorize_train(spec.job, spec.config_hash)
        except CampaignAuthorizationError as exc:
            return EXIT_SYSTEMIC, {"job": job_id, "status": "DENIED", "code": exc.code, "reason": str(exc)}
        cdir = campaign_dir(root, auth.parent_campaign_id)
        extra = {
            "continuation_id": continuation_id,
            "parent_campaign_id": auth.parent_campaign_id,
            "attempt_kind": "replacement" if replacement else "continuation",
            "compatibility_record_sha256": h["compatibility_record_sha256"],
        }
        plan_kwargs: dict[str, Any] = {}
        if replacement:
            assert auth.replacement is not None
            extra["replaces_attempt_id"] = auth.replacement.original_attempt_id
            plan_kwargs = {
                "allow_rerun": True,
                "rerun_reason": f"approved single replacement of {auth.replacement.original_attempt_id} "
                f"({continuation_id}; recovery failed without a systemic finding)",
            }
        return execute_authorized_job(
            root,
            ledger,
            spec,
            grant,
            h,
            authorization_sha256=auth.issued_hash(),
            paths_campaign=auth.parent_campaign_id,
            job_dir=cdir / (spec.slug + (REPLACEMENT_SUFFIX if replacement else "")),
            extra_context=extra,
            plan_kwargs=plan_kwargs,
            body=body,
        )


def execute_continuation(
    root: Path,
    continuation_id: str,
    *,
    timeout_s: float = 7200.0,
    command: list[str] | None = None,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Replacement (if permitted), then the never-attempted jobs in original order; one process each."""
    from elliptic_gnn.experiments.numerical_validation import MAX_NUMERICAL_FAILURES
    from elliptic_gnn.infrastructure.provenance import require_clean_for_campaign

    root = Path(root).resolve()
    _require_versions(root)
    auth, specs, h = _setup(root, continuation_id)
    require_clean_for_campaign(root, runtime_paths(auth.parent_campaign_id))
    by_id = {s.job.job_id: s for s in specs}
    guard = _guard(root, auth, specs, h)
    if auth.recovery is not None and guard.context.recovery_status is None:
        raise IntegrityError("the authorised recovery assessment must run before the continuation jobs")
    queue: list[tuple[CampaignJobSpec, bool]] = []
    if auth.replacement is not None and guard.context.recovery_status == "RECOVERY_FAILED":
        queue.append((by_id[auth.replacement.job_id], True))
    queue += [(by_id[j], False) for j in auth.allowed_job_ids]
    results: list[dict[str, Any]] = []
    numerical = 0
    for spec, is_replacement in queue:
        g = _guard(root, auth, specs, h)
        atts = g.context.job_attempts.get(spec.job.job_id, ())
        if not is_replacement and atts:
            results.append({"job": spec.number, "job_id": spec.job.job_id, "status": "ALREADY_ATTEMPTED"})
            continue
        if is_replacement and g.context.replacement_attempts:
            results.append(
                {"job": spec.number, "job_id": spec.job.job_id, "status": "REPLACEMENT_ALREADY_USED"}
            )
            continue
        args = ["continuation-run", "--continuation", continuation_id, "--job", spec.job.job_id]
        if is_replacement:
            args.append("--replacement")
        entry = launch_job_process(
            root, auth.parent_campaign_id, spec, h, args, timeout_s=timeout_s, command=command
        )
        entry["kind"] = "replacement" if is_replacement else "continuation"
        results.append(entry)
        log(f"{spec.number} {entry['kind']}: {entry['status']}")
        if entry["status"] == "FAILED_SYSTEMIC" or entry["status"] == "FAILED_TIMEOUT":
            log(f"{entry['status']} at {spec.job.job_id}: continuation stopped")
            break
        if entry.get("numerical_failure"):
            numerical += 1
            if numerical >= MAX_NUMERICAL_FAILURES:
                log("repeated numerical failures: continuation stopped for review")
                results.append({"status": "REVIEW_REQUIRED", "numerical_failures": numerical})
                break
    return results


def continuation_status(root: Path, continuation_id: str) -> dict[str, Any]:
    root = Path(root).resolve()
    auth, specs, h = _setup(root, continuation_id)
    guard = _guard(root, auth, specs, h)
    c = guard.context
    by_id = {s.job.job_id: s for s in specs}
    rows = []
    for jid in [*([auth.recovery.job_id] if auth.recovery else []), *auth.allowed_job_ids]:
        s = by_id[jid]
        rows.append(
            {
                "job": s.number,
                "job_id": jid,
                "candidate_id": s.candidate_id,
                "attempts": [st for _, st in c.job_attempts.get(jid, ())],
            }
        )
    return {
        "continuation_id": continuation_id,
        "parent_campaign_id": auth.parent_campaign_id,
        "allowed_jobs": len(auth.allowed_job_ids),
        "completed": sum(
            any(st == "COMPLETED" for _, st in c.job_attempts.get(j, ())) for j in auth.allowed_job_ids
        ),
        "consumed_training_runs": c.consumed_training_runs,
        "max_training_runs": auth.max_training_runs,
        "replacement_attempts": c.replacement_attempts,
        "recovery_status": c.recovery_status,
        "jobs": rows,
        "revoked": auth.revoked,
        "closed_at": str(auth.closed_at) if auth.closed_at else None,
    }
