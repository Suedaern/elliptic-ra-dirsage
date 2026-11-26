"""Phase 6A readiness sentinels R1-R14 (synthetic fixtures; LEAKAGE_SENTINELS.md). No real-data model."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from elliptic_gnn.experiments.executor import dry_run, execute_synthetic
from elliptic_gnn.experiments.pilot import load_pilot_plan
from elliptic_gnn.experiments.plan import Job, ResearchPlan, load_plan
from elliptic_gnn.models.adapter import AdapterRequest, ExpectedIdentity, SyntheticArtifactSource, build_fold
from elliptic_gnn.models.baselines import make_baseline
from elliptic_gnn.models.config import NeuralTraining, config_for
from elliptic_gnn.models.proxy_inputs import perturb_fold, with_active_graph
from elliptic_gnn.training.architecture_sentinels import synthetic_proxy_fold
from elliptic_gnn.training.authorization import TrainingNotAuthorizedError, active_grant, assert_authorized
from elliptic_gnn.training.pilot_authorization import (
    PilotAuthorization,
    PilotAuthorizationError,
    PilotContext,
    PilotGuard,
    seal,
)

__all__ = ["fixture_authorization", "fixture_context", "readiness_sentinels"]

FIXED_NOW = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)


def fixture_context(plan_sha: str, **kw: Any) -> PilotContext:
    base = {
        "pilot_plan_sha256": plan_sha,
        "dataset_manifest_sha256": "d" * 64,
        "graph_artifact_root": "artifacts/graphs/synthetic",
        "graph_index_sha256": "e" * 64,
        "consumed_training_runs": 0,
        "consumed_inference_evals": 0,
    }
    return PilotContext(**{**base, **kw})


def fixture_authorization(plan_sha: str, models: list[str], **kw: Any) -> PilotAuthorization:
    """Synthetic test fixture only (never written to disk, never used for real data)."""
    fields = {
        "approved_phase": "FAZ_6B",
        "scope": "pilot",
        "pilot_plan_sha256": plan_sha,
        "allowed_folds": ["F3"],
        "allowed_feature_sets": ["TX"],
        "allowed_models": models,
        "allowed_seeds": [42],
        "max_training_runs": 10,
        "max_inference_evals": 2,
        "dataset_manifest_sha256": "d" * 64,
        "graph_artifact_root": "artifacts/graphs/synthetic",
        "graph_index_sha256": "e" * 64,
        "issued_at": FIXED_NOW - timedelta(hours=1),
        "expires_at": FIXED_NOW + timedelta(days=7),
        "approved_by_user": True,
        "approval_statement": "SYNTHETIC TEST FIXTURE - not a user approval",
        **kw,
    }
    return seal(fields)


def _r(ok: bool, detail: str) -> dict[str, Any]:
    return {"passed": bool(ok), "detail": detail}


def _code(fn: Callable[[], object]) -> str | None:
    try:
        fn()
    except PilotAuthorizationError as exc:
        return exc.code
    return None


def readiness_sentinels(root: Path) -> dict[str, dict[str, Any]]:
    plan: ResearchPlan = load_plan(root)
    pilot = load_pilot_plan(root)
    sha = pilot.plan_sha256
    auth = fixture_authorization(sha, pilot.allowed_models())
    guard = PilotGuard(auth, fixture_context(sha), clock=lambda: FIXED_NOW)
    pil = next(j for j in plan.jobs if j.experiment_id == "PIL" and j.model_id == "ra_dirsage")
    hpo = next(j for j in plan.jobs if j.stage == "hpo")
    main = next(j for j in plan.jobs if j.experiment_id == "E1-TX")
    res: dict[str, dict[str, Any]] = {}

    positive = guard.authorize_job(pil)
    no_auth = PilotGuard(None, fixture_context(sha))
    dr = dry_run(plan, stage="pilot")
    res["R1_unauthorized_pilot_denied"] = _r(
        _code(lambda: no_auth.authorize_job(pil)) == "NO_PILOT_AUTHORIZATION" and dr["would_execute"] == 0,
        f"no authorisation -> denied; dry run: {dr['decisions']}; fixture grant issued for {positive.job_id}",
    )
    res["R2_pilot_cannot_authorize_hpo"] = _r(_code(lambda: guard.authorize_job(hpo)) == "SCOPE", hpo.job_id)
    res["R3_pilot_cannot_authorize_main"] = _r(
        _code(lambda: guard.authorize_job(main)) == "SCOPE", main.job_id
    )
    final_denied = True
    try:
        assert_authorized("final_test")
        final_denied = False
    except TrainingNotAuthorizedError:
        pass
    res["R4_pilot_cannot_authorize_final_test"] = _r(
        _code(lambda: guard.authorize_request("final_test")) == "SCOPE" and final_denied,
        "pilot scope refuses final_test; global policy still denies it",
    )

    # R5 adapter validation never authorises a model forward
    f = synthetic_proxy_fold(seed=4)
    src = SyntheticArtifactSource(
        f, dataset_manifest_sha256="d" * 64, graph_artifact_root="artifacts/graphs/synthetic"
    )
    src.provenance = "development"
    dev = build_fold(
        src,
        AdapterRequest("F3", "TX", purpose="adapter_validation"),
        ExpectedIdentity("d" * 64, f.preprocessing_hash, f.proxy_scaler_hash),
    )
    model = make_baseline(
        config_for("ra_dirsage", in_dim=21, hidden_dim=8, training=NeuralTraining(max_epochs=2, patience=2))
    )
    refused = []
    for call in (lambda: model.fit(dev), lambda: model.predict(dev, "val")):
        try:
            call()
            refused.append(False)
        except TrainingNotAuthorizedError:
            refused.append(True)
    res["R5_adapter_validation_cannot_authorize_forward"] = _r(
        all(refused) and not dev.synthetic,
        f"development fold built for validation; fit/predict refused {refused}",
    )

    bad_ds = PilotGuard(auth, fixture_context(sha, dataset_manifest_sha256="f" * 64), clock=lambda: FIXED_NOW)
    bad_gr = PilotGuard(auth, fixture_context(sha, graph_index_sha256="0" * 64), clock=lambda: FIXED_NOW)
    res["R6_invalid_dataset_or_graph_hash_denied"] = _r(
        _code(lambda: bad_ds.authorize_job(pil)) == "DATASET_HASH"
        and _code(lambda: bad_gr.authorize_job(pil)) == "GRAPH_HASH",
        "dataset and graph hash mismatches refused",
    )

    def variant(**kw: Any) -> Job:
        return replace(pil, **kw)

    res["R7_wrong_fold_denied"] = _r(_code(lambda: guard.authorize_job(variant(fold="F1"))) == "FOLD", "F1")
    res["R8_wrong_feature_set_denied"] = _r(
        _code(lambda: guard.authorize_job(variant(feature_set="LOCAL"))) == "FEATURE_SET", "LOCAL"
    )
    res["R9_wrong_seed_denied"] = _r(
        _code(lambda: guard.authorize_job(variant(seed=123))) == "SEED", "seed 123"
    )
    dup_guard = PilotGuard(
        auth, fixture_context(sha, completed_job_ids=frozenset({pil.job_id})), clock=lambda: FIXED_NOW
    )
    with tempfile.TemporaryDirectory() as d:
        runs = execute_synthetic([pil, pil], Path(d))
    res["R10_duplicate_execution_denied"] = _r(
        _code(lambda: dup_guard.authorize_job(pil)) == "DUPLICATE"
        and [r["status"] for r in runs] == ["COMPLETED", "DENIED_DUPLICATE"],
        "guard refuses completed jobs; the ledger refuses a second synthetic execution",
    )
    full = PilotGuard(auth, fixture_context(sha, consumed_training_runs=10), clock=lambda: FIXED_NOW)
    res["R11_unauthorized_training_count_denied"] = _r(
        _code(lambda: full.authorize_job(pil)) == "TRAINING_COUNT", "10/10 consumed -> refused"
    )
    ledger_files_before = sorted(str(p) for p in (root / "artifacts").glob("**/*.sqlite"))
    full_dry = dry_run(plan)
    ledger_files_after = sorted(str(p) for p in (root / "artifacts").glob("**/*.sqlite"))
    res["R12_dry_run_no_training_records"] = _r(
        full_dry["ledger_records_written"] == 0
        and not full_dry["training_performed"]
        and ledger_files_before == ledger_files_after,
        f"{full_dry['jobs']} jobs dry-run; no ledger file created or changed",
    )

    s = f.split("val")[0]
    x64 = s.x.astype(np.float64)
    same = with_active_graph(s, s.edge_index, f.proxy_scaler, x64=x64)
    p2 = perturb_fold(f, "P2", 0.5, 101)
    deg_equal = all(
        np.array_equal(a.proxies[:, :2], b.proxies[:, :2])  # type: ignore[index]
        for a, b in zip(f.split("val"), p2.fold.split("val"), strict=True)
    )
    res["R13_clean_perturbed_proxy_consistency"] = _r(
        np.array_equal(same.proxies, s.proxies) and deg_equal,  # type: ignore[arg-type]
        "recomputing on the clean graph with the common path reproduces stored proxies; "
        "P2 keeps degree proxies",
    )

    rob = [j for j in plan.jobs if j.experiment_id == "E5-ROB"]
    per_model: dict[str, set[Any]] = {}
    for j in rob:
        per_model.setdefault(j.model_id, set()).add((j.seed, j.perturbation))
    shared = len({frozenset(v) for v in per_model.values()}) == 1
    res["R14_shared_model_and_perturbation_identities"] = _r(
        shared and len(rob) == 540,
        f"{len(per_model)} models share the identical (seed, perturbation) set; "
        f"{len(rob)} robustness evaluations",
    )

    # extra guard properties (positive path, expiry, revocation, tampering) are covered by unit tests
    expired = PilotGuard(auth, fixture_context(sha), clock=lambda: FIXED_NOW + timedelta(days=30))
    tampered = PilotAuthorization.model_validate({**auth.model_dump(), "max_training_runs": 99})
    tampered_guard = PilotGuard(tampered, fixture_context(sha), clock=lambda: FIXED_NOW)
    res["R1_unauthorized_pilot_denied"]["detail"] += (
        f"; expired -> {_code(lambda: expired.authorize_job(pil))}; edited -> "
        f"{_code(lambda: tampered_guard.authorize_job(pil))}"
    )
    with active_grant(positive):
        pass
    return res
