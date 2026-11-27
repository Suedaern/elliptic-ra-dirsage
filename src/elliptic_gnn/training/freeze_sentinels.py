"""FAZ 6C freeze and authorisation sentinels F1-F12 (LEAKAGE_SENTINELS.md). Synthetic fixtures plus read-only
checks of the frozen files; no real-data model, no authorisation is created on disk."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from elliptic_gnn.training.campaign_authorization import (
    CampaignAuthorizationError,
    CampaignContext,
    CampaignGuard,
    seal_campaign,
)

__all__ = ["campaign_fixture", "run_freeze_sentinels"]

NOW = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)
FIX = {
    "protocol": "a" * 64,
    "plan": "b" * 64,
    "dataset": "d" * 64,
    "index": "e" * 64,
    "matrix": "1" * 64,
    "source": "2" * 64,
    "env": "3" * 64,
}


def campaign_fixture(job: Any, config_hash: str, **kw: Any) -> Any:
    """Synthetic test fixture only (never written to disk, never used for real data)."""
    fields = {
        "approved_phase": "FAZ_7A",
        "scope": "hpo",
        "protocol_freeze_sha256": FIX["protocol"],
        "plan_sha256": FIX["plan"],
        "allowed_job_ids": [job.job_id],
        "job_config_hashes": {job.job_id: config_hash},
        "job_devices": {job.job_id: job.device},
        "allowed_folds": [job.fold],
        "allowed_feature_sets": [job.feature_set],
        "allowed_models": [job.model_id],
        "allowed_seeds": [job.seed],
        "max_training_runs": 1,
        "max_inference_evals": 0,
        "dataset_manifest_sha256": FIX["dataset"],
        "graph_artifact_root": "artifacts/graphs/synthetic",
        "graph_index_sha256": FIX["index"],
        "issued_at": NOW - timedelta(hours=1),
        "expires_at": NOW + timedelta(days=1),
        "approved_by_user": True,
        "approval_statement": "SYNTHETIC TEST FIXTURE - not a user approval",
        "campaign_id": "SYNTH-CAMPAIGN",
        "matrix_sha256": FIX["matrix"],
        "source_fingerprint": FIX["source"],
        "environment_fingerprint": FIX["env"],
        "approval_reference": "SYNTHETIC TEST FIXTURE",
        "job_models": {job.job_id: job.model_id},
        "job_folds": {job.job_id: job.fold},
        "job_feature_sets": {job.job_id: job.feature_set},
        "job_seeds": {job.job_id: job.seed},
        **kw,
    }
    return seal_campaign(fields)


def fixture_campaign_context(**kw: Any) -> CampaignContext:
    base = {
        "protocol_freeze_sha256": FIX["protocol"],
        "plan_sha256": FIX["plan"],
        "dataset_manifest_sha256": FIX["dataset"],
        "graph_artifact_root": "artifacts/graphs/synthetic",
        "graph_index_sha256": FIX["index"],
        "matrix_sha256": FIX["matrix"],
        "source_fingerprint": FIX["source"],
        "environment_fingerprint": FIX["env"],
        "consumed_training_runs": 0,
        "consumed_inference_evals": 0,
    }
    return CampaignContext(**{**base, **kw})


def _code(fn: Any) -> str:
    try:
        fn()
    except CampaignAuthorizationError as exc:
        return exc.code
    return "ALLOWED"


def _r(ok: bool, detail: str) -> dict[str, Any]:
    return {"passed": bool(ok), "detail": detail}


def run_freeze_sentinels(root: Path) -> dict[str, dict[str, Any]]:
    from elliptic_gnn.config.freeze import FREEZE_MANIFEST, verify_freeze_manifest
    from elliptic_gnn.experiments.executor import dry_run
    from elliptic_gnn.experiments.hpo_candidates import config_for_ref, final_candidate_lists
    from elliptic_gnn.experiments.hpo_selection import CandidateResult, select_configuration
    from elliptic_gnn.experiments.plan import load_plan
    from elliptic_gnn.infrastructure.provenance import classify
    from elliptic_gnn.training.authorization import AUTHORIZED_REQUESTS

    root = Path(root)
    res: dict[str, dict[str, Any]] = {}
    plan = load_plan(root)
    hpo_jobs = [j for j in plan.jobs if j.stage == "hpo"]
    job = hpo_jobs[0]
    cfg_hash = config_for_ref(job.config_ref).config_hash()
    auth = campaign_fixture(job, cfg_hash)
    ctx = fixture_campaign_context()

    def guard(a: Any = auth, c: CampaignContext = ctx, clock: Any = None) -> CampaignGuard:
        return CampaignGuard(a, c, clock=clock or (lambda: NOW))

    present = (root / FREEZE_MANIFEST).is_file()
    if present:
        v = verify_freeze_manifest(root)
        res["F1_freeze_manifest_verifies"] = _r(v["passed"], f"mismatches: {v['mismatches']}")
    else:
        res["F1_freeze_manifest_verifies"] = _r(True, "no freeze manifest yet (checked once it exists)")
    dr = dry_run(plan)
    res["F2_freeze_grants_no_execution"] = _r(
        frozenset({"synthetic_test", "adapter_validation"}) == AUTHORIZED_REQUESTS
        and not any(r["would_execute"] for r in dr["rows"] if r["operation"] != "reuse_checkpoint"),
        f"authorised requests {sorted(AUTHORIZED_REQUESTS)}; dry run would execute {dr['would_execute']}",
    )
    ok = guard().authorize_job(job, cfg_hash).job_id == job.job_id
    res["F3_protocol_hash_bound"] = _r(
        ok
        and _code(lambda: guard(c=replace(ctx, protocol_freeze_sha256="f" * 64)).authorize_job(job, cfg_hash))
        == "PROTOCOL_HASH",
        "matching protocol hash allowed; changed protocol hash refused",
    )
    other = hpo_jobs[1]
    res["F4_allowlist_and_config_hash"] = _r(
        _code(lambda: guard().authorize_job(other, cfg_hash)) in ("JOB", "MODEL", "FOLD")
        and _code(lambda: guard().authorize_job(job, "0" * 64)) == "CONFIG_HASH"
        and _code(
            lambda: guard().authorize_job(
                replace(job, device="cpu" if job.device == "cuda" else "cuda"), cfg_hash
            )
        )
        == "DEVICE",
        "job outside the allowlist, wrong configuration hash and wrong device refused",
    )
    final_test = _code(lambda: guard().authorize_request("final_test"))
    main_job = next(j for j in plan.jobs if j.stage == "dev" and j.operation == "train")
    res["F5_no_final_test_or_cross_scope"] = _r(
        final_test == "SCOPE" and _code(lambda: guard().authorize_job(main_job, cfg_hash)) == "SCOPE",
        "final test and dev jobs refused under an HPO authorisation",
    )
    expired = guard(clock=lambda: NOW + timedelta(days=2))
    revoked = campaign_fixture(job, cfg_hash, revoked=True)
    tampered = auth.model_copy(update={"max_training_runs": 99})
    res["F6_expiry_revocation_tamper"] = _r(
        _code(lambda: expired.authorize_job(job, cfg_hash)) == "EXPIRED"
        and _code(lambda: guard(a=revoked).authorize_job(job, cfg_hash)) == "REVOKED"
        and _code(lambda: guard(a=tampered).authorize_job(job, cfg_hash)) == "TAMPERED",
        "expired, revoked and edited authorisations refused",
    )
    dep_job = replace(job, depends_on=("selection:rf",))
    res["F7_dependencies_required"] = _r(
        _code(lambda: guard().authorize_job(dep_job, cfg_hash)) == "DEPENDENCY"
        and _code(
            lambda: guard(c=replace(ctx, satisfied_dependencies=frozenset({"selection:rf"}))).authorize_job(
                dep_job, cfg_hash
            )
        )
        == "ALLOWED",
        "unmet dependency refused; satisfied dependency allowed",
    )
    res["F8_duplicates_and_retries_refused"] = _r(
        _code(
            lambda: guard(c=replace(ctx, completed_job_ids=frozenset({job.job_id}))).authorize_job(
                job, cfg_hash
            )
        )
        == "DUPLICATE"
        and _code(
            lambda: guard(c=replace(ctx, attempted_job_ids=frozenset({job.job_id}))).authorize_job(
                job, cfg_hash
            )
        )
        == "NOT_RETRIED"
        and _code(lambda: guard(c=replace(ctx, consumed_training_runs=1)).authorize_job(job, cfg_hash))
        == "TRAINING_COUNT",
        "completed, attempted and over-budget jobs refused",
    )
    cand = final_candidate_lists()
    refs_ok = all(config_for_ref(j.config_ref) is not None for j in hpo_jobs)
    counts = {k: len(v["candidates"]) for k, v in cand["lists"].items()}
    res["F9_hpo_candidates_frozen_and_resolvable"] = _r(
        len(hpo_jobs) == 132 and refs_ok and counts == {"gnn_shared": 6, "mlp": 6, "rf": 6, "xgb": 8},
        f"{len(hpo_jobs)} HPO jobs resolve to frozen candidates {counts}",
    )
    c = classify(
        ["src/x.py", "configs/a.yaml", "artifacts/manifests/test_access_audit.jsonl", "docs/a.md"],
        ("artifacts/manifests/test_access_audit.jsonl",),
    )
    res["F10_provenance_classification"] = _r(
        c
        == {
            "source": ["src/x.py"],
            "configuration": ["configs/a.yaml"],
            "runtime": ["artifacts/manifests/test_access_audit.jsonl"],
            "other": ["docs/a.md"],
        },
        "source, configuration, approved runtime and other changes are separated",
    )
    from elliptic_gnn.infrastructure.paths import audit_log_path

    tmp = Path("/nonexistent-root-for-sentinel")
    res["F11_audit_redirection_scoped"] = _r(
        audit_log_path(tmp, "a.jsonl") == tmp / "a.jsonl",
        "an unredirected root keeps its own audit log",
    )
    rows = [
        CandidateResult("rf", f"RF-C{i}", f, "COMPLETED", 0.5 + 0.01 * i)
        for i in (1, 2)
        for f in ("F1", "F2", "F3")
    ]
    rows[-1] = CandidateResult("rf", "RF-C2", "F3", "FAILED", None)
    sel = select_configuration("rf", rows)
    res["F12_failed_fold_makes_candidate_ineligible"] = _r(
        sel["selected"] == "RF-C1"
        and not next(e for e in sel["candidates"] if e["candidate_id"] == "RF-C2")["eligible"],
        "a candidate with a failed fold is not averaged over its successful folds",
    )
    res["F13_matrix_counts_and_rq_dependencies"] = _r(*matrix_freeze_check(root))
    legacy = campaign_fixture(job, cfg_hash, schema_id="campaign-authorization/v1")
    res["F14_legacy_authorization_refused"] = _r(
        _code(lambda: guard(a=legacy).authorize_job(job, cfg_hash)) == "LEGACY_SCHEMA",
        "a campaign-authorization/v1 record cannot authorise new execution",
    )
    missing_ok = True
    for field in (
        "matrix_sha256",
        "source_fingerprint",
        "environment_fingerprint",
        "campaign_id",
        "job_folds",
    ):
        try:
            campaign_fixture(job, cfg_hash, **{field: None})
            missing_ok = False
        except ValueError:
            pass
    ctx_missing = [
        _code(lambda c=c: guard(c=c).authorize_job(job, cfg_hash))
        for c in (
            replace(ctx, matrix_sha256=None),
            replace(ctx, source_fingerprint=None),
            replace(ctx, environment_fingerprint=None),
        )
    ]
    res["F15_mandatory_bindings_fail_closed"] = _r(
        missing_ok and ctx_missing == ["MATRIX_HASH", "SOURCE_FINGERPRINT", "ENVIRONMENT"],
        "v2 records without a mandatory binding are invalid; a context without it refuses",
    )
    rebound = campaign_fixture(job, cfg_hash, job_folds={job.job_id: "F9"})
    res["F16_per_job_binding"] = _r(
        _code(lambda: guard(a=rebound).authorize_job(job, cfg_hash)) == "JOB_BINDING",
        "a job whose model/fold/feature set/seed differs from its authorised binding is refused",
    )
    return res


def matrix_freeze_check(root: Path) -> tuple[bool, str]:
    """Executable plan vs frozen matrix: counts by kind and an RQ dependency for every planned job."""
    from collections import Counter

    from elliptic_gnn.config.loader import load_matrix, load_research_config
    from elliptic_gnn.experiments.plan import load_plan

    cfg = load_research_config(Path(root) / "configs" / "project.yaml")
    matrix = load_matrix(Path(root) / cfg.experiment_matrix_file)
    plan = load_plan(root)
    train = plan.by_operation("train")
    stages = Counter(j.stage for j in train)
    rq = {g.id: g.rq for g in matrix.groups}
    missing_rq = sorted({j.experiment_id for j in plan.jobs if not rq.get(j.experiment_id)})
    counts = {
        "training": len(train),
        "pilot": stages["pilot"],
        "hpo": stages["hpo"],
        "development": stages["dev"],
        "reuse": len(plan.by_operation("reuse_checkpoint")),
        "development_inference": len(plan.by_operation("inference")),
        "final_checkpoints": matrix.totals.final_eligible_checkpoints,
        "locked_test_inference": matrix.totals.inference_only_test_phase9,
        "pilot_inference": plan.counts["pilot_inference_evals"],
    }
    expected = {
        "training": 265,
        "pilot": 10,
        "hpo": 132,
        "development": 123,
        "reuse": 7,
        "development_inference": 549,
        "final_checkpoints": 130,
        "locked_test_inference": 670,
        "pilot_inference": 2,
    }
    unique = len({j.job_id for j in plan.jobs}) == len(plan.jobs)
    ok = counts == expected and unique and not missing_rq and matrix.frozen
    return ok, f"{counts}; unique IDs {unique}; groups without RQ {missing_rq}; matrix frozen {matrix.frozen}"
