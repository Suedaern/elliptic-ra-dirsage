"""Phase 6B pilot audit: authorisation, ledger integrity, checkpoints, predictions, resource profiles and the
test lock (PILOT_EXPERIMENT_RESULTS.md §9). Read-only; loads no model and runs no forward pass."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from elliptic_gnn.config.schema import Stage
from elliptic_gnn.experiments.pilot_runner import (
    LEDGER_FILE,
    PILOT_ROOT,
    ROUNDTRIP_ATOL,
    _hashes,
    job_config,
    ledger_context,
    load_authorization,
    pilot_jobs,
    run_identity,
)
from elliptic_gnn.infrastructure.ledger import Ledger, RunStatus
from elliptic_gnn.infrastructure.paths import audit_log_path

__all__ = ["REQUIRED_RESOURCE_FIELDS", "audit_pilot"]

REQUIRED_RESOURCE_FIELDS = {
    "train": (
        "data_loading_s",
        "graph_preparation_s",
        "proxy_preparation_s",
        "training_wall_s",
        "training_cpu_s",
        "process_os_peak_rss_bytes",
        "validation_predict_wall_s",
        "inference_benchmark",
        "checkpoint_bytes",
        "prediction_artifact_bytes",
    ),
    "inference": ("inference_wall_s", "inference_gpu_peak_allocated_bytes", "inference_benchmark"),
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check(ok: bool, detail: Any) -> dict[str, Any]:
    return {"passed": bool(ok), "detail": detail}


def audit_pilot(root: Path) -> dict[str, Any]:
    from elliptic_gnn.config.loader import load_research_config
    from elliptic_gnn.evaluation.predictions import load_predictions
    from elliptic_gnn.infrastructure.test_access import TestAccessGuard

    root = Path(root).resolve()
    jobs = pilot_jobs(root)
    pilot_plan_jobs = {pj.job.job_id for pj in jobs}
    from elliptic_gnn.experiments.pilot import load_pilot_plan

    pilot = load_pilot_plan(root)
    h = _hashes(root)
    checks: dict[str, dict[str, Any]] = {}
    auth = load_authorization(root)
    if auth is None:
        checks["authorization"] = _check(False, "no pilot authorisation file")
    else:
        sealed = auth.body_hash() == auth.authorization_sha256
        bound = (
            auth.pilot_plan_sha256 == h["pilot_plan_sha256"]
            and auth.dataset_manifest_sha256 == h["dataset_manifest_sha256"]
            and auth.graph_artifact_root == h["graph_artifact_root"]
            and auth.graph_index_sha256 == h["graph_index_sha256"]
        )
        scope = (
            auth.approved_phase == "FAZ_6B"
            and auth.scope == "pilot"
            and set(auth.allowed_job_ids or []) == pilot_plan_jobs
            and auth.max_training_runs == 10
            and auth.max_inference_evals == 2
            and auth.allowed_folds == ["F3"]
            and auth.allowed_feature_sets == ["TX"]
            and auth.allowed_seeds == [42]
        )
        checks["authorization"] = _check(
            sealed and bound and scope,
            {
                "sealed": sealed,
                "bound_to_current_hashes": bound,
                "scope_exact": scope,
                "revoked": auth.revoked,
                "closed_at": str(auth.closed_at) if auth.closed_at else None,
            },
        )
    records: dict[str, tuple[Path, dict[str, Any]]] = {}
    with Ledger(root / LEDGER_FILE) as ledger:
        try:
            ctx = ledger_context(root, ledger, jobs)
            mapped = True
        except Exception as exc:  # an attempt that is not an approved pilot job
            ctx, mapped = None, False
            checks["ledger_integrity"] = _check(False, str(exc))
        stages = {s.value: 0 for s in Stage}
        per_job: dict[str, list[str]] = {}
        open_attempts = 0
        for rec in ledger.attempts():
            stages[rec.identity.stage.value] += 1
            open_attempts += rec.status in (RunStatus.PLANNED, RunStatus.RUNNING)
        for pj in jobs:
            ident = run_identity(pj, job_config(pilot, pj).config_hash(), h["dataset_manifest_sha256"])
            atts = ledger.attempts(ident.run_key())
            per_job[pj.number] = [a.status.value for a in atts]
            for a in atts:
                if a.status == RunStatus.COMPLETED:
                    d = root / PILOT_ROOT / pj.slug / a.attempt_id
                    records[pj.number] = (d, json.loads((d / "run_record.json").read_text(encoding="utf-8")))
                    for ref in a.artifact_refs:
                        if not (root / ref).is_file():
                            checks.setdefault("ledger_artifact_refs", _check(False, []))["detail"].append(ref)
    if mapped and ctx is not None:
        checks["ledger_integrity"] = _check(
            ctx.consumed_training_runs <= 10
            and ctx.consumed_inference_evals <= 2
            and open_attempts == 0
            and all(len(v) <= 1 for v in per_job.values()),
            {
                "training_attempts": ctx.consumed_training_runs,
                "inference_attempts": ctx.consumed_inference_evals,
                "open_attempts": open_attempts,
                "attempts_per_job": per_job,
            },
        )
    checks.setdefault("ledger_artifact_refs", _check(True, "every artifact reference exists"))
    # amendment v1.0.2: every attempt is classified by its authority, never by stage name alone. Pilot
    # attempts
    # are validated by the pilot checks above; an HPO attempt counts as authorised only when its campaign
    # context names a sealed (possibly since revoked) campaign authority that covered the job when it started.
    from elliptic_gnn.experiments.cross_version import classify_ledger_attempts

    cls = classify_ledger_attempts(root)
    counts = cls["counts"]
    checks["no_unauthorized_stages"] = _check(
        counts["UNAUTHORIZED"] == 0
        and counts["UNKNOWN"] == 0
        and counts["PILOT"] == stages["pilot"]
        and counts["AUTHORIZED_HPO"] == stages["hpo"]
        and counts.get("AUTHORIZED_MAIN", 0) + counts.get("AUTHORIZED_OPERATIONS", 0) == stages["dev"]
        and stages["test"] == counts.get("AUTHORIZED_TEST", 0),
        {"stages": stages, "classification": counts, "problems": cls["problems"]},
    )
    ck_ok, pred_ok, res_ok, only_ok, auth_ok = [], [], [], [], []
    for number, (d, rr) in records.items():
        op = "train" if number.startswith("run") else "inference"
        if op == "train":
            ck = rr["checkpoint"]
            meta = json.loads((d / ck["meta_file"]).read_text(encoding="utf-8"))
            ck_ok.append(
                _sha(d / ck["artifact_file"]) == ck["sha256"] == meta["artifact_sha256"]
                and meta["synthetic"] is False
                and meta["config_hash"] == rr["config_hash"]
                and rr["roundtrip"]["max_abs_score_diff"] <= ROUNDTRIP_ATOL
                and rr["roundtrip"].get("parameters_bitwise_equal") in (True, None)
            )
        pr = rr["predictions"]
        pred, pmeta = load_predictions(d / pr["file"], expected_sha256=pr["sha256"])
        pred_ok.append(
            int(pred.steps.max()) < 35
            and (op != "train" or set(pred.steps.tolist()) == set(rr["correctness"]["val_steps"]))
            and pmeta.synthetic is False
            and pmeta.fold == "F3"
            and pmeta.feature_set == "TX"
            and (
                rr.get("correctness", {}).get("prediction_alignment", {}).get("node_ids_equal", True)
                if op == "train"
                else all(rr["alignment"].values())
            )
        )
        res = rr["resources"]
        res_ok.append(all(res.get(k) is not None for k in REQUIRED_RESOURCE_FIELDS[op]))
        only_ok.append(rr.get("pilot_only") is True)
        auth_ok.append(
            auth is not None
            and rr["header"]["authorization_sha256"]
            in (auth.authorization_sha256, _sealed_before_close(auth))
        )
    n = len(records)
    checks["checkpoints"] = _check(
        all(ck_ok), f"{sum(ck_ok)}/{len(ck_ok)} checkpoints verified (hash, metadata, round trip)"
    )
    checks["predictions"] = _check(
        all(pred_ok),
        f"{sum(pred_ok)}/{n} prediction artifacts verified (hash, validation steps only, < 35, alignment)",
    )
    checks["resource_profiles"] = _check(all(res_ok), f"{sum(res_ok)}/{n} complete resource profiles")
    checks["pilot_only_marking"] = _check(all(only_ok), f"{sum(only_ok)}/{n} records marked PILOT_ONLY")
    checks["records_reference_authorization"] = _check(all(auth_ok), f"{sum(auth_ok)}/{n}")
    cfg = load_research_config(root / "configs" / "project.yaml")
    st = TestAccessGuard(
        root,
        audit_log_path(root, cfg.test_access.audit_log),
        root / cfg.test_access.campaign_registry,
        campaigns_allowed=cfg.test_access.campaigns_allowed,
    ).status()
    from elliptic_gnn.experiments.historical_audit import lock_consistent

    checks["final_test_lock"] = _check(
        lock_consistent(root, st),  # v1.0.5: LOCKED 0/1 or an authorised final campaign
        f"{st['state']}, campaigns {st['campaigns_executed']}/{st['campaigns_allowed']}",
    )
    probe = [
        LEDGER_FILE.as_posix(),
        (PILOT_ROOT / "x" / "model.pt").as_posix(),
        (PILOT_ROOT / "x" / "predictions_val.npz").as_posix(),
        (PILOT_ROOT / "x" / "run_record.json").as_posix(),
    ]
    out = subprocess.run(
        ["git", "check-ignore", *probe], cwd=root, check=False, capture_output=True, text=True
    ).stdout
    ignored = len([line for line in out.splitlines() if line.strip()]) == len(probe)
    checks["restricted_artifacts_gitignored"] = _check(
        ignored, "ledger.sqlite and artifacts/pilots/ are git-ignored"
    )
    return {
        "passed": all(c["passed"] for c in checks.values()),
        "checks": checks,
        "completed_records": sorted(records),
    }


def _sealed_before_close(auth: Any) -> str | None:
    """Hash of the authorisation as issued (before closure), recomputed from its fields."""
    from elliptic_gnn.training.pilot_authorization import seal

    if auth.closed_at is None:
        return str(auth.authorization_sha256)
    body = auth.model_dump(mode="python") | {"revoked": False, "closed_at": None, "closure_reason": None}
    return str(seal(body).authorization_sha256)
