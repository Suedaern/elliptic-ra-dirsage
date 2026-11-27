"""Dry-run and synthetic execution of plan jobs (RESEARCH_EXECUTION_POLICY.md §4–§6).

* :func:`dry_run` decides, for every job, whether it would be authorised now, and why not. It trains nothing,
  predicts nothing and writes no ledger record.
* :func:`execute_synthetic` runs selected jobs end to end on **synthetic** folds with a separate synthetic
  ledger (``SYNTH-`` experiment IDs): plan -> start -> fit -> checkpoint -> complete, or fail with the reason
  recorded. Failure policy: an out-of-memory or training failure is recorded as FAILED with the reason and GPU
  memory diagnostics, partial artifacts are kept, and nothing is retried, re-batched or moved to the CPU.
  Duplicate execution is refused by the ledger. It never touches the research ledger.
"""

from __future__ import annotations

import traceback
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from elliptic_gnn.config.schema import Stage
from elliptic_gnn.errors import DuplicateRunError
from elliptic_gnn.experiments.plan import Job, ResearchPlan
from elliptic_gnn.infrastructure.ledger import Ledger, RunIdentity
from elliptic_gnn.models.baselines import make_baseline
from elliptic_gnn.training.authorization import TrainingNotAuthorizedError, assert_authorized
from elliptic_gnn.training.checkpoints import save_checkpoint
from elliptic_gnn.training.engine import TrainingFailureError
from elliptic_gnn.training.pilot_authorization import PilotAuthorizationError, PilotGuard
from elliptic_gnn.training.runner import synthetic_config, synthetic_fold_for

__all__ = ["dry_run", "execute_synthetic", "gpu_diagnostics"]

STAGES = {"pilot": Stage.PILOT, "hpo": Stage.HPO, "dev": Stage.DEV}


def _decision(job: Job, guard: PilotGuard | None) -> tuple[bool, str]:
    if job.required_authorization == "pilot":
        if guard is None:
            return False, "NO_PILOT_AUTHORIZATION"
        try:
            guard.authorize_job(job)
        except PilotAuthorizationError as exc:
            return False, exc.code
        return True, "AUTHORIZED_PILOT"
    try:
        assert_authorized(job.required_authorization)  # hpo / main_experiment: not authorised in Phase 6A
    except TrainingNotAuthorizedError:
        return False, f"{job.required_authorization.upper()}_NOT_AUTHORIZED"
    return True, "AUTHORIZED"  # reachable only if a later policy authorises the request (tested by patching)


def dry_run(
    plan: ResearchPlan, *, stage: str | None = None, guard: PilotGuard | None = None
) -> dict[str, Any]:
    jobs = [j for j in plan.jobs if stage is None or j.stage == stage]
    rows = []
    for j in jobs:
        ok, code = _decision(j, guard)
        rows.append({"job_id": j.job_id, "operation": j.operation, "would_execute": ok, "decision": code})
    return {
        "plan_sha256": plan.plan_sha256,
        "jobs": len(rows),
        "would_execute": sum(r["would_execute"] for r in rows),
        "decisions": dict(Counter(r["decision"] for r in rows)),
        "training_performed": False,
        "predictions_made": False,
        "ledger_records_written": 0,
        "rows": rows,
    }


def gpu_diagnostics() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda": False}
    return {
        "cuda": True,
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "device_total_bytes": int(torch.cuda.get_device_properties(0).total_memory),
    }


def execute_synthetic(
    jobs: list[Job],
    workdir: Path,
    *,
    device: str = "cpu",
    fit_hook: Callable[[Any, Any], Any] | None = None,
) -> list[dict[str, Any]]:
    """Run jobs on synthetic folds (``fit_hook`` lets tests inject failures such as a CUDA OOM)."""
    assert_authorized("synthetic_test")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(workdir / "ledger_synthetic.sqlite")
    out: list[dict[str, Any]] = []
    try:
        for job in jobs:
            fold = synthetic_fold_for(job.model_id)
            cfg = synthetic_config(job.model_id, fold, device if job.device == "cuda" else "cpu", job.seed)
            identity = RunIdentity(
                experiment_id=f"SYNTH-{job.experiment_id}",
                stage=STAGES[job.stage],
                model_id=job.model_id,
                feature_set=fold.feature_set,
                fold=fold.fold,
                seed=job.seed,
                config_hash=cfg.config_hash(),
                graph_variant=job.graph_variant.replace("_", "-"),
            )
            try:
                attempt = ledger.plan(identity)
            except DuplicateRunError as exc:
                out.append({"job_id": job.job_id, "status": "DENIED_DUPLICATE", "reason": str(exc)})
                continue
            ledger.start(attempt.attempt_id)
            run_dir = workdir / attempt.attempt_id
            run_dir.mkdir(parents=True, exist_ok=True)
            model = make_baseline(cfg)
            try:
                info = fit_hook(model, fold) if fit_hook is not None else model.fit(fold)
                meta = save_checkpoint(
                    model, run_dir, "model", feature_set=fold.feature_set, fold=fold.fold, synthetic=True,
                    preprocessing_hash=fold.preprocessing_hash,
                )  # fmt: skip
                ledger.complete(attempt.attempt_id, [f"{attempt.attempt_id}/{meta.name}"])
                out.append({"job_id": job.job_id, "status": "COMPLETED", "attempt_id": attempt.attempt_id,
                            "best": info.get("best_epoch", info.get("best_iteration"))})  # fmt: skip
            except (torch.cuda.OutOfMemoryError, TrainingFailureError, MemoryError) as exc:
                kind = (
                    "OUT_OF_MEMORY"
                    if isinstance(exc, (torch.cuda.OutOfMemoryError, MemoryError))
                    else "TRAINING_FAILURE"
                )
                diag = gpu_diagnostics()
                (run_dir / "failure.txt").write_text(
                    f"{kind}\n{''.join(traceback.format_exception_only(type(exc), exc))}\n{diag}\n",
                    encoding="utf-8",
                )
                ledger.fail(
                    attempt.attempt_id,
                    f"{kind}: {exc} | gpu={diag} | partial artifacts in {attempt.attempt_id}",
                )
                out.append(
                    {"job_id": job.job_id, "status": "FAILED", "failure": kind, "gpu": diag, "retried": False}
                )
    finally:
        ledger.close()
    return out
