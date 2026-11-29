"""Freeze and authorisation sentinels F1-F32 (LEAKAGE_SENTINELS.md): FAZ 6C F1-F13, amendment v1.0.1 F14-F16,
amendment v1.0.2 F17-F20 (continuation, recovery, replacement, numerical policy), amendment v1.0.3 F21-F24
(main campaign), amendment v1.0.4 F25-F28 (operations campaigns, E2-TOPO graphs), amendment v1.0.5 F29-F32
(final test lock,
final-test authorisation, test data boundary, historical audits). Synthetic fixtures plus
read-only checks of the frozen files; no real-data model, no authorisation is created on disk."""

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

__all__ = [
    "campaign_fixture",
    "continuation_fixture",
    "fixture_continuation_context",
    "fixture_main_context",
    "fixture_operations_context",
    "main_fixture",
    "operations_fixture",
    "run_freeze_sentinels",
]

NOW = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)
FIX = {
    "protocol": "a" * 64,
    "plan": "b" * 64,
    "dataset": "d" * 64,
    "index": "e" * 64,
    "matrix": "1" * 64,
    "source": "2" * 64,
    "env": "3" * 64,
    "compat": "4" * 64,
    "candidates": "5" * 64,
    "order": "6" * 64,
    "parent": "7" * 64,
    "parent_revoked": "8" * 64,
    "parent_freeze": "9" * 63 + "a",
}
_REPLACEMENT_DEFAULT: Any = object()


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


def continuation_fixture(
    jobs: list[Any],
    *,
    recovery_job: Any | None,
    cfg_hash: str = "c" * 64,
    replacement: Any = _REPLACEMENT_DEFAULT,
    recovery_config_hash: str | None = None,
    **kw: Any,
) -> Any:
    """Synthetic continuation fixture only (never written to disk, never used for real data)."""
    from elliptic_gnn.training.continuation_authorization import seal_continuation

    bound = list(jobs) + ([recovery_job] if recovery_job is not None else [])
    recovery = (
        {
            "job_id": recovery_job.job_id,
            "original_attempt_id": "orig-attempt",
            "checkpoint_sha256": "e" * 64,
            "predictions_sha256": "f" * 64,
            "config_hash": recovery_config_hash or cfg_hash,
            "original_failure_reason": "INTEGRITY_FAILURE: synthetic fixture",
        }
        if recovery_job is not None
        else None
    )
    if replacement is _REPLACEMENT_DEFAULT:
        replacement = (
            {
                "job_id": recovery_job.job_id,
                "original_attempt_id": "orig-attempt",
                "condition": "SYNTHETIC TEST FIXTURE - only after a non-systemic recovery failure",
            }
            if recovery_job is not None
            else None
        )
    fields = {
        "continuation_id": "SYNTH-CONTINUATION",
        "parent_campaign_id": "SYNTH-CAMPAIGN",
        "approved_phase": "FAZ_7A",
        "scope": "hpo",
        "parent_authorization_sha256": FIX["parent"],
        "parent_revoked_authorization_sha256": FIX["parent_revoked"],
        "parent_protocol_freeze_sha256": FIX["parent_freeze"],
        "protocol_freeze_sha256": FIX["protocol"],
        "compatibility_record_sha256": FIX["compat"],
        "plan_sha256": FIX["plan"],
        "matrix_sha256": FIX["matrix"],
        "candidates_sha256": FIX["candidates"],
        "execution_order_sha256": FIX["order"],
        "source_fingerprint": FIX["source"],
        "environment_fingerprint": FIX["env"],
        "dataset_manifest_sha256": FIX["dataset"],
        "graph_artifact_root": "artifacts/graphs/synthetic",
        "graph_index_sha256": FIX["index"],
        "allowed_job_ids": [j.job_id for j in jobs],
        "job_config_hashes": {j.job_id: cfg_hash for j in bound},
        "job_devices": {j.job_id: j.device for j in bound},
        "job_models": {j.job_id: j.model_id for j in bound},
        "job_folds": {j.job_id: j.fold for j in bound},
        "job_feature_sets": {j.job_id: j.feature_set for j in bound},
        "job_seeds": {j.job_id: j.seed for j in bound},
        "recovery": recovery,
        "replacement": replacement,
        "max_training_runs": len(jobs) + (1 if replacement else 0),
        "issued_at": NOW - timedelta(hours=1),
        "expires_at": NOW + timedelta(days=1),
        "approved_by_user": True,
        "approval_statement": "SYNTHETIC TEST FIXTURE - not a user approval",
        "approval_reference": "SYNTHETIC TEST FIXTURE",
        **kw,
    }
    return seal_continuation(fields)


def fixture_continuation_context(**kw: Any) -> Any:
    from elliptic_gnn.training.continuation_authorization import ContinuationContext

    base = {
        "protocol_freeze_sha256": FIX["protocol"],
        "compatibility_record_sha256": FIX["compat"],
        "plan_sha256": FIX["plan"],
        "matrix_sha256": FIX["matrix"],
        "candidates_sha256": FIX["candidates"],
        "execution_order_sha256": FIX["order"],
        "source_fingerprint": FIX["source"],
        "environment_fingerprint": FIX["env"],
        "dataset_manifest_sha256": FIX["dataset"],
        "graph_artifact_root": "artifacts/graphs/synthetic",
        "graph_index_sha256": FIX["index"],
        "parent_issued_sha256": FIX["parent"],
        "parent_current_sha256": FIX["parent_revoked"],
        "parent_revoked": True,
    }
    return ContinuationContext(**{**base, **kw})


def main_fixture(jobs: list[Any], *, with_reuse: bool = False, cfg_hash: str = "c" * 64, **kw: Any) -> Any:
    """Synthetic main-campaign fixture only (never written to disk, never used for real data)."""
    from elliptic_gnn.training.main_authorization import seal_main

    slots = (
        [
            {
                "slot_id": "E1-TX:rf:TX:F3:s42:reuse",
                "model_id": "rf",
                "feature_set": "TX",
                "fold": "F3",
                "seed": 42,
                "config_hash": cfg_hash,
                "source_campaign_id": "SYNTH-CAMPAIGN",
                "source_job_id": "HPO-B:rf:TX:F3:s42:hpo-rf-0:clean:hpo",
                "source_attempt_id": "a1",
                "source_checkpoint_sha256": "e" * 64,
                "source_predictions_sha256": "f" * 64,
                "source_freeze_record_sha256": FIX["parent_freeze"],
                "source_authorization_sha256": FIX["parent"],
            }
        ]
        if with_reuse
        else []
    )
    fields = {
        "campaign_id": "SYNTH-MAIN",
        "approved_phase": "FAZ_7B",
        "scope": "main_experiment",
        "protocol_freeze_sha256": FIX["protocol"],
        "compatibility_chain_head_sha256": FIX["compat"],
        "plan_sha256": FIX["plan"],
        "matrix_sha256": FIX["matrix"],
        "selection_campaign_id": "SYNTH-CAMPAIGN",
        "selection_manifest_sha256": FIX["candidates"],
        "selection_manifest_file_sha256": FIX["order"],
        "selected_config_hashes": {"rf": cfg_hash},
        "source_fingerprint": FIX["source"],
        "environment_fingerprint": FIX["env"],
        "dataset_manifest_sha256": FIX["dataset"],
        "graph_artifact_root": "artifacts/graphs/synthetic",
        "graph_index_sha256": FIX["index"],
        "scaler_manifest_sha256": FIX["parent_revoked"],
        "proxy_scaler_manifest_sha256": FIX["parent_freeze"],
        "allowed_job_ids": [j.job_id for j in jobs],
        "job_config_hashes": {j.job_id: cfg_hash for j in jobs},
        "job_devices": {j.job_id: j.device for j in jobs},
        "job_models": {j.job_id: j.model_id for j in jobs},
        "job_folds": {j.job_id: j.fold for j in jobs},
        "job_feature_sets": {j.job_id: j.feature_set for j in jobs},
        "job_seeds": {j.job_id: j.seed for j in jobs},
        "job_destinations": {j.job_id: f"artifacts/campaigns/SYNTH-MAIN/{i}" for i, j in enumerate(jobs)},
        "reuse_slots": slots,
        "validation_operations": ["clean_validation_inference", "validation_threshold_selection"],
        "max_training_runs": len(jobs),
        "max_reuse_registrations": len(slots),
        "issued_at": NOW - timedelta(hours=1),
        "expires_at": NOW + timedelta(days=1),
        "approved_by_user": True,
        "approval_statement": "SYNTHETIC TEST FIXTURE - not a user approval",
        "approval_reference": "SYNTHETIC TEST FIXTURE",
        **kw,
    }
    return seal_main(fields)


def fixture_main_context(**kw: Any) -> Any:
    from elliptic_gnn.training.main_authorization import MainCampaignContext

    base = {
        "protocol_freeze_sha256": FIX["protocol"],
        "compatibility_chain_head_sha256": FIX["compat"],
        "plan_sha256": FIX["plan"],
        "matrix_sha256": FIX["matrix"],
        "selection_manifest_sha256": FIX["candidates"],
        "selection_manifest_file_sha256": FIX["order"],
        "source_fingerprint": FIX["source"],
        "environment_fingerprint": FIX["env"],
        "dataset_manifest_sha256": FIX["dataset"],
        "graph_artifact_root": "artifacts/graphs/synthetic",
        "graph_index_sha256": FIX["index"],
        "scaler_manifest_sha256": FIX["parent_revoked"],
        "proxy_scaler_manifest_sha256": FIX["parent_freeze"],
        "selected_config_hashes": {"rf": "c" * 64},
    }
    return MainCampaignContext(**{**base, **kw})


def _main_sentinels(plan_jobs: list[Any]) -> dict[str, dict[str, Any]]:
    """F21-F24 (amendment v1.0.3): main campaign configuration, dependencies, reuse and the chain."""
    from elliptic_gnn.errors import IntegrityError
    from elliptic_gnn.experiments.main_campaign import verify_adaptation
    from elliptic_gnn.training.main_authorization import MainCampaignGuard

    job = next(j for j in plan_jobs if j.experiment_id == "E7-FS" and j.model_id == "rf")
    a = main_fixture([job], with_reuse=True)
    dest = a.job_destinations[job.job_id]

    def g(**ctx: Any) -> MainCampaignGuard:
        return MainCampaignGuard(a, fixture_main_context(**ctx), clock=lambda: NOW)

    base = {"model_id": "mlp", "in_dim": 21, "hidden_dim": 64, "seed": 42}
    refused = []
    for proposed in ({**base, "hidden_dim": 128}, {**base, "in_dim": 165}):
        try:
            verify_adaptation("mlp", base, proposed, "LOCAL")
            refused.append(False)
        except IntegrityError:
            refused.append(True)
    verify_adaptation("mlp", base, {**base, "in_dim": 93, "seed": 7}, "LOCAL")
    deps = frozenset(job.depends_on) | {"selection:rf"}
    f22 = (
        _code(lambda: g().authorize_train(job, "c" * 64, dest)),
        _code(lambda: g(satisfied_dependencies=deps).authorize_train(job, "c" * 64, dest)),
        _code(
            lambda: g(satisfied_dependencies=deps, selection_manifest_sha256="9" * 64).authorize_train(
                job, "c" * 64, dest
            )
        ),
    )
    slot = a.reuse_slots[0].slot_id
    f23 = (
        _code(lambda: g(satisfied_dependencies=deps).authorize_reuse(slot)),
        _code(
            lambda: g(satisfied_dependencies=deps, registered_reuse_slots=frozenset({slot})).authorize_reuse(
                slot
            )
        ),
        _code(lambda: g(satisfied_dependencies=deps).authorize_reuse("E1-TX:rf:TX:F3:s123:reuse")),
        _code(lambda: g(satisfied_dependencies=deps).authorize_request("final_test")),
    )
    f24 = _code(
        lambda: g(satisfied_dependencies=deps, compatibility_chain_head_sha256=None).authorize_train(
            job, "c" * 64, dest
        )
    )
    return {
        "F21_selected_configuration_only_feature_dimension_and_seed": _r(
            all(refused),
            "a changed hyperparameter or a wrong input dimension is refused; in_dim and seed allowed",
        ),
        "F22_selection_dependency_and_manifest_binding": _r(
            f22 == ("DEPENDENCY", "ALLOWED", "SELECTION_MANIFEST"),
            f"unsatisfied selection dependency or a different selection manifest is refused {f22}",
        ),
        "F23_reuse_once_authorised_slots_only_no_final_test": _r(
            f23 == ("ALLOWED", "DUPLICATE_REUSE", "REUSE_SLOT", "SCOPE"),
            f"reuse registered once, only for authorised slots; final test refused {f23}",
        ),
        "F24_compatibility_chain_bound": _r(
            f24 == "COMPATIBILITY", f"a missing or different compatibility chain refuses execution {f24}"
        ),
    }


OPS_LIVE = {
    "protocol_freeze_sha256": FIX["protocol"],
    "compatibility_chain_head_sha256": FIX["compat"],
    "plan_sha256": FIX["plan"],
    "matrix_sha256": FIX["matrix"],
    "selection_manifest_sha256": FIX["candidates"],
    "main_checkpoint_manifest_sha256": FIX["order"],
    "main_threshold_manifest_sha256": FIX["parent"],
    "perturbation_manifest_sha256": FIX["parent_revoked"],
    "sp_manifest_sha256": FIX["parent_freeze"],
    "source_fingerprint": FIX["source"],
    "environment_fingerprint": FIX["env"],
    "dataset_manifest_sha256": FIX["dataset"],
    "graph_artifact_root": "artifacts/graphs/synthetic",
    "graph_index_sha256": FIX["index"],
    "scaler_manifest_sha256": FIX["parent_revoked"],
    "proxy_scaler_manifest_sha256": FIX["parent_freeze"],
}


def _ops() -> list[dict[str, Any]]:
    common = {"feature_set": "TX", "fold": "F3", "seed": 42, "config_hash": "c" * 64}
    return [
        {
            **common,
            "op_id": "G",
            "operation": "graph_build",
            "experiment_id": "E2-TOPO",
            "model_id": "e2_topo_graphs",
            "seed": 404,
            "device": "cpu",
            "graph_variant": "p2_max_rewired",
            "destination": "artifacts/campaigns/S/G",
        },
        {
            **common,
            "op_id": "T",
            "operation": "train",
            "experiment_id": "E2-TOPO",
            "model_id": "sage",
            "device": "cuda",
            "graph_variant": "p2_max_rewired",
            "destination": "artifacts/campaigns/S/T",
            "depends_on": ["artifact:e2"],
        },
        {
            **common,
            "op_id": "I",
            "operation": "inference",
            "experiment_id": "E5-ROB",
            "model_id": "sage",
            "device": "cuda",
            "graph_variant": "P1-100-s101",
            "perturbation": ["P1", 0.1, 101],
            "checkpoint_ref": "main:slot",
            "checkpoint_sha256": "f" * 64,
            "destination": "artifacts/campaigns/S/I",
        },
    ]


def operations_fixture(**kw: Any) -> Any:
    """Synthetic operations-campaign fixture only (never written to disk, never used for real data)."""
    from elliptic_gnn.training.operations_authorization import seal_operations

    ops = kw.pop("operations", _ops())
    fields = {
        "campaign_id": "SYNTH-OPS",
        "approved_phase": "FAZ_8",
        "scope": "main_experiment",
        **OPS_LIVE,
        "operations": ops,
        "max_graph_builds": sum(o["operation"] == "graph_build" for o in ops),
        "max_training_runs": sum(o["operation"] == "train" for o in ops),
        "max_inference_evals": sum(o["operation"] == "inference" for o in ops),
        "issued_at": NOW - timedelta(hours=1),
        "expires_at": NOW + timedelta(days=1),
        "approved_by_user": True,
        "approval_statement": "SYNTHETIC TEST FIXTURE - not a user approval",
        "approval_reference": "SYNTHETIC TEST FIXTURE",
        **kw,
    }
    return seal_operations(fields)


def fixture_operations_context(**kw: Any) -> Any:
    from elliptic_gnn.training.operations_authorization import OperationsContext

    live = dict(OPS_LIVE) | kw.pop("live", {})
    return OperationsContext(live=live, **kw)


def _operations_sentinels() -> dict[str, dict[str, Any]]:
    """F25-F28 (amendment v1.0.4): operation binding, dependencies, no retry, scope, E2-TOPO invariants."""
    import numpy as np

    from elliptic_gnn.experiments.e2_topo import E2_STEPS, validate_rewired
    from elliptic_gnn.training.operations_authorization import OperationsGuard

    a = operations_fixture()
    ops = {o.op_id: o for o in a.operations}

    def bind(op_id: str, **kw: Any) -> dict[str, Any]:
        o = ops[op_id]
        b = {
            k: getattr(o, k)
            for k in (
                "operation",
                "experiment_id",
                "model_id",
                "feature_set",
                "fold",
                "seed",
                "device",
                "config_hash",
                "graph_variant",
                "destination",
            )
        }
        return b | {"perturbation": o.perturbation, "checkpoint_sha256": o.checkpoint_sha256} | kw

    def g(**ctx: Any) -> OperationsGuard:
        return OperationsGuard(a, fixture_operations_context(**ctx), clock=lambda: NOW)

    f25 = (
        _code(lambda: g().authorize("I", binding=bind("I"))),
        _code(lambda: g().authorize("I", binding=bind("I", perturbation=["P2", 0.1, 101]))),
        _code(lambda: g().authorize("I", binding=bind("I", checkpoint_sha256="0" * 64))),
        _code(lambda: g().authorize("I", binding=bind("I", graph_variant="clean"))),
    )
    f26 = (
        _code(lambda: g().authorize("T", binding=bind("T"))),
        _code(lambda: g(satisfied_dependencies=frozenset({"artifact:e2"})).authorize("T", binding=bind("T"))),
        _code(lambda: g(attempted_ops=frozenset({"G"})).authorize("G", binding=bind("G"))),
        _code(lambda: g(consumed={"inference": 1}).authorize("I", binding=bind("I"))),
    )
    tampered = a.model_copy(update={"max_inference_evals": 99})
    f27 = (
        _code(lambda: g().authorize_request("final_test")),
        _code(
            lambda: OperationsGuard(tampered, fixture_operations_context(), clock=lambda: NOW).authorize(
                "I", binding=bind("I")
            )
        ),
        _code(
            lambda: g(live={"main_checkpoint_manifest_sha256": "0" * 64}).authorize("I", binding=bind("I"))
        ),
        _code(lambda: g(live={"perturbation_manifest_sha256": "0" * 64}).authorize("I", binding=bind("I"))),
    )
    ei = np.array([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=np.int64)
    good = np.array([[0, 1, 2, 3], [2, 3, 0, 1]], dtype=np.int64)
    bad_degree = np.array([[0, 0, 2, 3], [1, 2, 3, 0]], dtype=np.int64)
    self_loop = np.array([[0, 1, 2, 3], [0, 2, 3, 1]], dtype=np.int64)
    f28 = (
        all(validate_rewired(ei, good, 4).values()),
        not all(validate_rewired(ei, bad_degree, 4).values()),
        not all(validate_rewired(ei, self_loop, 4).values()),
        max(E2_STEPS) < 35,
    )
    return {
        "F25_operation_binding_perturbation_and_checkpoint": _r(
            f25 == ("ALLOWED", "PERTURBATION", "CHECKPOINT", "JOB_BINDING"),
            f"an operation with another perturbation, checkpoint or graph variant is refused {f25}",
        ),
        "F26_operation_dependencies_no_retry_and_limits": _r(
            f26 == ("DEPENDENCY", "ALLOWED", "NOT_RETRIED", "COUNT"),
            f"unmet dependencies, attempted operations and exhausted limits are refused {f26}",
        ),
        "F27_operations_scope_seal_and_manifest_binding": _r(
            f27 == ("SCOPE", "TAMPERED", "MAIN_MANIFEST", "PERTURBATION_MANIFEST"),
            f"final test, edited records and changed checkpoint or perturbation manifests are refused {f27}",
        ),
        "F28_e2_topo_graph_invariants_development_only": _r(
            all(f28),
            f"degree-preserving, loop-free rewiring accepted; violations refused; steps < 35 only {f28}",
        ),
    }


def _final_test_sentinels() -> dict[str, dict[str, Any]]:
    """F29-F32 (amendment v1.0.5): final-test authorisation, lock, test data boundary, historical evidence."""
    import tempfile

    import numpy as np

    from elliptic_gnn.errors import TestAccessDenied
    from elliptic_gnn.graphs.snapshot import build_snapshot
    from elliptic_gnn.infrastructure.test_access import TestAccessGuard, assert_test_access
    from elliptic_gnn.training.final_test_authorization import FinalTestContext, FinalTestGuard, seal_final

    live = {
        "protocol_freeze_sha256": FIX["protocol"],
        "compatibility_chain_head_sha256": FIX["compat"],
        "plan_sha256": FIX["plan"],
        "matrix_sha256": FIX["matrix"],
        "final_test_plan_sha256": FIX["candidates"],
        "final_checkpoint_manifest_sha256": FIX["order"],
        "main_threshold_manifest_sha256": FIX["parent"],
        "controlled_threshold_manifest_sha256": FIX["parent_revoked"],
        "policy_sections_sha256": FIX["parent_freeze"],
        "source_fingerprint": FIX["source"],
        "environment_fingerprint": FIX["env"],
        "dataset_manifest_sha256": FIX["dataset"],
        "test_access_authorization_sha256": FIX["index"],
    }
    op = {
        "op_id": "TEST-CLEAN:x",
        "operation": "test_inference",
        "experiment_id": "TEST-CLEAN",
        "model_id": "rf",
        "feature_set": "TX",
        "fold": "F3",
        "seed": 42,
        "device": "cpu",
        "config_hash": "c" * 64,
        "graph_condition": "clean",
        "slot_id": "x",
        "checkpoint_sha256": "f" * 64,
        "destination": "d/x",
    }
    a = seal_final(
        {
            "authorization_id": "SYNTH-FT",
            "test_campaign_id": "SYNTH-T",
            "approved_phase": "FAZ_9",
            "scope": "final_test",
            **live,
            "test_steps": list(range(35, 50)),
            "operations": [op],
            "max_graph_builds": 0,
            "max_inference_evals": 1,
            "issued_at": NOW - timedelta(hours=1),
            "expires_at": NOW + timedelta(days=1),
            "approved_by_user": True,
            "approval_statement": "SYNTHETIC TEST FIXTURE - not a user approval",
            "approval_reference": "SYNTHETIC TEST FIXTURE",
        }
    )
    b = {
        k: op[k]
        for k in (
            "operation",
            "experiment_id",
            "model_id",
            "feature_set",
            "fold",
            "seed",
            "device",
            "config_hash",
            "graph_condition",
            "slot_id",
            "destination",
            "checkpoint_sha256",
        )
    }
    b |= {"perturbation": None, "graph_artifact_root": "artifacts/finaltest/SYNTH-T/graphs"}

    def g(lock: str = "OPEN", campaign: str | None = "SYNTH-T", **kw: Any) -> FinalTestGuard:
        return FinalTestGuard(
            a,
            FinalTestContext(
                live | kw.pop("live", {}),
                frozenset({"slot:x"}),
                lock_state=lock,
                lock_campaign=campaign,
                **kw,
            ),
            clock=lambda: NOW,
        )

    f29 = (
        _code(lambda: g().authorize("TEST-CLEAN:x", binding=b)),
        _code(lambda: g(lock="LOCKED", campaign=None).authorize("TEST-CLEAN:x", binding=b)),
        _code(lambda: g(campaign="OTHER").authorize("TEST-CLEAN:x", binding=b)),
        _code(
            lambda: g(lock="LOCKED_CAMPAIGN_LIMIT_REACHED", campaign=None).authorize(
                "TEST-CLEAN:x", binding=b
            )
        ),
        _code(lambda: g(attempted_ops=frozenset({"TEST-CLEAN:x"})).authorize("TEST-CLEAN:x", binding=b)),
    )
    f30 = (
        _code(lambda: g().authorize("TEST-CLEAN:x", binding=b | {"feature_set": "LOCAL"})),
        _code(lambda: g().authorize("TEST-CLEAN:x", binding=b | {"checkpoint_sha256": "0" * 64})),
        _code(
            lambda: g(live={"test_access_authorization_sha256": "0" * 64}).authorize(
                "TEST-CLEAN:x", binding=b
            )
        ),
        _code(lambda: g().authorize_request("main_experiment")),
    )
    with tempfile.TemporaryDirectory() as tmp:
        guard = TestAccessGuard(Path(tmp), Path(tmp) / "audit.jsonl", Path(tmp) / "registry.json")
        no_grant = refused = False
        try:
            build_snapshot(35, np.array([1]), np.array(["unknown"]), np.zeros(0), np.zeros(0))
        except TestAccessDenied:
            no_grant = True
        try:
            assert_test_access(None)
        except TestAccessDenied:
            refused = True
        locked = guard.status()["state"] == "LOCKED"
    from elliptic_gnn.experiments.historical_audit import compatible_for_use

    link = {
        "verified": True,
        "from_manifest_sha256": "a",
        "to_manifest_sha256": "b",
        "record_body": {
            "compatible": True,
            "semantic_scope": {"training_objective_optimizer_loop": {"identical": False}},
        },
    }
    use = compatible_for_use([link], {"a": {}}, "a")
    return {
        "F29_final_test_lock_and_campaign_identity": _r(
            f29 == ("ALLOWED", "LOCK_NOT_OPEN", "CAMPAIGN_IDENTITY", "LOCK_CLOSED", "NOT_RETRIED"),
            f"operations run only while the campaign's own lock is OPEN; never retried {f29}",
        ),
        "F30_final_test_binding_and_scope": _r(
            f30 == ("JOB_BINDING", "CHECKPOINT", "TEST_ACCESS_AUTHORIZATION", "SCOPE"),
            f"feature set, checkpoint and signed authorisation bound; no other scope {f30}",
        ),
        "F31_test_data_boundary_fail_closed": _r(
            no_grant and refused and locked,
            "test snapshots and test access are refused without a grant; a fresh lock is LOCKED",
        ),
        "F32_historical_audit_rejects_changed_semantics": _r(
            any("changes" in p for p in use),
            f"a transition that changes training semantics makes historical artifacts unusable {use}",
        ),
    }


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
    res.update(_continuation_sentinels(hpo_jobs))
    res.update(_main_sentinels(plan.jobs))
    res.update(_operations_sentinels())
    res.update(_final_test_sentinels())
    return res


def _continuation_sentinels(hpo_jobs: list[Any]) -> dict[str, dict[str, Any]]:
    """F17-F20 (amendment v1.0.2): continuation, recovery, replacement and the numerical policy."""
    from elliptic_gnn.experiments.numerical_validation import decide, tolerance_for
    from elliptic_gnn.training.continuation_authorization import ContinuationGuard

    new, failed, other = hpo_jobs[:3]
    cfg = "c" * 64
    cont = continuation_fixture([new], recovery_job=failed)

    def g(**ctx: Any) -> ContinuationGuard:
        return ContinuationGuard(cont, fixture_continuation_context(**ctx), clock=lambda: NOW)

    orig = {failed.job_id: (("orig-attempt", "FAILED"),)}
    done = {new.job_id: (("a", "COMPLETED"),)}
    f17 = (
        _code(lambda: g().authorize_train(new, cfg)),
        _code(lambda: g(job_attempts=done).authorize_train(new, cfg)),
        _code(lambda: g(job_attempts=orig).authorize_train(failed, cfg)),
        _code(lambda: g().authorize_train(other, cfg)),
        _code(lambda: g(parent_revoked=False).authorize_train(new, cfg)),
    )
    states = (
        (None, 0),
        ("RECOVERED_VALIDATED", 0),
        ("RECOVERY_SYSTEMIC_FAILURE", 0),
        ("RECOVERY_FAILED", 0),
        ("RECOVERY_FAILED", 1),
    )
    f18 = tuple(
        _code(
            lambda st=st, n=n: g(
                job_attempts=orig, recovery_status=st, replacement_attempts=n
            ).authorize_replacement(failed, cfg)
        )
        for st, n in states
    )
    f19 = (
        _code(lambda: g(job_attempts=orig).authorize_recovery(failed, cfg)),
        _code(
            lambda: g(job_attempts=orig, recovery_status="RECOVERY_FAILED").authorize_recovery(failed, cfg)
        ),
        _code(lambda: g(job_attempts=orig).authorize_recovery(new, cfg)),
    )
    scoped = (
        tolerance_for("ra_dirsage", "cuda")[0] == 1e-5
        and tolerance_for("sage", "cuda")[0] == 1e-5
        and tolerance_for("mlp", "cuda")[0] == 1e-6
        and tolerance_for("ra_dirsage", "cpu")[0] == 1e-6
        and tolerance_for("rf", "cpu")[0] == tolerance_for("xgb", "cpu")[0] == 1e-6
    )
    classes = (
        decide({"parameters_and_buffers_identical": False}, 0.0, 1e-5),
        decide({"parameters_and_buffers_identical": True}, 2e-6, 1e-5),
        decide({"parameters_and_buffers_identical": True}, 2e-5, 1e-5),
    )
    want18 = ("RECOVERY_PENDING", "RECOVERY_SUCCEEDED", "RECOVERY_SYSTEMIC", "ALLOWED", "REPLACEMENT_LIMIT")
    return {
        "F17_continuation_never_attempted_only": _r(
            f17 == ("ALLOWED", "DUPLICATE", "JOB", "JOB", "PARENT_NOT_REVOKED"),
            f"never-attempted allowed; completed / failed / other jobs refused; parent must be revoked {f17}",
        ),
        "F18_single_replacement_after_nonsystemic_recovery_failure": _r(
            f18 == want18, f"replacement only after RECOVERY_FAILED and at most once {f18}"
        ),
        "F19_single_recovery_assessment": _r(
            f19 == ("ALLOWED", "DUPLICATE_RECOVERY", "RECOVERY_SCOPE"),
            f"one recovery of the bound FAILED attempt only {f19}",
        ),
        "F20_numerical_policy_scoped": _r(
            scoped and classes == ("SYSTEMIC", "PASS", "NUMERICAL_TOLERANCE"),
            "1e-5 only for CUDA message-passing models, 1e-6 elsewhere; integrity failure systemic at zero "
            f"difference {classes}",
        ),
    }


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
