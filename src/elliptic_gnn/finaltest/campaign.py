"""Final test campaign (FAZ 9 kind; amendment v1.0.5; FINAL_TEST_EXECUTION_GUIDE.md).

The shared engine runs every operation (``campaign_runner.execute_authorized_job`` and
``launch_job_process``: clean
source, preflight, ledger PLANNED -> RUNNING -> COMPLETED | FAILED, append-only context, one process per
operation,
no retry). Two independent authorities are required:

1. the HMAC-signed test-access authorisation, which opens the single-campaign lock (``TestAccessGuard``, mode
   ``open``) and then gives each operation process a process grant (mode ``continue``) while the campaign is
   OPEN;
2. a sealed ``final-test-campaign-authorization/v1`` record listing the exact operations
(:class:`FinalTestGuard`).

Inference loads the bound checkpoint (hash and strict integrity verified), assembles the evaluation fold on
the
operation's graph condition (``finaltest.data.test_fold``), predicts in evaluation mode (no fit, no
gradient; a fit
under the inference grant is refused by ``assert_fold_allowed``), applies the frozen clean-validation
thresholds and
writes write-once predictions and metrics. Continuation runs never-attempted operations of the same campaign
only;
closure revokes the authorisation and closes the lock permanently.
"""

from __future__ import annotations

import functools
import hashlib
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.errors import IntegrityError, TestAccessDenied
from elliptic_gnn.experiments.campaign_runner import (
    AUTH_DIR,
    LEDGER_FILE,
    execute_authorized_job,
    launch_job_process,
    runtime_paths,
)
from elliptic_gnn.experiments.pilot_runner import EXIT_SYSTEMIC
from elliptic_gnn.finaltest.data import graph_root, read_manifest, test_fold
from elliptic_gnn.finaltest.plan import (
    CHECKPOINT_MANIFEST,
    FINAL_DIR,
    PLAN_MANIFEST,
    FinalSpec,
    final_specs,
    load_final_manifest,
)
from elliptic_gnn.infrastructure.ledger import Ledger, RunIdentity, RunStatus
from elliptic_gnn.training.campaign_authorization import CampaignAuthorizationError
from elliptic_gnn.training.final_test_authorization import (
    FinalTestAuthorization,
    FinalTestContext,
    FinalTestGuard,
    seal_final,
)

__all__ = [
    "audit_final",
    "close_final",
    "close_lock",
    "create_final_authorization",
    "execute_final",
    "final_dry_run",
    "final_hashes",
    "final_status",
    "lock_status",
    "open_lock",
    "operation_run_keys",
    "run_final_op",
    "write_final_manifests",
]

PHASE = "FAZ_9"


# ---------------------------------------------------------------- lock
def test_guard(root: Path) -> Any:
    from elliptic_gnn.config.loader import load_research_config
    from elliptic_gnn.infrastructure.paths import audit_log_path
    from elliptic_gnn.infrastructure.test_access import TestAccessGuard

    cfg = load_research_config(Path(root) / "configs" / "project.yaml")
    return TestAccessGuard(
        Path(root),
        audit_log_path(Path(root), cfg.test_access.audit_log),
        Path(root) / cfg.test_access.campaign_registry,
        campaigns_allowed=cfg.test_access.campaigns_allowed,
    )


def lock_status(root: Path) -> dict[str, Any]:
    return dict(test_guard(root).status())


def _plan(root: Path) -> dict[str, Any]:
    plan = load_final_manifest(root, PLAN_MANIFEST)
    if plan is None:
        raise IntegrityError("final test plan missing (research final-plan-write)")
    return plan


def _request(root: Path, test_auth: Path, key: Path, mode: str) -> Any:
    from elliptic_gnn.infrastructure.test_access import REQUIRED_PHASE, AccessRequest

    plan = _plan(root)
    return AccessRequest(
        REQUIRED_PHASE,
        Path(root) / FINAL_DIR / PLAN_MANIFEST,
        tuple(plan["frozen_config_hashes"]),
        Path(test_auth),
        Path(key),
        mode=cast(Any, mode),
    )


def open_lock(root: Path, test_auth: Path, key: Path) -> dict[str, Any]:
    """Open the single campaign (atomic, audited); refused unless LOCKED and the signature verifies."""
    g = test_guard(root)
    g.request_access(_request(root, test_auth, key, "open"))
    return dict(g.status())


def process_grant(root: Path, test_auth: Path, key: Path) -> Any:
    return test_guard(root).request_access(_request(root, test_auth, key, "continue"))


def close_lock(root: Path, campaign_id: str, reason: str) -> dict[str, Any]:
    return dict(test_guard(root).close_campaign(campaign_id, reason))


# ---------------------------------------------------------------- identities and hashes
def _identity(spec: FinalSpec, h: dict[str, Any]) -> RunIdentity:
    from elliptic_gnn.config.schema import Stage

    return RunIdentity(
        experiment_id=spec.experiment_id,
        stage=Stage.TEST,
        model_id=spec.model_id,
        feature_set=spec.feature_set,
        fold="F3",
        seed=spec.seed,
        config_hash=spec.config_hash,
        dataset_hash=h["dataset_manifest_sha256"],
        split_manifest_hash=h["partition_manifest_sha256"],
        graph_variant=spec.graph_condition.replace("_", "-"),
    )


def operation_run_keys(root: Path) -> dict[str, str]:
    from elliptic_gnn.experiments.campaign_runner import campaign_hashes

    h = campaign_hashes(root, require_freeze=False)
    return {s.op_id: _identity(s, h).run_key() for s in final_specs(root, "provenance")}


def _file_sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def final_hashes(root: Path, test_auth: Path | None, *, require_freeze: bool = True) -> dict[str, Any]:
    from elliptic_gnn.config.freeze import BOUND_FILES, FREEZE_MANIFEST
    from elliptic_gnn.experiments.campaign_runner import campaign_hashes
    from elliptic_gnn.experiments.cross_version import compatibility_chain, previous_freeze_path

    root = Path(root)
    h: dict[str, Any] = dict(campaign_hashes(root, require_freeze=require_freeze))
    plan = load_final_manifest(root, PLAN_MANIFEST)
    man = load_final_manifest(root, CHECKPOINT_MANIFEST)
    h["final_test_plan_sha256"] = plan["manifest_sha256"] if plan else None
    h["final_checkpoint_manifest_sha256"] = man["manifest_sha256"] if man else None
    src = (man or {}).get("source_manifests", {})
    h["main_threshold_manifest_sha256"] = src.get("main_thresholds")
    h["controlled_threshold_manifest_sha256"] = src.get("controlled_thresholds")
    h["policy_sections_sha256"] = _file_sha(root / BOUND_FILES["protocol_policies"])
    h["test_access_authorization_sha256"] = _file_sha(Path(test_auth)) if test_auth else None
    pending = not require_freeze and not (root / FREEZE_MANIFEST).is_file()
    chain = compatibility_chain(root, head=previous_freeze_path() if pending else None)
    h["compatibility_chain_head_sha256"] = chain["head_record_sha256"] if chain["passed"] else None
    return h


LIVE_KEYS = (
    "protocol_freeze_sha256",
    "compatibility_chain_head_sha256",
    "plan_sha256",
    "matrix_sha256",
    "final_test_plan_sha256",
    "final_checkpoint_manifest_sha256",
    "main_threshold_manifest_sha256",
    "controlled_threshold_manifest_sha256",
    "policy_sections_sha256",
    "source_fingerprint",
    "environment_fingerprint",
    "dataset_manifest_sha256",
    "test_access_authorization_sha256",
)


# ---------------------------------------------------------------- authorisation lifecycle
def auth_path(root: Path, authorization_id: str) -> Path:
    return Path(root) / AUTH_DIR / f"{authorization_id}.json"


def load_final_authorization(root: Path, authorization_id: str) -> FinalTestAuthorization | None:
    path = auth_path(root, authorization_id)
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("schema_id") != "final-test-campaign-authorization/v1":
        raise CampaignAuthorizationError(
            "CAMPAIGN_TYPE", f"{authorization_id} is not a final-test authorisation"
        )
    return FinalTestAuthorization.model_validate(raw)


def _specs(root: Path, auth: FinalTestAuthorization) -> list[FinalSpec]:
    return final_specs(root, auth.test_campaign_id, load_final_manifest(root, CHECKPOINT_MANIFEST))


def _require_versions(root: Path) -> None:
    from elliptic_gnn.experiments.main_campaign import _require_versions as req

    req(root)


def satisfied_dependencies(root: Path, campaign_id: str, specs: list[FinalSpec]) -> frozenset[str]:
    out: set[str] = set()
    try:
        g = read_manifest(root, campaign_id, "test_graph_manifest.json")
        if g:
            out.add("test_graph:TEST-GRAPH:clean")
        e2 = read_manifest(root, campaign_id, "e2_test_manifest.json")
        if e2 and e2["status"] == "COMPLETE":
            out.add("test_graph:TEST-GRAPH:e2")
        if read_manifest(root, campaign_id, "test_perturbation_manifest.json"):
            out.add("test_graph:TEST-GRAPH:perturbations")
    except IntegrityError:
        pass
    man = load_final_manifest(root, CHECKPOINT_MANIFEST) or {"slots": []}
    for s in man["slots"]:
        if s["eligible"] and s.get("run_dir"):
            rec_path = Path(root) / s["run_dir"] / "run_record.json"
            if rec_path.is_file():
                rec = json.loads(rec_path.read_text(encoding="utf-8"))
                if (
                    _file_sha(Path(root) / s["run_dir"] / rec["checkpoint"]["artifact_file"])
                    == s["checkpoint_sha256"]
                ):
                    out.add(f"slot:{s['slot_id']}")
    return frozenset(out)


def create_final_authorization(
    root: Path,
    authorization_id: str,
    test_campaign_id: str,
    *,
    op_ids: list[str],
    test_auth: Path,
    approval_statement: str,
    approval_reference: str,
    valid_hours: float = 72.0,
    continuation_of: str | None = None,
    now: datetime | None = None,
) -> Path:
    from elliptic_gnn.infrastructure.provenance import require_clean_for_campaign

    root = Path(root).resolve()
    path = auth_path(root, authorization_id)
    if path.exists():
        raise IntegrityError(f"{path.name} exists; an authorisation is never overwritten")
    _require_versions(root)
    require_clean_for_campaign(root, runtime_paths(authorization_id))
    if not Path(test_auth).is_file():
        raise IntegrityError("signed test-access authorisation file missing")
    h = final_hashes(root, test_auth)
    missing = [k for k in LIVE_KEYS if k != "compatibility_chain_head_sha256" and not h.get(k)]
    if missing:
        raise IntegrityError(f"live bindings unavailable: {missing}")
    specs = final_specs(root, test_campaign_id, load_final_manifest(root, CHECKPOINT_MANIFEST))
    by = {s.op_id: s for s in specs}
    unknown = [o for o in op_ids if o not in by]
    if unknown:
        raise IntegrityError(f"operations not in the final test plan: {unknown[:3]}")
    chosen = [by[o] for o in op_ids]
    bad = [s.op_id for s in chosen if s.operation == "test_inference" and not s.checkpoint_sha256]
    if bad:
        raise IntegrityError(f"operations without an eligible checkpoint: {bad[:3]}")
    if continuation_of is not None:
        pred = load_final_authorization(root, continuation_of)
        if (
            pred is None
            or pred.test_campaign_id != test_campaign_id
            or pred.final_test_plan_sha256 != h["final_test_plan_sha256"]
        ):
            raise IntegrityError("a continuation keeps the predecessor's test campaign and final test plan")
        outside = [o for o in op_ids if pred.operation(o) is None]
        if outside:
            raise IntegrityError(
                f"continuation operations outside the predecessor's allowlist: {outside[:3]}"
            )
    issued = (now or datetime.now(tz=UTC)).replace(microsecond=0)
    groot = graph_root(test_campaign_id)
    ops = [
        {k: v for k, v in s.binding(groot).items() if k != "graph_artifact_root"}
        | {"op_id": s.op_id, "depends_on": list(s.depends_on)}
        for s in chosen
    ]
    auth = seal_final(
        {
            "authorization_id": authorization_id,
            "test_campaign_id": test_campaign_id,
            "approved_phase": PHASE,
            "scope": "final_test",
            "continuation_of": continuation_of,
            **{k: h[k] for k in LIVE_KEYS},
            "test_steps": list(range(35, 50)),
            "operations": ops,
            "max_graph_builds": sum(o["operation"] == "test_graph_build" for o in ops),
            "max_inference_evals": sum(o["operation"] == "test_inference" for o in ops),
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


def close_final(root: Path, authorization_id: str) -> FinalTestAuthorization:
    auth = load_final_authorization(root, authorization_id)
    if auth is None:
        raise IntegrityError(f"no final-test authorisation {authorization_id}")
    if auth.body_hash() != auth.authorization_sha256:
        raise IntegrityError("final-test authorisation was edited without re-sealing")
    closed = seal_final(
        auth.model_dump(mode="python")
        | {"revoked": True, "closed_at": datetime.now(tz=UTC)}
    )
    auth_path(root, authorization_id).write_text(
        json.dumps(closed.model_dump(mode="json"), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return closed


def _context(
    root: Path, auth: FinalTestAuthorization, specs: list[FinalSpec], h: dict[str, Any]
) -> FinalTestContext:
    from elliptic_gnn.experiments.hpo_continuation import _context_event

    keys = {_identity(s, h).run_key(): s for s in specs}
    attempted: set[str] = set()
    completed: set[str] = set()
    consumed = {"test_graph_build": 0, "test_inference": 0}
    issued = auth.issued_hash()
    with Ledger(Path(root) / LEDGER_FILE) as ledger:
        for rec in ledger.attempts():
            if rec.identity.stage.value != "test":
                continue
            spec = keys.get(rec.run_key)
            if spec is None:
                raise IntegrityError(
                    f"test-stage attempt {rec.attempt_id} is not an operation of the final test plan"
                )
            attempted.add(spec.op_id)
            if rec.status == RunStatus.COMPLETED:
                completed.add(spec.op_id)
            if (_context_event(ledger, rec.attempt_id) or {}).get("authorization_sha256") == issued:
                consumed[spec.operation] += 1
    st = lock_status(root)
    pred_ops = None
    if auth.continuation_of is not None:
        try:
            pred = load_final_authorization(root, auth.continuation_of)
        except CampaignAuthorizationError:
            pred = None
        if pred is not None and pred.test_campaign_id == auth.test_campaign_id:
            pred_ops = frozenset(o.op_id for o in pred.operations)
    return FinalTestContext(
        {k: h.get(k) for k in LIVE_KEYS},
        satisfied_dependencies(root, auth.test_campaign_id, specs),
        frozenset(attempted),
        frozenset(completed),
        consumed,
        st["state"],
        st.get("open_campaign"),
        pred_ops,
    )


def guard_for(
    root: Path, authorization_id: str, test_auth: Path
) -> tuple[FinalTestGuard, FinalTestAuthorization, list[FinalSpec], dict[str, Any]]:
    auth = load_final_authorization(root, authorization_id)
    if auth is None:
        raise CampaignAuthorizationError(
            "NO_CAMPAIGN_AUTHORIZATION", f"no final-test authorisation {authorization_id}"
        )
    specs = _specs(root, auth)
    h = final_hashes(root, test_auth)
    return FinalTestGuard(auth, _context(root, auth, specs, h)), auth, specs, h


# ---------------------------------------------------------------- bodies
class _Op(SimpleNamespace):
    """Shape expected by the shared engine (``spec.job``, ``spec.slug``, ``spec.config_hash``, ...)."""


def _engine_spec(spec: FinalSpec) -> Any:
    job = SimpleNamespace(
        job_id=spec.op_id,
        device=spec.device,
        experiment_id=spec.experiment_id,
        fold="F3",
        feature_set=spec.feature_set,
        model_id=spec.model_id,
        seed=spec.seed,
        graph_variant=spec.graph_condition,
        stage="test",
        operation=spec.operation,
    )
    return _Op(
        job=job,
        campaign_id=spec.campaign_id,
        candidate_id=spec.slot_id,
        config_hash=spec.config_hash,
        number=spec.number,
        slug=spec.slug,
        final=spec,
    )


def graph_body(
    root: Path, spec: Any, run_dir: Path, attempt_id: str, env: Any, git: Any, *, test_grant: Any
) -> tuple[dict[str, Any], list[str]]:
    from elliptic_gnn.finaltest.data import build_e2_test_graphs, build_test_graphs, build_test_perturbations

    s: FinalSpec = spec.final
    fn = {
        "TEST-GRAPH:clean": build_test_graphs,
        "TEST-GRAPH:e2": build_e2_test_graphs,
        "TEST-GRAPH:perturbations": build_test_perturbations,
    }[s.op_id]
    t0 = time.perf_counter()
    body = fn(root, s.campaign_id, test_grant)
    summary = {
        k: v
        for k, v in body.items()
        if k in ("schema_id", "status", "manifest_sha256", "pooled_edge_weighted_achieved_ratio")
    }
    if "conditions" in body:
        summary["condition_status"] = {c["condition"]: c["status"] for c in body["conditions"]}
    record = {
        "status": "COMPLETED",
        "operation": "test_graph_build",
        "op_id": s.op_id,
        "attempt_id": attempt_id,
        "manifest": summary,
        "wall_s": time.perf_counter() - t0,
        "counts_as_training_fit": False,
    }
    return record, ["run_record.json"]


def inference_body(
    root: Path, spec: Any, run_dir: Path, attempt_id: str, env: Any, git: Any, *, test_grant: Any
) -> tuple[dict[str, Any], list[str]]:
    """Frozen checkpoint, frozen thresholds, evaluation mode only, on the operation's test graph condition."""
    import torch

    from elliptic_gnn.evaluation.metrics import evaluate
    from elliptic_gnn.evaluation.predictions import PredictionArtifactMeta, save_predictions
    from elliptic_gnn.experiments.pilot_runner import _alignment, _gate_extras
    from elliptic_gnn.graphs.permutation import permutation_hash, sp_permutation
    from elliptic_gnn.infrastructure.resources import ResourceMonitor
    from elliptic_gnn.models.proposed import DirectionalModel
    from elliptic_gnn.training.checkpoints import load_checkpoint

    s: FinalSpec = spec.final
    man = load_final_manifest(root, CHECKPOINT_MANIFEST)
    slot = next((x for x in (man or {}).get("slots", []) if x["slot_id"] == s.slot_id), None)
    if slot is None or not slot["eligible"] or slot["checkpoint_sha256"] != s.checkpoint_sha256:
        raise IntegrityError(f"{s.op_id}: checkpoint slot {s.slot_id} missing, ineligible or different")
    src_dir = Path(root) / slot["run_dir"]
    rec = json.loads((src_dir / "run_record.json").read_text(encoding="utf-8"))
    if _file_sha(src_dir / rec["checkpoint"]["artifact_file"]) != slot["checkpoint_sha256"]:
        raise IntegrityError(f"{s.op_id}: checkpoint file differs from the final checkpoint manifest")
    expected = {
        "model_id": s.model_id,
        "feature_set": s.feature_set,
        "fold": "F3",
        "config_hash": s.config_hash,
        "seed": s.seed,
    }
    model: Any = load_checkpoint(src_dir / rec["checkpoint"]["meta_file"], expected=expected)[0]
    cfg = model.config
    uses_proxies = bool(getattr(cfg, "uses_proxies", False))
    t_all = time.perf_counter()
    fold, ginfo = test_fold(
        root,
        s.campaign_id,
        s.feature_set,
        with_proxies=uses_proxies,
        graph_condition=s.graph_condition,
        perturbation=s.perturbation,
        grant=test_grant,
    )
    fold_s = time.perf_counter() - t_all
    device = "cuda" if s.device == "cuda" else None
    if device:
        torch.cuda.reset_peak_memory_stats()
    with ResourceMonitor(device=device, sample_interval_s=0.02) as mon:
        pred = model.predict(
            fold, "val"
        )  # evaluation split of the frozen model code; values are test steps 35-49
    sp_check = None
    if getattr(cfg, "proxy_mode", None) == "gate_shuffled":
        want = {
            snap.step: permutation_hash(sp_permutation(cfg.seed, snap.step, snap.n_nodes)[0])
            for snap in fold.snapshots
        }
        got = dict(getattr(model, "permutation_hashes", {}))
        if any(got.get(t) != h for t, h in want.items()):
            raise IntegrityError(
                f"{s.op_id}: SP test permutations differ from derive_seed(model_seed, 'sp', t)"
            )
        sp_check = {"steps": len(want), "permutation_sha256": {str(k): v for k, v in want.items()}}
    alignment = _alignment(pred, fold)
    if not all(v for k, v in alignment.items() if k != "rows"):
        raise IntegrityError(f"{s.op_id}: prediction alignment failed {alignment}")
    thr = slot["thresholds"]
    if thr["bound_checkpoint_sha256"] != slot["checkpoint_sha256"]:
        raise IntegrityError(f"{s.op_id}: frozen thresholds are not bound to this checkpoint")
    thresholds = {
        k: (float("inf") if thr[k] is None else float(thr[k])) for k in ("default", "f1_opt", "low_fpr")
    }
    report = evaluate(pred, thresholds)
    pred_sha = save_predictions(
        run_dir / "predictions_test.npz",
        pred,
        PredictionArtifactMeta(
            experiment_id=s.experiment_id,
            run_id=attempt_id,
            model_id=model.model_id,
            model_seed=cfg.seed,
            fold="F3",
            feature_set=s.feature_set,
            split="val",
            score_type=pred.score_type,
            threshold_reference="frozen_clean_validation",
            checkpoint_sha256=slot["checkpoint_sha256"],
            dataset_manifest_sha256=fold.dataset_manifest_sha256,
            graph_artifact_sha256=fold.graph_artifact_root,
            preprocessing_hash=fold.preprocessing_hash,
            perturbation=s.graph_condition,
            synthetic=False,
            n_rows=int(pred.node_ids.size),
        ),
    )
    gates = None
    if isinstance(model, DirectionalModel) and model.config.fusion != "sum":
        diag = model.gate_diagnostics(fold, "val")
        gates = {"validation": diag.validate(), "summary": diag.summary(), "extras": _gate_extras(diag, fold)}
    record = {
        "status": "COMPLETED",
        "operation": "test_inference",
        "op_id": s.op_id,
        "attempt_id": attempt_id,
        "evaluation_period": "locked test steps 35-49",
        "test_campaign_id": s.campaign_id,
        "experiment_id": s.experiment_id,
        "model_id": model.model_id,
        "feature_set": s.feature_set,
        "seed": cfg.seed,
        "device_requested": s.device,
        "graph_condition": s.graph_condition,
        "perturbation": list(s.perturbation) if s.perturbation else None,
        "slot_id": s.slot_id,
        "checkpoint_sha256": slot["checkpoint_sha256"],
        "config_hash": s.config_hash,
        "thresholds": thr,
        "graph": ginfo,
        "prediction_alignment": alignment,
        "sp_permutations": sp_check,
        "metrics": {
            "pooled_ap": report.pooled_ap,
            "macro_snapshot_ap": report.macro_ap,
            "roc_auc": report.pooled_roc_auc,
            "per_snapshot_ap": {str(k): v for k, v in report.per_snapshot_ap.items()},
            "undefined_snapshots": {str(k): v for k, v in report.excluded_snapshots.items()},
            "n_labelled": report.n_labelled,
            "n_unknown_excluded": report.n_unknown_excluded,
            "at_threshold": report.threshold_metrics,
            "note": "frozen clean-validation thresholds; no test threshold optimisation or calibration",
        },
        "predictions": {
            "file": "predictions_test.npz",
            "sha256": pred_sha,
            "bytes": (run_dir / "predictions_test.npz").stat().st_size,
        },
        "gates": gates,
        "resources": {
            "fold_construction_s": fold_s,
            "predict_wall_s": mon.report.wall_time_s,
            "process_os_peak_rss_bytes": mon.report.os_peak_rss_bytes,
            "gpu_peak_allocated_bytes": mon.report.gpu_peak_allocated_bytes,
            "gpu_peak_reserved_bytes": mon.report.gpu_peak_reserved_bytes,
            "end_to_end_job_wall_s": time.perf_counter() - t_all,
        },
        "counts_as_training_fit": False,
        "training_mode": False,
    }
    return record, ["predictions_test.npz", "run_record.json"]


# ---------------------------------------------------------------- execution
def run_final_op(
    root: Path,
    authorization_id: str,
    op_id: str,
    test_auth: Path,
    key: Path,
    body: Callable[..., tuple[dict[str, Any], list[str]]] | None = None,
) -> tuple[int, dict[str, Any]]:
    root = Path(root).resolve()
    try:
        guard, auth, specs, h = guard_for(root, authorization_id, test_auth)
        spec = next((s for s in specs if s.op_id == op_id), None)
        if spec is None:
            return EXIT_SYSTEMIC, {
                "op": op_id,
                "status": "DENIED",
                "code": "JOB",
                "reason": "not a final test operation",
            }
        groot = graph_root(auth.test_campaign_id)
        binding = spec.binding(groot)
        if spec.slot_id and not spec.slot_id.startswith("missing:"):
            binding["checkpoint_sha256"] = (
                spec.checkpoint_sha256
                if f"slot:{spec.slot_id}" in guard.context.satisfied_dependencies
                else None
            )
        _, grant = guard.authorize(op_id, binding=binding)
    except CampaignAuthorizationError as exc:
        return EXIT_SYSTEMIC, {"op": op_id, "status": "DENIED", "code": exc.code, "reason": str(exc)}
    try:
        test_grant = process_grant(root, test_auth, key)
    except TestAccessDenied as exc:
        return EXIT_SYSTEMIC, {
            "op": op_id,
            "status": "DENIED",
            "code": f"TEST_ACCESS:{exc.reason_code}",
            "reason": str(exc),
        }
    if test_grant.campaign_id != auth.test_campaign_id:
        return EXIT_SYSTEMIC, {
            "op": op_id,
            "status": "DENIED",
            "code": "CAMPAIGN_IDENTITY",
            "reason": "lock opened by another campaign",
        }
    chosen = body or (graph_body if spec.operation == "test_graph_build" else inference_body)
    with Ledger(root / LEDGER_FILE) as ledger:
        return execute_authorized_job(
            root,
            ledger,
            cast(Any, _engine_spec(spec)),
            grant,
            h,
            authorization_sha256=auth.issued_hash(),
            paths_campaign=authorization_id,
            job_dir=root / spec.destination(),
            extra_context={
                "campaign_kind": PHASE,
                "operation": spec.operation,
                "op_id": spec.op_id,
                "test_campaign_id": auth.test_campaign_id,
                "graph_condition": spec.graph_condition,
                "slot_id": spec.slot_id,
                "test_grant_campaign": test_grant.campaign_id,
            },
            body=functools.partial(chosen, test_grant=test_grant),
            identity=_identity(spec, h),
        )


def final_dry_run(root: Path, authorization_id: str, test_auth: Path) -> dict[str, Any]:
    from collections import Counter

    guard, auth, specs, _ = guard_for(Path(root).resolve(), authorization_id, test_auth)
    by = {s.op_id: s for s in specs}
    out: dict[str, Counter[str]] = {}
    lock_open = guard.context.lock_state == "OPEN"
    for op in auth.operations:
        s = by[op.op_id]
        b = s.binding(graph_root(auth.test_campaign_id))
        b["checkpoint_sha256"] = (
            s.checkpoint_sha256 if f"slot:{s.slot_id}" in guard.context.satisfied_dependencies else None
        )
        try:
            if lock_open:
                guard.authorize(op.op_id, binding=b)
            else:
                guard.authorize_request("final_test")
            code = "WOULD_EXECUTE" if lock_open else "WOULD_EXECUTE_AFTER_LOCK_OPEN"
        except CampaignAuthorizationError as exc:
            code = exc.code
        out.setdefault(op.operation, Counter())[code] += 1
    return {k: dict(v) for k, v in out.items()} | {"lock": guard.context.lock_state, "executes": "nothing"}


def execute_final(
    root: Path,
    authorization_id: str,
    test_auth: Path,
    key: Path,
    *,
    timeout_s: float = 7200.0,
    stop_after: int | None = None,
    command: list[str] | None = None,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Open (or continue) the single campaign, then run never-attempted operations in authorisation order."""
    from elliptic_gnn.infrastructure.provenance import require_clean_for_campaign

    root = Path(root).resolve()
    _require_versions(root)
    require_clean_for_campaign(root, runtime_paths(authorization_id))
    auth = load_final_authorization(root, authorization_id)
    if auth is None:
        raise CampaignAuthorizationError(
            "NO_CAMPAIGN_AUTHORIZATION", f"no final-test authorisation {authorization_id}"
        )
    guard, _, specs, h = guard_for(root, authorization_id, test_auth)
    guard.authorize_request("final_test")  # sealed, unexpired, bound, lock not closed, campaign identity
    st = lock_status(root)
    if st["state"] == "LOCKED":
        open_lock(root, test_auth, key)
        log(f"final test lock opened for campaign {auth.test_campaign_id}")
    elif st.get("open_campaign") != auth.test_campaign_id:
        raise TestAccessDenied(
            "CAMPAIGN_IDENTITY", f"the lock is {st['state']} for {st.get('open_campaign')}"
        )
    by = {s.op_id: s for s in specs}
    results: list[dict[str, Any]] = []
    executed = 0
    for op in auth.operations:
        spec = by[op.op_id]
        with Ledger(root / LEDGER_FILE) as ledger:
            atts = ledger.attempts(_identity(spec, h).run_key())
        if atts:
            done = any(a.status == RunStatus.COMPLETED for a in atts)
            results.append(
                {
                    "op": spec.number,
                    "op_id": op.op_id,
                    "status": "ALREADY_COMPLETED" if done else "NOT_RETRIED",
                }
            )
            continue
        if stop_after is not None and executed >= stop_after:
            results.append({"status": "INTERRUPTED", "remaining_never_attempted": True})
            break
        args = [
            "final-run",
            "--authorization",
            authorization_id,
            "--op",
            op.op_id,
            "--test-authorization",
            str(test_auth),
            "--key",
            str(key),
        ]
        entry = launch_job_process(
            root,
            authorization_id,
            cast(Any, _engine_spec(spec)),
            h,
            args,
            timeout_s=timeout_s,
            command=command,
            identity=_identity(spec, h),
        )
        entry["operation"] = op.operation
        executed += 1
        results.append(entry)
        if entry["status"] in ("FAILED_SYSTEMIC", "FAILED_TIMEOUT"):
            log(
                f"{entry['status']} at {op.op_id}: campaign stopped (the lock stays OPEN; "
                "continuation needs approval)"
            )
            break
    return results


def final_status(root: Path, authorization_id: str, test_auth: Path | None = None) -> dict[str, Any]:
    root = Path(root).resolve()
    auth = load_final_authorization(root, authorization_id)
    if auth is None:
        raise CampaignAuthorizationError(
            "NO_CAMPAIGN_AUTHORIZATION", f"no final-test authorisation {authorization_id}"
        )
    specs = {s.op_id: s for s in _specs(root, auth)}
    h = final_hashes(root, test_auth, require_freeze=False)
    counts: dict[str, dict[str, int]] = {}
    with Ledger(root / LEDGER_FILE) as ledger:
        for op in auth.operations:
            c = counts.setdefault(
                op.operation,
                {"authorized": 0, "completed": 0, "failed": 0, "aborted": 0, "never_attempted": 0},
            )
            c["authorized"] += 1
            atts = ledger.attempts(_identity(specs[op.op_id], h).run_key())
            if not atts:
                c["never_attempted"] += 1
            for a in atts:
                k = {"COMPLETED": "completed", "FAILED": "failed", "ABORTED": "aborted"}.get(a.status.value)
                if k:
                    c[k] += 1
    return {
        "authorization_id": authorization_id,
        "test_campaign_id": auth.test_campaign_id,
        "counts": counts,
        "revoked": auth.revoked,
        "closed_at": str(auth.closed_at) if auth.closed_at else None,
        "lock": lock_status(root),
    }


# ---------------------------------------------------------------- aggregation, manifests, audit
def _finite(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _finite(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_finite(v) for v in obj]
    return obj


def aggregate_final(root: Path, authorization_id: str) -> dict[str, Any]:
    from elliptic_gnn.experiments.campaign_runner import attempt_dir
    from elliptic_gnn.experiments.cross_version import job_provenance, load_authorities

    root = Path(root).resolve()
    auth = load_final_authorization(root, authorization_id)
    assert auth is not None
    specs = {s.op_id: s for s in _specs(root, auth)}
    h = final_hashes(root, None, require_freeze=False)
    authorities = load_authorities(root)
    rows = []
    with Ledger(root / LEDGER_FILE) as ledger:
        for op in auth.operations:
            s = specs[op.op_id]
            atts = ledger.attempts(_identity(s, h).run_key())
            row: dict[str, Any] = {
                "op_id": op.op_id,
                "operation": op.operation,
                "experiment_id": s.experiment_id,
                "model_id": s.model_id,
                "feature_set": s.feature_set,
                "seed": s.seed,
                "graph_condition": s.graph_condition,
                "slot_id": s.slot_id,
                "historical_attempts": [a.status.value for a in atts],
                "eligible": False,
                "reasons": [],
            }
            done = [a for a in atts if a.status == RunStatus.COMPLETED]
            if not atts:
                row["status"] = "NEVER_ATTEMPTED"
            elif len(done) > 1:
                row["status"], row["reasons"] = "INTEGRITY_FAILED", ["more than one completed attempt"]
            elif not done:
                row["status"] = atts[-1].status.value
            else:
                a = done[0]
                run_dir = attempt_dir(root, authorization_id, cast(Any, _engine_spec(s)), a)
                rec = json.loads((run_dir / "run_record.json").read_text(encoding="utf-8"))
                reasons = []
                if (
                    op.operation == "test_inference"
                    and _file_sha(run_dir / rec["predictions"]["file"]) != rec["predictions"]["sha256"]
                ):
                    reasons.append("prediction artifact hash mismatch")
                ok, why, _ = job_provenance(
                    authorities, rec["header"]["context"], a.start_time or a.planned_at, 1
                )
                reasons += [] if ok else ["provenance: " + "; ".join(why)]
                row |= {
                    "status": "COMPLETED" if not reasons else "INTEGRITY_FAILED",
                    "reasons": reasons,
                    "eligible": not reasons,
                    "run_dir": run_dir.relative_to(root).as_posix(),
                    "record": rec,
                }
            rows.append(row)
    return {"rows": rows, "authorization": auth}


def write_final_manifests(root: Path, authorization_id: str) -> dict[str, Path]:
    from elliptic_gnn.infrastructure.atomic import atomic_write_json

    root = Path(root).resolve()
    agg = aggregate_final(root, authorization_id)
    auth: FinalTestAuthorization = agg["authorization"]
    rows = agg["rows"]
    common = {
        "authorization_id": authorization_id,
        "test_campaign_id": auth.test_campaign_id,
        "label": "LOCKED TEST (steps 35-49); per-seed results; no statistical inference in FAZ 9",
        "authorization_sha256": auth.issued_hash(),
        "freeze_record_sha256": auth.protocol_freeze_sha256,
        "exactly_one_result_per_operation": all(
            r["historical_attempts"].count("COMPLETED") <= 1 for r in rows
        ),
        "status_counts": {
            o: {
                st: sum(1 for r in rows if r["operation"] == o and r["status"] == st)
                for st in {r["status"] for r in rows if r["operation"] == o}
            }
            for o in {r["operation"] for r in rows}
        },
    }
    inf = [r for r in rows if r["operation"] == "test_inference"]
    bodies = {
        "final_prediction_manifest": common
        | {
            "schema_id": "final-prediction-manifest/v1",
            "entries": [
                {
                    k: r.get(k)
                    for k in (
                        "op_id",
                        "experiment_id",
                        "model_id",
                        "feature_set",
                        "seed",
                        "graph_condition",
                        "slot_id",
                        "status",
                        "eligible",
                        "run_dir",
                    )
                }
                | {
                    "predictions_sha256": (r.get("record") or {}).get("predictions", {}).get("sha256"),
                    "checkpoint_sha256": (r.get("record") or {}).get("checkpoint_sha256"),
                    "active_graph_sha256": ((r.get("record") or {}).get("graph") or {}).get(
                        "active_graph_sha256"
                    ),
                }
                for r in inf
            ],
        },
        "final_metric_manifest": common
        | {
            "schema_id": "final-metric-manifest/v1",
            "rows": [
                {
                    k: r.get(k)
                    for k in (
                        "op_id",
                        "operation",
                        "experiment_id",
                        "model_id",
                        "feature_set",
                        "seed",
                        "graph_condition",
                        "slot_id",
                        "status",
                        "eligible",
                        "reasons",
                    )
                }
                | {
                    "metrics": (r.get("record") or {}).get("metrics"),
                    "thresholds": (r.get("record") or {}).get("thresholds"),
                    "graph_status": ((r.get("record") or {}).get("graph") or {}).get("graph_status"),
                    "gates": (r.get("record") or {}).get("gates"),
                    "resources": (r.get("record") or {}).get("resources"),
                    "manifest": (r.get("record") or {}).get("manifest"),
                }
                for r in rows
            ],
        },
    }
    d = root / FINAL_DIR
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, body in bodies.items():
        path = d / f"{name}_{authorization_id}.json"
        if path.exists():
            raise IntegrityError(f"{path.name} exists; a final test manifest is never overwritten")
        body = _finite(json.loads(json.dumps(body, default=str)))
        body["manifest_sha256"] = config_hash(body)
        atomic_write_json(path, body, overwrite=False)
        out[name] = path
    return out


def audit_final(root: Path, authorization_id: str) -> dict[str, Any]:
    from elliptic_gnn.config.freeze import verify_freeze_manifest
    from elliptic_gnn.experiments.cross_version import compatibility_chain
    from elliptic_gnn.experiments.historical_audit import historical_binding

    root = Path(root).resolve()
    auth = load_final_authorization(root, authorization_id)
    assert auth is not None
    h = final_hashes(root, None, require_freeze=False)
    sealed = auth.body_hash() == auth.authorization_sha256
    checks: dict[str, dict[str, Any]] = {}
    if auth.revoked and auth.protocol_freeze_sha256 != h["protocol_freeze_sha256"]:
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
        checks["authorization"] = {"passed": hist["passed"], "detail": hist}
    else:
        checks["authorization"] = {
            "passed": sealed
            and auth.protocol_freeze_sha256 == h["protocol_freeze_sha256"]
            and auth.final_test_plan_sha256 == h["final_test_plan_sha256"],
            "detail": {"revoked": auth.revoked, "closed_at": str(auth.closed_at)},
        }
    agg = aggregate_final(root, authorization_id)
    bad = [r["op_id"] for r in agg["rows"] if r["status"] == "INTEGRITY_FAILED"]
    with Ledger(root / LEDGER_FILE) as ledger:
        open_ = sum(a.status in (RunStatus.PLANNED, RunStatus.RUNNING) for a in ledger.attempts())
    checks["ledger"] = {
        "passed": open_ == 0 and all(len(r["historical_attempts"]) <= 1 for r in agg["rows"]),
        "detail": {"open": open_},
    }
    checks["artifacts_and_provenance"] = {
        "passed": not bad,
        "detail": f"{len(bad)} integrity failures {bad[:3]}",
    }
    v = verify_freeze_manifest(root)
    checks["freeze_record"] = {"passed": v["passed"], "detail": v["mismatches"]}
    c = compatibility_chain(root)
    checks["compatibility_chain"] = {"passed": c["passed"], "detail": {"links": len(c["links"])}}
    st = lock_status(root)
    checks["lock"] = {
        "passed": st["campaigns_executed"] <= 1
        and (st.get("open_campaign") in (None, auth.test_campaign_id)),
        "detail": {"state": st["state"], "campaigns": st["campaign_states"]},
    }
    return {
        "passed": all(x["passed"] for x in checks.values()),
        "checks": checks,
        "status_counts": {
            r["status"]: sum(1 for x in agg["rows"] if x["status"] == r["status"]) for r in agg["rows"]
        },
    }
