"""Phase 6B pilot execution (PILOT_EXPERIMENT_RESULTS.md, RESEARCH_EXECUTION_POLICY.md §6-§7).

Exactly the jobs of the approved pilot plan: 10 training jobs (``PIL`` / ``PIL-REPEAT``) and 2 structural
perturbation evaluations of run 7's checkpoint (``PIL-PERT``). Every job

1. is authorised by :class:`PilotGuard` against the sealed pilot authorisation (plan hash, job ID, device,
   configuration hash, dataset and graph hashes, counts consumed in the research ledger);
2. passes a resource preflight (RAM, disk, VRAM, device, no concurrent execution, fresh output directory);
3. runs in its own process (:func:`execute_pilot` enforces the per-job wall-clock limit), one at a time;
4. loads the development artifacts through the audited adapter **inside** ``active_grant`` only;
5. records PLANNED -> RUNNING -> COMPLETED | FAILED in the research ledger, never retried automatically.

Failure policy: out-of-memory and training failures (non-finite loss/gradients) are job-level failures
(exit 10; later independent jobs may run). Authorisation, integrity, leakage or unexpected execution errors
are systemic (exit 20; the campaign stops). No retry, no batch change, no CPU fallback, no hyper-parameter
change. Artifacts are written once into ``artifacts/pilots/phase6b/<job>/<attempt>/`` (git-ignored) and
marked ``PILOT_ONLY``; aggregate summaries are produced separately.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from elliptic_gnn.config.schema import Stage
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.experiments.pilot import PilotInference, PilotPlan, PilotRun, load_pilot_plan
from elliptic_gnn.experiments.plan import Job, load_plan
from elliptic_gnn.infrastructure.atomic import atomic_write_json
from elliptic_gnn.infrastructure.ledger import Ledger, RunIdentity, RunStatus
from elliptic_gnn.training.pilot_authorization import (
    PilotAuthorization,
    PilotAuthorizationError,
    PilotContext,
    PilotGuard,
    seal,
)

__all__ = [
    "AUTH_FILE",
    "LEDGER_FILE",
    "PILOT_ROOT",
    "PilotJob",
    "close_authorization",
    "create_authorization",
    "current_context",
    "execute_pilot",
    "job_config",
    "ledger_context",
    "load_authorization",
    "pilot_jobs",
    "run_identity",
    "run_job",
    "summarise_pilot",
]

PILOT_ROOT = Path("artifacts") / "pilots" / "phase6b"
LEDGER_FILE = Path("artifacts") / "manifests" / "ledger.sqlite"
AUTH_FILE = Path("configs") / "authorizations" / "pilot_authorization.json"
LOCK_NAME = ".execution.lock"
EXPERIMENT_IDS = {"pilot": "PIL", "pilot_repeat": "PIL-REPEAT", "pilot_perturbation": "PIL-PERT"}
TARGET_FPR = 0.01  # research protocol: low_fpr target (D-08)
#: Preflight minima (pre-specified, Phase 6B): enough headroom for the measured fold sizes (13-96 MB).
PREFLIGHT_MIN = {
    "ram_available_bytes": 2 * 1024**3,
    "disk_free_bytes": 2 * 1024**3,
    "vram_free_bytes": 1024**3,
}
#: Gate saturation indicator (descriptive, pre-specified): a node with >= 2 available channels is saturated if
#: its largest available weight is >= 0.99; "collapse" is flagged if > 90 % of such nodes are saturated or the
#: mean normalised entropy is < 0.1.
GATE_SATURATION = {"max_weight": 0.99, "collapse_fraction": 0.90, "low_entropy": 0.10}

#: Checkpoint round trip (pre-specified before any real run): parameters must be bitwise identical after
#: reloading; reloaded predictions may differ only by CUDA scatter-sum ordering (atomic adds in mean
#: aggregation; float32), bounded by this absolute tolerance on probabilities.
ROUNDTRIP_ATOL = 1e-6

EXIT_COMPLETED = 0
EXIT_JOB_FAILURE = 10
EXIT_SYSTEMIC = 20


# ---------------------------------------------------------------- jobs and configurations
@dataclass(frozen=True)
class PilotJob:
    number: str  # run-01 .. run-10, eval-1, eval-2
    job: Job
    run: PilotRun | None = None
    inference: PilotInference | None = None

    @property
    def experiment_id(self) -> str:
        return EXPERIMENT_IDS[self.job.tag]

    @property
    def slug(self) -> str:
        return f"{self.number}_{self.job.model_id}"


def _graph_variant(perturbation: tuple[str, float, int] | None) -> str:
    if perturbation is None:
        return "clean"
    ptype, level, seed = perturbation
    return f"{ptype}-r{round(level * 100):03d}-s{seed}"


def pilot_jobs(root: Path) -> list[PilotJob]:
    """The 12 pilot jobs in execution order (training runs 1-10, then the evaluations in plan order)."""
    plan = load_plan(root)
    pilot = load_pilot_plan(root)
    if pilot.check_against(plan):
        raise IntegrityError("pilot plan differs from the matrix PIL group")
    pil = [j for j in plan.jobs if j.experiment_id == "PIL"]
    out: list[PilotJob] = []
    by_run: dict[int, Job] = {}
    for r in sorted(pilot.runs, key=lambda r: r.run):
        matches = [j for j in pil if j.model_id == r.model and j.tag == r.tag]
        if len(matches) != 1:
            raise IntegrityError(f"pilot run {r.run}: {len(matches)} matching plan jobs")
        if matches[0].device != r.device:
            raise IntegrityError(f"pilot run {r.run}: device differs from the plan")
        by_run[r.run] = matches[0]
        out.append(PilotJob(f"run-{r.run:02d}", matches[0], run=r))
    for inf in sorted(pilot.inference, key=lambda i: i.eval):
        src = by_run[inf.source_run]
        ptype, level, seed = inf.perturbation
        job = Job(
            job_id=f"PIL-PERT:{inf.model}:TX:F3:s{pilot.seed}:{ptype}-{level}-{seed}:from-run{inf.source_run}",
            experiment_id="PIL",
            operation="inference",
            stage="pilot",
            model_id=inf.model,
            feature_set=pilot.data_scope.feature_set,
            fold=pilot.data_scope.fold,
            seed=pilot.seed,
            config_ref=src.config_ref,
            graph_variant="clean",
            device=src.device,
            tag="pilot_perturbation",
            required_authorization="pilot",
            depends_on=(src.job_id,),
            expected_outputs=(f"PIL-PERT/{ptype}/predictions_val.npz",),
            perturbation=(ptype, float(level), int(seed)),
        )
        if inf.model != src.model_id:
            raise IntegrityError("perturbation evaluation model differs from its source run")
        out.append(PilotJob(f"eval-{inf.eval}", job, inference=inf))
    return out


def job_config(pilot: PilotPlan, pj: PilotJob, jobs: list[PilotJob] | None = None) -> Any:
    """Exact pilot configuration of a job (inference jobs use their source run's configuration)."""
    from elliptic_gnn.models.config import DIRECTIONAL_IDS, FEATURE_DIMS, NeuralTraining, config_for

    run = pj.run
    if run is None:
        assert pj.inference is not None
        run = next(r for r in pilot.runs if r.run == pj.inference.source_run)
    model = run.model
    seed = pilot.seed
    if model == "rf":
        c = dict(run.config or {})
        return config_for("rf", seed=seed, n_jobs=-1, **c)
    if model == "xgb":
        c = dict(run.config or {})
        return config_for("xgb", seed=seed, device=run.device, n_jobs=-1, **c)
    nd = pilot.neural_defaults
    training = NeuralTraining(
        device=run.device,
        lr=float(nd["lr"]),
        weight_decay=float(nd["weight_decay"]),
        max_epochs=int(nd["max_epochs"]),
        patience=int(nd["patience"]),
        min_delta=float(nd["min_delta"]),
        batch_snapshots=int(nd["batch_snapshots"]),
    )
    fs = pilot.data_scope.feature_set
    extra: dict[str, Any] = {"feature_set": fs} if model in DIRECTIONAL_IDS else {}
    return config_for(
        model,
        seed=seed,
        in_dim=FEATURE_DIMS[fs],
        hidden_dim=int(nd["hidden_dim"]),
        dropout=float(nd["dropout"]),
        training=training,
        **extra,
    )


def run_identity(pj: PilotJob, config_hash: str, dataset_hash: str) -> RunIdentity:
    return RunIdentity(
        experiment_id=pj.experiment_id,
        stage=Stage.PILOT,
        model_id=pj.job.model_id,
        feature_set=pj.job.feature_set,
        fold=pj.job.fold,
        seed=pj.job.seed,
        config_hash=config_hash,
        dataset_hash=dataset_hash,
        graph_variant=_graph_variant(pj.job.perturbation),
    )


# ---------------------------------------------------------------- authorisation
def _hashes(root: Path) -> dict[str, str]:
    from elliptic_gnn.graphs.pipeline import GraphPipeline
    from elliptic_gnn.infrastructure.artifacts import sha256_file

    pipe = GraphPipeline(root)
    return {
        "pilot_plan_sha256": load_pilot_plan(root).plan_sha256,
        "dataset_manifest_sha256": str(pipe.upstream["dataset_manifest_sha256"]),
        "graph_artifact_root": f"artifacts/graphs/{pipe.store.root_hash}",
        "graph_index_sha256": sha256_file(pipe.store.index_path),
    }


def load_authorization(root: Path) -> PilotAuthorization | None:
    path = Path(root) / AUTH_FILE
    if not path.is_file():
        return None
    return PilotAuthorization.model_validate_json(path.read_text(encoding="utf-8"))


def create_authorization(
    root: Path,
    approval_statement: str,
    *,
    valid_hours: float = 72.0,
    expected_plan_prefix: str = "55b81e77",
    now: datetime | None = None,
) -> Path:
    """Write the sealed Phase 6B pilot authorisation (never overwrites an existing one)."""
    root = Path(root)
    path = root / AUTH_FILE
    if path.exists():
        raise IntegrityError(f"{AUTH_FILE} already exists; a new authorisation needs a new decision")
    h = _hashes(root)
    if not h["pilot_plan_sha256"].startswith(expected_plan_prefix):
        raise IntegrityError(
            f"pilot plan hash {h['pilot_plan_sha256'][:12]} does not match the approved prefix "
            f"{expected_plan_prefix}"
        )
    pilot = load_pilot_plan(root)
    jobs = pilot_jobs(root)
    issued = (now or datetime.now(tz=UTC)).replace(microsecond=0)
    auth = seal(
        {
            "approved_phase": "FAZ_6B",
            "scope": "pilot",
            "pilot_plan_sha256": h["pilot_plan_sha256"],
            "allowed_folds": [pilot.data_scope.fold],
            "allowed_feature_sets": [pilot.data_scope.feature_set],
            "allowed_models": pilot.allowed_models(),
            "allowed_seeds": [pilot.seed],
            "max_training_runs": pilot.training_budget,
            "max_inference_evals": pilot.inference_budget,
            "dataset_manifest_sha256": h["dataset_manifest_sha256"],
            "graph_artifact_root": h["graph_artifact_root"],
            "graph_index_sha256": h["graph_index_sha256"],
            "issued_at": issued,
            "expires_at": issued + timedelta(hours=valid_hours),
            "revoked": False,
            "approved_by_user": True,
            "approval_statement": approval_statement,
            "allowed_job_ids": [pj.job.job_id for pj in jobs],
            "job_config_hashes": {pj.job.job_id: job_config(pilot, pj).config_hash() for pj in jobs},
            "job_devices": {pj.job.job_id: pj.job.device for pj in jobs},
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, auth.model_dump(mode="json"), overwrite=False)
    return path


def close_authorization(root: Path, reason: str, *, revoke: bool = True) -> PilotAuthorization:
    """Close (and by default revoke) the authorisation; the closed record is re-sealed and kept."""
    root = Path(root)
    auth = load_authorization(root)
    if auth is None:
        raise IntegrityError("no pilot authorisation to close")
    if auth.body_hash() != auth.authorization_sha256:
        raise IntegrityError("pilot authorisation was edited without re-sealing")
    body = auth.model_dump(mode="python") | {
        "revoked": revoke or auth.revoked,
        "closed_at": datetime.now(tz=UTC).replace(microsecond=0),
        "closure_reason": reason,
    }
    closed = seal(body)
    atomic_write_json(root / AUTH_FILE, closed.model_dump(mode="json"), overwrite=True)
    return closed


def ledger_context(root: Path, ledger: Ledger, jobs: list[PilotJob]) -> PilotContext:
    """Consumed pilot budget and completed jobs, counted from the research ledger (every attempt counts)."""
    pilot = load_pilot_plan(root)
    h = _hashes(root)
    keys = {
        run_identity(pj, job_config(pilot, pj).config_hash(), h["dataset_manifest_sha256"]).run_key(): pj
        for pj in jobs
    }
    train = inference = 0
    completed: set[str] = set()
    for rec in ledger.attempts():
        if rec.identity.stage != Stage.PILOT:
            continue
        pj = keys.get(rec.run_key)
        if pj is None:
            raise IntegrityError(f"ledger attempt {rec.attempt_id} is not an approved pilot job")
        if pj.job.operation == "train":
            train += 1
        else:
            inference += 1
        if rec.status == RunStatus.COMPLETED:
            completed.add(pj.job.job_id)
    return PilotContext(
        h["pilot_plan_sha256"],
        h["dataset_manifest_sha256"],
        h["graph_artifact_root"],
        h["graph_index_sha256"],
        train,
        inference,
        frozenset(completed),
    )


def current_context(root: Path, jobs: list[PilotJob]) -> PilotContext:
    """Read-only variant: without a research ledger nothing was consumed (and no ledger file is created)."""
    path = Path(root) / LEDGER_FILE
    if not path.is_file():
        h = _hashes(root)
        return PilotContext(
            h["pilot_plan_sha256"],
            h["dataset_manifest_sha256"],
            h["graph_artifact_root"],
            h["graph_index_sha256"],
            0,
            0,
        )
    with Ledger(path) as ledger:
        return ledger_context(root, ledger, jobs)


# ---------------------------------------------------------------- helpers
def _clean(obj: Any) -> Any:
    """JSON-safe copy: NaN/inf -> None, numpy scalars -> Python, tuples -> lists."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (datetime, Path)):
        return str(obj)
    return obj


def _write(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_json(path, _clean(payload), overwrite=False)


def state_sha256(state: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        t = state[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


class TimedSource:
    """Delegating artifact source that accumulates time per category (data / graph / proxy preparation)."""

    CATEGORY: ClassVar[dict[str, str]] = {
        "topology": "graph_preparation_s",
        "perturbation": "graph_preparation_s",
        "sp_permutation": "graph_preparation_s",
        "features": "data_loading_s",
        "feature_scaler_hash": "data_loading_s",
        "fold_steps": "data_loading_s",
        "proxies": "proxy_preparation_s",
        "proxy_scaler": "proxy_preparation_s",
        "standardized_features64": "proxy_preparation_s",
    }

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.timings = {"data_loading_s": 0.0, "graph_preparation_s": 0.0, "proxy_preparation_s": 0.0}

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        cat = self.CATEGORY.get(name)
        if cat is None or not callable(attr):
            return attr

        def timed(*a: Any, **k: Any) -> Any:
            t0 = time.perf_counter()
            try:
                return attr(*a, **k)
            finally:
                self.timings[cat] += time.perf_counter() - t0

        return timed


def _git(root: Path) -> dict[str, Any]:
    from elliptic_gnn.infrastructure.environment import git_state

    g = git_state(root)
    if g.get("available"):
        out = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=False
        ).stdout
        g["porcelain"] = [line for line in out.splitlines() if line.strip()][:50]
    return g


def preflight(root: Path, pj: PilotJob, run_dir: Path) -> dict[str, Any]:
    import psutil
    import torch

    disk = shutil.disk_usage(root)
    out: dict[str, Any] = {
        "time": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "ram_available_bytes": int(psutil.virtual_memory().available),
        "disk_free_bytes": int(disk.free),
        "expected_device": pj.job.device,
        "output_dir_absent": not run_dir.exists(),
        "minima": PREFLIGHT_MIN,
    }
    problems = []
    if out["ram_available_bytes"] < PREFLIGHT_MIN["ram_available_bytes"]:
        problems.append("available RAM below the minimum")
    if out["disk_free_bytes"] < PREFLIGHT_MIN["disk_free_bytes"]:
        problems.append("free disk below the minimum")
    if not out["output_dir_absent"]:
        problems.append("output directory already exists")
    if pj.job.device == "cuda":
        if not torch.cuda.is_available():
            problems.append("CUDA required but not available (no CPU fallback)")
        else:
            free, total = torch.cuda.mem_get_info()
            out |= {"vram_free_bytes": int(free), "vram_total_bytes": int(total)}
            out["gpu_name"] = torch.cuda.get_device_name(0)
            if free < PREFLIGHT_MIN["vram_free_bytes"]:
                problems.append("free VRAM below the minimum")
    out["problems"] = problems
    out["passed"] = not problems
    return out


class _Lock:
    """Exclusive execution lock (no concurrent pilot job)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self) -> _Lock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise IntegrityError(f"another pilot job is running (lock {self.path})") from exc
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
        return self

    def __exit__(self, *exc: object) -> None:
        self.path.unlink(missing_ok=True)


# ---------------------------------------------------------------- correctness checks
def _correctness(root: Path, source: Any, fold: Any, model: Any) -> dict[str, Any]:
    fm = json.loads((root / "data" / "manifests" / "feature_mapping.json").read_text(encoding="utf-8"))
    approved = next(list(f["included_csv_columns"]) for f in fm["feature_sets"] if f["name"] == "TX")
    sc = source.feature_scaler("F3", "TX")
    train = fold.split("train")
    val = fold.split("val")
    ytr = np.concatenate([s.labels for s in train])
    yva = np.concatenate([s.labels for s in val])
    checks: dict[str, Any] = {
        "feature_dim": fold.in_dim,
        "tx_21_features": fold.in_dim == 21,
        "columns_equal_approved_tx_mapping": list(sc.columns) == approved,
        "no_txid_or_time_step_column": 0 not in sc.columns and 1 not in sc.columns,
        "feature_set": fold.feature_set,
        "train_steps": [s.step for s in train],
        "val_steps": [s.step for s in val],
        "train_steps_1_28": [s.step for s in train] == list(range(1, 29)),
        "val_steps_29_34": [s.step for s in val] == list(range(29, 35)),
        "max_step_below_35": max(s.step for s in fold.snapshots) < 35,
        "feature_scaler_train_steps": list(sc.train_steps),
        "feature_scaler_fitted_on_training_snapshots_only": tuple(sc.train_steps) == (1, 28),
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
        "graph_input": getattr(model, "graph", "none") if hasattr(model, "net") else "none (tabular)",
        "edges_total": int(sum(s.edge_index.shape[1] for s in fold.snapshots)),
    }
    if fold.proxy_scaler is not None:
        checks["proxy_scaler_train_steps"] = list(fold.proxy_scaler.train_steps)
        checks["proxy_scaler_fitted_on_training_snapshots_only"] = tuple(fold.proxy_scaler.train_steps) == (
            1,
            28,
        )
        checks["proxy_scaler_hash"] = fold.proxy_scaler_hash
    return checks


def _alignment(pred: Any, fold: Any) -> dict[str, Any]:
    val = fold.split("val")
    ids = np.concatenate([s.tx_ids for s in val])
    steps = np.concatenate([np.full(s.n_nodes, s.step) for s in val])
    labels = np.concatenate([s.labels for s in val])
    return {
        "rows": int(pred.node_ids.size),
        "node_ids_equal": bool(np.array_equal(pred.node_ids, ids)),
        "steps_equal": bool(np.array_equal(pred.steps, steps)),
        "labels_equal": bool(np.array_equal(pred.labels, labels)),
    }


def _gate_extras(diag: Any, fold: Any, split: str = "val") -> dict[str, Any]:
    """Availability-mask check against the active edges, saturation and channel dominance (descriptive)."""
    from elliptic_gnn.models.gnn.diagnostics import gate_entropy

    masks = []
    for s in fold.split(split):
        n = s.n_nodes
        ei = s.edge_index
        indeg = np.bincount(ei[1], minlength=n) if ei.size else np.zeros(n, np.int64)
        outdeg = np.bincount(ei[0], minlength=n) if ei.size else np.zeros(n, np.int64)
        masks.append(np.stack([np.ones(n, bool), indeg > 0, outdeg > 0], 1))
    expected = np.concatenate(masks)
    k = diag.mask.sum(axis=1)
    multi = k >= 2
    layers = []
    for a in diag.alphas:
        ent = gate_entropy(a, diag.mask)
        norm = ent[multi] / np.log(k[multi]) if multi.any() else np.zeros(0)
        amax = np.where(diag.mask, a, -1.0).max(axis=1)
        sat = float((amax[multi] >= GATE_SATURATION["max_weight"]).mean()) if multi.any() else None
        full = k == 3
        dom = (
            {c: float((a[full].argmax(axis=1) == i).mean()) for i, c in enumerate(("self", "in", "out"))}
            if full.any()
            else None
        )
        mean_norm = float(norm.mean()) if norm.size else None
        layers.append(
            {
                "saturated_fraction_k_ge_2": sat,
                "normalised_entropy_mean_k_ge_2": mean_norm,
                "normalised_entropy_median_k_ge_2": float(np.median(norm)) if norm.size else None,
                "argmax_channel_share_k_eq_3": dom,
                "collapse_indicator": bool(
                    (sat is not None and sat > GATE_SATURATION["collapse_fraction"])
                    or (mean_norm is not None and mean_norm < GATE_SATURATION["low_entropy"])
                ),
            }
        )
    return {
        "mask_equals_active_graph_availability": bool(np.array_equal(diag.mask, expected)),
        "masked_channel_violations": int(np.sum(diag.alphas[:, ~diag.mask] != 0.0)),
        "saturation_rule": GATE_SATURATION,
        "layers": layers,
    }


# ---------------------------------------------------------------- job bodies
def _expected(root: Path, source: Any, with_proxies: bool) -> Any:
    from elliptic_gnn.models.adapter import ExpectedIdentity

    dm = json.loads((root / "data" / "manifests" / "dataset_manifest.json").read_text(encoding="utf-8"))
    return ExpectedIdentity(
        dm["manifest_sha256"],
        source.feature_scaler_hash("F3", "TX"),
        source._proxy_scalers[("F3", "TX")]["proxy_scaler_hash"] if with_proxies else None,
    )


def _train_body(
    root: Path,
    pj: PilotJob,
    cfg: Any,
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
    from elliptic_gnn.models.baselines import NeuralBaseline, XGBBaseline, make_baseline
    from elliptic_gnn.models.pipeline_source import PipelineArtifactSource
    from elliptic_gnn.models.proposed import DirectionalModel
    from elliptic_gnn.training.checkpoints import load_checkpoint, save_checkpoint
    from elliptic_gnn.training.runner import benchmark_inference

    uses_proxies = bool(getattr(cfg, "uses_proxies", False))
    is_sp = getattr(cfg, "proxy_mode", None) == "gate_shuffled"
    t_all = time.perf_counter()
    inner = PipelineArtifactSource(root, purpose=f"phase6b pilot {pj.job.job_id} (PILOT_ONLY)")
    t_src = time.perf_counter() - t_all
    source = TimedSource(inner)
    try:
        t0 = time.perf_counter()
        fold = build_fold(
            source,
            AdapterRequest(
                "F3",
                "TX",
                with_proxies=uses_proxies,
                purpose="pilot",
                sp_model_seed=pj.job.seed if is_sp else None,
            ),
            _expected(root, inner, uses_proxies),
        )
        fold_s = time.perf_counter() - t0
        sp_manifest = (
            {s.step: inner._sp[(pj.job.seed, s.step)]["permutation_sha256"] for s in fold.snapshots}
            if is_sp
            else None
        )
        model: Any = make_baseline(cfg)
        correctness = _correctness(root, inner, fold, model)
    finally:
        inner.close()
    timings = dict(source.timings)
    timings["data_loading_s"] += t_src
    timings["adapter_checks_s"] = max(0.0, fold_s - sum(source.timings.values()))
    timings["fold_construction_total_s"] = fold_s + t_src
    neural = isinstance(model, NeuralBaseline)
    init_hash = state_sha256(model.net.state_dict()) if neural else None
    mon_device = "cuda" if (neural and cfg.training.device == "cuda") else None
    with ResourceMonitor(device=mon_device, sample_interval_s=0.05) as mon:
        info = model.fit(fold)
    fit_rep = mon.report
    with ResourceMonitor(device=mon_device, sample_interval_s=0.02) as pmon:
        val = model.predict(fold, "val")
    meta_path = save_checkpoint(
        model,
        run_dir,
        "model",
        feature_set=fold.feature_set,
        fold=fold.fold,
        synthetic=False,
        preprocessing_hash=fold.preprocessing_hash,
        git_commit=git.get("commit"),
        environment_fingerprint=env["fingerprint"],
    )
    ck = json.loads(meta_path.read_text(encoding="utf-8"))
    thr = select_thresholds(val, target_fpr=TARGET_FPR, checkpoint_sha256=ck["artifact_sha256"])
    report = evaluate(val, thr.as_dict())
    pred_meta = PredictionArtifactMeta(
        experiment_id=pj.experiment_id,
        run_id=attempt_id,
        model_id=model.model_id,
        model_seed=cfg.seed,
        fold="F3",
        feature_set="TX",
        split="val",
        score_type=val.score_type,
        threshold_reference="f1_opt",
        checkpoint_sha256=ck["artifact_sha256"],
        dataset_manifest_sha256=fold.dataset_manifest_sha256,
        graph_artifact_sha256=fold.graph_artifact_root,
        preprocessing_hash=fold.preprocessing_hash,
        perturbation="clean",
        synthetic=False,
        n_rows=int(val.node_ids.size),
    )
    pred_sha = save_predictions(run_dir / "predictions_val.npz", val, pred_meta)
    # checkpoint round trip
    t0 = time.perf_counter()
    reloaded: Any
    reloaded, _ = load_checkpoint(
        meta_path,
        expected={
            "model_id": model.model_id,
            "feature_set": "TX",
            "fold": "F3",
            "config_hash": cfg.config_hash(),
            "seed": cfg.seed,
        },
    )
    load_s = time.perf_counter() - t0
    val2 = reloaded.predict(fold, "val")
    roundtrip: dict[str, Any] = {
        "model_load_s": load_s,
        "max_abs_score_diff": float(np.max(np.abs(val2.scores - val.scores))),
        "tolerance": ROUNDTRIP_ATOL,
        "parameters_bitwise_equal": (
            state_sha256(reloaded.net.state_dict()) == state_sha256(model.net.state_dict())
            if neural and isinstance(reloaded, NeuralBaseline)
            else None
        ),
        "alignment_equal": bool(
            np.array_equal(val2.node_ids, val.node_ids) and np.array_equal(val2.steps, val.steps)
        ),
    }
    extra: dict[str, Any] = {}
    if isinstance(model, XGBBaseline):
        assert model.model is not None
        assert isinstance(reloaded, XGBBaseline)
        assert reloaded.model is not None
        best = int(model.model.best_iteration)
        x = np.vstack([s.x for s in fold.split("val")])
        explicit = model.model.predict_proba(x, iteration_range=(0, best + 1))[:, 1]
        allrounds = model.model.predict_proba(x, iteration_range=(0, 0))[:, 1]
        extra["xgb"] = {
            "best_iteration": best,
            "best_exact_validation_ap": info.get("best_validation_score"),
            "boosting_rounds_run": info.get("boosting_rounds_run"),
            "stopped_early": info.get("boosting_rounds_run", 0) < cfg.n_estimators,
            "early_stopping_reason": (
                f"no improvement of exact sklearn AP for {cfg.early_stopping_rounds} rounds"
                if info.get("boosting_rounds_run", 0) < cfg.n_estimators
                else "maximum rounds reached"
            ),
            "prediction_uses_trees_0_to_best": bool(np.allclose(explicit, val.scores, atol=0, rtol=0)),
            "all_rounds_prediction_differs": bool(not np.array_equal(allrounds, val.scores)),
            "reloaded_best_iteration": int(reloaded.model.best_iteration),
            "exact_ap_equals_pooled_ap": abs(
                float(info.get("best_validation_score", np.nan)) - report.pooled_ap
            )
            < 1e-12,
            "device_actual": info.get("device_actual"),
        }
    if model.model_id == "rf":
        assert model.model is not None
        assert hasattr(model.model, "estimators_")
        extra["rf"] = {
            "fitted_trees": len(model.model.estimators_),
            "n_features_in": int(model.model.n_features_in_),
        }
    bench = benchmark_inference(model, fold)
    gates: dict[str, Any] | None = None
    if isinstance(model, DirectionalModel) and model.config.fusion != "sum":
        diag = model.gate_diagnostics(fold, "val")
        gates = {"validation": diag.validate(), "summary": diag.summary(), "extras": _gate_extras(diag, fold)}
        np.savez(
            run_dir / "gates_val.npz",
            alphas=diag.alphas,
            mask=diag.mask,
            node_ids=diag.node_ids,
            steps=diag.steps,
        )
        if is_sp:
            gates["sp_permutation_hashes_equal_manifest"] = bool(
                sp_manifest is not None
                and all(model.permutation_hashes.get(t) == h for t, h in sp_manifest.items())
            )
    training: dict[str, Any] = {k: v for k, v in info.items() if k != "history"}
    if neural:
        hist = info["history"]
        tc = cfg.training
        training |= {
            "initial_train_loss": hist[0]["train_loss"],
            "final_train_loss": hist[-1]["train_loss"],
            "train_loss_trajectory": [h["train_loss"] for h in hist],
            "val_ap_trajectory": [h["val_ap"] for h in hist],
            "stopping_epoch": info["epochs_run"],
            "early_stopping_reason": (
                f"no validation-AP improvement for {tc.patience} epochs"
                if info["stopped_early"]
                else f"maximum epochs ({tc.max_epochs}) reached"
            ),
            "finite_loss_and_gradients": True,  # the engine raises TrainingFailureError otherwise
            "optimizer": {
                "name": "torch.optim.Adam",
                "lr": tc.lr,
                "weight_decay_coupled_l2": tc.weight_decay,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
            },
            "loss": "BCEWithLogits(pos_weight = n_neg/n_pos of labelled training nodes), node-level mean",
            "class_weight_pos_weight": info["pos_weight"],
            "initial_parameter_sha256": init_hash,
            "best_parameter_sha256": state_sha256(model.net.state_dict()),
            "seconds_per_epoch": fit_rep.wall_time_s / max(1, info["epochs_run"]),
        }
        ytr = np.concatenate([s.labels for s in fold.split("train")])
        npos, nneg = int((ytr == 1).sum()), int((ytr == 0).sum())
        correctness["pos_weight_from_training_labels_only"] = abs(info["pos_weight"] - nneg / npos) < 1e-12
        correctness["supervised_population_equals_labelled_training_nodes"] = (
            info["n_train_labeled"] == npos + nneg
        )
        correctness["unknown_nodes_in_message_passing_graph"] = int((ytr < 0).sum())
    elif model.model_id == "xgb":
        training["seconds_per_round"] = fit_rep.wall_time_s / max(1, int(info["boosting_rounds_run"]))
    correctness["prediction_alignment"] = _alignment(val, fold)
    imbalance = {
        "rf": "class_weight=None (pilot setting; not the final imbalance comparison policy)",
        "xgb": "scale_pos_weight=1 (policy 'none'; pilot setting; not the final imbalance comparison policy)",
    }.get(model.model_id, "BCEWithLogits pos_weight = n_neg/n_pos from training labels only")
    record = {
        "status": "COMPLETED",
        "pilot_only": True,
        "job_number": pj.number,
        "job_id": pj.job.job_id,
        "experiment_id": pj.experiment_id,
        "attempt_id": attempt_id,
        "model_id": model.model_id,
        "device": pj.job.device,
        "config": cfg.model_dump(mode="json"),
        "config_hash": cfg.config_hash(),
        "dataset_manifest_sha256": fold.dataset_manifest_sha256,
        "graph_artifact_root": fold.graph_artifact_root,
        "feature_scaler_hash": fold.preprocessing_hash,
        "proxy_scaler_hash": fold.proxy_scaler_hash,
        "training_population_sha256": fold.population_hash("train"),
        "validation_population_sha256": fold.population_hash("val"),
        "correctness": correctness,
        "imbalance_policy": imbalance,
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
            "note": "f1_opt and low_fpr are selected and evaluated on the same validation predictions "
            "(descriptive, optimistic)",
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
        "resources": {
            **timings,
            "training_wall_s": fit_rep.wall_time_s,
            "training_cpu_s": fit_rep.cpu_process_time_s,
            "training_peak_sampled_rss_bytes": fit_rep.peak_sampled_rss_bytes,
            "process_os_peak_rss_bytes": fit_rep.os_peak_rss_bytes,
            "gpu_peak_allocated_bytes": fit_rep.gpu_peak_allocated_bytes,
            "gpu_peak_reserved_bytes": fit_rep.gpu_peak_reserved_bytes,
            "gpu_measurement_scope": (
                "torch caching allocator during fit (synchronised; peaks reset); excludes CUDA context"
                if mon_device
                else None
            ),
            "validation_predict_wall_s": pmon.report.wall_time_s,
            "validation_predict_gpu_peak_allocated_bytes": pmon.report.gpu_peak_allocated_bytes,
            "inference_benchmark": bench,
            "checkpoint_bytes": ck["size_bytes"],
            "prediction_artifact_bytes": (run_dir / "predictions_val.npz").stat().st_size,
            "end_to_end_job_wall_s": time.perf_counter() - t_all,
        },
        "cuda_peak_total_process_bytes": int(torch.cuda.max_memory_reserved()) if mon_device else None,
    }
    refs = [ck["artifact_file"], meta_path.name, "predictions_val.npz", "run_record.json"]
    if gates is not None:
        refs.append("gates_val.npz")
    return record, refs


def _source_run_artifacts(
    root: Path, jobs: list[PilotJob], pj: PilotJob, ledger: Ledger
) -> tuple[Path, dict[str, Any]]:
    pilot = load_pilot_plan(root)
    src = next(p for p in jobs if p.job.job_id == pj.job.depends_on[0])
    h = _hashes(root)
    ident = run_identity(src, job_config(pilot, src).config_hash(), h["dataset_manifest_sha256"])
    rec = ledger.find_completed(ident)
    if rec is None:
        raise IntegrityError(f"source run {src.number} has no COMPLETED attempt")
    run_dir = root / PILOT_ROOT / src.slug / rec.attempt_id
    record = json.loads((run_dir / "run_record.json").read_text(encoding="utf-8"))
    return run_dir, record


def _perturbation_body(
    root: Path, pj: PilotJob, cfg: Any, run_dir: Path, attempt_id: str, jobs: list[PilotJob], ledger: Ledger
) -> tuple[dict[str, Any], list[str]]:
    from elliptic_gnn.evaluation.metrics import evaluate
    from elliptic_gnn.evaluation.predictions import PredictionArtifactMeta, load_predictions, save_predictions
    from elliptic_gnn.infrastructure.resources import ResourceMonitor
    from elliptic_gnn.models.adapter import AdapterRequest, build_fold
    from elliptic_gnn.models.data import edge_index_sha256
    from elliptic_gnn.models.pipeline_source import PipelineArtifactSource
    from elliptic_gnn.models.proposed import DirectionalModel
    from elliptic_gnn.training.checkpoints import load_checkpoint
    from elliptic_gnn.training.runner import benchmark_inference

    assert pj.job.perturbation is not None
    ptype, level, seed = pj.job.perturbation
    pert_key: Any = (ptype, level, seed)
    src_dir, src_rec = _source_run_artifacts(root, jobs, pj, ledger)
    h_before = _hashes(root)
    model, meta = load_checkpoint(
        src_dir / src_rec["checkpoint"]["meta_file"],
        expected={
            "model_id": pj.job.model_id,
            "feature_set": "TX",
            "fold": "F3",
            "config_hash": cfg.config_hash(),
            "seed": cfg.seed,
        },
    )
    if meta.artifact_sha256 != src_rec["checkpoint"]["sha256"]:
        raise IntegrityError("source checkpoint differs from its run record")
    if not isinstance(model, DirectionalModel):
        raise IntegrityError("perturbation pilot expects the RA-DirSAGE checkpoint")
    t_all = time.perf_counter()
    inner = PipelineArtifactSource(root, purpose=f"phase6b pilot {pj.job.job_id} (PILOT_ONLY)")
    source = TimedSource(inner)
    try:
        t0 = time.perf_counter()
        fold = build_fold(
            source,
            AdapterRequest("F3", "TX", with_proxies=True, perturbation=pert_key, purpose="pilot"),
            _expected(root, inner, True),
        )
        fold_s = time.perf_counter() - t0
        pert_records = {
            r["step"]: r
            for r in inner.pipe._read("perturbation_manifest.json")["records"]
            if r["ptype"] == ptype and r["level"] == level and r["seed"] == seed
        }
        condition = next(
            c
            for c in inner.pipe._read("perturbation_manifest.json")["conditions"]
            if c["ptype"] == ptype and c["level"] == level and c["seed"] == seed
        )
        clean_topo = {s.step: inner.pipe.load_topology(s.step) for s in fold.split("val")}
        stored_proxy_scaler = inner._proxy_scalers[("F3", "TX")]["proxy_scaler_hash"]
    finally:
        inner.close()
    graph_checks: dict[str, Any] = {"per_step": {}}
    ok_ids = ok_labels = ok_proxy_src = deg_equal = changed = True
    for s in fold.split("val"):
        topo = clean_topo[s.step]
        n = s.n_nodes
        ok_ids &= bool(np.array_equal(s.tx_ids, topo.tx_ids))
        ok_labels &= bool(np.array_equal(s.labels, topo.labels.astype(np.int8)))
        ok_proxy_src &= s.proxy_source_sha256 == edge_index_sha256(s.edge_index)
        ei, cei = s.edge_index, topo.edge_index
        din = np.array_equal(np.bincount(ei[1], minlength=n), np.bincount(cei[1], minlength=n))
        dout = np.array_equal(np.bincount(ei[0], minlength=n), np.bincount(cei[0], minlength=n))
        deg_equal &= bool(din and dout)
        changed &= not np.array_equal(ei, cei)
        rec = pert_records[s.step]
        graph_checks["per_step"][s.step] = {
            "edges_clean": int(cei.shape[1]),
            "edges_perturbed": int(ei.shape[1]),
            "realised_ratio": rec["realised_ratio"],
            "target_reached": rec["target_reached"],
            "edge_hash_equals_manifest": edge_index_sha256(ei) == rec["edge_hash"],
            "in_out_degree_identical": bool(din and dout),
        }
    graph_checks |= {
        "node_ids_unchanged": ok_ids,
        "labels_unchanged": ok_labels,
        "proxies_recomputed_on_active_graph": ok_proxy_src,
        "proxy_scaler_reused_training_fit": fold.proxy_scaler_hash
        == stored_proxy_scaler
        == src_rec["proxy_scaler_hash"],
        "edges_changed_every_step": changed,
        "in_out_degrees_preserved_all_steps": deg_equal,
        "condition_status": condition["status"],
        "pooled_realised_ratio": condition["pooled_realised_ratio"],
        "min_max_realised_ratio": [condition["min_realised_ratio"], condition["max_realised_ratio"]],
        "proxy_path": "float64 transform64 features -> raw proxies on the perturbed graph -> "
        "training proxy scaler -> float32 once (D-74)",
    }
    with ResourceMonitor(device="cuda", sample_interval_s=0.02) as mon:
        pred = model.predict(fold, "val")
    bench = benchmark_inference(model, fold)
    thresholds = {k: src_rec["metrics"]["thresholds"][k] for k in ("default", "f1_opt", "low_fpr")}
    thresholds = {k: (float("inf") if v is None else float(v)) for k, v in thresholds.items()}
    pert = evaluate(pred, thresholds)
    clean_pred, _ = load_predictions(
        src_dir / "predictions_val.npz", expected_sha256=src_rec["predictions"]["sha256"]
    )
    clean = evaluate(clean_pred, thresholds)
    alignment = {
        "node_ids_equal_clean": bool(np.array_equal(pred.node_ids, clean_pred.node_ids)),
        "steps_equal_clean": bool(np.array_equal(pred.steps, clean_pred.steps)),
        "labels_equal_clean": bool(np.array_equal(pred.labels, clean_pred.labels)),
    }
    diag = model.gate_diagnostics(fold, "val")
    clean_g = np.load(src_dir / "gates_val.npz")
    cmask, calpha = clean_g["mask"], clean_g["alphas"]
    gate_change = []
    for layer in range(diag.alphas.shape[0]):
        a, c = diag.alphas[layer], calpha[layer]
        gate_change.append(
            {
                "layer": layer + 1,
                "mean_weight_clean": {
                    ch: float(c[:, i].mean()) for i, ch in enumerate(("self", "in", "out"))
                },
                "mean_weight_perturbed": {
                    ch: float(a[:, i].mean()) for i, ch in enumerate(("self", "in", "out"))
                },
                "mean_abs_change_per_node": float(np.abs(a - c).sum(axis=1).mean() / 2),
                "max_abs_change": float(np.abs(a - c).max()),
            }
        )
    gates = {
        "validation": diag.validate(),
        "summary": diag.summary(),
        "extras": _gate_extras(diag, fold),
        "availability_patterns_changed_nodes": int(np.any(diag.mask != cmask, axis=1).sum()),
        "change_vs_clean": gate_change,
    }
    pred_sha = save_predictions(
        run_dir / "predictions_val.npz",
        pred,
        PredictionArtifactMeta(
            experiment_id=pj.experiment_id,
            run_id=attempt_id,
            model_id=pj.job.model_id,
            model_seed=cfg.seed,
            fold="F3",
            feature_set="TX",
            split="val",
            score_type=pred.score_type,
            threshold_reference="clean f1_opt",
            checkpoint_sha256=meta.artifact_sha256,
            dataset_manifest_sha256=fold.dataset_manifest_sha256,
            graph_artifact_sha256=fold.graph_artifact_root,
            preprocessing_hash=fold.preprocessing_hash,
            perturbation=f"{ptype}/rho={level}/seed={seed}",
            synthetic=False,
            n_rows=int(pred.node_ids.size),
        ),
    )
    h_after = _hashes(root)
    graph_checks["original_graph_artifacts_unchanged"] = h_before == h_after
    graph_checks["graph_index_sha256"] = h_after["graph_index_sha256"]

    def deg(a: float, b: float) -> dict[str, Any]:
        d = a - b
        return {
            "clean": a,
            "perturbed": b,
            "absolute_degradation": d,
            "relative_degradation": d / a if a else None,
        }

    record = {
        "status": "COMPLETED",
        "pilot_only": True,
        "job_number": pj.number,
        "job_id": pj.job.job_id,
        "experiment_id": pj.experiment_id,
        "attempt_id": attempt_id,
        "model_id": pj.job.model_id,
        "source_run": pj.job.depends_on[0],
        "source_attempt": src_rec["attempt_id"],
        "source_checkpoint_sha256": meta.artifact_sha256,
        "perturbation": {"type": ptype, "nominal_level": level, "base_seed": seed},
        "retraining": False,
        "thresholds_from_clean_validation": thresholds,
        "graph_checks": graph_checks,
        "alignment": alignment,
        "metrics": {
            "pooled_ap": deg(clean.pooled_ap, pert.pooled_ap),
            "macro_snapshot_ap": deg(clean.macro_ap, pert.macro_ap),
            "roc_auc": deg(clean.pooled_roc_auc, pert.pooled_roc_auc),
            "per_snapshot_ap_perturbed": pert.per_snapshot_ap,
            "per_snapshot_ap_clean": clean.per_snapshot_ap,
            "at_clean_thresholds_perturbed": pert.threshold_metrics,
            "at_clean_thresholds_clean": clean.threshold_metrics,
            "clean_reference": "run 7 stored validation predictions (no additional clean forward pass)",
            "note": "one nonzero corruption level: no corruption-curve RDA; not a robustness comparison",
        },
        "gates": gates,
        "predictions": {"file": "predictions_val.npz", "sha256": pred_sha},
        "resources": {
            **source.timings,
            "fold_construction_s": fold_s,
            "inference_wall_s": mon.report.wall_time_s,
            "inference_cpu_s": mon.report.cpu_process_time_s,
            "inference_gpu_peak_allocated_bytes": mon.report.gpu_peak_allocated_bytes,
            "inference_gpu_peak_reserved_bytes": mon.report.gpu_peak_reserved_bytes,
            "process_os_peak_rss_bytes": mon.report.os_peak_rss_bytes,
            "inference_benchmark": bench,
            "end_to_end_job_wall_s": time.perf_counter() - t_all,
        },
    }
    return record, ["predictions_val.npz", "run_record.json"]


# ---------------------------------------------------------------- one job (child process)
def _classify(exc: BaseException) -> tuple[str, int]:
    import torch

    from elliptic_gnn.errors import TestAccessDenied
    from elliptic_gnn.training.authorization import TrainingNotAuthorizedError
    from elliptic_gnn.training.engine import TrainingFailureError

    if isinstance(exc, (torch.cuda.OutOfMemoryError, MemoryError)):
        return "OUT_OF_MEMORY", EXIT_JOB_FAILURE
    if isinstance(exc, TrainingFailureError):
        return "TRAINING_FAILURE", EXIT_JOB_FAILURE
    if isinstance(exc, (PilotAuthorizationError, TrainingNotAuthorizedError, TestAccessDenied)):
        return "AUTHORIZATION_FAILURE", EXIT_SYSTEMIC
    if isinstance(exc, IntegrityError):
        return "INTEGRITY_FAILURE", EXIT_SYSTEMIC
    return "EXECUTION_ERROR", EXIT_SYSTEMIC


def run_job(root: Path, number: str) -> tuple[int, dict[str, Any]]:
    """Authorise, preflight and execute one pilot job; returns (exit code, summary)."""
    from elliptic_gnn.experiments.executor import gpu_diagnostics
    from elliptic_gnn.infrastructure.environment import environment_fingerprint
    from elliptic_gnn.training.authorization import active_grant

    root = Path(root).resolve()
    jobs = pilot_jobs(root)
    pj = next((p for p in jobs if p.number == number), None)
    if pj is None:
        raise IntegrityError(f"unknown pilot job {number!r}")
    pilot = load_pilot_plan(root)
    cfg = job_config(pilot, pj, jobs)
    h = _hashes(root)
    with Ledger(root / LEDGER_FILE) as ledger:
        guard = PilotGuard(load_authorization(root), ledger_context(root, ledger, jobs))
        try:
            grant = guard.authorize_job(pj.job)
            guard.check_config_hash(pj.job, cfg.config_hash())
        except PilotAuthorizationError as exc:
            return EXIT_SYSTEMIC, {"job": number, "status": "DENIED", "code": exc.code, "reason": str(exc)}
        identity = run_identity(pj, cfg.config_hash(), h["dataset_manifest_sha256"])
        if ledger.attempts(identity.run_key()):
            return EXIT_SYSTEMIC, {
                "job": number,
                "status": "DENIED",
                "code": "NOT_RETRIED",
                "reason": "an attempt already exists; a new attempt needs separate approval",
            }
        with _Lock(root / PILOT_ROOT / LOCK_NAME):
            job_dir = root / PILOT_ROOT / pj.slug
            pre = preflight(root, pj, job_dir)
            if not pre["passed"]:  # before any ledger record: a failed preflight consumes no budget
                return EXIT_SYSTEMIC, {"job": number, "status": "PREFLIGHT_FAILED", "preflight": pre}
            env = environment_fingerprint()
            git = _git(root)
            attempt = ledger.plan(
                identity,
                git_commit=git.get("commit"),
                git_dirty=git.get("dirty"),
                environment_fingerprint=env["fingerprint"],
            )
            run_dir = job_dir / attempt.attempt_id
            run_dir.mkdir(parents=True, exist_ok=False)
            started = datetime.now(tz=UTC)
            ledger.start(attempt.attempt_id)
            header = {
                "pilot_only": True,
                "authorization_sha256": grant.authorization_sha256,
                "job_id": pj.job.job_id,
                "attempt_id": attempt.attempt_id,
                "run_key": identity.run_key(),
                "identity": identity.model_dump(mode="json"),
                "git": git,
                "environment": env,
                "preflight": pre,
                "start_time": started.isoformat(),
            }
            _write(run_dir / "job_header.json", header)
            try:
                with active_grant(grant):
                    if pj.job.operation == "train":
                        record, refs = _train_body(root, pj, cfg, run_dir, attempt.attempt_id, env, git)
                    else:
                        record, refs = _perturbation_body(
                            root, pj, cfg, run_dir, attempt.attempt_id, jobs, ledger
                        )
                record |= {"header": header, "end_time": datetime.now(tz=UTC).isoformat()}
                _write(run_dir / "run_record.json", record)
                rel = (run_dir.relative_to(root)).as_posix()
                ledger.complete(attempt.attempt_id, [f"{rel}/{r}" for r in refs])
                return EXIT_COMPLETED, {
                    "job": number,
                    "status": "COMPLETED",
                    "attempt_id": attempt.attempt_id,
                }
            except Exception as exc:  # recorded, never retried
                kind, code = _classify(exc)
                failure = {
                    "status": "FAILED",
                    "failure_kind": kind,
                    "systemic": code == EXIT_SYSTEMIC,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-4000:],
                    "gpu": gpu_diagnostics(),
                    "retried": False,
                    "end_time": datetime.now(tz=UTC).isoformat(),
                }
                _write(run_dir / "failure.json", failure)
                ledger.fail(
                    attempt.attempt_id,
                    f"{kind}: {type(exc).__name__}: {str(exc)[:300]} | "
                    f"partial artifacts in {run_dir.relative_to(root).as_posix()}",
                )
                return code, {
                    "job": number,
                    "status": "FAILED",
                    "kind": kind,
                    "attempt_id": attempt.attempt_id,
                }


# ---------------------------------------------------------------- campaign (parent process)
def execute_pilot(
    root: Path,
    *,
    timeout_s: float = 7200.0,
    command: list[str] | None = None,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Run the pilot jobs sequentially, each in its own process with a wall-clock limit."""
    root = Path(root).resolve()
    jobs = pilot_jobs(root)
    pilot = load_pilot_plan(root)
    h = _hashes(root)
    base = command or [sys.executable, "-m", "elliptic_gnn.cli.main"]
    logs = root / PILOT_ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    observed: dict[str, float] = {}
    for pj in jobs:
        with Ledger(root / LEDGER_FILE) as ledger:
            ctx = ledger_context(root, ledger, jobs)
            ident = run_identity(pj, job_config(pilot, pj).config_hash(), h["dataset_manifest_sha256"])
            prior = ledger.attempts(ident.run_key())
            deps_ok = all(d in ctx.completed_job_ids for d in pj.job.depends_on)
        if pj.job.job_id in ctx.completed_job_ids:
            results.append({"job": pj.number, "status": "ALREADY_COMPLETED"})
            continue
        if prior:
            results.append(
                {"job": pj.number, "status": "NOT_RETRIED", "prior": [p.status.value for p in prior]}
            )
            continue
        if not deps_ok:
            results.append({"job": pj.number, "status": "SKIPPED_DEPENDENCY_NOT_COMPLETED"})
            log(f"{pj.number}: skipped (dependency not completed)")
            continue
        log(f"{datetime.now(tz=UTC).isoformat(timespec='seconds')} start {pj.number} {pj.job.job_id}")
        t0 = time.perf_counter()
        logfile = logs / f"{pj.slug}_{datetime.now(tz=UTC):%Y%m%dT%H%M%SZ}.log"
        with logfile.open("x", encoding="utf-8") as fh:
            try:
                proc = subprocess.run(
                    [*base, "--root", str(root), "research", "pilot-run", "--job", pj.number],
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
        observed[pj.number] = wall
        if rc == "TIMEOUT":
            (root / PILOT_ROOT / LOCK_NAME).unlink(missing_ok=True)  # the killed child cannot release it
            with Ledger(root / LEDGER_FILE) as ledger:
                for rec in ledger.attempts(ident.run_key()):
                    if rec.status == RunStatus.RUNNING:
                        ledger.fail(rec.attempt_id, f"TIMEOUT: wall-clock limit {timeout_s:.0f} s exceeded")
                    elif rec.status == RunStatus.PLANNED:
                        ledger.abort(rec.attempt_id, f"TIMEOUT before start ({timeout_s:.0f} s)")
            status = "FAILED_TIMEOUT"
            code = EXIT_JOB_FAILURE
        else:
            code = int(rc)
            status = {EXIT_COMPLETED: "COMPLETED", EXIT_JOB_FAILURE: "FAILED_JOB"}.get(
                code, "FAILED_SYSTEMIC"
            )
        remaining = [
            p for p in jobs if p.number not in observed and p.job.job_id not in ctx.completed_job_ids
        ]
        mean_obs = sum(observed.values()) / len(observed)
        entry = {
            "job": pj.number,
            "job_id": pj.job.job_id,
            "status": status,
            "exit_code": rc,
            "wall_s": wall,
            "log": logfile.relative_to(root).as_posix(),
            "remaining_jobs": len(remaining),
            "naive_remaining_estimate_s": mean_obs * len(remaining),
        }
        results.append(entry)
        with (root / PILOT_ROOT / "progress.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        log(f"  -> {status} ({wall:.1f} s); remaining {len(remaining)} jobs")
        if status == "FAILED_SYSTEMIC":
            log("systemic failure: campaign stopped")
            break
    return results


def summarise_pilot(root: Path) -> dict[str, Any]:
    """Ledger-based accounting of the pilot (attempted / completed / failed; consumed budget)."""
    root = Path(root).resolve()
    jobs = pilot_jobs(root)
    pilot = load_pilot_plan(root)
    h = _hashes(root)
    out: dict[str, Any] = {"jobs": []}
    with Ledger(root / LEDGER_FILE) as ledger:
        ctx = ledger_context(root, ledger, jobs)
        for pj in jobs:
            ident = run_identity(pj, job_config(pilot, pj).config_hash(), h["dataset_manifest_sha256"])
            atts = ledger.attempts(ident.run_key())
            out["jobs"].append(
                {
                    "job": pj.number,
                    "job_id": pj.job.job_id,
                    "operation": pj.job.operation,
                    "attempts": [
                        {
                            "attempt_id": a.attempt_id,
                            "status": a.status.value,
                            "runtime_s": a.runtime_s,
                            "failure_reason": a.failure_reason,
                        }
                        for a in atts
                    ],
                }
            )
        out["status_counts"] = ledger.status_counts()
    out["consumed_training_runs"] = ctx.consumed_training_runs
    out["consumed_inference_evals"] = ctx.consumed_inference_evals
    out["completed_jobs"] = sorted(ctx.completed_job_ids)
    return out
