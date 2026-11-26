"""Synthetic end-to-end check for each baseline (Phase 4 §25). Real data is never used.

Steps: config validation -> synthetic input -> fit -> validation prediction -> metrics -> thresholds ->
checkpoint save
-> reload -> prediction equivalence -> resource profiling -> ledger completion. Runs are recorded in a
separate
synthetic ledger (``SYNTH-`` experiment IDs) and never count towards the 260 planned research runs.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import torch

from elliptic_gnn.config.hashing import sha256_hex
from elliptic_gnn.config.schema import Stage
from elliptic_gnn.evaluation.metrics import evaluate
from elliptic_gnn.evaluation.predictions import PredictionArtifactMeta, save_predictions
from elliptic_gnn.evaluation.thresholds import select_thresholds
from elliptic_gnn.infrastructure.ledger import Ledger, RunIdentity
from elliptic_gnn.infrastructure.resources import ResourceMonitor
from elliptic_gnn.models.baselines import Baseline, NeuralBaseline, make_baseline
from elliptic_gnn.models.config import NeuralTraining, config_for
from elliptic_gnn.models.data import FoldData, make_synthetic_fold
from elliptic_gnn.training.checkpoints import load_checkpoint, save_checkpoint
from elliptic_gnn.training.engine import iter_batches, resolve_device

__all__ = ["benchmark_inference", "run_synthetic_check", "synthetic_config"]


def synthetic_config(model_id: str, fold: FoldData, device: str, seed: int = 42) -> Any:
    if model_id == "rf":
        return config_for("rf", seed=seed, n_estimators=50, n_jobs=1)
    if model_id == "xgb":
        return config_for(
            "xgb", seed=seed, n_estimators=200, early_stopping_rounds=20, device=device, n_jobs=1
        )
    training = NeuralTraining(device=device, lr=1e-2, max_epochs=80, patience=25, batch_snapshots=2)  # type: ignore[arg-type]
    return config_for(model_id, seed=seed, in_dim=fold.in_dim, hidden_dim=16, dropout=0.1, training=training)


def benchmark_inference(
    model: Baseline, fold: FoldData, *, warmup: int = 2, repetitions: int = 5
) -> dict[str, Any]:
    """Warm-up runs are discarded; CUDA is synchronised around timed regions."""
    is_cuda = isinstance(model, NeuralBaseline) and model.config.training.device == "cuda"

    def sync() -> None:
        if is_cuda:
            torch.cuda.synchronize()

    n_nodes = sum(s.n_nodes for s in fold.split("val"))
    for _ in range(warmup):
        model.predict(fold, "val")
    times = []
    for _ in range(repetitions):
        sync()
        t0 = time.perf_counter()
        model.predict(fold, "val")
        sync()
        times.append(time.perf_counter() - t0)
    out: dict[str, Any] = {
        "warmup": warmup,
        "repetitions": repetitions,
        "nodes": n_nodes,
        "end_to_end_latency_s_median": median(times),
        "end_to_end_throughput_nodes_per_s": n_nodes / median(times),
        "device": getattr(
            getattr(model.config, "training", None), "device", getattr(model.config, "device", "cpu")
        ),
    }
    if isinstance(model, NeuralBaseline):
        device = resolve_device(model.config.training.device)
        batches = list(iter_batches(fold.split("val"), len(fold.split("val")), model.net.graph, device))
        model.net.eval()
        with torch.no_grad():
            for _ in range(warmup):
                for b in batches:
                    model.net(b.x) if model.net.graph == "none" else model.net(b.x, b.edge_index)
            mt = []
            for _ in range(repetitions):
                sync()
                t0 = time.perf_counter()
                for b in batches:
                    model.net(b.x) if model.net.graph == "none" else model.net(b.x, b.edge_index)
                sync()
                mt.append(time.perf_counter() - t0)
        out["model_only_latency_s_median"] = median(mt)
    return out


def run_synthetic_check(
    model_id: str, workdir: Path, *, device: str = "cpu", seed: int = 42
) -> dict[str, Any]:
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    fold = make_synthetic_fold(seed=7)
    cfg = synthetic_config(model_id, fold, device, seed)
    model = make_baseline(cfg)
    ledger = Ledger(workdir / "ledger_synthetic.sqlite")
    identity = RunIdentity(
        experiment_id=f"SYNTH-{model_id}",
        stage=Stage.DEV,
        model_id=model_id,
        feature_set=fold.feature_set,
        fold=fold.fold,
        seed=seed,
        config_hash=cfg.config_hash(),
        graph_variant="synthetic",
    )
    attempt = (
        ledger.plan(identity, allow_rerun=True, rerun_reason="synthetic check")
        if ledger.find_completed(identity)
        else ledger.plan(identity)
    )
    ledger.start(attempt.attempt_id)
    run_dir = workdir / attempt.attempt_id
    try:
        mon_device = device if (device == "cuda" and isinstance(model, NeuralBaseline)) else "cpu"
        with ResourceMonitor(
            device=mon_device if mon_device == "cuda" else None, sample_interval_s=0.02
        ) as mon:
            info = model.fit(fold)
        val = model.predict(fold, "val")
        meta_path = save_checkpoint(
            model,
            run_dir,
            "model",
            feature_set=fold.feature_set,
            fold=fold.fold,
            synthetic=True,
            preprocessing_hash=fold.preprocessing_hash,
        )
        import json

        ck = json.loads(meta_path.read_text(encoding="utf-8"))
        thr = select_thresholds(val, target_fpr=0.01, checkpoint_sha256=ck["artifact_sha256"])
        report = evaluate(val, thr.as_dict())
        t0 = time.perf_counter()
        reloaded, _ = load_checkpoint(
            meta_path,
            expected={
                "model_id": model_id,
                "feature_set": fold.feature_set,
                "fold": fold.fold,
                "config_hash": cfg.config_hash(),
            },
        )
        load_s = time.perf_counter() - t0
        val2 = reloaded.predict(fold, "val")
        max_diff = float(np.max(np.abs(val2.scores - val.scores)))
        bench = benchmark_inference(model, fold)
        pred_sha = save_predictions(
            run_dir / "predictions_val.npz",
            val,
            PredictionArtifactMeta(
                experiment_id=identity.experiment_id,
                run_id=attempt.attempt_id,
                model_id=model_id,
                model_seed=seed,
                fold=fold.fold,
                feature_set=fold.feature_set,
                split="val",
                score_type=val.score_type,
                threshold_reference="f1_opt",
                checkpoint_sha256=ck["artifact_sha256"],
                dataset_manifest_sha256=None,
                preprocessing_hash=fold.preprocessing_hash,
                synthetic=True,
                n_rows=int(val.node_ids.size),
            ),
        )
        rep = mon.report
        ledger.complete(
            attempt.attempt_id,
            [f"{attempt.attempt_id}/{ck['artifact_file']}", f"{attempt.attempt_id}/predictions_val.npz"],
        )
        return {
            "model_id": model_id,
            "device": device,
            "attempt_id": attempt.attempt_id,
            "fit": {k: v for k, v in info.items() if k != "history"},
            "val_pooled_ap": report.pooled_ap,
            "val_macro_ap": report.macro_ap,
            "val_roc_auc": report.pooled_roc_auc,
            "thresholds": thr.record(),
            "threshold_metrics": report.threshold_metrics,
            "checkpoint_sha256": ck["artifact_sha256"],
            "checkpoint_bytes": ck["size_bytes"],
            "checkpoint_format": ck["format"],
            "reload_max_abs_score_diff": max_diff,
            "model_load_s": load_s,
            "prediction_sha256": pred_sha,
            "complexity": model.complexity(),
            "inference": bench,
            "resources": {
                "fit_wall_s": rep.wall_time_s,
                "fit_cpu_s": rep.cpu_process_time_s,
                "peak_sampled_rss_bytes": rep.peak_sampled_rss_bytes,
                "gpu_peak_allocated_bytes": rep.gpu_peak_allocated_bytes,
                "gpu_peak_reserved_bytes": rep.gpu_peak_reserved_bytes,
            },
            "ledger_status": ledger.get(attempt.attempt_id).status.value,
            "synthetic": True,
            "config_hash": cfg.config_hash(),
            "run_identity_sha256": sha256_hex(identity.run_key()),
        }
    except Exception as exc:
        tb = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        ledger.fail(
            attempt.attempt_id,
            f"{type(exc).__name__}: {exc} | {tb[:300]} | partial artifacts in {attempt.attempt_id}",
        )
        raise
    finally:
        ledger.close()
