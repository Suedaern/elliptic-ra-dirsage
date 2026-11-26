"""Model/evaluation-layer leakage and fairness sentinels M1-M13 (synthetic only; LEAKAGE_SENTINELS.md)."""

from __future__ import annotations

import copy
import tempfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from elliptic_gnn.errors import EllipticGNNError, IntegrityError, TestAccessDenied
from elliptic_gnn.evaluation.metrics import average_precision
from elliptic_gnn.evaluation.predictions import align_predictions
from elliptic_gnn.evaluation.thresholds import select_thresholds
from elliptic_gnn.models.baselines import make_baseline
from elliptic_gnn.models.config import NeuralTraining, config_for
from elliptic_gnn.models.data import FoldData, PredictionSet, SnapshotData, make_synthetic_fold
from elliptic_gnn.training.authorization import (
    TrainingNotAuthorizedError,
    assert_authorized,
    assert_fold_allowed,
)
from elliptic_gnn.training.checkpoints import CheckpointMismatchError, load_checkpoint, save_checkpoint
from elliptic_gnn.training.engine import compute_pos_weight

__all__ = ["model_layer_sentinels"]


def _r(ok: bool, detail: str) -> dict[str, Any]:
    return {"passed": bool(ok), "detail": detail}


def _mutate(fold: FoldData, split: str, fn: Any) -> FoldData:
    snaps = tuple(fn(s) if s.split == split else s for s in fold.snapshots)
    return replace(fold, snapshots=snaps)


def _quick(model_id: str, fold: FoldData) -> Any:
    if model_id == "rf":
        return make_baseline(config_for("rf", n_estimators=20, n_jobs=1))
    if model_id == "xgb":
        return make_baseline(config_for("xgb", n_estimators=50, early_stopping_rounds=10, n_jobs=1))
    tr = NeuralTraining(lr=1e-2, max_epochs=15, patience=5, batch_snapshots=2)
    return make_baseline(config_for(model_id, in_dim=fold.in_dim, hidden_dim=8, training=tr))


def model_layer_sentinels() -> dict[str, dict[str, Any]]:
    fold = make_synthetic_fold(seed=11)
    res: dict[str, dict[str, Any]] = {}

    # M1 unknown labels excluded from the supervised fit (MLP/RF: changing unknown-node features changes
    # nothing)
    def scramble_unknown(s: SnapshotData) -> SnapshotData:
        x = s.x.copy()
        x[s.labels == -1] = 99.0
        return replace(s, x=x)

    f_unk = _mutate(fold, "train", scramble_unknown)
    same = []
    for mid in ("rf", "mlp"):
        a, b = _quick(mid, fold), _quick(mid, f_unk)
        a.fit(fold)
        b.fit(f_unk)
        same.append(np.allclose(a.predict(fold, "val").scores, b.predict(fold, "val").scores, atol=1e-6))
    res["M1_unknown_excluded_from_loss"] = _r(
        all(same), "RF and MLP fits identical when unknown-node features change"
    )

    # M2 unknown labels excluded from metrics
    p = _quick("rf", fold)
    p.fit(fold)
    val = p.predict(fold, "val")
    shuffled = replace(val, scores=np.where(val.labels == -1, 0.999, val.scores))
    res["M2_unknown_excluded_from_metrics"] = _r(
        average_precision(val.labels, val.scores) == average_precision(shuffled.labels, shuffled.scores),
        "AP unchanged when unknown-node scores change",
    )

    # M3 training-only class weights (validation labels mutated)
    def flip_val(s: SnapshotData) -> SnapshotData:
        y = s.labels.copy()
        y[y == 0] = 1
        y[0], y[1] = 1, 0
        return replace(s, labels=y)

    f_val = _mutate(fold, "val", flip_val)
    pw = compute_pos_weight(fold.split("train"))
    pw2 = compute_pos_weight(f_val.split("train"))
    x1 = _quick("xgb", fold)
    x2 = _quick("xgb", f_val)
    x1.config = x1.config.model_copy(update={"scale_pos_weight_policy": "neg_pos_ratio"})
    x2.config = x2.config.model_copy(update={"scale_pos_weight_policy": "neg_pos_ratio"})
    x1.fit(fold)
    x2.fit(f_val)
    res["M3_training_only_class_weights"] = _r(
        pw == pw2 and x1.fit_info["scale_pos_weight"] == x2.fit_info["scale_pos_weight"],
        "pos_weight and scale_pos_weight unchanged when validation labels change",
    )

    # M4 validation-only threshold selection
    try:
        select_thresholds(replace(val, meta={"split": "train"}), target_fpr=0.01, checkpoint_sha256="0" * 64)
        m4 = False
    except IntegrityError:
        m4 = True
    res["M4_validation_only_thresholds"] = _r(m4, "threshold selection refuses non-validation predictions")

    # M5 validation-only checkpoint selection
    m = _quick("mlp", fold)
    info = m.fit(fold)
    aps = [h["val_ap"] for h in info["history"]]
    res["M5_validation_only_checkpoint_selection"] = _r(
        info["best_epoch"] == int(np.argmax(aps)) + 1, "best epoch = first maximum of validation AP"
    )

    # M6 no test split before Phase 9
    try:
        s0 = fold.snapshots[0]
        SnapshotData(s0.step, "test", s0.tx_ids, s0.x, s0.edge_index, s0.labels)  # type: ignore[arg-type]
        m6 = False
    except TestAccessDenied:
        m6 = True
    res["M6_no_test_access"] = _r(m6, "a 'test' split cannot be constructed")

    # M7 same inputs and evaluation population across models; M8 positive-class semantics
    preds: dict[str, PredictionSet] = {}
    for mid in ("rf", "xgb", "mlp", "sage", "dirsage"):
        b = _quick(mid, fold)
        b.fit(fold)
        preds[mid] = b.predict(fold, "val")
    try:
        for mid in preds:
            align_predictions(preds["rf"], preds[mid])
        m7 = True
    except IntegrityError:
        m7 = False
    res["M7_same_evaluation_population"] = _r(
        m7, "all five baselines predict the same (snapshot, node) population"
    )
    pos_ok = all(
        p.score_type == "probability" and average_precision(p.labels, p.scores) > 0.5 for p in preds.values()
    )
    res["M8_positive_class_semantics"] = _r(
        pos_ok, "probabilities for class 1 (illicit); AP above chance on a learnable task"
    )

    # M9 prediction alignment: a missing or duplicated row is refused
    try:
        cut = replace(
            preds["rf"],
            steps=preds["rf"].steps[1:],
            node_ids=preds["rf"].node_ids[1:],
            labels=preds["rf"].labels[1:],
            scores=preds["rf"].scores[1:],
        )
        align_predictions(preds["rf"], cut)
        m9 = False
    except IntegrityError:
        m9 = True
    res["M9_prediction_alignment"] = _r(m9, "missing rows are detected")

    # M10 fold-specific checkpoint validation
    with tempfile.TemporaryDirectory() as d:
        meta = save_checkpoint(
            p, Path(d), "rf", feature_set="TX", fold=fold.fold, synthetic=True, preprocessing_hash="none"
        )
        try:
            load_checkpoint(meta, expected={"fold": "F3"})
            m10 = False
        except CheckpointMismatchError:
            m10 = True
    res["M10_fold_specific_checkpoint"] = _r(m10, "loading under another fold is refused")

    # M11 shared perturbation references: perturbation cache keys carry no model, fold or feature set
    from elliptic_gnn.graphs.artifacts import GraphArtifactStore

    with tempfile.TemporaryDirectory() as d:
        st = GraphArtifactStore(
            Path(d),
            {"dataset_manifest_sha256": "a", "feature_mapping_sha256": "b", "partition_manifest_sha256": "c"},
        )
        k = st.key(
            kind="perturbation",
            snapshot=30,
            perturbation_type="P2",
            perturbation_level=0.25,
            perturbation_seed=101,
        )
    res["M11_shared_perturbation_graphs"] = _r(
        k["fold"] is None and k["feature_set"] is None and "model_id" not in k,
        "perturbation keys are independent of model, fold and feature set",
    )

    # M12 synthetic-only authorisation
    dev = replace(
        fold,
        provenance="development",
        provenance_id="dev",
        dataset_manifest_sha256="x" * 64,
        graph_artifact_root="artifacts/graphs/x",
    )
    denied = 0
    checks: tuple[Callable[[], None], ...] = (
        lambda: assert_fold_allowed(dev),
        lambda: assert_fold_allowed(dev, inference=True),
        lambda: assert_authorized("hpo"),
        lambda: assert_authorized("final_test"),
    )
    for fn in checks:
        try:
            fn()
        except TrainingNotAuthorizedError:
            denied += 1
    try:
        replace(fold, dataset_manifest_sha256="x" * 64)
        disguised = False
    except IntegrityError:
        disguised = True
    res["M12_synthetic_only_authorization"] = _r(
        denied == 4 and disguised,
        f"real fit/inference/HPO/final-test denied ({denied}/4); synthetic fold with a dataset hash refused",
    )

    # M13 validation mutations do not touch training artifacts
    res["M13_training_artifacts_isolated"] = _r(
        fold.population_hash("train") == f_val.population_hash("train") and copy.deepcopy(pw) == pw2,
        "training population hash and class weights unchanged after validation label mutation",
    )
    return res


def all_passed(results: dict[str, dict[str, Any]]) -> bool:
    return all(r["passed"] for r in results.values())


class SentinelError(EllipticGNNError):
    pass
