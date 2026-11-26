"""Phase 4 metrics, threshold selection and prediction artifacts."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.evaluation.metrics import (
    average_precision,
    evaluate,
    roc_auc,
    threshold_metrics,
    validate_metric_inputs,
)
from elliptic_gnn.evaluation.predictions import (
    PredictionArtifactMeta,
    align_predictions,
    load_predictions,
    save_predictions,
)
from elliptic_gnn.evaluation.selfcheck import metric_checks, statistics_checks
from elliptic_gnn.evaluation.thresholds import select_thresholds
from elliptic_gnn.models.data import PredictionSet


def pset(
    labels: list[int] | np.ndarray,
    scores: list[float] | np.ndarray,
    steps: list[int] | np.ndarray | None = None,
    **meta: str,
) -> PredictionSet:
    y = np.asarray(labels, dtype=np.int8)
    st = np.ones(y.size, np.int64) if steps is None else np.asarray(steps, np.int64)
    return PredictionSet(
        "m",
        0,
        "F",
        "TX",
        "probability",
        st,
        np.arange(y.size, dtype=np.int64),
        y,
        np.asarray(scores, dtype=np.float64),
        dict(meta),
    )


def test_metrics_match_sklearn_and_filter_unknown() -> None:
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 500)
    s = rng.random(500)
    yu, su = np.concatenate([y, -np.ones(40, int)]), np.concatenate([s, rng.random(40)])
    assert average_precision(yu, su) == pytest.approx(average_precision_score(y, s))
    assert roc_auc(yu, su) == pytest.approx(roc_auc_score(y, s))
    tm = threshold_metrics(yu, su, 0.4)
    pred = (s >= 0.4).astype(int)
    assert tm["precision"] == pytest.approx(precision_score(y, pred))
    assert tm["recall"] == pytest.approx(recall_score(y, pred))
    assert tm["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, pred))
    assert tm["fpr"] == pytest.approx(tm["fp"] / (tm["fp"] + tm["tn"]))
    assert tm["fp_per_1000_licit"] == pytest.approx(1000 * tm["fpr"])
    assert tm["tn"] + tm["fp"] + tm["fn"] + tm["tp"] == 500
    # ">=" rule: a score equal to the threshold is predicted illicit
    assert threshold_metrics(np.array([1, 0]), np.array([0.5, 0.2]), 0.5)["tp"] == 1


def test_undefined_metrics_are_nan_not_zero() -> None:
    assert math.isnan(average_precision(np.array([0, 0, -1]), np.array([0.1, 0.2, 0.3])))
    assert math.isnan(roc_auc(np.array([1, 1]), np.array([0.1, 0.2])))
    assert math.isnan(average_precision(np.array([-1, -1]), np.array([0.1, 0.2])))
    tm = threshold_metrics(np.array([1, 0, 0]), np.array([0.1, 0.2, 0.3]), 0.9)  # no positive predictions
    assert math.isnan(tm["precision"]) and tm["recall"] == 0.0 and math.isnan(tm["mcc"])
    tm2 = threshold_metrics(np.array([0, 0]), np.array([0.1, 0.9]), 0.5)  # no positives at all
    assert math.isnan(tm2["recall"]) and math.isnan(tm2["balanced_accuracy"])


def test_input_validation() -> None:
    with pytest.raises(IntegrityError, match="shapes"):
        validate_metric_inputs(np.array([1, 0]), np.array([0.1]))
    with pytest.raises(IntegrityError, match="empty"):
        validate_metric_inputs(np.array([]), np.array([]))
    with pytest.raises(IntegrityError, match="labels"):
        validate_metric_inputs(np.array([2]), np.array([0.1]))
    with pytest.raises(IntegrityError, match="NaN"):
        validate_metric_inputs(np.array([1]), np.array([np.inf]))
    with pytest.raises(IntegrityError, match="probabilities"):
        threshold_metrics(np.array([1, 0]), np.array([1.2, 0.1]), 0.5)


def test_evaluate_pooled_macro_and_exclusions() -> None:
    labels = [1, 0, 1, 0, 0, 0, -1, -1, 1, 0, -1]
    scores = [0.9, 0.1, 0.4, 0.6, 0.3, 0.2, 0.5, 0.5, 0.8, 0.7, 0.1]
    steps = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5]
    rep = evaluate(pset(labels, scores, steps), {"default": 0.5})
    assert rep.excluded_snapshots == {3: "single class", 4: "no labelled nodes"}
    assert rep.per_snapshot_ap == {1: 1.0, 2: 0.5, 5: 1.0}
    assert rep.macro_ap == pytest.approx(2.5 / 3)
    lab = np.array(labels) >= 0
    assert rep.pooled_ap == pytest.approx(
        average_precision_score(np.array(labels)[lab], np.array(scores)[lab])
    )
    assert rep.n_labelled == 8 and rep.n_unknown_excluded == 3
    assert rep.threshold_metrics["default"]["threshold"] == 0.5 and "pooled_ap" in rep.to_dict()
    empty = evaluate(pset([0, 0, -1], [0.1, 0.2, 0.3]))
    assert math.isnan(empty.macro_ap) and math.isnan(empty.pooled_ap)


def test_threshold_selection_rules() -> None:
    p = pset([1, 1, 0, 1, 0, 0, -1], [0.9, 0.8, 0.7, 0.6, 0.3, 0.2, 0.95])
    t = select_thresholds(p, target_fpr=0.01, checkpoint_sha256="c" * 64)
    assert t.default == 0.5
    # F1: tau=0.8 -> 2*2/(4+0+1)=0.8; tau=0.6 -> 2*3/(6+1)=0.857 -> best
    assert t.f1_opt == 0.6
    assert (t.low_fpr, t.low_fpr_status, t.validation_fpr_at_low_fpr) == (0.8, "OK", 0.0)
    assert t.validation_recall_at_low_fpr == pytest.approx(2 / 3)
    assert (
        t.as_dict() == {"default": 0.5, "f1_opt": 0.6, "low_fpr": 0.8}
        and t.record()["checkpoint_sha256"] == "c" * 64
    )
    # F1 tie between tau=0.9 (2/3) and tau=0.6 (2*2/(4+2)=2/3): the larger threshold wins
    tie = select_thresholds(
        pset([1, 0, 0, 1], [0.9, 0.8, 0.7, 0.6]), target_fpr=0.5, checkpoint_sha256="c" * 64
    )
    assert tie.f1_opt == 0.9
    # the highest-scored labelled node is licit: no non-trivial threshold reaches FPR <= 1 %
    inf = select_thresholds(
        pset([0, 1, 0, 1], [0.9, 0.8, 0.2, 0.1]), target_fpr=0.01, checkpoint_sha256="c" * 64
    )
    assert inf.low_fpr_status == "NO_FEASIBLE_NONTRIVIAL" and math.isinf(inf.low_fpr)
    assert threshold_metrics(np.array([0, 1]), np.array([0.9, 0.8]), inf.low_fpr)["tp"] == 0


def test_threshold_selection_guards() -> None:
    with pytest.raises(IntegrityError, match="validation predictions"):
        select_thresholds(pset([1, 0], [0.9, 0.1], split="train"), target_fpr=0.01, checkpoint_sha256="c")
    with pytest.raises(ValueError, match="target FPR"):
        select_thresholds(pset([1, 0], [0.9, 0.1]), target_fpr=0.0, checkpoint_sha256="c")
    with pytest.raises(IntegrityError, match="both classes"):
        select_thresholds(pset([0, 0, -1], [0.9, 0.1, 0.5]), target_fpr=0.01, checkpoint_sha256="c")
    a = select_thresholds(pset([1, 0], [0.9, 0.1]), target_fpr=0.1, checkpoint_sha256="c")
    b = select_thresholds(pset([1, 0], [0.9, 0.2]), target_fpr=0.1, checkpoint_sha256="c")
    assert a.validation_predictions_sha256 != b.validation_predictions_sha256


def meta_for(p: PredictionSet, **kw: object) -> PredictionArtifactMeta:
    args: dict[str, object] = {
        "experiment_id": "SYNTH",
        "run_id": "r1",
        "model_id": p.model_id,
        "model_seed": p.seed,
        "fold": p.fold,
        "feature_set": p.feature_set,
        "split": "val",
        "score_type": p.score_type,
        "checkpoint_sha256": "c" * 64,
        "dataset_manifest_sha256": None,
        "preprocessing_hash": "none",
        "synthetic": True,
        "n_rows": int(p.node_ids.size),
    }
    args.update(kw)
    return PredictionArtifactMeta(**args)  # type: ignore[arg-type]


def test_prediction_artifacts(tmp_path: Path) -> None:
    p = pset([1, 0, -1], [0.9, 0.1, 0.4])
    sha = save_predictions(tmp_path / "p.npz", p, meta_for(p))
    q, meta = load_predictions(
        tmp_path / "p.npz", expected_sha256=sha, expected={"fold": "F", "synthetic": True}
    )
    assert np.array_equal(q.scores, p.scores) and q.meta["split"] == "val" and meta.perturbation == "clean"
    with pytest.raises(IntegrityError, match="hash mismatch"):
        load_predictions(tmp_path / "p.npz", expected_sha256="0" * 64)
    with pytest.raises(IntegrityError, match="differs from expected"):
        load_predictions(tmp_path / "p.npz", expected_sha256=sha, expected={"fold": "F2"})
    with pytest.raises(FileExistsError):
        save_predictions(tmp_path / "p.npz", p, meta_for(p))
    with pytest.raises(IntegrityError, match="does not describe"):
        save_predictions(tmp_path / "q.npz", p, meta_for(p, n_rows=7))


def test_alignment_fails_closed() -> None:
    a = pset([1, 0, 1], [0.9, 0.1, 0.5])
    shuffled = PredictionSet(
        "b",
        0,
        "F",
        "TX",
        "probability",
        a.steps[::-1].copy(),
        a.node_ids[::-1].copy(),
        a.labels[::-1].copy(),
        np.array([0.2, 0.3, 0.4]),
    )
    align_predictions(a, shuffled)  # order differs, population identical
    with pytest.raises(IntegrityError, match="different populations"):
        align_predictions(a, pset([1, 0], [0.9, 0.1]))
    with pytest.raises(IntegrityError, match="disagree on labels"):
        align_predictions(a, pset([1, 0, 0], [0.9, 0.1, 0.5]))


def test_selfchecks_pass() -> None:
    assert all(v["passed"] for v in metric_checks().values())
    assert all(v["passed"] for v in statistics_checks().values())
