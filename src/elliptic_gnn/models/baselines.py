"""The five Phase 4 baselines behind one contract: fit(fold) -> info, predict(fold, split) -> PredictionSet.

* Every fit/predict call first passes the training-authorisation guard (Phase 4: synthetic folds only).
* Tabular models (RF, XGBoost) fit on labelled training nodes only; neural models keep unknown nodes as graph
  context but compute the loss on labelled training nodes only.
* Positive class = illicit (1). Probabilities for tabular models come from the ``classes_`` column of class 1.
* Imbalance: RF uses the HPO dimension ``class_weight`` (None or balanced_subsample) and no sample weights;
  XGBoost uses ``scale_pos_weight`` (1 or n_neg/n_pos from training labels) and no sample weights; neural
  models use BCEWithLogits with pos_weight = n_neg/n_pos from training labels. No double weighting.
"""

from __future__ import annotations

import json
import time
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from torch import nn
from xgboost import XGBClassifier

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.infrastructure.seeds import seed_everything
from elliptic_gnn.models.config import DirectionalConfig, GNNConfig, MLPConfig, RFConfig, XGBConfig
from elliptic_gnn.models.data import FoldData, PredictionSet, SnapshotData, Split
from elliptic_gnn.models.gnn.networks import build_network, count_parameters
from elliptic_gnn.training.authorization import assert_fold_allowed
from elliptic_gnn.training.engine import (
    TrainingFailureError,
    describe_training,
    predict_logits,
    resolve_device,
    train_network,
)

__all__ = [
    "ExactAPEarlyStopping",
    "NeuralBaseline",
    "RFBaseline",
    "XGBBaseline",
    "booster_device",
    "make_baseline",
    "xgb_iteration_diagnostics",
]


def _positive_column(classes: npt.NDArray[Any]) -> int:
    idx = [i for i, c in enumerate(classes.tolist()) if int(c) == 1]
    if len(idx) != 1:
        raise IntegrityError(f"positive class 1 not uniquely present in classes_ {classes.tolist()}")
    return idx[0]


def _check_fit_labels(y: npt.NDArray[np.int8]) -> None:
    if np.any(y < 0):
        raise IntegrityError("unknown labels (-1) must never be part of a supervised fit")
    if len(np.unique(y)) < 2:
        raise IntegrityError("training labels must contain both classes")


def _prediction(
    model_id: str,
    seed: int,
    fold: FoldData,
    split: Split,
    scores: list[npt.NDArray[np.float64]],
    score_type: str,
    meta: dict[str, str],
) -> PredictionSet:
    parts = fold.split(split)
    return PredictionSet(
        model_id=model_id,
        seed=seed,
        fold=fold.fold,
        feature_set=fold.feature_set,
        score_type=score_type,  # type: ignore[arg-type]
        steps=np.concatenate([np.full(s.n_nodes, s.step, dtype=np.int64) for s in parts]),
        node_ids=np.concatenate([s.tx_ids for s in parts]),
        labels=np.concatenate([s.labels for s in parts]),
        scores=np.concatenate(scores).astype(np.float64),
        meta=meta,
    )


class RFBaseline:
    family = "tabular"

    def __init__(self, config: RFConfig) -> None:
        self.config = config
        self.model: RandomForestClassifier | None = None
        self.fit_info: dict[str, Any] = {}

    @property
    def model_id(self) -> str:
        return "rf"

    def fit(self, fold: FoldData) -> dict[str, Any]:
        assert_fold_allowed(fold)
        x, y = fold.labeled_xy("train")
        _check_fit_labels(y)
        c = self.config
        self.model = RandomForestClassifier(
            n_estimators=c.n_estimators,
            max_depth=c.max_depth,
            min_samples_leaf=c.min_samples_leaf,
            max_features=c.max_features,
            class_weight=c.class_weight,
            random_state=c.seed,
            n_jobs=c.n_jobs,
        )
        t0 = time.perf_counter()
        self.model.fit(x, y)
        self.fit_info = {
            "fit_population": int(y.size),
            "n_pos": int((y == 1).sum()),
            "n_neg": int((y == 0).sum()),
            "class_weight": c.class_weight,
            "sample_weights": None,
            "seconds": time.perf_counter() - t0,
            "training_population_sha256": fold.population_hash("train"),
        }
        return self.fit_info

    def predict(self, fold: FoldData, split: Split) -> PredictionSet:
        assert_fold_allowed(fold, inference=True)
        if self.model is None:
            raise IntegrityError("model is not fitted")
        col = _positive_column(self.model.classes_)
        scores = [self.model.predict_proba(s.x)[:, col].astype(np.float64) for s in fold.split(split)]
        return _prediction(
            "rf", self.config.seed, fold, split, scores, "probability", {"positive_column": str(col)}
        )

    def complexity(self) -> dict[str, Any]:
        if self.model is None:
            return {"n_estimators": self.config.n_estimators, "fitted": False}
        depths = [e.get_depth() for e in self.model.estimators_]
        leaves = [e.get_n_leaves() for e in self.model.estimators_]
        return {
            "n_estimators": len(depths),
            "max_depth_config": self.config.max_depth,
            "fitted_depth_mean": float(np.mean(depths)),
            "fitted_depth_max": int(max(depths)),
            "leaves_total": int(sum(leaves)),
            "fitted": True,
        }


def booster_device(model: XGBClassifier) -> str:
    """Device the fitted booster actually used (XGBoost may switch CUDA -> CPU with only a warning)."""
    cfg = json.loads(model.get_booster().save_config())
    return str(cfg["learner"]["generic_param"].get("device", "cpu"))


class ExactAPEarlyStopping(xgb.callback.TrainingCallback):
    """Early stopping on the exact scikit-learn AP of the validation set (D-63).

    XGBoost evaluates :meth:`metric` once per boosting round on its cached validation predictions (the
    transformed probability of label 1 for ``binary:logistic``) and stores the value rounded to 6 significant
    digits in its evaluation log. Early stopping therefore uses the exact values kept here: improvement means
    AP > best + min_delta (ties keep the earlier round, as in the neural engine); training stops after
    ``rounds`` rounds without improvement. ``best_iteration`` / ``best_score`` are written as booster
    attributes, so prediction uses the trees up to the best round and the values survive UBJSON serialisation.
    """

    def __init__(self, rounds: int, min_delta: float = 0.0) -> None:
        super().__init__()
        self.rounds = rounds
        self.min_delta = min_delta
        self.values: list[float] = []
        self.best_score = -np.inf
        self.best_iteration = -1

    def metric(self, y_true: npt.NDArray[Any], y_score: npt.NDArray[Any]) -> float:
        value = float(average_precision_score(y_true, y_score))
        self.values.append(value)
        return value

    def after_iteration(self, model: Any, epoch: int, evals_log: Any) -> bool:
        if len(self.values) != epoch + 1:
            raise TrainingFailureError("exact-AP early stopping: metric and boosting rounds out of step")
        value = self.values[-1]
        if value > self.best_score + self.min_delta:
            self.best_score, self.best_iteration = value, epoch
        model.set_attr(best_iteration=str(self.best_iteration), best_score=repr(self.best_score))
        return bool(epoch - self.best_iteration >= self.rounds)


def _sklearn_ap_metric(cb: ExactAPEarlyStopping) -> Any:
    def sklearn_ap(y_true: npt.NDArray[Any], y_score: npt.NDArray[Any]) -> float:
        return cb.metric(y_true, y_score)

    return sklearn_ap


class XGBBaseline:
    family = "tabular"

    def __init__(self, config: XGBConfig) -> None:
        self.config = config
        self.model: XGBClassifier | None = None
        self.fit_info: dict[str, Any] = {}

    @property
    def model_id(self) -> str:
        return "xgb"

    def _device(self) -> str:
        if self.config.device == "cuda" and not torch.cuda.is_available():
            raise TrainingFailureError(
                "XGBoost device 'cuda' requested but CUDA is not available (no silent CPU fallback)"
            )
        return self.config.device

    def fit(self, fold: FoldData) -> dict[str, Any]:
        assert_fold_allowed(fold)
        x, y = fold.labeled_xy("train")
        xv, yv = fold.labeled_xy("val")
        _check_fit_labels(y)
        n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
        spw = n_neg / n_pos if self.config.scale_pos_weight_policy == "neg_pos_ratio" else 1.0
        c = self.config
        exact = ExactAPEarlyStopping(c.early_stopping_rounds) if c.eval_metric == "sklearn_ap" else None
        stopping: dict[str, Any] = (
            {"eval_metric": _sklearn_ap_metric(exact), "callbacks": [exact]}
            if exact is not None
            else {"eval_metric": c.eval_metric, "early_stopping_rounds": c.early_stopping_rounds}
        )
        self.model = XGBClassifier(
            objective=c.objective,
            n_estimators=c.n_estimators,
            max_depth=c.max_depth,
            learning_rate=c.learning_rate,
            subsample=c.subsample,
            colsample_bytree=c.colsample_bytree,
            scale_pos_weight=spw,
            **stopping,
            tree_method=c.tree_method,
            device=self._device(),
            random_state=c.seed,
            n_jobs=c.n_jobs,
        )
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.model.fit(x, y, eval_set=[(xv, yv)], verbose=False)  # validation only; never test
        actual = booster_device(self.model)
        if c.device == "cuda" and not actual.startswith("cuda"):
            msgs = "; ".join(str(w.message).strip()[-120:] for w in caught)
            self.model = None
            raise TrainingFailureError(
                f"XGBoost fell back from CUDA to {actual!r} (no silent CPU fallback): {msgs}"
            )
        self.fit_info = {
            "fit_population": int(y.size),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "scale_pos_weight": spw,
            "sample_weights": None,
            "best_iteration": int(self.model.best_iteration),
            "best_validation_score": (
                exact.best_score if exact is not None else float(self.model.best_score)
            ),
            "boosting_rounds_run": int(self.model.get_booster().num_boosted_rounds()),
            "early_stopping_metric": (
                "validation scikit-learn AP (exact)" if exact is not None else f"validation {c.eval_metric}"
            ),
            "device": c.device,
            "device_actual": actual,
            "seconds": time.perf_counter() - t0,
            "training_population_sha256": fold.population_hash("train"),
        }
        return self.fit_info

    def predict(self, fold: FoldData, split: Split) -> PredictionSet:
        assert_fold_allowed(fold, inference=True)
        if self.model is None:
            raise IntegrityError("model is not fitted")
        col = _positive_column(self.model.classes_)
        scores = [self.model.predict_proba(s.x)[:, col].astype(np.float64) for s in fold.split(split)]
        return _prediction(
            "xgb", self.config.seed, fold, split, scores, "probability", {"positive_column": str(col)}
        )

    def complexity(self) -> dict[str, Any]:
        if self.model is None:
            return {"max_rounds": self.config.n_estimators, "fitted": False}
        return {
            "max_rounds": self.config.n_estimators,
            "best_iteration": int(self.model.best_iteration),
            "max_depth": self.config.max_depth,
            "trees_used": int(self.model.best_iteration) + 1,
            "fitted": True,
        }


def xgb_iteration_diagnostics(
    model: XGBBaseline,
    x: npt.NDArray[np.float32],
    y: npt.NDArray[np.int8],
    reloaded: XGBBaseline | None = None,
) -> dict[str, Any]:
    """Validate the selected boosting iteration (FAZ 6C §11; replaces the Phase 6B "all rounds differ" field).

    Checks on labelled validation rows ``x``/``y``: the best iteration lies inside the boosted rounds; default
    prediction equals prediction with the explicit range ``(0, best + 1)``; the exact scikit-learn AP of that
    prediction equals the early-stopping best score; after a checkpoint round trip the best iteration and the
    predictions are identical. Whether the full-range prediction differs from the best-range one is reported
    but not required (it need not differ, e.g. when no rounds follow the best one).
    """
    if model.model is None:
        raise IntegrityError("model is not fitted")
    booster = model.model.get_booster()
    rounds = int(booster.num_boosted_rounds())
    best = int(model.model.best_iteration)
    default = model.model.predict_proba(x)[:, 1]
    explicit = model.model.predict_proba(x, iteration_range=(0, best + 1))[:, 1]
    full = model.model.predict_proba(x, iteration_range=(0, rounds))[:, 1]
    ap_best = float(average_precision_score(y, explicit))
    stored = float(model.fit_info.get("best_validation_score", np.nan))
    out: dict[str, Any] = {
        "best_iteration": best,
        "num_boosted_rounds": rounds,
        "trees_used": best + 1,
        "rounds_after_best": rounds - 1 - best,
        "best_within_boosted_rounds": 0 <= best < rounds,
        "default_prediction_equals_best_range": bool(np.array_equal(default, explicit)),
        "full_range_prediction_differs_from_best_range": bool(not np.array_equal(full, explicit)),
        "exact_ap_at_best_range": ap_best,
        "early_stopping_best_score": stored,
        "exact_ap_consistent": bool(abs(ap_best - stored) <= 1e-12),
    }
    if reloaded is not None:
        if reloaded.model is None:
            raise IntegrityError("reloaded model is not fitted")
        out["roundtrip_best_iteration_equal"] = int(reloaded.model.best_iteration) == best
        out["roundtrip_predictions_equal"] = bool(
            np.array_equal(reloaded.model.predict_proba(x)[:, 1], default)
        )
    required = ("best_within_boosted_rounds", "default_prediction_equals_best_range", "exact_ap_consistent")
    out["passed"] = all(out[k] for k in required) and all(
        out.get(k, True) for k in ("roundtrip_best_iteration_equal", "roundtrip_predictions_equal")
    )
    return out


class NeuralBaseline:
    """MLP / GraphSAGE / Dir-SAGE; the Phase 5 directional models subclass it (``models.proposed``)."""

    family = "neural"

    def __init__(self, config: MLPConfig | GNNConfig | DirectionalConfig) -> None:
        self.config = config
        seed_everything(config.seed)
        self.net: nn.Module = self._build()
        self.fit_info: dict[str, Any] = {}

    def _build(self) -> nn.Module:
        c = self.config
        return build_network(c.model_id, c.in_dim, c.hidden_dim, c.num_layers, c.dropout)

    @property
    def graph(self) -> str:
        return str(getattr(self.net, "graph", "none"))

    @property
    def model_id(self) -> str:
        return self.config.model_id

    def _check_fold(self, fold: FoldData) -> None:
        if fold.in_dim != self.config.in_dim:
            raise IntegrityError(
                f"feature dimension {fold.in_dim} differs from the model input {self.config.in_dim}"
            )

    def model_inputs(self, fold: FoldData, split: Split) -> tuple[SnapshotData, ...]:
        """Snapshots fed to the network for a split (Phase 5 models check or shuffle proxies here)."""
        return fold.split(split)

    def fit(self, fold: FoldData) -> dict[str, Any]:
        assert_fold_allowed(fold)
        self._check_fold(fold)
        seed_everything(self.config.seed)
        result = train_network(
            self.net,
            self.model_inputs(fold, "train"),
            self.model_inputs(fold, "val"),
            self.config.training,
            self.graph,
        )
        self.fit_info = {
            **describe_training(result),
            "history": [r.__dict__ for r in result.history],
            "training_population_sha256": fold.population_hash("train"),
        }
        return self.fit_info

    def _meta(self, fold: FoldData) -> dict[str, str]:
        return {"graph": self.graph}

    def predict(self, fold: FoldData, split: Split) -> PredictionSet:
        assert_fold_allowed(fold, inference=True)
        self._check_fold(fold)
        device = resolve_device(self.config.training.device)
        self.net.to(device)
        logits = predict_logits(
            self.net, self.model_inputs(fold, split), self.graph, device, self.config.training.batch_snapshots
        )
        probs = [1.0 / (1.0 + np.exp(-z)) for z in logits]
        return _prediction(
            self.model_id, self.config.seed, fold, split, probs, "probability", self._meta(fold)
        )

    def complexity(self) -> dict[str, Any]:
        return {
            **count_parameters(self.net),
            "hidden_dim": self.config.hidden_dim,
            "num_layers": self.config.num_layers,
            "graph_input": self.graph,
        }


Baseline = RFBaseline | XGBBaseline | NeuralBaseline


def make_baseline(config: RFConfig | XGBConfig | MLPConfig | GNNConfig | DirectionalConfig) -> Baseline:
    """Model factory for every implemented model (Phase 4 baselines and Phase 5 directional models)."""
    if isinstance(config, RFConfig):
        return RFBaseline(config)
    if isinstance(config, XGBConfig):
        return XGBBaseline(config)
    if isinstance(config, DirectionalConfig):
        from elliptic_gnn.models.proposed import DirectionalModel  # subclass module imports this one

        return DirectionalModel(config)
    return NeuralBaseline(config)
