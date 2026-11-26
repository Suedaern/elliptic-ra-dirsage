"""The five Phase 4 baselines behind one contract: fit(fold) -> info, predict(fold, split) -> PredictionSet.

* Every fit/predict call first passes the training-authorisation guard (Phase 4: synthetic folds only).
* Tabular models (RF, XGBoost) fit on labelled training nodes only; neural models keep unknown nodes as graph
  context
  but compute the loss on labelled training nodes only.
* Positive class = illicit (1). Probabilities for tabular models come from the ``classes_`` column of class 1.
* Imbalance: RF uses the HPO dimension ``class_weight`` (None or balanced_subsample) and no sample weights;
  XGBoost uses ``scale_pos_weight`` (1 or n_neg/n_pos from training labels) and no sample weights; neural
  models use
  BCEWithLogits with pos_weight = n_neg/n_pos from training labels. No double weighting.
"""

from __future__ import annotations

import json
import time
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.infrastructure.seeds import seed_everything
from elliptic_gnn.models.config import GNNConfig, MLPConfig, RFConfig, XGBConfig
from elliptic_gnn.models.data import FoldData, PredictionSet, Split
from elliptic_gnn.models.gnn.networks import BaselineNet, build_network, count_parameters
from elliptic_gnn.training.authorization import assert_fold_allowed
from elliptic_gnn.training.engine import (
    TrainingFailureError,
    describe_training,
    predict_logits,
    resolve_device,
    train_network,
)

__all__ = ["NeuralBaseline", "RFBaseline", "XGBBaseline", "booster_device", "make_baseline"]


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
        self.model = XGBClassifier(
            objective=c.objective,
            n_estimators=c.n_estimators,
            early_stopping_rounds=c.early_stopping_rounds,
            max_depth=c.max_depth,
            learning_rate=c.learning_rate,
            subsample=c.subsample,
            colsample_bytree=c.colsample_bytree,
            scale_pos_weight=spw,
            eval_metric=c.eval_metric,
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
            "early_stopping_metric": f"validation {c.eval_metric}",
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


class NeuralBaseline:
    family = "neural"

    def __init__(self, config: MLPConfig | GNNConfig) -> None:
        self.config = config
        seed_everything(config.seed)
        self.net: BaselineNet = build_network(
            config.model_id, config.in_dim, config.hidden_dim, config.num_layers, config.dropout
        )
        self.fit_info: dict[str, Any] = {}

    @property
    def model_id(self) -> str:
        return self.config.model_id

    def fit(self, fold: FoldData) -> dict[str, Any]:
        assert_fold_allowed(fold)
        if fold.in_dim != self.config.in_dim:
            raise IntegrityError(
                f"feature dimension {fold.in_dim} differs from the model input {self.config.in_dim}"
            )
        seed_everything(self.config.seed)
        result = train_network(
            self.net, fold.split("train"), fold.split("val"), self.config.training, self.net.graph
        )
        self.fit_info = {
            **describe_training(result),
            "history": [r.__dict__ for r in result.history],
            "training_population_sha256": fold.population_hash("train"),
        }
        return self.fit_info

    def predict(self, fold: FoldData, split: Split) -> PredictionSet:
        assert_fold_allowed(fold, inference=True)
        device = resolve_device(self.config.training.device)
        self.net.to(device)
        logits = predict_logits(
            self.net, fold.split(split), self.net.graph, device, self.config.training.batch_snapshots
        )
        probs = [1.0 / (1.0 + np.exp(-z)) for z in logits]
        return _prediction(
            self.model_id, self.config.seed, fold, split, probs, "probability", {"graph": self.net.graph}
        )

    def complexity(self) -> dict[str, Any]:
        return {
            **count_parameters(self.net),
            "hidden_dim": self.config.hidden_dim,
            "num_layers": self.config.num_layers,
            "graph_input": self.net.graph,
        }


Baseline = RFBaseline | XGBBaseline | NeuralBaseline


def make_baseline(config: RFConfig | XGBConfig | MLPConfig | GNNConfig) -> Baseline:
    if isinstance(config, RFConfig):
        return RFBaseline(config)
    if isinstance(config, XGBConfig):
        return XGBBaseline(config)
    return NeuralBaseline(config)
