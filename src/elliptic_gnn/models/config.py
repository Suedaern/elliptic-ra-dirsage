"""Typed baseline configurations and the approved HPO search spaces (EXPERIMENT_MATRIX §3).

Only parameters listed in :data:`SEARCH_SPACES` are exposed to HPO; everything else is fixed by the protocol.
Early-stopping values (patience, maximum epochs/rounds) are placeholders until frozen in Phase 6.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.config.schema import SeedValue, StrictModel

__all__ = [
    "BASELINE_IDS",
    "SEARCH_SPACES",
    "GNNConfig",
    "MLPConfig",
    "NeuralTraining",
    "RFConfig",
    "XGBConfig",
    "check_in_search_space",
    "config_for",
]

BASELINE_IDS = ("rf", "xgb", "mlp", "sage", "dirsage")

#: Approved HPO dimensions; values are frozen in Phase 6.
SEARCH_SPACES: dict[str, dict[str, list[Any]]] = {
    "rf": {
        "max_features": ["sqrt", 0.3],
        "min_samples_leaf": [1, 5],
        "class_weight": [None, "balanced_subsample"],
    },
    "xgb": {
        "max_depth": [3, 4, 6, 8],
        "learning_rate": [0.03, 0.05, 0.1],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "scale_pos_weight_policy": ["none", "neg_pos_ratio"],
    },
    "mlp": {"hidden_dim": [64, 128], "lr": [1e-3, 3e-3], "dropout": [0.2, 0.5]},
    "sage": {"hidden_dim": [64, 128], "lr": [1e-3, 3e-3], "dropout": [0.2, 0.5]},
    "dirsage": {"hidden_dim": [64, 128], "lr": [1e-3, 3e-3], "dropout": [0.2, 0.5]},
}


class _Base(StrictModel):
    model_id: str
    seed: SeedValue = 42

    def config_hash(self) -> str:
        return config_hash(self)


class RFConfig(_Base):
    model_id: Literal["rf"] = "rf"
    n_estimators: int = Field(default=500, ge=1)
    max_depth: int | None = Field(default=None, ge=1)
    min_samples_leaf: int = Field(default=1, ge=1)
    max_features: Literal["sqrt", "log2"] | float = "sqrt"
    class_weight: Literal["balanced_subsample", "balanced"] | None = None
    n_jobs: int = -1

    @model_validator(mode="after")
    def _features(self) -> RFConfig:
        if isinstance(self.max_features, float) and not 0.0 < self.max_features <= 1.0:
            raise ValueError("max_features as a fraction must be in (0, 1]")
        return self


class XGBConfig(_Base):
    model_id: Literal["xgb"] = "xgb"
    objective: Literal["binary:logistic"] = "binary:logistic"
    n_estimators: int = Field(default=2000, ge=1)  # maximum boosting rounds
    early_stopping_rounds: int = Field(default=50, ge=1)  # placeholder until Phase 6
    max_depth: int = Field(default=6, ge=1, le=20)
    learning_rate: float = Field(default=0.05, gt=0, le=1)
    subsample: float = Field(default=1.0, gt=0, le=1)
    colsample_bytree: float = Field(default=1.0, gt=0, le=1)
    # : imbalance policy: 'neg_pos_ratio' -> scale_pos_weight = n_neg/n_pos from training labels; no sample
    # weights
    scale_pos_weight_policy: Literal["none", "neg_pos_ratio"] = "none"
    eval_metric: Literal["aucpr"] = "aucpr"
    tree_method: Literal["hist"] = "hist"
    device: Literal["cpu", "cuda"] = "cpu"
    n_jobs: int = -1


class NeuralTraining(StrictModel):
    optimizer: Literal["adam"] = "adam"
    lr: float = Field(default=1e-3, gt=0, le=1)
    weight_decay: float = Field(default=5e-4, ge=0)
    max_epochs: int = Field(default=200, ge=1)  # placeholder until Phase 6
    patience: int = Field(default=20, ge=1)  # placeholder until Phase 6
    min_delta: float = Field(default=0.0, ge=0)
    batch_snapshots: int = Field(default=4, ge=1)  # snapshots per group; one optimizer step per epoch
    device: Literal["cpu", "cuda"] = "cpu"
    loss: Literal["weighted_bce"] = "weighted_bce"


class MLPConfig(_Base):
    model_id: Literal["mlp"] = "mlp"
    in_dim: int = Field(ge=1)
    hidden_dim: int = Field(default=64, ge=1)
    num_layers: Literal[2] = 2  # hidden layers replacing the message-passing layers (MODEL_DESIGN §2)
    activation: Literal["relu"] = "relu"
    dropout: float = Field(default=0.2, ge=0, lt=1)
    training: NeuralTraining = NeuralTraining()


class GNNConfig(_Base):
    model_id: Literal["sage", "dirsage"]
    in_dim: int = Field(ge=1)
    hidden_dim: int = Field(default=64, ge=1)
    num_layers: Literal[2] = 2
    activation: Literal["relu"] = "relu"
    dropout: float = Field(default=0.2, ge=0, lt=1)
    aggregation: Literal["mean"] = "mean"
    training: NeuralTraining = NeuralTraining()


ModelConfigT = RFConfig | XGBConfig | MLPConfig | GNNConfig


def config_for(model_id: str, **kwargs: Any) -> ModelConfigT:
    if model_id == "rf":
        return RFConfig(**kwargs)
    if model_id == "xgb":
        return XGBConfig(**kwargs)
    if model_id == "mlp":
        return MLPConfig(**kwargs)
    if model_id in ("sage", "dirsage"):
        return GNNConfig.model_validate({"model_id": model_id, **kwargs})
    raise ValueError(f"not a Phase 4 baseline: {model_id!r} (Phase 5 models are not implemented)")


def check_in_search_space(model_id: str, params: dict[str, Any]) -> None:
    """Refuse HPO parameters outside the approved search space."""
    space = SEARCH_SPACES.get(model_id)
    if space is None:
        raise ValueError(f"no approved search space for {model_id!r}")
    for name, value in params.items():
        if name not in space:
            raise ValueError(f"{model_id}: {name!r} is not an approved HPO dimension")
        if value not in space[name]:
            raise ValueError(f"{model_id}: {name}={value!r} is outside the approved values {space[name]}")
