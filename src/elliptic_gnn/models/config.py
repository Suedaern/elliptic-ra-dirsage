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
    "DIRECTIONAL_IDS",
    "FEATURE_DIMS",
    "MODEL_ALIASES",
    "PHASE5_IDS",
    "PROXY_DIM",
    "SEARCH_SPACES",
    "DirectionalConfig",
    "GNNConfig",
    "MLPConfig",
    "NeuralTraining",
    "RFConfig",
    "XGBConfig",
    "canonical_model_id",
    "check_in_search_space",
    "config_for",
]

BASELINE_IDS = ("rf", "xgb", "mlp", "sage", "dirsage")
# : Phase 5 models (MODEL_DESIGN §1.1, mandatory) and the controlled masked-uniform fusion mode (optional
# O-UNI).
PHASE5_IDS = ("dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage")
DIRECTIONAL_IDS = (*PHASE5_IDS, "dirsage_uniform")
#: Hyphenated spellings accepted at the CLI / factory and mapped to the canonical protocol IDs.
MODEL_ALIASES = {
    "dir-sage-g": "dirsage_g",
    "ra-dirsage": "ra_dirsage",
    "ri-dirsage-g": "ri_dirsage_g",
    "sp-dirsage": "sp_dirsage",
    "dirsage-uniform": "dirsage_uniform",
}
FEATURE_DIMS = {"TX": 21, "LOCAL": 93, "FULL": 165}
PROXY_DIM = 4

_NEURAL_SPACE: dict[str, list[Any]] = {
    "hidden_dim": [32, 64, 128],
    "lr": [3e-4, 1e-3, 3e-3],
    "dropout": [0.0, 0.2, 0.5],
    "weight_decay": [0.0, 1e-4, 5e-4, 1e-3],  # 5e-4 only through the anchor candidate (D-89)
}

#: Approved HPO dimensions (FAZ 6C, D-89): the frozen candidate lists in
#: ``configs/experiments/hpo_candidates_final.yaml`` draw only from these values. Epochs and patience are
#: fixed (300 / 25), not dimensions; the ``NeuralTraining`` defaults below remain generic library defaults
#: and the frozen experiment configurations always set them explicitly.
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
    "mlp": dict(_NEURAL_SPACE),
    "sage": dict(_NEURAL_SPACE),
    "dirsage": dict(_NEURAL_SPACE),
    # shared GNN list (EXPERIMENT_MATRIX §3); RI and SP inherit RA's selected configuration (no own search)
    "dirsage_g": dict(_NEURAL_SPACE),
    "ra_dirsage": dict(_NEURAL_SPACE),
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
    # 'sklearn_ap': exact scikit-learn AP via a custom metric and an exact-value early-stopping callback
    # (D-63);
    # 'aucpr': XGBoost's built-in PR-area estimate (Phase 4 behaviour, kept selectable)
    eval_metric: Literal["sklearn_ap", "aucpr"] = "sklearn_ap"
    tree_method: Literal["hist"] = "hist"
    device: Literal["cpu", "cuda"] = "cpu"
    n_jobs: int = -1


class NeuralTraining(StrictModel):
    optimizer: Literal["adam"] = "adam"
    lr: float = Field(default=1e-3, gt=0, le=1)
    weight_decay: float = Field(default=5e-4, ge=0)
    max_epochs: int = Field(default=200, ge=1)  # library default; frozen experiments set 300 explicitly
    patience: int = Field(default=20, ge=1)  # library default; frozen experiments set 25 explicitly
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


# : proxy route per directional model: where the four-dimensional proxy vector r_v enters (MODEL_DESIGN
# §3-§5.1)
PROXY_MODES: dict[str, str] = {
    "dirsage_uniform": "none",
    "dirsage_g": "none",
    "ra_dirsage": "gate_aligned",
    "sp_dirsage": "gate_shuffled",
    "ri_dirsage_g": "input_aligned",
}
FUSIONS: dict[str, str] = {
    "dirsage_uniform": "uniform",
    "dirsage_g": "gate",
    "ra_dirsage": "gate",
    "sp_dirsage": "gate",
    "ri_dirsage_g": "gate",
}


class DirectionalConfig(_Base):
    """Phase 5 directional models. ``in_dim`` is the base feature dimension of ``feature_set`` (proxies
    excluded;
    RI-DirSAGE-G adds the 4 proxy columns itself). Proxy mode and fusion are fixed by the model ID."""

    model_id: Literal["dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage", "dirsage_uniform"]
    feature_set: Literal["TX", "LOCAL", "FULL"] = "TX"
    in_dim: int = Field(ge=1)
    hidden_dim: int = Field(default=64, ge=1)
    num_layers: Literal[2] = 2
    activation: Literal["relu"] = "relu"
    dropout: float = Field(default=0.2, ge=0, lt=1)
    aggregation: Literal["mean"] = "mean"
    proxy_dim: Literal[4] = 4
    proxy_mode: Literal["none", "gate_aligned", "gate_shuffled", "input_aligned"]
    fusion: Literal["sum", "uniform", "gate"]
    training: NeuralTraining = NeuralTraining()

    @model_validator(mode="before")
    @classmethod
    def _defaults(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("model_id") in PROXY_MODES:
            data = dict(data)
            data.setdefault("proxy_mode", PROXY_MODES[data["model_id"]])
            data.setdefault("fusion", FUSIONS[data["model_id"]])
        return data

    @model_validator(mode="after")
    def _consistent(self) -> DirectionalConfig:
        if self.in_dim != FEATURE_DIMS[self.feature_set]:
            raise ValueError(
                f"in_dim {self.in_dim} does not match feature set {self.feature_set} "
                f"({FEATURE_DIMS[self.feature_set]} features)"
            )
        if self.proxy_mode != PROXY_MODES[self.model_id]:
            raise ValueError(
                f"{self.model_id} requires proxy_mode {PROXY_MODES[self.model_id]!r}, got {self.proxy_mode!r}"
            )
        if self.fusion != FUSIONS[self.model_id]:
            raise ValueError(
                f"{self.model_id} requires fusion {FUSIONS[self.model_id]!r}, got {self.fusion!r}"
            )
        return self

    @property
    def uses_proxies(self) -> bool:
        return self.proxy_mode != "none"


ModelConfigT = RFConfig | XGBConfig | MLPConfig | GNNConfig | DirectionalConfig


def canonical_model_id(model_id: str) -> str:
    return MODEL_ALIASES.get(model_id, model_id)


def config_for(model_id: str, **kwargs: Any) -> ModelConfigT:
    model_id = canonical_model_id(model_id)
    if model_id == "rf":
        return RFConfig(**kwargs)
    if model_id == "xgb":
        return XGBConfig(**kwargs)
    if model_id == "mlp":
        return MLPConfig(**kwargs)
    if model_id in ("sage", "dirsage"):
        return GNNConfig.model_validate({"model_id": model_id, **kwargs})
    if model_id in DIRECTIONAL_IDS:
        return DirectionalConfig.model_validate({"model_id": model_id, **kwargs})
    raise ValueError(f"unknown model ID {model_id!r}")


def check_in_search_space(model_id: str, params: dict[str, Any]) -> None:
    """Refuse HPO parameters outside the approved search space."""
    space = SEARCH_SPACES.get(canonical_model_id(model_id))
    if space is None:
        raise ValueError(f"no approved search space for {model_id!r}")
    for name, value in params.items():
        if name not in space:
            raise ValueError(f"{model_id}: {name!r} is not an approved HPO dimension")
        if value not in space[name]:
            raise ValueError(f"{model_id}: {name}={value!r} is outside the approved values {space[name]}")
