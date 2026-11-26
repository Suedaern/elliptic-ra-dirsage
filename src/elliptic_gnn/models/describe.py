"""Architecture and complexity accounting for the Phase 4 baselines (BASELINE_MODELS.md §6)."""

from __future__ import annotations

from typing import Any

from elliptic_gnn.models.config import RFConfig, XGBConfig
from elliptic_gnn.models.gnn.networks import build_network, count_parameters

__all__ = ["FEATURE_DIMS", "describe_model"]

FEATURE_DIMS = {"TX": 21, "LOCAL": 93, "FULL": 165}

_ARCH = {
    "mlp": {"aggregation": "none (Linear hidden layers)", "input_representation": "node features only"},
    "sage": {
        "aggregation": "mean over undirected neighbours (PyG SAGEConv, root weight)",
        "input_representation": "fold-normalised features + undirected edge index",
    },
    "dirsage": {
        "aggregation": "separate means over in- and out-neighbours; sum fusion with self transform",
        "input_representation": "fold-normalised features + directed edge index",
    },
}


def describe_model(model_id: str) -> dict[str, Any]:
    if model_id == "rf":
        c = RFConfig()
        return {
            "model_id": "rf",
            "family": "tabular (scikit-learn RandomForestClassifier)",
            "n_estimators": c.n_estimators,
            "max_depth": c.max_depth,
            "hpo_dimensions": ["max_features", "min_samples_leaf", "class_weight"],
            "input_representation": "labelled training nodes' features (no graph)",
            "output": "probability of class 1 (illicit) via classes_",
            "complexity_note": "tree statistics after fitting; not comparable to neural parameter counts",
        }
    if model_id == "xgb":
        x = XGBConfig()
        return {
            "model_id": "xgb",
            "family": "tabular (XGBoost XGBClassifier)",
            "objective": x.objective,
            "max_rounds": x.n_estimators,
            "early_stopping": f"{x.early_stopping_rounds} rounds on validation {x.eval_metric}",
            "tree_method": x.tree_method,
            "device_policy": "explicit cpu or cuda; no silent fallback",
            "input_representation": "labelled training nodes' features (no graph)",
            "output": "probability of class 1",
        }
    params = {}
    for fs, d in FEATURE_DIMS.items():
        for h in (64, 128):
            params[f"{fs}_d{h}"] = count_parameters(build_network(model_id, d, h))
    return {
        "model_id": model_id,
        "family": "neural (PyTorch / PyG)",
        "layers": "input Linear -> 2 x [dropout, layer, ReLU] -> dropout -> Linear",
        "activation": "ReLU",
        "dropout": "before each hidden layer and the output layer",
        "output": "one logit per node (sigmoid only for probabilities)",
        **_ARCH[model_id],
        "trainable_parameters": params,
    }
