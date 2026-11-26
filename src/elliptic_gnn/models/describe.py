"""Architecture and complexity accounting (BASELINE_MODELS.md §3/§7; PROPOSED_ARCHITECTURE.md §6)."""

from __future__ import annotations

from typing import Any

from torch import nn

from elliptic_gnn.models.config import DIRECTIONAL_IDS, FEATURE_DIMS, RFConfig, XGBConfig, canonical_model_id
from elliptic_gnn.models.gnn.directional import DirectionalNet, parameter_breakdown
from elliptic_gnn.models.gnn.networks import build_network, count_parameters

__all__ = ["FEATURE_DIMS", "NEURAL_IDS", "describe_model", "parameter_table"]

NEURAL_IDS = (
    "mlp",
    "sage",
    "dirsage",
    "dirsage_uniform",
    "dirsage_g",
    "ra_dirsage",
    "sp_dirsage",
    "ri_dirsage_g",
)

_DIRECTIONAL_ARCH = {
    "dirsage_uniform": (
        "masked-uniform fusion alpha_c = m_c / sum(m) of self/in/out channels (no gate parameters)"
    ),
    "dirsage_g": "gate g = W_g [z_self||z_in||z_out] + b_g; alpha = masked_softmax(g, [1, a_in, a_out])",
    "ra_dirsage": "gate g = W_g [z_self||z_in||z_out||r_v] + b_g with the 4 static proxies; masked softmax",
    "sp_dirsage": (
        "RA-DirSAGE network; proxies jointly permuted within each snapshot (derive_seed(seed,'sp',t))"
    ),
    "ri_dirsage_g": "Dir-SAGE-G with r_v concatenated to the node input; the gate sees no proxies",
}


def _network(model_id: str, d_in: int, hidden: int) -> nn.Module:
    if model_id in DIRECTIONAL_IDS:
        return DirectionalNet(model_id, d_in, hidden)
    return build_network(model_id, d_in, hidden)


def parameter_table(feature_set: str = "TX", hidden: int = 64) -> dict[str, dict[str, int]]:
    """Actual trainable parameters per neural model (total, message passing, gates, input projection)."""
    d_in = FEATURE_DIMS[feature_set]
    out: dict[str, dict[str, int]] = {}
    for mid in NEURAL_IDS:
        net = _network(mid, d_in, hidden)
        counts = count_parameters(net)
        row = {"total": counts["total"], "message_passing_layers": counts["message_passing_layers"]}
        if isinstance(net, DirectionalNet):
            b = parameter_breakdown(net)
            row["gates"] = sum(v for k, v in b.items() if k.endswith("_gate"))
            row["input_projection"] = b["input_projection"]
        else:
            row["gates"] = 0
            row["input_projection"] = d_in * hidden + hidden
        out[mid] = row
    return out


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
    model_id = canonical_model_id(model_id)
    if model_id in DIRECTIONAL_IDS:
        return _describe_directional(model_id)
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


def _describe_directional(model_id: str) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for fs, d in FEATURE_DIMS.items():
        for h in (64, 128):
            params[f"{fs}_d{h}"] = count_parameters(DirectionalNet(model_id, d, h))
    net = DirectionalNet(model_id, FEATURE_DIMS["TX"], 64)
    return {
        "model_id": model_id,
        "family": "neural (PyTorch / PyG scatter), directional aggregation",
        "layers": "input Linear -> 2 x [dropout, DirectionalLayer, ReLU] -> dropout -> Linear",
        "channels": (
            "z_self = W_self h_v, z_in = W_in mean_in, z_out "
            "= W_out mean_out (no bias); one bias after fusion"
        ),
        "fusion": _DIRECTIONAL_ARCH[model_id],
        "availability_mask": (
            "[1, in-degree > 0, out-degree > 0] of the active graph; masked channels weight 0"
        ),
        "proxy_route": net.proxy_route,
        "proxy_dim": 4 if net.uses_proxies else 0,
        "status": (
            "masked-uniform fusion control (E-UNI, D-69): 5 final-seed runs in the 265-run budget"
            if model_id == "dirsage_uniform"
            else "implemented (Phase 5); synthetic validation only"
        ),
        "output": "one logit per node (sigmoid only for probabilities)",
        "trainable_parameters": params,
        "layer_breakdown_TX_d64": parameter_breakdown(net),
    }
