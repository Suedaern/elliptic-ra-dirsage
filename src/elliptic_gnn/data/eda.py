"""Development-only exploratory data analysis (steps 1-34). Aggregates only; no test-period statistics.

The input must be a :class:`DevelopmentView`; the function refuses anything else, so test rows cannot enter.
Results are descriptive and are not used for feature selection or architecture changes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from elliptic_gnn.config.protocol import TxFeatureMapping
from elliptic_gnn.data.access import DevelopmentView
from elliptic_gnn.data.feature_mapping import feature_columns
from elliptic_gnn.errors import TestAccessDenied

__all__ = ["development_eda"]


def _summary(x: np.ndarray) -> dict[str, float]:
    if x.size == 0:
        return {}
    q = np.quantile(x, [0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0])
    return {
        "mean": float(x.mean()),
        "min": float(q[0]),
        "p25": float(q[1]),
        "median": float(q[2]),
        "p75": float(q[3]),
        "p90": float(q[4]),
        "p99": float(q[5]),
        "max": float(q[6]),
    }


def development_eda(view: DevelopmentView, tx: TxFeatureMapping) -> dict[str, Any]:
    if not isinstance(view, DevelopmentView) or view.max_step >= 35:
        raise TestAccessDenied("UNAUTHORIZED_EVALUATION", "EDA accepts only a development view (steps 1-34)")
    f, c, e = view.features, view.classes, view.edges
    if int(f["c1"].max()) > view.max_step:
        raise TestAccessDenied("UNAUTHORIZED_EVALUATION", "development view contains locked-period rows")
    lab = c.set_index("txId")["class"]
    cls = f["c0"].map(lab)
    per_step = []
    step_of = pd.Series(f["c1"].to_numpy(), index=f["c0"].to_numpy())
    e_step = e["src"].map(step_of)
    for t, g in f.groupby("c1"):
        ct = cls.loc[g.index]
        n = len(g)
        n_e = int((e_step == t).sum())
        n_ill, n_lic = int((ct == "1").sum()), int((ct == "2").sum())
        per_step.append(
            {
                "step": int(t),
                "transactions": n,
                "illicit": n_ill,
                "licit": n_lic,
                "unknown": int((ct == "unknown").sum()),
                "edges": n_e,
                "edge_density": n_e / (n * (n - 1)) if n > 1 else 0.0,
                "illicit_share_of_labelled": n_ill / (n_ill + n_lic) if n_ill + n_lic else None,
            }
        )
    n_ill = int((cls == "1").sum())
    n_lic = int((cls == "2").sum())
    n_unk = int((cls == "unknown").sum())
    outdeg = e.groupby("src").size().reindex(f["c0"], fill_value=0).to_numpy()
    indeg = e.groupby("dst").size().reindex(f["c0"], fill_value=0).to_numpy()
    sets = {}
    for name in ("TX", "LOCAL", "FULL"):
        cols = [f"c{k}" for k in feature_columns(name, tx)]
        x = f[cols].to_numpy(dtype=np.float64)
        sd = x.std(axis=0)
        sets[name] = {
            "dimensionality": len(cols),
            "nan": int(np.isnan(x).sum()),
            "inf": int(np.isinf(x).sum()),
            "constant_features": int((sd == 0).sum()),
            "near_constant_features_sd_lt_1e-6": int((sd < 1e-6).sum()),
            "feature_mean_abs_max": float(np.abs(x.mean(axis=0)).max()),
            "feature_sd_min": float(sd.min()),
            "feature_sd_max": float(sd.max()),
            "distinct_values_median": float(np.median([np.unique(x[:, j]).size for j in range(x.shape[1])])),
        }
    return {
        "schema_id": "development-eda/v1",
        "scope": "development period only (time steps 1-34); no test-period statistics",
        "steps": [int(f["c1"].min()), int(f["c1"].max())],
        "totals": {
            "transactions": len(f),
            "illicit": n_ill,
            "licit": n_lic,
            "unknown": n_unk,
            "labelled": n_ill + n_lic,
            "edges_within_development": len(e),
        },
        "ratios": {
            "labelled_fraction": (n_ill + n_lic) / len(f),
            "unlabelled_fraction": n_unk / len(f),
            "illicit_to_licit": n_ill / n_lic if n_lic else None,
            "illicit_share_of_labelled": n_ill / (n_ill + n_lic) if n_ill + n_lic else None,
        },
        "per_step": per_step,
        "degree": {
            "in": _summary(indeg.astype(float)),
            "out": _summary(outdeg.astype(float)),
            "isolated_transactions": int(((indeg == 0) & (outdeg == 0)).sum()),
            "no_in_edges": int((indeg == 0).sum()),
            "no_out_edges": int((outdeg == 0).sum()),
        },
        "feature_sets": sets,
        "m1_development_distribution": {
            "note": "means and SDs over development rows only; values near 0/1 are consistent with, "
            "not proof of, a dataset-wide z-score",
            "abs_mean_max_over_features_2_166": float(np.abs(f.iloc[:, 2:].mean().to_numpy()).max()),
            "sd_min_over_features_2_166": float(f.iloc[:, 2:].std().min()),
            "sd_max_over_features_2_166": float(f.iloc[:, 2:].std().max()),
        },
    }
