"""Label-free neighbourhood descriptors ("reliability proxies") for RA-DirSAGE.

r_v = [log1p(d_in), log1p(d_out), s_in, s_out], computed per snapshot on the **active** graph (clean or
perturbed) from the fold-standardised features of the **active** feature set. s_in (s_out) is the mean cosine
similarity between x_v and its in- (out-) neighbours. These are descriptors, not validated reliability scores.

Numerical conventions:
* a pair with a zero-norm vector (||x|| <= 1e-12) gets similarity 0 (counted);
* cosine values are clipped to [-1, 1];
* an empty neighbourhood gets s = 0 as a placeholder; the availability mask distinguishes it from a true 0.

Normalisation (ProxyScaler, fitted on clean training snapshots of the fold only):
* degree components over all training nodes;
* each similarity component over training nodes that have that neighbourhood;
* after the transform, unavailable similarities are set to the neutral value 0; masks are kept separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.errors import IntegrityError

__all__ = ["EPS_NORM", "ProxyScaler", "RawProxies", "compute_raw_proxies", "fit_proxy_scaler"]

EPS_NORM = 1e-12
NAMES = ("log1p_in_degree", "log1p_out_degree", "mean_cosine_in", "mean_cosine_out")


@dataclass(frozen=True)
class RawProxies:
    values: np.ndarray  # float64 (n, 4)
    incoming_available: np.ndarray  # bool (n,)
    outgoing_available: np.ndarray  # bool (n,)
    zero_norm_pairs: int


def compute_raw_proxies(x: np.ndarray, edge_index: np.ndarray, n_nodes: int) -> RawProxies:
    """``x``: standardised features (n, d) of the active feature set; ``edge_index``: active graph."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape[0] != n_nodes:
        raise IntegrityError("feature rows do not match the node count")
    src, dst = (edge_index[0], edge_index[1]) if edge_index.size else (np.zeros(0, np.int64),) * 2
    indeg = np.bincount(dst, minlength=n_nodes).astype(np.float64)
    outdeg = np.bincount(src, minlength=n_nodes).astype(np.float64)
    norms = np.linalg.norm(x, axis=1)
    cos = np.zeros(src.size, dtype=np.float64)
    zero_pairs = 0
    if src.size:
        valid = (norms[src] > EPS_NORM) & (norms[dst] > EPS_NORM)
        zero_pairs = int((~valid).sum())
        num = np.einsum("ij,ij->i", x[src[valid]], x[dst[valid]])
        cos[valid] = np.clip(num / (norms[src[valid]] * norms[dst[valid]]), -1.0, 1.0)
    s_in = np.divide(
        np.bincount(dst, weights=cos, minlength=n_nodes), indeg, out=np.zeros(n_nodes), where=indeg > 0
    )
    s_out = np.divide(
        np.bincount(src, weights=cos, minlength=n_nodes), outdeg, out=np.zeros(n_nodes), where=outdeg > 0
    )
    values = np.column_stack([np.log1p(indeg), np.log1p(outdeg), s_in, s_out])
    if not np.isfinite(values).all():
        raise IntegrityError("non-finite proxy values")
    return RawProxies(values, indeg > 0, outdeg > 0, zero_pairs)


@dataclass(frozen=True)
class ProxyScaler:
    fold: str
    feature_set: str
    train_steps: tuple[int, int]
    mean: np.ndarray  # (4,)
    std: np.ndarray  # (4,), 1.0 where the fitted SD is 0
    n_fit: tuple[int, int, int, int]

    @property
    def scaler_hash(self) -> str:
        return config_hash(self.summary(include_hash=False))

    def transform(self, raw: RawProxies) -> np.ndarray:
        z = (raw.values - self.mean) / self.std
        z[~raw.incoming_available, 2] = 0.0
        z[~raw.outgoing_available, 3] = 0.0
        if not np.isfinite(z).all():
            raise IntegrityError("non-finite normalised proxies")
        out: npt.NDArray[np.float32] = z.astype(np.float32)
        return out

    def summary(self, *, include_hash: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "fold": self.fold,
            "feature_set": self.feature_set,
            "train_steps": list(self.train_steps),
            "components": list(NAMES),
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
            "fit_counts": list(self.n_fit),
            "fit_population": "clean training snapshots; degrees: all nodes; "
            "similarities: nodes with that neighbourhood",
            "missing_similarity_after_transform": 0.0,
        }
        if include_hash:
            out["proxy_scaler_hash"] = self.scaler_hash
        return out


def fit_proxy_scaler(
    raws: list[RawProxies], *, fold: str, feature_set: str, train_steps: tuple[int, int]
) -> ProxyScaler:
    """Fit on the clean training snapshots of one fold (pass only those)."""
    v = np.vstack([r.values for r in raws])
    inc = np.concatenate([r.incoming_available for r in raws])
    out = np.concatenate([r.outgoing_available for r in raws])
    cols = [v[:, 0], v[:, 1], v[inc, 2], v[out, 3]]
    if any(c.size == 0 for c in cols):
        raise IntegrityError("empty proxy fit population")
    mean = np.array([c.mean() for c in cols])
    sd = np.array([c.std() for c in cols])
    sd = np.where(sd > 0, sd, 1.0)
    return ProxyScaler(fold, feature_set, train_steps, mean, sd, tuple(int(c.size) for c in cols))  # type: ignore[arg-type]
