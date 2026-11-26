"""Fold-local feature standardisation (label-free graph-context preprocessing).

* One scaler per (fold, feature set), fitted on **all** nodes (labelled and unknown) of the fold's training
  snapshots only. Labels are never used. Validation, perturbed graphs and the locked test period never refit
  it.
* Statistics in float64 (population variance, ddof = 0); model-ready output float32.
* Constant-in-training features (variance 0) are mapped to 0 everywhere and listed.
* NaN/Inf are checked before and after the transform (fail closed).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.errors import IntegrityError

__all__ = ["FeatureScaler", "fit_feature_scaler", "population_hash"]


def population_hash(ids: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(np.sort(np.asarray(ids, dtype=np.int64))).tobytes()
    ).hexdigest()


def _array_hash(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class FeatureScaler:
    fold: str
    feature_set: str
    columns: tuple[int, ...]
    train_steps: tuple[int, int]
    n_fit: int
    fit_population_sha256: str
    mean: np.ndarray
    var: np.ndarray
    constant: np.ndarray
    dataset_manifest_sha256: str

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.var)

    @property
    def scaler_hash(self) -> str:
        return config_hash(
            {"meta": self.summary(include_hash=False), "stats": _array_hash(self.mean, self.var)}
        )

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.columns):
            raise IntegrityError(f"feature matrix has shape {x.shape}; expected (*, {len(self.columns)})")
        if not np.isfinite(x).all():
            raise IntegrityError("non-finite feature values before scaling")
        std = np.where(self.constant, 1.0, self.std)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):  # checked explicitly below
            z = (x - self.mean) / std
        z[:, self.constant] = 0.0
        if not np.isfinite(z).all():
            raise IntegrityError("non-finite feature values after scaling")
        out: npt.NDArray[np.float32] = z.astype(np.float32)
        return out

    def transform64(self, x: np.ndarray) -> np.ndarray:
        """float64 output, used for proxy similarities (same statistics as :meth:`transform`)."""
        x = np.asarray(x, dtype=np.float64)
        std = np.where(self.constant, 1.0, self.std)
        z = (x - self.mean) / std
        z[:, self.constant] = 0.0
        out: npt.NDArray[np.float64] = z
        return out

    def summary(self, *, include_hash: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "fold": self.fold,
            "feature_set": self.feature_set,
            "feature_order_csv_columns": list(self.columns),
            "n_features": len(self.columns),
            "train_steps": list(self.train_steps),
            "fit_population_count": self.n_fit,
            "fit_population_sha256": self.fit_population_sha256,
            "fit_population": "all nodes (labelled and unknown) of the training snapshots; labels unused",
            "constant_feature_policy": "variance 0 in training -> output 0",
            "constant_features": int(self.constant.sum()),
            "dtype_statistics": "float64",
            "dtype_output": "float32",
            "ddof": 0,
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "statistics_sha256": _array_hash(self.mean, self.var),
        }
        if include_hash:
            out["scaler_hash"] = self.scaler_hash
        return out

    def full_record(self) -> dict[str, Any]:
        """Restricted record (includes per-feature mean and variance); stored outside version control."""
        return {**self.summary(), "mean": self.mean.tolist(), "var": self.var.tolist()}


def fit_feature_scaler(
    blocks: dict[int, tuple[np.ndarray, np.ndarray]],
    *,
    fold: str,
    feature_set: str,
    columns: tuple[int, ...],
    train_steps: tuple[int, int],
    dataset_manifest_sha256: str,
) -> FeatureScaler:
    """``blocks``: step -> (tx_ids, raw feature matrix). Only steps inside ``train_steps`` are used."""
    lo, hi = train_steps
    steps = [s for s in sorted(blocks) if lo <= s <= hi]
    if steps != list(range(lo, hi + 1)):
        raise IntegrityError(f"training blocks incomplete for steps {lo}-{hi}: have {steps}")
    x = np.vstack([np.asarray(blocks[s][1], dtype=np.float64) for s in steps])
    ids = np.concatenate([blocks[s][0] for s in steps])
    if not np.isfinite(x).all():
        raise IntegrityError("non-finite values in the scaler fit population")
    mean = x.mean(axis=0)
    var = x.var(axis=0)
    return FeatureScaler(
        fold=fold,
        feature_set=feature_set,
        columns=tuple(columns),
        train_steps=train_steps,
        n_fit=int(x.shape[0]),
        fit_population_sha256=population_hash(ids),
        mean=mean,
        var=var,
        constant=var == 0.0,
        dataset_manifest_sha256=dataset_manifest_sha256,
    )
