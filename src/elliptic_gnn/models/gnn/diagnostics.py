"""Gate diagnostics (GATE_DIAGNOSTICS.md; SAP §10). Descriptive only.

Fusion weights describe how a fitted model mixed its self / incoming / outgoing channels for a node. They are
not causal feature importances and not verified reliability scores. Nodes whose channels are masked have
weights that are fixed by construction (an isolated node always has alpha = (1, 0, 0)), so every summary is
also reported per availability pattern.

Entropy: H = -sum_c alpha_c log alpha_c over the available channels (0 log 0 = 0). Its maximum depends on the
number k of available channels (log k), so the normalised entropy H / log k is reported for k >= 2 only; for k
= 1 the entropy is 0 by construction and such nodes are counted, not averaged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from elliptic_gnn.errors import IntegrityError

__all__ = ["PATTERNS", "GateDiagnostics", "gate_entropy"]

CHANNELS = ("self", "in", "out")
#: availability pattern label -> mask (self, in, out)
PATTERNS = {
    "self_only": (True, False, False),
    "self_in": (True, True, False),
    "self_out": (True, False, True),
    "self_in_out": (True, True, True),
}


def gate_entropy(alpha: npt.NDArray[np.float64], mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.float64]:
    """Per-node entropy over available channels (natural log)."""
    a = np.where(mask, alpha, 1.0)  # log(1) = 0 for masked channels
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(mask & (alpha > 0), -alpha * np.log(a), 0.0)
    out: npt.NDArray[np.float64] = terms.sum(axis=1)
    return out


@dataclass(frozen=True)
class GateDiagnostics:
    model_id: str
    fusion: str
    steps: npt.NDArray[np.int64]
    node_ids: npt.NDArray[np.int64]
    mask: npt.NDArray[np.bool_]  # (n, 3)
    alphas: npt.NDArray[np.float64]  # (L, n, 3)

    def __post_init__(self) -> None:
        n = self.node_ids.size
        if self.mask.shape != (n, 3) or self.alphas.ndim != 3 or self.alphas.shape[1:] != (n, 3):
            raise IntegrityError("gate diagnostics arrays have inconsistent shapes")

    def validate(self, *, atol: float = 1e-6) -> dict[str, Any]:
        """Masked channels exactly 0, weights in [0, 1], sums 1, isolated nodes (1, 0, 0)."""
        a, m = self.alphas, self.mask[None, :, :]
        masked_zero = bool(np.all(a[~np.broadcast_to(m, a.shape)] == 0.0))
        in_range = bool(np.all((a >= 0) & (a <= 1 + atol)))
        sums = float(np.max(np.abs(a.sum(axis=2) - 1.0))) if a.size else 0.0
        iso = ~self.mask[:, 1] & ~self.mask[:, 2]
        iso_ok = bool(np.all(a[:, iso, 0] == 1.0)) if iso.any() else True
        finite = bool(np.isfinite(a).all())
        return {
            "masked_channels_exactly_zero": masked_zero,
            "weights_in_unit_interval": in_range,
            "max_abs_sum_deviation": sums,
            "sums_to_one": sums <= atol,
            "isolated_nodes": int(iso.sum()),
            "isolated_nodes_self_weight_one": iso_ok,
            "finite": finite,
            "passed": masked_zero and in_range and sums <= atol and iso_ok and finite,
        }

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model_id": self.model_id,
            "fusion": self.fusion,
            "nodes": int(self.node_ids.size),
            "note": "descriptive fusion weights; not causal importances or verified reliability scores",
            "layers": [],
        }
        k = self.mask.sum(axis=1)
        patterns = {name: np.all(self.mask == np.array(p), axis=1) for name, p in PATTERNS.items()}
        out["availability_patterns"] = {name: int(sel.sum()) for name, sel in patterns.items()}
        for layer, a in enumerate(self.alphas, start=1):
            ent = gate_entropy(a, self.mask)
            multi = k >= 2
            norm = ent[multi] / np.log(k[multi]) if multi.any() else np.zeros(0)
            channels = {}
            for c, name in enumerate(CHANNELS):
                v = a[:, c]
                channels[name] = {
                    "mean": float(v.mean()),
                    "median": float(np.median(v)),
                    "std": float(v.std()),
                    "mean_when_available": float(v[self.mask[:, c]].mean())
                    if self.mask[:, c].any()
                    else None,
                }
            by_pattern = {
                name: ({ch: float(a[sel, c].mean()) for c, ch in enumerate(CHANNELS)} if sel.any() else None)
                for name, sel in patterns.items()
            }
            iso = patterns["self_only"]
            out["layers"].append(
                {
                    "layer": layer,
                    "channels": channels,
                    "mean_weight_by_availability_pattern": by_pattern,
                    "entropy_mean_k_ge_2": float(ent[multi].mean()) if multi.any() else None,
                    "normalised_entropy_mean_k_ge_2": float(norm.mean()) if norm.size else None,
                    "normalised_entropy_by_k": {
                        str(kk): float((ent[k == kk] / np.log(kk)).mean()) for kk in (2, 3) if np.any(k == kk)
                    },
                    "nodes_with_single_available_channel": int((~multi).sum()),
                    "isolated_nodes_max_abs_self_weight_deviation": (
                        float(np.max(np.abs(a[iso, 0] - 1.0))) if iso.any() else None
                    ),
                }
            )
        return out
