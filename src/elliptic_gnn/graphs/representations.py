"""Directed and undirected views derived from one immutable directed edge index.

* ``incoming_view``: edges as stored, ``source -> target``; aggregating at the target collects in-neighbours.
* ``outgoing_view``: the reversed index ``target -> source``; aggregating at the (new) target collects
  out-neighbours. The reversal is a computational view, not a new real connection.
* ``undirected_view``: for GraphSAGE. Every directed edge contributes both directions; duplicate pairs (e.g.
  from reciprocal u->v, v->u) are collapsed; no self-loops are added; output sorted by (source, target).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

__all__ = ["incoming_view", "outgoing_view", "undirected_corruption", "undirected_stats", "undirected_view"]


def incoming_view(edge_index: np.ndarray) -> np.ndarray:
    return edge_index


def outgoing_view(edge_index: np.ndarray) -> np.ndarray:
    return edge_index[::-1].copy()


def undirected_view(edge_index: np.ndarray) -> np.ndarray:
    if edge_index.size == 0:
        return np.zeros((2, 0), dtype=np.int64)
    both = np.hstack([edge_index, edge_index[::-1]])
    pairs = np.unique(both.T, axis=0)  # sorted lexicographically, duplicates removed
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    out: npt.NDArray[np.int64] = pairs.T.astype(np.int64)
    return out


def undirected_stats(edge_index: np.ndarray) -> dict[str, int]:
    u = undirected_view(edge_index)
    return {
        "directed_edges": int(edge_index.shape[1]),
        "undirected_arcs": int(u.shape[1]),
        "undirected_pairs": int(u.shape[1] // 2),
        "collapsed_reciprocal": int(2 * edge_index.shape[1] - u.shape[1]),
    }


def _pair_keys(edge_index: np.ndarray, n: int) -> np.ndarray:
    a = np.minimum(edge_index[0], edge_index[1])
    b = np.maximum(edge_index[0], edge_index[1])
    return np.unique(a * n + b)


def undirected_corruption(original: np.ndarray, perturbed: np.ndarray, n_nodes: int) -> float:
    """Fraction of original undirected pairs absent from the perturbed graph's undirected view."""
    orig = _pair_keys(original, n_nodes)
    if orig.size == 0:
        return 0.0
    pert = _pair_keys(perturbed, n_nodes)
    return float(np.setdiff1d(orig, pert, assume_unique=True).size / orig.size)
