"""SP-DirSAGE shuffled-proxy permutations (D-29; MODEL_DESIGN §5.1).

pi_{s,t} = default_rng(derive_seed(model_seed, "sp", t)).permutation(n_t). Node v receives the complete proxy
vector of node pi[v] (joint permutation of all four dimensions). Within one snapshot only; no labels involved.
The same pi is used on the clean graph and on every perturbed version of the snapshot (the node order does not
change); on a perturbed graph the proxies are recomputed and normalised first, then permuted.

Availability masks always belong to the real active graph and are **not** permuted. A node can therefore carry
a proxy vector that implies "no in-neighbours" while its incoming channel is available, or the reverse. This
proxy-mask inconsistency is an intended property of the control and a documented limitation (T33).
"""

from __future__ import annotations

import hashlib

import numpy as np
import numpy.typing as npt

from elliptic_gnn.infrastructure.seeds import derive_seed

__all__ = ["apply_permutation", "permutation_hash", "sp_permutation"]


def sp_permutation(model_seed: int, step: int, n_nodes: int) -> tuple[np.ndarray, int]:
    seed = derive_seed(model_seed, "sp", step)
    return np.random.default_rng(seed).permutation(n_nodes).astype(np.int64), seed


def apply_permutation(proxies: np.ndarray, perm: np.ndarray) -> np.ndarray:
    if proxies.shape[0] != perm.size:
        raise ValueError("permutation length differs from the node count")
    out: npt.NDArray[np.float32] = np.asarray(proxies[perm], dtype=proxies.dtype)
    return out


def permutation_hash(perm: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(perm, dtype=np.int64).tobytes()).hexdigest()
