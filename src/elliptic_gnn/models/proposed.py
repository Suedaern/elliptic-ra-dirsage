"""Phase 5 directional models behind the common baseline contract (PROPOSED_ARCHITECTURE.md,
CONTROLLED_ABLATION_MODELS.md).

* ``dirsage_g``      Dir-SAGE-G: gate over [z_self, z_in, z_out]; no proxies.
* ``ra_dirsage``     RA-DirSAGE (proposed): gate over [z_self, z_in, z_out, r_v]; aligned static proxies.
* ``sp_dirsage``     SP-DirSAGE: RA-DirSAGE's network fed proxies jointly permuted within each snapshot
                     (``derive_seed(model_seed, "sp", t)``); identical architecture and parameter count.
* ``ri_dirsage_g``   RI-DirSAGE-G: Dir-SAGE-G with r_v concatenated to the node input; the gate sees
                     no proxies.
* ``dirsage_uniform`` controlled masked-uniform fusion (no gate parameters); optional O-UNI, not in
                     the budget.

Training, early stopping, checkpoints and prediction artefacts are the Phase 4 ones (:class:`NeuralBaseline`).
Proxies are the fold's static, label-free, training-normalised proxies (Phase 3 policy); the model never fits
or recomputes them. Gate diagnostics are produced only on request (:meth:`DirectionalModel.gate_diagnostics`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.models.baselines import NeuralBaseline
from elliptic_gnn.models.config import DirectionalConfig
from elliptic_gnn.models.data import FoldData, SnapshotData, Split
from elliptic_gnn.models.gnn.diagnostics import GateDiagnostics
from elliptic_gnn.models.gnn.directional import DirectionalNet, parameter_breakdown
from elliptic_gnn.models.proxy_inputs import sp_shuffle
from elliptic_gnn.training.authorization import assert_fold_allowed
from elliptic_gnn.training.engine import iter_batches, resolve_device

__all__ = ["DirectionalModel"]


class DirectionalModel(NeuralBaseline):
    config: DirectionalConfig
    net: DirectionalNet

    def __init__(self, config: DirectionalConfig) -> None:
        super().__init__(config)
        self.permutation_hashes: dict[int, str] = {}

    def _build(self) -> DirectionalNet:
        c = self.config
        return DirectionalNet(c.model_id, c.in_dim, c.hidden_dim, c.num_layers, c.dropout, c.proxy_dim)

    def _check_fold(self, fold: FoldData) -> None:
        if fold.feature_set != self.config.feature_set:
            raise IntegrityError(
                f"{self.model_id} is configured for {self.config.feature_set}; "
                f"the fold provides {fold.feature_set}"
            )
        super()._check_fold(fold)
        if self.config.uses_proxies and (not fold.has_proxies or fold.proxy_scaler is None):
            raise IntegrityError(f"{self.model_id} needs proxies normalised with the fold's proxy scaler")

    def model_inputs(self, fold: FoldData, split: Split) -> tuple[SnapshotData, ...]:
        snaps = fold.split(split)
        if self.config.proxy_mode == "gate_shuffled":
            snaps, hashes = sp_shuffle(snaps, self.config.seed)
            self.permutation_hashes.update(hashes)
        return snaps

    def _meta(self, fold: FoldData) -> dict[str, str]:
        meta = {"graph": self.graph, "proxy_mode": self.config.proxy_mode, "fusion": self.config.fusion}
        if fold.proxy_scaler_hash is not None:
            meta["proxy_scaler_hash"] = fold.proxy_scaler_hash
        return meta

    @torch.no_grad()
    def gate_diagnostics(self, fold: FoldData, split: Split) -> GateDiagnostics:
        """Per-node, per-layer fusion weights and availability masks (inference mode; dropout off)."""
        assert_fold_allowed(fold, inference=True)
        self._check_fold(fold)
        if self.config.fusion == "sum":  # pragma: no cover - no Phase 5 model uses sum fusion
            raise IntegrityError("sum fusion has no fusion weights")
        device = resolve_device(self.config.training.device)
        self.net.to(device).eval()
        snaps = self.model_inputs(fold, split)
        steps, ids, masks = [], [], []
        alphas: list[list[np.ndarray]] = [[] for _ in range(self.config.num_layers)]
        for b in iter_batches(
            snaps,
            self.config.training.batch_snapshots,
            self.graph,
            device,
            with_proxies=self.net.uses_proxies,
        ):
            proxies = b.proxies if self.net.uses_proxies else None
            _, trace = self.net(b.x, b.edge_index, proxies, return_gates=True)
            masks.append(trace.mask.cpu().numpy())
            for i, a in enumerate(trace.alphas):
                alphas[i].append(a.double().cpu().numpy())
            part = [s for s in snaps if s.step in b.steps]
            steps.append(np.concatenate([np.full(s.n_nodes, s.step, dtype=np.int64) for s in part]))
            ids.append(np.concatenate([s.tx_ids for s in part]))
        return GateDiagnostics(
            model_id=self.model_id,
            fusion=self.config.fusion,
            steps=np.concatenate(steps),
            node_ids=np.concatenate(ids),
            mask=np.concatenate(masks),
            alphas=np.stack([np.concatenate(a) for a in alphas]),
        )

    def complexity(self) -> dict[str, Any]:
        return {
            **super().complexity(),
            "parameter_breakdown": parameter_breakdown(self.net),
            "fusion": self.config.fusion,
            "proxy_mode": self.config.proxy_mode,
            "feature_set": self.config.feature_set,
            "network_input_dim": self.config.in_dim
            + (self.config.proxy_dim if self.config.proxy_mode == "input_aligned" else 0),
        }
