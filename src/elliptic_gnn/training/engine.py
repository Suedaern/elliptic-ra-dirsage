"""Shared neural training engine (MLP, GraphSAGE, Dir-SAGE and the Phase 5 directional models).

Phase 5: networks with ``uses_proxies = True`` receive the snapshots' normalised proxy matrices, stacked in
the same disjoint-union order as the features (``Batch.proxies``); every other network is called exactly as in
Phase 4.

Loss reduction (TRAINING_ENGINE.md): full-batch semantics over the disjoint union of the fold's training
snapshots. Snapshots are processed in groups of ``batch_snapshots`` (disjoint unions with node offsets, no
cross-snapshot edges); each group contributes ``sum(weighted BCE over its labelled nodes) / N_labelled_train``
and gradients are accumulated, so one optimizer step per epoch equals the gradient of the node-level mean over
all labelled training nodes. A group without labelled nodes contributes nothing. A fold without labelled
training nodes is an error. Epoch loss is reported as the same node-level mean (never an unweighted mean of
snapshot means).

Early stopping: validation AP pooled over the labelled nodes of all validation snapshots (unknown excluded).
Improvement means AP > best + min_delta; ties keep the earlier epoch. The best state dict is restored at the
end.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import Tensor, nn

from elliptic_gnn.errors import EllipticGNNError, IntegrityError
from elliptic_gnn.models.config import NeuralTraining
from elliptic_gnn.models.data import SnapshotData

__all__ = [
    "EpochRecord",
    "TrainingFailureError",
    "TrainingResult",
    "compute_pos_weight",
    "forward_batch",
    "iter_batches",
    "predict_logits",
    "resolve_device",
    "train_network",
    "uses_proxies",
]


class TrainingFailureError(EllipticGNNError):
    """Non-finite loss or gradients, or an unusable validation signal."""


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    val_ap: float


@dataclass
class TrainingResult:
    best_epoch: int
    best_val_ap: float
    epochs_run: int
    stopped_early: bool
    pos_weight: float
    n_train_labeled: int
    history: list[EpochRecord] = field(default_factory=list)
    best_state: dict[str, Tensor] = field(default_factory=dict)
    seconds: float = 0.0


def resolve_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise TrainingFailureError("CUDA requested but not available (no silent CPU fallback)")
        return torch.device("cuda")
    return torch.device("cpu")


def compute_pos_weight(snapshots: tuple[SnapshotData, ...]) -> tuple[float, int, int]:
    """pos_weight = n_negative / n_positive over labelled training nodes (unknown labels excluded)."""
    labels = np.concatenate([s.labels for s in snapshots]) if snapshots else np.zeros(0, np.int8)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise IntegrityError("training labels must contain both classes")
    return n_neg / n_pos, n_pos, n_neg


@dataclass
class Batch:
    x: Tensor
    edge_index: Tensor
    labels: Tensor
    snapshot_of_node: Tensor
    steps: list[int]
    proxies: Tensor | None = None


def uses_proxies(net: nn.Module) -> bool:
    return bool(getattr(net, "uses_proxies", False))


def iter_batches(
    snaps: tuple[SnapshotData, ...],
    group: int,
    graph: str,
    device: torch.device,
    *,
    with_proxies: bool = False,
) -> Iterator[Batch]:
    """Disjoint unions of ``group`` snapshots; verifies that every edge stays inside one snapshot."""
    for i in range(0, len(snaps), group):
        part = snaps[i : i + group]
        if with_proxies and any(s.proxies is None for s in part):
            raise IntegrityError("this network needs proxies, but a snapshot has none")
        xs, eis, ys, sid = [], [], [], []
        offset = 0
        for k, s in enumerate(part):
            ei = s.undirected_edge_index() if graph == "undirected" else s.edge_index
            if graph != "none":
                eis.append(ei + offset)
            xs.append(s.x)
            ys.append(s.labels)
            sid.append(np.full(s.n_nodes, k, dtype=np.int64))
            offset += s.n_nodes
        node_snap = np.concatenate(sid)
        ei_all = np.hstack(eis) if eis else np.zeros((2, 0), dtype=np.int64)
        if ei_all.size and not np.array_equal(node_snap[ei_all[0]], node_snap[ei_all[1]]):
            raise IntegrityError("batching produced a cross-snapshot edge")
        yield Batch(
            x=torch.from_numpy(np.vstack(xs)).to(device),
            edge_index=torch.from_numpy(ei_all).to(device),
            labels=torch.from_numpy(np.concatenate(ys).astype(np.int64)).to(device),
            snapshot_of_node=torch.from_numpy(node_snap).to(device),
            steps=[s.step for s in part],
            proxies=(
                torch.from_numpy(np.vstack([s.proxies for s in part if s.proxies is not None])).to(device)
                if with_proxies
                else None
            ),
        )


def forward_batch(net: nn.Module, batch: Batch, graph: str) -> Tensor:
    if graph == "none":
        out: Tensor = net(batch.x)
    elif batch.proxies is not None:
        out = net(batch.x, batch.edge_index, batch.proxies)
    else:
        out = net(batch.x, batch.edge_index)
    return out


_forward = forward_batch


@torch.no_grad()
def predict_logits(
    net: nn.Module, snaps: tuple[SnapshotData, ...], graph: str, device: torch.device, group: int = 4
) -> list[np.ndarray]:
    net.eval()
    out: list[np.ndarray] = []
    for b in iter_batches(snaps, group, graph, device, with_proxies=uses_proxies(net)):
        logits = _forward(net, b, graph).detach().cpu().numpy().astype(np.float64)
        sizes = [s.n_nodes for s in snaps if s.step in b.steps]
        out.extend(np.split(logits, np.cumsum(sizes)[:-1]))
    return out


def _val_ap(
    net: nn.Module, snaps: tuple[SnapshotData, ...], graph: str, device: torch.device, group: int
) -> float:
    logits = predict_logits(net, snaps, graph, device, group)
    y = np.concatenate([s.labels for s in snaps])
    z = np.concatenate(logits)
    keep = y >= 0
    if keep.sum() == 0 or len(np.unique(y[keep])) < 2:
        raise TrainingFailureError("validation AP undefined: labelled validation nodes need both classes")
    return float(average_precision_score(y[keep], z[keep]))


def train_network(
    net: nn.Module,
    train: tuple[SnapshotData, ...],
    val: tuple[SnapshotData, ...],
    cfg: NeuralTraining,
    graph: str,
) -> TrainingResult:
    t0 = time.perf_counter()
    device = resolve_device(cfg.device)
    net.to(device)
    pos_weight, n_pos, n_neg = compute_pos_weight(train)
    n_lab = n_pos + n_neg
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device), reduction="sum")
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_ap, best_epoch, best_state = -np.inf, 0, copy.deepcopy(net.state_dict())
    history: list[EpochRecord] = []
    since_best = 0
    stopped = False
    epoch = 0
    for epoch in range(1, cfg.max_epochs + 1):
        net.train()
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for b in iter_batches(train, cfg.batch_snapshots, graph, device, with_proxies=uses_proxies(net)):
            mask = b.labels >= 0
            if not bool(mask.any()):
                continue
            logits = _forward(net, b, graph)
            loss = loss_fn(logits[mask], b.labels[mask].float()) / n_lab
            if not torch.isfinite(loss):
                raise TrainingFailureError(f"non-finite loss at epoch {epoch}")
            loss.backward()
            total += float(loss.detach())
        for name, p in net.named_parameters():
            if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                raise TrainingFailureError(f"non-finite gradient in {name} at epoch {epoch}")
        opt.step()
        ap = _val_ap(net, val, graph, device, cfg.batch_snapshots)
        history.append(EpochRecord(epoch, total, ap))
        if ap > best_ap + cfg.min_delta:
            best_ap, best_epoch, since_best = ap, epoch, 0
            best_state = copy.deepcopy(net.state_dict())
        else:
            since_best += 1
            if since_best >= cfg.patience:
                stopped = True
                break
    net.load_state_dict(best_state)
    return TrainingResult(
        best_epoch,
        float(best_ap),
        epoch,
        stopped,
        pos_weight,
        n_lab,
        history,
        {k: v.detach().cpu().clone() for k, v in best_state.items()},
        time.perf_counter() - t0,
    )


def describe_training(result: TrainingResult) -> dict[str, Any]:
    return {
        "best_epoch": result.best_epoch,
        "best_val_ap": result.best_val_ap,
        "epochs_run": result.epochs_run,
        "stopped_early": result.stopped_early,
        "pos_weight": result.pos_weight,
        "n_train_labeled": result.n_train_labeled,
        "seconds": result.seconds,
    }
