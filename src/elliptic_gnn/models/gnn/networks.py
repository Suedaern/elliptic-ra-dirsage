"""Neural baselines sharing one skeleton (MODEL_DESIGN §2-§3).

    x -> Linear(d_in, d_h) -> ReLU -> [Dropout -> layer_l -> ReLU] for l = 1..L -> Dropout -> Linear(d_h, 1)
    -> logit

* MLP: ``layer_l`` = Linear(d_h, d_h).
* GraphSAGE: ``layer_l`` = PyG ``SAGEConv(d_h, d_h, aggr="mean", root_weight=True)`` on the **undirected**
  view:
  h' = W_nb · mean_{u in N_und(v)} h_u + b + W_self · h_v (bias in the neighbour transform, none in the root
  transform, i.e. exactly one bias; no self-loops, so there is no duplicate self contribution).
* Dir-SAGE: ``layer_l`` = :class:`DirSAGEConv` on the **directed** graph:
  h' = W_self h_v + b + W_in m_in(v) + W_out m_out(v), with m_in / m_out the means over in- / out-neighbours
  and an
  empty neighbourhood contributing the zero vector (no NaN). Fixed (non-adaptive) sum fusion, as in
  MODEL_DESIGN §3;
  W_in and W_out have no bias (D-09). No gate, no reliability proxies.
The forward pass returns one **logit** per node; the sigmoid is applied only when probabilities are produced.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import scatter

__all__ = ["BaselineNet", "DirSAGEConv", "build_network", "count_parameters"]


class DirSAGEConv(nn.Module):
    """Directional mean aggregation with separate self / in / out transforms and sum fusion."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim, bias=True)
        self.lin_in = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_out = nn.Linear(in_dim, out_dim, bias=False)

    @staticmethod
    def neighbour_means(h: Tensor, edge_index: Tensor) -> tuple[Tensor, Tensor]:
        n = h.size(0)
        src, dst = edge_index[0], edge_index[1]
        m_in = scatter(
            h[src], dst, dim=0, dim_size=n, reduce="mean"
        )  # messages from in-neighbours, collected at targets
        m_out = scatter(
            h[dst], src, dim=0, dim_size=n, reduce="mean"
        )  # messages from out-neighbours, collected at sources
        return m_in, m_out

    def forward(self, h: Tensor, edge_index: Tensor) -> Tensor:
        m_in, m_out = self.neighbour_means(h, edge_index)
        out: Tensor = self.lin_self(h) + self.lin_in(m_in) + self.lin_out(m_out)
        return out


class BaselineNet(nn.Module):
    def __init__(self, kind: str, in_dim: int, hidden_dim: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        if kind not in ("mlp", "sage", "dirsage"):
            raise ValueError(f"unknown neural baseline {kind!r}")
        self.kind = kind
        self.graph = "none" if kind == "mlp" else ("undirected" if kind == "sage" else "directed")
        self.inp = nn.Linear(in_dim, hidden_dim)
        layers: list[nn.Module] = []
        for _ in range(num_layers):
            if kind == "mlp":
                layers.append(nn.Linear(hidden_dim, hidden_dim))
            elif kind == "sage":
                layers.append(SAGEConv(hidden_dim, hidden_dim, aggr="mean", root_weight=True, bias=True))
            else:
                layers.append(DirSAGEConv(hidden_dim, hidden_dim))
        self.layers = nn.ModuleList(layers)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x: Tensor, edge_index: Tensor | None = None) -> Tensor:
        h = torch.relu(self.inp(x))
        for layer in self.layers:
            h = self.drop(h)
            h = torch.relu(layer(h) if self.kind == "mlp" else layer(h, edge_index))
        logit: Tensor = self.out(self.drop(h)).squeeze(-1)
        return logit


def build_network(
    kind: str, in_dim: int, hidden_dim: int, num_layers: int = 2, dropout: float = 0.2
) -> BaselineNet:
    return BaselineNet(kind, in_dim, hidden_dim, num_layers, dropout)


def count_parameters(module: nn.Module) -> dict[str, int]:
    """Trainable parameters in total and in the message-passing (or hidden) layers."""
    total = sum(p.numel() for p in module.parameters() if p.requires_grad)
    sub = getattr(module, "layers", None)
    layers = sum(p.numel() for p in sub.parameters() if p.requires_grad) if isinstance(sub, nn.Module) else 0
    return {"total": int(total), "message_passing_layers": int(layers)}
