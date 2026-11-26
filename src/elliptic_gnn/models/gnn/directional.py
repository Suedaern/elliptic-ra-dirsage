"""Shared directional aggregation for the Phase 5 models (MODEL_DESIGN §3; MASKED_DIRECTIONAL_GATING.md).

Per layer and node v (h = input representation of the layer):

    z_self = W_self h_v,  z_in = W_in mean_{u -> v} h_u,  z_out = W_out mean_{v -> w} h_w
    (no bias in any W; D-09)
    mask   = [1, a_in(v), a_out(v)],  a_in = 1[in-degree > 0], a_out = 1[out-degree > 0]   (active graph)

    sum      : h'_v = z_self + z_in + z_out + b                 (= Phase 4 Dir-SAGE; empty mean = 0)
    uniform  : h'_v = sum_c (m_c / sum m) z_c + b               (controlled masked-uniform fusion)
    gate     : g = W_g [z_self || z_in || z_out (|| r_v)] + b_g,  alpha = masked_softmax(g, mask)
               h'_v = sum_c alpha_c z_c + b

The activation (ReLU) is applied by the network after the layer, exactly as for the Phase 4 baselines. The
single bias b sits outside the fusion (MODEL_DESIGN §3), so the gate sees bias-free channel representations.
In-/out- orientation follows the Phase 3 convention (``graphs.representations``): edges are stored source ->
target; in-neighbours of v are the sources of edges ending at v. No self-loops are added.

The Phase 4 :class:`~elliptic_gnn.models.gnn.networks.DirSAGEConv` is **not** changed; ``fusion="sum"`` of
:class:`DirectionalLayer` reproduces it exactly (tested by copying weights).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.models.gnn.networks import DirSAGEConv

__all__ = [
    "CHANNELS",
    "VARIANTS",
    "DirectionalLayer",
    "DirectionalNet",
    "GateInputError",
    "GateTrace",
    "availability_mask",
    "masked_softmax",
    "parameter_breakdown",
]

CHANNELS = ("self", "in", "out")
Fusion = Literal["sum", "uniform", "gate"]
ProxyRoute = Literal["none", "gate", "input"]

#: model ID -> (fusion, proxy route). SP-DirSAGE is RA-DirSAGE's network; the shuffling happens in its inputs.
VARIANTS: dict[str, tuple[Fusion, ProxyRoute]] = {
    "dirsage_uniform": ("uniform", "none"),
    "dirsage_g": ("gate", "none"),
    "ra_dirsage": ("gate", "gate"),
    "sp_dirsage": ("gate", "gate"),
    "ri_dirsage_g": ("gate", "input"),
}


class GateInputError(IntegrityError):
    """Non-finite gate logits or a node without any available channel."""


def availability_mask(edge_index: Tensor, n_nodes: int) -> Tensor:
    """Boolean (n, 3) mask [self, incoming, outgoing] of the active graph; self is always available."""
    mask = torch.zeros(n_nodes, 3, dtype=torch.bool, device=edge_index.device)
    mask[:, 0] = True
    if edge_index.numel():
        mask[edge_index[1], 1] = True  # v has an in-neighbour iff it is the target of an edge
        mask[edge_index[0], 2] = True  # v has an out-neighbour iff it is the source of an edge
    return mask


def masked_softmax(logits: Tensor, mask: Tensor, *, check: bool = True) -> Tensor:
    """Softmax over the available channels only; unavailable channels get exactly 0.

    Numerically stable: the maximum over the available logits is subtracted; unavailable entries are replaced
    by 0 before ``exp`` and multiplied by 0 afterwards, so no ``inf`` or ``NaN`` is created and their gradient
    is exactly zero. ``check`` refuses non-finite logits and rows without any available channel (all-masked
    input is invalid).
    """
    if logits.shape != mask.shape:
        raise GateInputError(f"logits {tuple(logits.shape)} and mask {tuple(mask.shape)} differ in shape")
    mask = mask.to(torch.bool)
    if check:
        if not bool(mask.any(dim=-1).all()):
            raise GateInputError("a node has no available channel (all-masked input)")
        if not bool(torch.isfinite(logits).all()):
            raise GateInputError("non-finite gate logits")
    lowest = torch.finfo(logits.dtype).min
    top = logits.masked_fill(~mask, lowest).amax(dim=-1, keepdim=True).detach()
    shifted = torch.where(mask, logits - top, torch.zeros_like(logits))
    weights = torch.exp(shifted) * mask.to(logits.dtype)
    return weights / weights.sum(dim=-1, keepdim=True)


class DirectionalLayer(nn.Module):
    """Self / incoming / outgoing channels with separate bias-free transforms, one bias, and a fusion rule."""

    def __init__(self, in_dim: int, out_dim: int, fusion: Fusion, gate_proxy_dim: int = 0) -> None:
        super().__init__()
        if fusion not in ("sum", "uniform", "gate"):
            raise ValueError(f"unknown fusion {fusion!r}")
        if gate_proxy_dim and fusion != "gate":
            raise ValueError("proxy inputs are only defined for the gate")
        self.fusion: Fusion = fusion
        self.gate_proxy_dim = gate_proxy_dim
        self.lin_self = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_in = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_out = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.empty(out_dim))
        bound = 1.0 / math.sqrt(in_dim)  # same initialisation as an nn.Linear bias with this fan-in
        nn.init.uniform_(self.bias, -bound, bound)
        self.gate = nn.Linear(3 * out_dim + gate_proxy_dim, 3) if fusion == "gate" else None

    def channels(self, h: Tensor, edge_index: Tensor) -> Tensor:
        """(n, 3, d) stack of z_self, z_in, z_out."""
        m_in, m_out = DirSAGEConv.neighbour_means(h, edge_index)
        return torch.stack([self.lin_self(h), self.lin_in(m_in), self.lin_out(m_out)], dim=1)

    def gate_logits(self, z: Tensor, proxies: Tensor | None) -> Tensor:
        if self.gate is None:
            raise IntegrityError("this layer has no gate")
        parts = [z.flatten(1)]
        if self.gate_proxy_dim:
            if proxies is None or proxies.shape != (z.size(0), self.gate_proxy_dim):
                raise GateInputError(f"the gate needs a ({z.size(0)}, {self.gate_proxy_dim}) proxy matrix")
            parts.append(proxies)
        out: Tensor = self.gate(torch.cat(parts, dim=1))
        return out

    def forward(
        self, h: Tensor, edge_index: Tensor, mask: Tensor, proxies: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        """Pre-activation output and the fusion weights (None for sum fusion)."""
        z = self.channels(h, edge_index)
        if self.fusion == "sum":
            return z.sum(dim=1) + self.bias, None
        if self.fusion == "uniform":
            m = mask.to(z.dtype)
            alpha = m / m.sum(dim=1, keepdim=True)
        else:
            alpha = masked_softmax(self.gate_logits(z, proxies), mask)
        return (alpha.unsqueeze(-1) * z).sum(dim=1) + self.bias, alpha


@dataclass
class GateTrace:
    """Per-layer fusion weights (L tensors (n, 3)) and the availability mask (n, 3) of one forward pass."""

    alphas: list[Tensor]
    mask: Tensor


class DirectionalNet(nn.Module):
    """Shared skeleton (MODEL_DESIGN §2) with :class:`DirectionalLayer` message passing.

    x (|| r) -> Linear -> ReLU -> [Dropout -> DirectionalLayer -> ReLU] x L -> Dropout -> Linear -> logit
    """

    graph = "directed"

    def __init__(
        self,
        variant: str,
        in_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.2,
        proxy_dim: int = 4,
    ) -> None:
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"unknown directional variant {variant!r}")
        fusion, route = VARIANTS[variant]
        self.variant = variant
        self.fusion: Fusion = fusion
        self.proxy_route: ProxyRoute = route
        self.proxy_dim = proxy_dim
        self.uses_proxies = route != "none"
        self.inp = nn.Linear(in_dim + (proxy_dim if route == "input" else 0), hidden_dim)
        self.layers = nn.ModuleList(
            DirectionalLayer(hidden_dim, hidden_dim, fusion, proxy_dim if route == "gate" else 0)
            for _ in range(num_layers)
        )
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        proxies: Tensor | None = None,
        *,
        return_gates: bool = False,
    ) -> Tensor | tuple[Tensor, GateTrace]:
        """Logits (and, on request, the gate trace). Models without a proxy route ignore ``proxies``."""
        if self.uses_proxies and (proxies is None or proxies.shape != (x.size(0), self.proxy_dim)):
            raise GateInputError(f"{self.variant} needs a ({x.size(0)}, {self.proxy_dim}) proxy matrix")
        mask = availability_mask(edge_index, x.size(0))
        h = torch.cat([x, proxies], dim=1) if self.proxy_route == "input" and proxies is not None else x
        h = torch.relu(self.inp(h))
        gate_proxies = proxies if self.proxy_route == "gate" else None
        alphas: list[Tensor] = []
        for layer in self.layers:
            h = self.drop(h)
            out, alpha = layer(h, edge_index, mask, gate_proxies)
            h = torch.relu(out)
            if return_gates and alpha is not None:
                alphas.append(alpha.detach())
        logit: Tensor = self.out(self.drop(h)).squeeze(-1)
        if return_gates:
            return logit, GateTrace(alphas, mask)
        return logit


def parameter_breakdown(net: DirectionalNet) -> dict[str, int]:
    """Trainable parameters per block (input projection, each layer's transforms/bias/gate, output head)."""
    out: dict[str, int] = {"input_projection": sum(p.numel() for p in net.inp.parameters())}
    for i, layer in enumerate(net.layers):
        if not isinstance(layer, DirectionalLayer):  # pragma: no cover - construction guarantees the type
            raise IntegrityError("unexpected layer type")
        out[f"layer{i + 1}_transforms"] = sum(
            p.numel() for m in (layer.lin_self, layer.lin_in, layer.lin_out) for p in m.parameters()
        )
        out[f"layer{i + 1}_bias"] = layer.bias.numel()
        out[f"layer{i + 1}_gate"] = sum(p.numel() for p in layer.gate.parameters()) if layer.gate else 0
    out["output_head"] = sum(p.numel() for p in net.out.parameters())
    out["total"] = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return out
