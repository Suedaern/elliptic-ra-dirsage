"""Synthetic mathematical checks for the Phase 5 directional layers (``elliptic-gnn models math-check``).

Small hand-built graphs only; no real data. Dropout is disabled (``eval()``) in every equivalence check. Each
check returns ``{"passed": bool, "detail": str}``.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import Tensor

from elliptic_gnn.graphs.proxies import compute_raw_proxies
from elliptic_gnn.models.gnn.diagnostics import GateDiagnostics
from elliptic_gnn.models.gnn.directional import (
    DirectionalLayer,
    DirectionalNet,
    GateInputError,
    availability_mask,
    masked_softmax,
)
from elliptic_gnn.models.gnn.networks import DirSAGEConv

__all__ = ["FIXTURES", "architecture_math_checks", "brute_force_means", "reversal_parameters"]

#: name -> (n_nodes, directed edges source -> target)
FIXTURES: dict[str, tuple[int, list[tuple[int, int]]]] = {
    "directed_chain": (3, [(0, 1), (1, 2)]),
    "directed_star_out": (4, [(0, 1), (0, 2), (0, 3)]),
    "directed_star_in": (4, [(1, 0), (2, 0), (3, 0)]),
    "directed_cycle": (4, [(0, 1), (1, 2), (2, 3), (3, 0)]),
    "incoming_only_node": (3, [(0, 2), (1, 2)]),
    "outgoing_only_node": (3, [(0, 1), (0, 2)]),
    "isolated_node": (4, [(0, 1), (1, 2)]),
    "disconnected_components": (6, [(0, 1), (1, 0), (2, 3), (4, 5)]),
    "empty_edge_graph": (3, []),
}


def _ei(edges: list[tuple[int, int]]) -> Tensor:
    return (
        torch.tensor(edges, dtype=torch.long).T.contiguous() if edges else torch.zeros(2, 0, dtype=torch.long)
    )


def brute_force_means(h: np.ndarray, n: int, edges: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Reference in-/out-neighbour means by explicit loops (0 for an empty neighbourhood)."""
    d = h.shape[1]
    m_in, m_out = np.zeros((n, d)), np.zeros((n, d))
    for v in range(n):
        ins = [u for (u, w) in edges if w == v]
        outs = [w for (u, w) in edges if u == v]
        if ins:
            m_in[v] = h[ins].mean(axis=0)
        if outs:
            m_out[v] = h[outs].mean(axis=0)
    return m_in, m_out


def _r(ok: bool, detail: str) -> dict[str, Any]:
    return {"passed": bool(ok), "detail": detail}


def _check_masked_softmax(device: torch.device) -> dict[str, Any]:
    cases = {
        "all_available": [True, True, True],
        "incoming_only": [True, True, False],
        "outgoing_only": [True, False, True],
        "isolated": [True, False, False],
    }
    problems = []
    for name, m in cases.items():
        mask = torch.tensor([m], device=device)
        logits = torch.tensor([[0.3, -1.2, 2.0]], device=device, requires_grad=True)
        a = masked_softmax(logits, mask)
        (a * torch.tensor([[1.0, 2.0, 3.0]], device=device)).sum().backward()  # type: ignore[no-untyped-call]
        assert logits.grad is not None
        ref = torch.softmax(logits.detach()[mask].double(), 0)
        if not torch.allclose(a.detach()[mask].double(), ref, atol=1e-6):
            problems.append(f"{name}: weights differ from softmax over available channels")
        if bool((a.detach()[~mask] != 0).any()) or bool((logits.grad[~mask] != 0).any()):
            problems.append(f"{name}: masked channel has nonzero weight or gradient")
        if abs(float(a.sum()) - 1.0) > 1e-6 or not bool(torch.isfinite(logits.grad).all()):
            problems.append(f"{name}: weights do not sum to 1 or gradient not finite")
    big = torch.tensor([[3.0e38, -3.0e38, 1.0], [-3.0e38, 0.0, 3.0e38]], device=device, requires_grad=True)
    a = masked_softmax(big, torch.tensor([[True, True, True], [True, False, True]], device=device))
    a[:, 0].sum().backward()  # type: ignore[no-untyped-call]
    assert big.grad is not None
    if not (bool(torch.isfinite(a).all()) and bool(torch.isfinite(big.grad).all())):
        problems.append("extreme finite logits gave non-finite weights or gradients")
    refused = 0
    for bad, mask in (
        (torch.tensor([[float("nan"), 0.0, 0.0]]), torch.tensor([[True, True, True]])),
        (torch.tensor([[float("inf"), 0.0, 0.0]]), torch.tensor([[True, True, True]])),
        (torch.tensor([[0.0, 0.0, 0.0]]), torch.tensor([[False, False, False]])),
    ):
        try:
            masked_softmax(bad.to(device), mask.to(device))
        except GateInputError:
            refused += 1
    if refused != 3:
        problems.append(f"invalid inputs refused {refused}/3")
    return _r(
        not problems,
        f"{device.type}: " + ("; ".join(problems) or "4 mask patterns, extreme logits, 3 invalid inputs"),
    )


def _check_directional_means() -> dict[str, Any]:
    rng = np.random.default_rng(0)
    bad = []
    for name, (n, edges) in FIXTURES.items():
        h = rng.normal(size=(n, 3))
        m_in, m_out = DirSAGEConv.neighbour_means(torch.tensor(h), _ei(edges))
        r_in, r_out = brute_force_means(h, n, edges)
        mask = availability_mask(_ei(edges), n).numpy()
        exp_mask = np.array(
            [[True, any(w == v for _, w in edges), any(u == v for u, _ in edges)] for v in range(n)]
        )
        if not (
            np.allclose(m_in.numpy(), r_in) and np.allclose(m_out.numpy(), r_out) and (mask == exp_mask).all()
        ):
            bad.append(name)
    return _r(not bad, f"{len(FIXTURES)} fixtures vs brute force" + (f"; failed: {bad}" if bad else ""))


def _check_hand_computed() -> dict[str, Any]:
    """d = 2 layer with fixed weights on the chain 0 -> 1 -> 2 plus an isolated node 3, gate with 1 proxy."""
    layer = DirectionalLayer(2, 2, "gate", gate_proxy_dim=1).double()
    with torch.no_grad():
        layer.lin_self.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        layer.lin_in.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 0.0]]))
        layer.lin_out.weight.copy_(torch.tensor([[0.0, 0.0], [0.0, 3.0]]))
        layer.bias.copy_(torch.tensor([0.5, -0.5]))
        assert layer.gate is not None
        w = torch.zeros(3, 7, dtype=torch.float64)
        w[0, 0], w[1, 2], w[2, 5], w[:, 6] = 1.0, 1.0, 1.0, torch.tensor([0.0, 1.0, -1.0])
        layer.gate.weight.copy_(w)
        layer.gate.bias.copy_(torch.tensor([0.0, 0.1, 0.2]))
    h = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=torch.float64)
    r = torch.tensor([[0.5], [-0.5], [1.0], [0.0]], dtype=torch.float64)
    ei = _ei([(0, 1), (1, 2)])
    mask = availability_mask(ei, 4)
    out, alpha = layer(h, ei, mask, r)
    # by hand: node 1 has in = {0}, out = {2}
    zs = h.numpy() @ np.eye(2).T
    m_in = np.array([[0, 0], [1, 2], [3, 4], [0, 0]], dtype=float)
    m_out = np.array([[3, 4], [5, 6], [0, 0], [0, 0]], dtype=float)
    zi = m_in @ np.array([[2.0, 0.0], [0.0, 0.0]]).T
    zo = m_out @ np.array([[0.0, 0.0], [0.0, 3.0]]).T
    g = np.stack([zs[:, 0], zi[:, 0] + r[:, 0].numpy() + 0.1, zo[:, 1] - r[:, 0].numpy() + 0.2], axis=1)
    m = mask.numpy()
    e = np.where(m, np.exp(g - np.where(m, g, -np.inf).max(axis=1, keepdims=True)), 0.0)
    a = e / e.sum(axis=1, keepdims=True)
    fused = a[:, [0]] * zs + a[:, [1]] * zi + a[:, [2]] * zo + np.array([0.5, -0.5])
    assert alpha is not None
    ok = np.allclose(alpha.detach().numpy(), a) and np.allclose(out.detach().numpy(), fused)
    ok &= np.allclose(a[3], [1, 0, 0]) and np.allclose(a[0, 1], 0.0) and np.allclose(a[2, 2], 0.0)
    return _r(ok, "channels, gate logits, masked weights and fused output match a NumPy hand computation")


def _copy_shared(dst: DirectionalNet, src: DirectionalNet) -> None:
    """Copy every parameter whose name and shape agree (gate weights handled by the caller)."""
    sd = dst.state_dict()
    for k, v in src.state_dict().items():
        if k in sd and sd[k].shape == v.shape:
            sd[k] = v.clone()
    dst.load_state_dict(sd)


def _random_graph(n: int, p: float, seed: int) -> Tensor:
    g = torch.Generator().manual_seed(seed)
    adj = (torch.rand(n, n, generator=g) < p) & ~torch.eye(n, dtype=torch.bool)
    adj[n - 1, :] = False  # one isolated node
    adj[:, n - 1] = False
    return adj.nonzero().T.contiguous()


def reversal_parameters(net: DirectionalNet) -> DirectionalNet:
    """Parameters for the reversed graph: swap W_in/W_out, gate rows/columns of in/out and proxy pairs."""
    rev = copy.deepcopy(net)
    for layer in rev.layers:
        assert isinstance(layer, DirectionalLayer)
        with torch.no_grad():
            w_in, w_out = layer.lin_in.weight.clone(), layer.lin_out.weight.clone()
            layer.lin_in.weight.copy_(w_out)
            layer.lin_out.weight.copy_(w_in)
            if layer.gate is not None:
                d = layer.lin_self.weight.shape[0]
                cols = list(range(d)) + list(range(2 * d, 3 * d)) + list(range(d, 2 * d))
                if layer.gate_proxy_dim:
                    cols += [3 * d + 1, 3 * d, 3 * d + 3, 3 * d + 2]
                rows = [0, 2, 1]
                layer.gate.weight.copy_(layer.gate.weight[rows][:, cols].clone())
                layer.gate.bias.copy_(layer.gate.bias[rows].clone())
    if net.proxy_route == "input":
        with torch.no_grad():
            d_in = rev.inp.weight.shape[1] - 4
            cols = [*range(d_in), d_in + 1, d_in, d_in + 3, d_in + 2]
            rev.inp.weight.copy_(rev.inp.weight[:, cols].clone())
    return rev


def _equivalences() -> dict[str, dict[str, Any]]:
    torch.manual_seed(0)
    n, d_in = 12, 5
    ei = _random_graph(n, 0.2, 1)
    x = torch.randn(n, d_in)
    r = torch.randn(n, 4)
    res: dict[str, dict[str, Any]] = {}

    # sum fusion == Phase 4 DirSAGEConv
    conv = DirSAGEConv(d_in, 6)
    lay = DirectionalLayer(d_in, 6, "sum")
    with torch.no_grad():
        lay.lin_self.weight.copy_(conv.lin_self.weight)
        lay.bias.copy_(conv.lin_self.bias)
        lay.lin_in.weight.copy_(conv.lin_in.weight)
        lay.lin_out.weight.copy_(conv.lin_out.weight)
    out_sum, _ = lay(x, ei, availability_mask(ei, n))
    res["E0_sum_fusion_equals_phase4_dirsage"] = _r(
        torch.allclose(out_sum, conv(x, ei), atol=1e-6),
        "fusion='sum' reproduces DirSAGEConv with copied weights",
    )

    g = DirectionalNet("dirsage_g", d_in, 8, dropout=0.3).eval()
    ra = DirectionalNet("ra_dirsage", d_in, 8, dropout=0.3).eval()
    _copy_shared(ra, g)
    with torch.no_grad():
        for lr_, lg in zip(ra.layers, g.layers, strict=True):
            assert isinstance(lr_, DirectionalLayer)
            assert isinstance(lg, DirectionalLayer)
            assert lr_.gate is not None
            assert lg.gate is not None
            lr_.gate.weight.zero_()
            lr_.gate.weight[:, : lg.gate.weight.shape[1]] = lg.gate.weight
            lr_.gate.bias.copy_(lg.gate.bias)
    res["E1_ra_zero_proxy_weights_equals_dirsage_g"] = _r(
        torch.allclose(ra(x, ei, r), g(x, ei), atol=1e-6),
        "RA with zero proxy gate columns and Dir-SAGE-G's other weights gives identical logits",
    )

    torch.manual_seed(5)
    ra1 = DirectionalNet("ra_dirsage", d_in, 8).eval()
    torch.manual_seed(5)
    sp1 = DirectionalNet("sp_dirsage", d_in, 8).eval()
    same_init = all(
        torch.equal(a, b) for a, b in zip(ra1.state_dict().values(), sp1.state_dict().values(), strict=True)
    )
    ident = torch.arange(n)
    shuffled = torch.randperm(n, generator=torch.Generator().manual_seed(3))
    eq_ident = torch.allclose(ra1(x, ei, r), sp1(x, ei, r[ident]))
    differs = not torch.allclose(ra1(x, ei, r), sp1(x, ei, r[shuffled]))
    res["E2_ra_sp_identity_permutation"] = _r(
        same_init and eq_ident and differs,
        (
            "same seed -> identical RA/SP parameters; identity permutation "
            "-> identical outputs; a real permutation differs"
        ),
    )

    uni = DirectionalLayer(d_in, 6, "uniform")
    gat = DirectionalLayer(d_in, 6, "gate")
    with torch.no_grad():
        for name in ("lin_self", "lin_in", "lin_out"):
            getattr(gat, name).weight.copy_(getattr(uni, name).weight)
        gat.bias.copy_(uni.bias)
        assert gat.gate is not None
        gat.gate.weight.zero_()
        gat.gate.bias.fill_(0.7)
    mask = availability_mask(ei, n)
    ou, au = uni(x, ei, mask)
    og, ag = gat(x, ei, mask)
    assert au is not None
    assert ag is not None
    expected = mask.float() / mask.float().sum(1, keepdim=True)
    res["E3_equal_logits_equal_masked_uniform"] = _r(
        torch.allclose(ou, og, atol=1e-6) and torch.allclose(ag, expected) and torch.allclose(au, expected),
        "equal gate logits give alpha = m / sum(m), identical to the uniform fusion mode",
    )

    out_g, alpha_g = gat(x, ei, mask)
    iso = n - 1
    selfonly = gat.lin_self(x[iso]) + gat.bias
    assert alpha_g is not None
    res["E4_isolated_node_self_only"] = _r(
        torch.allclose(out_g[iso], selfonly, atol=1e-6) and alpha_g[iso].tolist() == [1.0, 0.0, 0.0],
        "isolated node: alpha = (1, 0, 0) and output = W_self h + b",
    )

    rev_ok = []
    for variant in ("dirsage_g", "ra_dirsage", "ri_dirsage_g", "dirsage_uniform"):
        torch.manual_seed(11)
        net = DirectionalNet(variant, d_in, 8).eval()
        rev = reversal_parameters(net)
        r_rev = r[:, [1, 0, 3, 2]]
        a = net(x, ei, r)
        b = rev(x, ei.flip(0), r_rev)
        rev_ok.append(torch.allclose(a, b, atol=1e-5))
    raw = compute_raw_proxies(x.double().numpy(), ei.numpy(), n)
    raw_rev = compute_raw_proxies(x.double().numpy(), ei.flip(0).numpy(), n)
    proxies_swap = np.allclose(raw_rev.values, raw.values[:, [1, 0, 3, 2]])
    res["E5_graph_reversal_swaps_channels"] = _r(
        all(rev_ok) and proxies_swap,
        "reversed edges + swapped W_in/W_out, gate rows/columns and proxy pairs give identical logits "
        "(4 variants); recomputed raw proxies swap (in, out) columns exactly",
    )

    perm_ok = []
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(9))
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(n)
    ei_p = inv[ei]
    for variant in ("dirsage_g", "ra_dirsage", "ri_dirsage_g", "dirsage_uniform"):
        torch.manual_seed(13)
        net = DirectionalNet(variant, d_in, 8).eval()
        perm_ok.append(torch.allclose(net(x[perm], ei_p, r[perm]), net(x, ei, r)[perm], atol=1e-5))
    res["E6_node_permutation_equivariance"] = _r(
        all(perm_ok), "relabelled nodes (features, edges, proxies) give the correspondingly permuted logits"
    )
    return res


def _proxy_conditioning() -> dict[str, Any]:
    torch.manual_seed(2)
    n, d_in = 10, 4
    ei = _random_graph(n, 0.3, 4)
    x = torch.randn(n, d_in)
    r1, r2 = torch.randn(n, 4), torch.randn(n, 4)
    ra = DirectionalNet("ra_dirsage", d_in, 8).eval()
    g = DirectionalNet("dirsage_g", d_in, 8).eval()
    with torch.no_grad():
        for layer in ra.layers:
            assert isinstance(layer, DirectionalLayer)
            assert layer.gate is not None
            layer.gate.weight[:, -4:] = torch.tensor(
                [[0.0] * 4, [1.0, -1.0, 0.5, 0.5], [-1.0, 1.0, -0.5, 0.5]]
            )
    _, t1 = ra(x, ei, r1, return_gates=True)
    _, t2 = ra(x, ei, r2, return_gates=True)
    multi = t1.mask.sum(1) >= 2
    changed = bool((t1.alphas[0][multi] - t2.alphas[0][multi]).abs().max() > 1e-4)
    single_fixed = torch.equal(t1.alphas[0][~multi], t2.alphas[0][~multi])
    g_same = torch.equal(g(x, ei, r1), g(x, ei, r2))
    return _r(
        changed and single_fixed and g_same,
        (
            "RA gate weights change with the proxy vector (nonzero "
            "proxy weights, fixed parameters, features, graph); "
            "nodes with one available channel stay (1, 0, 0); Dir-SAGE-G "
            "output is unchanged. Connectivity check only."
        ),
    )


def _gate_diagnostics_check() -> dict[str, Any]:
    torch.manual_seed(4)
    n = 15
    ei = _random_graph(n, 0.15, 6)
    net = DirectionalNet("ra_dirsage", 3, 8).eval()
    _, tr = net(torch.randn(n, 3), ei, torch.randn(n, 4), return_gates=True)
    diag = GateDiagnostics(
        "ra_dirsage",
        "gate",
        np.ones(n, np.int64),
        np.arange(n, dtype=np.int64),
        tr.mask.numpy(),
        np.stack([a.double().numpy() for a in tr.alphas]),
    )
    v = diag.validate()
    s = diag.summary()
    return _r(v["passed"] and len(s["layers"]) == 2, f"validation {v}")


def architecture_math_checks(*, include_cuda: bool | None = None) -> dict[str, dict[str, Any]]:
    res: dict[str, dict[str, Any]] = {"S1_masked_softmax_cpu": _check_masked_softmax(torch.device("cpu"))}
    cuda = torch.cuda.is_available() if include_cuda is None else include_cuda
    if cuda:
        res["S1_masked_softmax_cuda"] = _check_masked_softmax(torch.device("cuda"))
    res["S2_directional_means_fixtures"] = _check_directional_means()
    res["S3_hand_computed_gated_layer"] = _check_hand_computed()
    res.update(_equivalences())
    res["S4_proxy_conditioning"] = _proxy_conditioning()
    res["S5_gate_diagnostics"] = _gate_diagnostics_check()
    return res


CHECK: Callable[[], dict[str, dict[str, Any]]] = architecture_math_checks
