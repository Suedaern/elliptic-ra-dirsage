# Masked Directional Gating (Phase 5)

Code: `src/elliptic_gnn/models/gnn/directional.py`. Checks: `elliptic-gnn models math-check`
(`models/gnn/selfcheck.py`) and `tests/unit/test_directional_phase5.py`. Synthetic data only.

## 1. Shared directional layer (`DirectionalLayer`)

    z_self = W_self h_v      z_in = W_in m_in(v)      z_out = W_out m_out(v)      (no bias in any W; D-09)
    output = fuse(z, mask) + b                                                   (ReLU applied by the network)

- **Orientation** (Phase 3 convention, `graphs.representations`): edges are stored source → target. In-neighbours of
  v are the sources of edges ending at v (`scatter(h[src] → dst)`); out-neighbours are the targets of edges starting
  at v (`scatter(h[dst] → src)`). Means use `torch_geometric.utils.scatter(reduce="mean")`; an empty neighbourhood
  gives the zero vector (no NaN). No self-loops are added.
- **Bias convention:** one bias b per layer, added after the fusion. With `fusion="sum"` the layer equals the Phase 4
  `DirSAGEConv` (whose bias lives in `lin_self`) exactly (check E0); the Phase 4 module itself is not modified.
- **Fusion modes:** `sum` (Phase 4 reference), `uniform` (α_c = m_c / Σm), `gate` (α = masked_softmax(g, m)).
- **Initialisation:** PyTorch defaults for the linear maps; b ~ U(−1/√d_in, 1/√d_in), the default of an `nn.Linear`
  bias of the same fan-in.

## 2. Availability mask

`availability_mask(edge_index, n)` → bool (n, 3) = [self, incoming, outgoing] with self always True, incoming True iff
the node is the target of an active edge, outgoing True iff it is the source of one. It is computed from the **active**
edge index on every forward pass (clean or perturbed), equals `graphs.snapshot.availability_masks` (sentinel A6), and
is shared by both layers of a forward pass.

## 3. Masked softmax

```
masked_softmax(logits, mask):
    refuse rows without any available channel                  # all-masked input is invalid
    refuse non-finite logits                                   # NaN / +-Inf
    top     = max over available logits (detached; softmax is shift-invariant)
    shifted = where(mask, logits - top, 0)                     # no -inf is ever created
    w       = exp(shifted) * mask                              # masked entries exactly 0
    return w / sum(w)
```

Properties (all tested on CPU and CUDA):

| Property | Check |
|---|---|
| α ≥ 0 and Σα = 1 over available channels | 4 mask patterns; random graphs (|Σ − 1| ≤ 1e-6) |
| Masked channels: weight exactly 0 and gradient exactly 0 | all-available, incoming-only, outgoing-only, isolated |
| Isolated node / empty edge set: α = (1, 0, 0) | fixtures `isolated_node`, `empty_edge_graph` |
| Equals softmax over the available entries | comparison with `torch.softmax` on the available subset |
| Extreme finite logits (±3e38, ±1e4) | finite weights and gradients |
| NaN, ±Inf logits and all-masked rows refused | `GateInputError` |
| Forward/backward on full models | finite gradients for every parameter of all five variants |

MODEL_DESIGN §3 specified "set masked logits to −1e9". The implementation gives exactly 0 by construction instead of
relying on float underflow; the resulting weights are identical in float32 (D-68).

## 4. Gate inputs

- Dir-SAGE-G: [z_self ‖ z_in ‖ z_out] (3d).
- RA-DirSAGE / SP-DirSAGE: [z_self ‖ z_in ‖ z_out ‖ r_v] (3d + 4), r_v the static normalised proxies.
- No label, prediction or future-snapshot quantity can reach a gate input: the forward signatures contain no label
  argument and flipping every label leaves all fusion weights unchanged (sentinel A1); proxies are label-free
  (sentinel A2) and depend on their own snapshot only (sentinel A5).

## 5. Mathematical verification (synthetic fixtures)

Fixtures: directed chain, out-star, in-star, directed cycle, incoming-only node, outgoing-only node, isolated node,
disconnected components, empty edge graph. Directional means and masks match a brute-force loop on every fixture
(S2). A d = 2 layer with hand-set weights on chain + isolated node matches a NumPy hand computation of channels, gate
logits, masked weights and fused output (S3).

| ID | Equivalence | Result |
|---|---|---|
| E0 | `fusion="sum"` = Phase 4 `DirSAGEConv` (copied weights) | PASS |
| E1 | RA with zero proxy gate columns = Dir-SAGE-G with the same other weights | PASS |
| E2 | RA and SP with the identity permutation give identical outputs; same seed → identical parameters; a real permutation differs | PASS |
| E3 | equal gate logits = masked-uniform fusion | PASS |
| E4 | isolated node: α = (1, 0, 0), output = W_self h + b | PASS |
| E5 | reversing all edges + swapping W_in/W_out, gate rows/columns of in/out and the (in, out) proxy pairs gives identical logits (4 variants); recomputed raw proxies swap columns exactly | PASS |
| E6 | node relabelling (features, edges, proxies) permutes the logits accordingly | PASS |
| S4 | proxy conditioning: with fixed parameters, features and graph, changing r_v changes RA's gate weights (nodes with ≥ 2 available channels), not Dir-SAGE-G's output | PASS |

Dropout is disabled (`eval()`) in every equivalence check. S4 verifies connectivity of the architecture only; it does
not show that the model benefits from the proxies on real data.

## 6. Numerical notes

- Training uses float32. Results are not guaranteed bitwise reproducible: CUDA scatter reductions are
  nondeterministic and floating-point summation order varies with batching (observed reload differences ≤ 1.4e-8).
- Finite-logit checks force a host synchronisation per layer on CUDA; the cost is negligible at the graph sizes of
  this project but is noted for profiling.
