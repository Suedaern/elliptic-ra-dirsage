# Proposed Architecture: RA-DirSAGE (Phase 5)

Status: **implemented; exercised on synthetic data only.** No Phase 5 model has been trained, evaluated or run on
Elliptic tensors. Real-data fitting and inference stay denied by the training-authorisation guard
(TEST_ACCESS_POLICY §8). Source of truth for the design: MODEL_DESIGN §3–§6; RELIABILITY_PROXY_SPECIFICATION;
EXPERIMENT_MATRIX.

Code: `src/elliptic_gnn/models/gnn/directional.py` (layer, masked softmax, network),
`models/proposed.py` (model wrapper), `models/proxy_inputs.py` (proxy attachment, active graph, SP shuffle),
`models/gnn/diagnostics.py` (gate diagnostics), `models/adapter.py` (real-data adapter contract, §9).

**Contribution framing.** RA-DirSAGE is an incremental design: Dir-SAGE-G's node-wise gate over direction channels
(MODEL_DESIGN §1.1, ACM-style mixing over directions, L21) conditioned additionally on four static, label-free
neighbourhood descriptors. It is not claimed to be superior, state of the art or first of its kind. Whether the
proxy conditioning helps is an empirical question answered by the pre-registered contrasts PF5, PF6, PF7 and PF8
(STATISTICAL_ANALYSIS_PLAN §7) against the controls in CONTROLLED_ABLATION_MODELS.md.

## 1. Mathematical formulation

Shared skeleton (MODEL_DESIGN §2): x̃_v (fold-standardised TX features, d_in = 21) → Linear(d_in, d) → ReLU →
L = 2 directional layers → Linear(d, 1) → logit; dropout before each directional layer and before the output.

Layer l, node v, input h_v (MASKED_DIRECTIONAL_GATING.md for the shared parts):

    z_self = W_self h_v,   z_in = W_in m_in(v),   z_out = W_out m_out(v)           (W bias-free; D-09)
    m_in(v)  = mean_{u : u -> v} h_u,   m_out(v) = mean_{w : v -> w} h_w            (0 for an empty set)
    a(v)     = [1, 1[|N_in(v)| > 0], 1[|N_out(v)| > 0]]                             (active graph)
    g(v)     = W_g [z_self || z_in || z_out || r_v] + b_g                           (W_g in R^{3 x (3d + 4)})
    alpha(v) = masked_softmax(g(v), a(v))
    h'_v     = ReLU( alpha_self z_self + alpha_in z_in + alpha_out z_out + b )

r_v ∈ R⁴ is the fold-normalised proxy vector [log1p d_in, log1p d_out, s_in, s_out] of the active graph (Phase 3,
D-49): degree components standardised over all clean training nodes; each similarity component over the training
nodes that have that neighbourhood; unavailable similarities set to 0 after the transform. The **same static r_v**
enters the gate of every layer (approved static-proxy policy, MODEL_DESIGN §4.4); no dynamic proxy is computed from
hidden states, and neither labels, prediction confidence nor any other snapshot's data enter r_v.

The bias b sits outside the fusion, so the gate input [z_self ‖ z_in ‖ z_out] is bias-free (MODEL_DESIGN §3). The
only architectural difference from Dir-SAGE-G is the 4 extra gate input columns per layer.

## 2. Pseudocode

```
forward(x, edge_index, r):                      # one disjoint union of snapshots
    mask = availability(edge_index)             # (n, 3): [True, in-degree > 0, out-degree > 0]
    h = relu(W_0 x + b_0)
    for layer in (1, 2):
        h = dropout(h)
        m_in, m_out = scatter_mean(h[src] -> dst), scatter_mean(h[dst] -> src)
        z = stack(W_self h, W_in m_in, W_out m_out)            # (n, 3, d)
        g = W_g concat(flatten(z), r) + b_g                     # (n, 3)
        alpha = masked_softmax(g, mask)                         # exact zeros for masked channels
        h = relu(sum_c alpha[:, c] * z[:, c] + b)
    return W_out dropout(h) + b_out                             # logits; sigmoid only for probabilities
```

## 3. Inputs and data contract

- `SnapshotData.proxies` (n, 4) float32 with `proxy_source_sha256` = SHA-256 of the snapshot's **own active**
  edge index (refused otherwise), so proxies of one graph can never be paired with another graph.
- `FoldData.proxy_scaler`: the training-fitted proxy scaler. It is required when proxies are present, must belong to
  the same fold and feature set, and is never refitted on validation, perturbed or test graphs.
- Availability masks are not stored with the data: the network derives them from the active edge index on every
  forward pass, so masks always describe the graph that is actually used for message passing.
- Configuration (`DirectionalConfig`): `feature_set` ∈ {TX, LOCAL, FULL} with `in_dim` fixed to 21 / 93 / 165;
  `proxy_mode` and `fusion` are fixed by the model ID and validated (RA: `gate_aligned`, `gate`). A TX model refuses
  a LOCAL/FULL fold (sentinel A3).

## 4. Training

The Phase 4 engine is reused unchanged (TRAINING_ENGINE.md): weighted BCE with training-only `pos_weight`, sum per
snapshot group divided by the fold's total labelled training nodes, gradient accumulation, one optimizer step per
epoch (D-57), early stopping on pooled validation AP (ties keep the earlier epoch), best-state restoration,
checkpoints (`torch-state-dict`, `weights_only`), synthetic ledger. The engine only adds the proxy matrix to a
batch when the network declares `uses_proxies`.

## 5. Structural robustness

On a P1/P2 graph (STRUCTURAL_ROBUSTNESS_PROTOCOL): the generator receives only the edge index, node count and its
seed; node identities, features and labels are unchanged; proxies are **recomputed on the active graph** and
normalised with the training scaler (`models.proxy_inputs.with_active_graph`); masks are recomputed by the network.
Under P2 the raw degree proxies are unchanged exactly (directed degrees preserved); similarities can change. Under
P1 degrees and availability change. Verified in `tests/unit/test_directional_phase5.py::test_perturbation_integration`
and sentinel A10.

## 6. Parameter accounting (actual counts from code; `elliptic-gnn models parameters`)

TX (d_in = 21), d = 64, L = 2:

| Block | Dir-SAGE (Phase 4) | Dir-SAGE-G | RA-DirSAGE | SP-DirSAGE | RI-DirSAGE-G | masked-uniform |
|---|---|---|---|---|---|---|
| Input projection | 1,408 | 1,408 | 1,408 | 1,408 | 1,664 (25 inputs) | 1,408 |
| Layer transforms W_self, W_in, W_out (each layer) | 12,288 | 12,288 | 12,288 | 12,288 | 12,288 | 12,288 |
| Layer bias b (each layer) | 64 | 64 | 64 | 64 | 64 | 64 |
| Gate W_g, b_g (each layer) | 0 | 579 = 3·192 + 3 | 591 = 3·196 + 3 | 591 | 579 | 0 |
| Output head | 65 | 65 | 65 | 65 | 65 | 65 |
| **Total** | **26,177** | **27,335** | **27,359** | **27,359** | **27,591** | **26,177** |

- RA − Dir-SAGE-G = **24** = 2 layers × (4 proxy inputs × 3 gate outputs), exactly as expected (MODEL_DESIGN §6).
  This capacity difference is real and is not hidden: it is the reason SP-DirSAGE exists (CONTROLLED_ABLATION_MODELS
  §3).
- RA = SP exactly (identical architecture; same parameter names and shapes; sentinel A8).
- RI − Dir-SAGE-G = 256 = 4 · 64 (wider input projection); RI − RA = 232.
- Gate overhead per layer: 579 / 12,352 = 4.7 % (Dir-SAGE-G) and 591 / 12,352 = 4.8 % (RA).
- d = 128: Dir-SAGE-G 1,155 and RA 1,167 gate parameters per layer; totals in `models describe <id>`.

## 7. Computational complexity (per layer, n nodes, |E| edges, width d)

| Step | Time | Extra memory vs Dir-SAGE |
|---|---|---|
| Directional means (2 scatters) | O(\|E\| d) | none |
| Transforms | O(3 n d²) | none (Dir-SAGE also has three transforms) |
| Gate logits | O(n · 3 · (3d + 4)) | the (n, 3, d) channel stack and (n, 3) logits |
| Masked softmax and fusion | O(n · 3 · d) | (n, 3) weights |
| Mask | O(\|E\| + n), once per forward pass | (n, 3) booleans |

The proxies are precomputed per graph (O(\|E\| · d_in), Phase 3). Gate diagnostics are produced only on request
(`return_gates=True` / `DirectionalModel.gate_diagnostics`); the default training path stores no fusion weights.
Synthetic timings exist only for tiny graphs and are **not** an estimate of real training time (RESOURCE_PROFILING).

## 8. Limitations

- The proxies are descriptors, not validated reliability measures; the gate weights are not reliability scores or
  causal importances (GATE_DIAGNOSTICS.md).
- d_out and s_out use later transactions (forward information), as message passing does (MODEL_DESIGN §4.3).
- Static proxies use input-space similarity, which irrelevant feature dimensions can dominate.
- Nodes with a single available channel (isolated nodes) have fixed weights (1, 0, 0); proxy conditioning can only
  act on nodes with at least two available channels.
- The 24-parameter capacity difference to Dir-SAGE-G is controlled by SP-DirSAGE, not removed; SP's own limits
  apply (T33).
- Masked softmax with exact zeros differs from MODEL_DESIGN's "−1e9 logits" only in that masked weights are exactly
  0 by construction rather than by float underflow (D-68).

## 9. Real-data adapter contract (Phase 3 artifacts → FoldData)

`models/adapter.py` defines the interface (`ArtifactSource` protocol), the request (`AdapterRequest`), the expected
identity from the committed manifests (`ExpectedIdentity`) and `build_fold`. In Phase 5 it is tested only on the
synthetic `SyntheticArtifactSource`; a development source is refused by the authorisation guard **before any artifact
is accessed** (sentinel A11). Checks, in order: authorisation; dataset-manifest hash; feature set allowed for the fold;
training/validation membership (contiguous, below the test start 35, otherwise `TestAccessDenied`); directed
representation; node-order hash; feature-scaler and proxy-scaler hashes; proxy alignment (row count, stored masks vs
recomputed masks, degree proxies vs the scaler, similarity proxies vs a recomputation within `similarity_atol`);
perturbed edge-index hash and node set, with proxies recomputed on the active graph; SP permutation hashes. Each
tampered input is refused in `test_adapter_refuses_tampered_artifacts` (11 cases).

**Open for Phase 6 (T40):** the stored features are float32 while Phase 3 computed similarities from float64
standardised values, so the adapter compares similarities within a tolerance. For perturbed graphs Phase 6 must use
one recomputation path for clean and perturbed proxies (either recompute clean proxies from float32 features as well,
or read raw development features through the audited loader and use `FeatureScaler.transform64`).
