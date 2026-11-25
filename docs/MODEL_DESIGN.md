# Model Design

Status: **DRAFT**. No implementation exists (implementation happens in Phases 4–5).

## 1. Model families (8, fixed; additions need user approval)

| # | ID | Family | Graph | Notes |
|---|---|---|---|---|
| 1 | `lr` | Logistic Regression | no | L2 penalty, class weighting allowed; deterministic solver → 1 run per configuration |
| 2 | `rf` | Random Forest | no | seeded; class_weight option |
| 3 | `xgb` | XGBoost | no | seeded; `scale_pos_weight` from training fold; CPU `hist` (GPU only if deterministic behaviour is verified) |
| 4 | `mlp` | MLP | no | the same depth, width and training loop as the GNNs: the "no graph" control |
| 5 | `gcn` | GCN (L14) | undirected + self-loops, symmetric normalisation | 2 layers |
| 6 | `sage` | GraphSAGE (L13), mean | undirected (symmetrised, deduplicated) | 2 layers |
| 7 | `dirsage` | Direction-Aware GraphSAGE = **Dir-SAGE (L17)** | directed | 2 layers, fixed sum of self/in/out |
| 8 | `dirsage_gated` | **DA-Gated GraphSAGE** (working name; proposed rename: Dir-SAGE-G) | directed | node-wise gate (§3) |

**Controls** (variants used in ablations; not separate families):

| ID | Purpose |
|---|---|
| `dirsage_uniform` | Same transforms and masks as `dirsage_gated`, with fixed weights α = 1/|available channels| (masked uniform) |
| `dirsage_pm` | Dir-SAGE with its hidden size increased so that its trainable parameter count matches `dirsage_gated` as closely as possible |
| `sage_in`, `sage_out` | Self + in-only, or self + out-only aggregation (E3) |

## 2. Shared GNN skeleton

input → [Linear(d_in → d_h) optional] → L message-passing layers (L = 2 by default) → dropout between layers →
Linear(d_h → 1) → sigmoid. Activation: ReLU. The MLP uses the same skeleton with the message passing removed.
The default is full-batch, per-snapshot training: the graph of each training snapshot is batched as a
disjoint union, which is exact because there are no cross-step edges.

## 3. DA-Gated layer (specification)

For node v, with incoming neighbours N_in(v) = {u : (u→v) ∈ E} and outgoing neighbours N_out(v) = {u : (v→u) ∈ E}:

```
m_in(v)  = mean_{u∈N_in(v)}  h_u      (0-vector if N_in(v) = ∅)
m_out(v) = mean_{u∈N_out(v)} h_u      (0-vector if N_out(v) = ∅)

z_self = W_self h_v
z_in   = W_in   m_in(v)
z_out  = W_out  m_out(v)

g      = W_gate [z_self ‖ z_in ‖ z_out] + b_gate          ∈ R^3
mask   = [1, 1{|N_in(v)|>0}, 1{|N_out(v)|>0}]
g_k    = g_k            if mask_k = 1
       = −∞ (−1e9)      otherwise
α      = softmax(g)                                         α ≥ 0, Σα = 1
h'_v   = σ(α_self z_self + α_in z_in + α_out z_out)
```

Properties to test (Phase 5):
- An isolated node gets α = (1, 0, 0): no NaN/Inf.
- A masked channel gets exactly 0 weight and **0 gradient** through its transform for that node.
- Incoming/outgoing orientation is checked on a 3-node synthetic chain a→b→c: for b, N_in = {a} and N_out = {c}.
- Gradients are finite. A gate with constant logits reduces to `dirsage_uniform`.
- **Bias question for D-09.** Should z_in/z_out include a bias? A bias makes "z_in of an empty neighbourhood" non-zero.
  Proposal: no bias inside W_in/W_out, one shared output bias.

**Parameter overhead** of the gate per layer: 3·d_h·3 + 3 = 9·d_h + 3, which is small relative to 3·d_h² for
the transforms. The parameter-matched control increases d_h of Dir-SAGE so that its count is ≥ the gated model's.

**Diagnostics saved:** α for every node at every layer, written at evaluation time for E8 (no retraining).

## 4. Dir-SAGE (reference)

`h'_v = σ(W_self h_v + W_in m_in(v) + W_out m_out(v))`, empty neighbourhoods → 0 contribution. This matches the
Dir-SAGE equation in L17 (mean aggregation on D⁻¹A and D⁻¹Aᵀ), apart from the global α, which we fix at
0.5/0.5 by construction (both directions used, separate weights).

## 5. Undirected GraphSAGE construction

Edge set E_u = E ∪ reverse(E), deduplicated, with no self-loops (GraphSAGE has an explicit self term).
Reciprocal pairs (u→v and v→u both present) collapse to one undirected neighbour relation. Their count is
reported in Phase 2.

## 6. Loss functions (E5)

- BCE.
- Weighted BCE with pos_weight = n_licit / n_illicit, from the training fold. **This is the default for E1.**
- Focal loss with γ = 2 and no α-balancing (pre-registered; not tuned, to keep E5 small).
