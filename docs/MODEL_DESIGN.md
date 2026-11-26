# Model Design

Status: **DRAFT / PENDING_APPROVAL** (revised in Phase 0-R1, Phase 1 and Phase 1-R1). Phase 4 implemented the
baselines and Phase 5 the directional models (§9); both are exercised on synthetic data only.

## 1. Model set

### 1.1 Mandatory

| ID | Name | Graph | Role |
|---|---|---|---|
| `rf` | Random Forest | no | strong tabular baseline (best model in L01 and L10) |
| `xgb` | XGBoost | no | strong tabular baseline (L04, L32) |
| `mlp` | MLP | no | neural no-graph control (same skeleton as the GNNs) |
| `sage` | **GraphSAGE** | undirected | undirected reference (L13) |
| `dirsage` | **Dir-SAGE** | directed | direction-aware reference = Dir-SAGE of L17 |
| `dirsage_g` | **Dir-SAGE-G** | directed | node-specific gated directional aggregation (ACM-style mixing, L21, over direction channels) |
| `ra_dirsage` | **RA-DirSAGE** | directed | reliability-aware gated candidate (working name; §4) |
| `ri_dirsage_g` | **RI-DirSAGE-G** (control C7) | directed | reliability proxies as *input features* to Dir-SAGE-G, *not* as gate inputs (§5) |
| `sp_dirsage` | **SP-DirSAGE** (shuffled-proxy control; mandatory, D-29 as revised in Phase 1-R1) | directed | RA-DirSAGE architecture and parameter count, fed proxy vectors jointly permuted across nodes within each snapshot: same capacity, no true proxy–node alignment (§5.1) |

### 1.2 Optional (not run unless approved)

| ID | Name | Why optional |
|---|---|---|
| `lr` | Logistic Regression | Weak baseline. It anchors comparability with L01, but published numbers come from other protocols anyway. Cheap: 13 fits. |
| `gcn` | GCN | GraphSAGE already covers the undirected GNN. It adds comparability with L01/L10 at about 27 fits. |
| `dirsage_uniform` | Uniform directional fusion | Dir-SAGE (fixed sum) is the fixed-fusion reference. Uniform fusion only adds a normalisation difference. |
| `ra_dirsage_disp` | RA-DirSAGE + dispersion proxy | Keeps the core proxy set minimal (§4.2) |

Renamed in Phase 0-R1: "Direction-Aware GraphSAGE" → Dir-SAGE; "DA-Gated GraphSAGE" → Dir-SAGE-G (D-02 revised).

## 2. Shared skeleton (all neural models)

input x_v (standardised, fold-fitted) → Linear(d_in → d_h) → ReLU → L = 2 message-passing layers (ReLU, dropout
between layers) → Linear(d_h → 1) → sigmoid. The MLP replaces the message-passing layers with Linear layers of the same width.

Training is full-batch per snapshot, on a disjoint union of the training snapshots. This is exact, because no edges cross time steps.

Empty neighbourhoods: mean aggregation over ∅ is defined as the 0-vector. Masks prevent it from receiving weight
in the gated models (§3).

## 3. Directional layers

Notation: N_in(v) = {u : (u→v) ∈ E_t}; N_out(v) = {u : (v→u) ∈ E_t}; m_in(v), m_out(v) are means of h_u (0 if empty).
a_in(v) = 1[|N_in(v)| > 0]; a_out(v) = 1[|N_out(v)| > 0].

```
z_self = W_self h_v          z_in = W_in m_in(v)          z_out = W_out m_out(v)      (no bias in W_in, W_out; D-09)

Dir-SAGE    : h'_v = σ( z_self + z_in + z_out + b )
Dir-SAGE-G  : g = W_g [z_self ‖ z_in ‖ z_out] + b_g ;  α = masked_softmax(g, [1, a_in, a_out])
              h'_v = σ( α_self z_self + α_in z_in + α_out z_out + b )
RA-DirSAGE  : g = W_g [z_self ‖ z_in ‖ z_out ‖ r_v] + b_g ;  α, h'_v as in Dir-SAGE-G
```

`masked_softmax` sets the logits of masked channels to −1e9 before the softmax. α ≥ 0 and Σα = 1. An isolated node
gets α = (1, 0, 0). (Phase 5 implementation: masked weights are exactly 0 by construction rather than by
underflow of −1e9; identical weights, no −inf/NaN; D-68, MASKED_DIRECTIONAL_GATING §3.)

GraphSAGE (mean, undirected): `h'_v = σ(W_self h_v + W_nb mean_{u∈N_und(v)} h_u + b)`.

## 4. Reliability proxies (RA-DirSAGE)

**Terminology.** r_v is a vector of **neighbourhood descriptors used as proxies**. They are *not* validated reliability
measures. We do not assume that high similarity or high degree means a more trustworthy neighbourhood. The model
learns how, or whether, to use them.

### 4.1 Core set (4 dims; D-15)

Computed on the *input* features x̃ of the **active feature set** (fold-standardised; TX in all primary experiments, LOCAL or FULL only in the secondary benchmark; never across feature sets),
for each snapshot graph (clean or perturbed):

| Proxy | Definition | Empty-neighbourhood value | Cost |
|---|---|---|---|
| d_in(v) | log(1 + \|N_in(v)\|) | 0 | O(\|E\|) |
| d_out(v) | log(1 + \|N_out(v)\|) | 0 | O(\|E\|) |
| s_in(v) | (1/\|N_in\|) Σ_{u∈N_in} cos(x̃_v, x̃_u), with cos(a, b) = a·b / (‖a‖‖b‖ + ε), ε = 1e-8 | 0 (masked) | O(\|E\|·D) |
| s_out(v) | same over N_out | 0 (masked) | O(\|E\|·D) |

r_v = [d_in, d_out, s_in, s_out], then standardised with statistics fitted on the **clean training snapshots of the
current fold**: degree components over all nodes; each similarity component over the nodes that have that
neighbourhood; after the transform, unavailable similarities are set to 0 (Phase 3, D-49; RELIABILITY_PROXY_SPECIFICATION).

Availability masks a_in and a_out are used **as masks**, not as extra inputs: they are already implied by d = 0.

### 4.2 Optional proxy (not in core)
Dispersion: q_in(v) = (1/D) · [ mean_{u∈N_in} ‖x̃_u‖² − ‖mean_{u∈N_in} x̃_u‖² ], the trace of the neighbour covariance
divided by D. It is computed with two scatter-means in O(|E|·D), with **no covariance matrix**. It is 0 for
|N| ≤ 1. Likewise q_out.

### 4.3 Access, leakage and interpretation

| Aspect | Status |
|---|---|
| Labels used | **None.** Proxies are label-free (true labels are never gate inputs). |
| Data used | Features and edges of the same snapshot only. Computable at prediction time **under the snapshot-level retrospective setting**. |
| Forward information | N_out(v) are later transactions that spend v's outputs, so d_out and s_out are *not* real-time-available. This is the same caveat as message passing and FULL features. |
| Unknown nodes | Their features enter the proxies (label-free, observed). |
| Fold isolation | The proxy scaler is fitted on the training snapshots of each fold only. |
| Perturbation | Proxies are recomputed on every perturbed graph (STRUCTURAL_ROBUSTNESS_PROTOCOL §5). |
| Shift | Degree and similarity distributions may drift over time. Out-of-range values are reported, not clipped. |

### 4.4 Static (precomputed) vs dynamic (hidden-state) proxies

| | Static, from input features (chosen) | Dynamic, from layer-wise hidden states |
|---|---|---|
| Label-free and auditable | yes; computed once per graph | yes, but entangled with training |
| Leakage audit | simple: deterministic function of (X_t, E_t) | harder |
| Cost | negligible, precomputed | per layer and per step; extra backprop |
| Recompute on perturbation | trivial | automatic |
| Expressiveness | fixed input-space notion of similarity; may be dominated by irrelevant feature dimensions | adapts to learned representation (cf. GNNGuard L33) |
| Circularity | none | the gate is conditioned on representations it shapes |
| Interpretability for E8 | the proxy has a fixed meaning | the meaning shifts during training |

Static proxies are chosen for the core design. Dynamic proxies are recorded as future work.

## 5. Control C7: RI-DirSAGE-G (reliability-input control)

The same r_v (same definition and scaler) is **concatenated to the node input features**: x'_v = [x̃_v ‖ r_v].
This is then fed to the **unchanged Dir-SAGE-G**, whose gate sees only [z_self ‖ z_in ‖ z_out].

- **Purpose:** to separate "the proxies carry predictive information" from "using the proxies *in the gate* helps".
  - If RA-DirSAGE > Dir-SAGE-G but RA-DirSAGE ≈ RI-DirSAGE-G, any benefit comes from the extra information, not
    from reliability-conditioned gating.
- **Known limitation:** in RI-DirSAGE-G the gate can still access r_v *indirectly* through z_self, and neighbours'
  r_u reach z_in and z_out. So the contrast is "explicit, per-layer gate conditioning" versus "proxies available
  as features". An alternative, readout-only injection, is optional (not planned).
- **Hyperparameters:** inherited from RA-DirSAGE's selected configuration (D-11 revised), so only the injection point changes.
- **Parameters:** RI adds about 4·d_h (input projection). RA adds 3·4 = 12 per layer (gate). Both are reported.

## 5.1 Shuffled-proxy control: SP-DirSAGE (D-29, revised in Phase 1-R1)

**Purpose.** SP-DirSAGE is **not only a parameter-matched control.** Under equal capacity, it tests whether the
**correct alignment between each node and its own proxy vector** matters. The capacity question is part of it:
RA-DirSAGE has 3·4 = 12 more parameters per layer than Dir-SAGE-G (24 for L = 2; §6), and SP-DirSAGE matches
RA-DirSAGE exactly.

**Why permutation, not other matching methods (Phase 1 assessment):**

| Matching method | Parameter difference to RA-DirSAGE | New confound? | Verdict |
|---|---|---|---|
| Widen Dir-SAGE-G's hidden size d_h | the smallest step (64 → 65) adds ≈ +880 parameters, about 37× the gap | yes: changes every layer | rejected |
| Add 4 constant gate inputs | 0 | function class equals Dir-SAGE-G (constant = bias) | rejected (uninformative) |
| **Shuffled proxy vectors (SP-DirSAGE)** | **0** (identical architecture) | shuffled proxies are structured noise with the true marginal distribution; see limits below | **chosen** |

**Definition and permutation policy (pre-registered; protocol YAML `shuffled_proxy_control`):**
- **Architecture, configuration and optimizer policy** are identical to RA-DirSAGE (inherited, D-11R).
- **Within-snapshot permutation.** For each snapshot t, the rows of the proxy matrix R_t (all nodes, labelled and
  unknown) are permuted by π_{s,t}.
- **Joint permutation of all four proxy dimensions.** A node receives another node's complete vector
  [d_in, d_out, s_in, s_out], so the joint distribution of the proxies is preserved.
- **No cross-snapshot permutation** and **no label-conditioned permutation** (π ignores labels).
- **Deterministic and recorded seeds:** π_{s,t} = `default_rng(derive_seed(s, "sp", t)).permutation(|V_t|)`, where s is
  the model seed.
- **Training and evaluation use the same rule.** Every training, validation and (Phase 9) test snapshot gets its own
  π_{s,t}, derived the same way. Nothing is chosen by looking at results (no test-driven permutation selection).
- **Perturbed graphs:** the proxies are first **recomputed on the perturbed graph** (from TX features), and then the
  **same** π_{s,t} as on the clean snapshot is applied. P1/P2 do not change the node set, so the clean-to-perturbed
  difference reflects only the proxy values.
- **Separate permutation manifests:** `artifacts/manifests/sp_permutations.json`, one entry per (seed, t), with the
  SHA-256 of π. They are separate from the perturbation manifest.
- **Scaling:** within-snapshot permutation preserves each snapshot's proxy distribution, so the fold-fitted proxy scaler
  is unchanged.

**Interpretation (PF8, ra_dirsage vs sp_dirsage; plus PF5 ra vs dirsage_g):**

| Pattern | Reading |
|---|---|
| RA > SP and RA > G | the gain needs correctly aligned proxies, not just extra parameters or inputs |
| RA ≈ SP > G | the extra gate inputs act as a regulariser or noise; no evidence that the aligned proxies inform the gate |
| RA ≈ SP ≈ G | no detectable effect of proxy conditioning |

**Limits.** Pure causal isolation is **not** claimed. Shuffled proxies keep the marginal distribution but inject
structured noise, and the model may learn to suppress the gate's proxy weights (approaching Dir-SAGE-G), to use the
noise as regularisation, or be harmed by it. Each of these differs from "no proxies".

SP-DirSAGE is trained on TX, F3, with the 5 final seeds and the same loss, early stopping and evaluation protocol. It is
evaluated on clean graphs and under perturbation (E5-ROB). **RI-DirSAGE-G is kept.** Its known limitation (the gate
sees the proxies indirectly via z_self, §5) means that RA vs RI separates "explicit gate conditioning" from "proxies
available as features", not "gate" from "no gate".

## 6. Parameter fairness

For d_h = 64, L = 2 (independent of d_in: TX has d_in = 21, LOCAL 93), counting the message-passing layers only (the shared input and output
layers are identical across models):

| Model | Transform params per layer | Gate params per layer |
|---|---|---|
| GraphSAGE | 2·d_h² + d_h | 0 |
| Dir-SAGE | 3·d_h² + d_h | 0 |
| Dir-SAGE-G | 3·d_h² + d_h | 3·(3·d_h) + 3 = 9·d_h + 3 |
| RA-DirSAGE | 3·d_h² + d_h | 3·(3·d_h + 4) + 3 |
| SP-DirSAGE | 3·d_h² + d_h | 3·(3·d_h + 4) + 3 (identical to RA-DirSAGE) |

The gate overhead is about 4.7% (Dir-SAGE-G: 579 / 12,352) and 4.8% (RA-DirSAGE: 591 / 12,352) of a directional layer at d_h = 64. Dir-SAGE has 1.5× GraphSAGE's transform
parameters. That is an intrinsic property of directional aggregation (also noted in L17): it is reported and is a
named threat (T08). Exact counts are produced by code in Phase 5 and reported for every model.

**Phase 5 actual counts (TX, d_h = 64, L = 2, whole network):** Dir-SAGE 26,177; Dir-SAGE-G 27,335 (gate 579 per
layer, as above); RA-DirSAGE 27,359 (gate 591 per layer; +24 = 2 × 4 × 3 vs Dir-SAGE-G); SP-DirSAGE 27,359 (= RA);
RI-DirSAGE-G 27,591 (+256 = 4 · d_h in the input projection vs Dir-SAGE-G); masked-uniform 26,177. Layer-by-layer
breakdown: PROPOSED_ARCHITECTURE §6; `elliptic-gnn models parameters`.

## 7. Correctness tests (Phase 5; specification)

- 3-node chain a→b→c: for b, N_in = {a} and N_out = {c}. The undirected builder gives b two neighbours.
- Gate: α ≥ 0, Σα = 1. Masked channels get exactly α = 0 and zero gradient through W_in/W_out for that node. An isolated node gets α = (1, 0, 0). No NaN/Inf for degree-0 nodes or for nodes with an all-zero feature vector (ε in the cosine).
- With constant gate logits, Dir-SAGE-G equals uniform masked fusion.
- The proxy functions match a brute-force reference on random small graphs. Recomputing them on a perturbed graph changes only the affected nodes.
- True labels are not reachable from any gate input (a static check on the forward signature).

## 8. Loss

Default: weighted BCE, pos_weight = n_licit / n_illicit from the training fold.
Optional: BCE and focal loss (γ = 2, no α).

## 9. Phase 5 implementation status (synthetic data only)

| Item | Where | Status |
|---|---|---|
| Shared directional layer (self/in/out, bias-free transforms, one bias after fusion) | `models/gnn/directional.py`; MASKED_DIRECTIONAL_GATING §1 | implemented; equals Phase 4 Dir-SAGE with `fusion="sum"` |
| Dir-SAGE-G, RA-DirSAGE, SP-DirSAGE, RI-DirSAGE-G | `models/proposed.py`; PROPOSED_ARCHITECTURE, CONTROLLED_ABLATION_MODELS | implemented |
| Masked-uniform fusion (optional `dirsage_uniform`) | same layer, `fusion="uniform"` | implemented; not in the budget (CONTROLLED_ABLATION_MODELS §4.1) |
| §7 correctness tests | `elliptic-gnn models math-check`; `tests/unit/test_directional_phase5.py` | all pass (CPU and CUDA) |
| Gate export per node and layer | GATE_DIAGNOSTICS | implemented |
| Static proxies, same r_v in every layer's gate | §4.4; `models/proxy_inputs.py` | implemented |

No conflict between this document, RESEARCH_PROTOCOL and EXPERIMENT_MATRIX was found that required a design change.
Two refinements are recorded: exact-zero masking instead of −1e9 (D-68) and hyphenated aliases of the model IDs at the
CLI (canonical IDs unchanged, D-71).
