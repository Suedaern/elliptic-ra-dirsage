# Related Methods Comparison (RA-DirSAGE)

Status: **DRAFT** (Phase 0-R1). Literature IDs refer to LITERATURE_REVIEW.md.

Verification legend: **F** = equations or method read in the paper text; **A** = abstract, summary or snippets
only; **S** = secondary. Cells marked "?" were not verified.

## 1. Feature-by-feature comparison

Columns:
- Dir = separate in/out aggregation
- Ch = separate self/in/out channels
- NG = node-specific gating over channels
- Deg / Sim / Disp = degree, similarity or dispersion signal used to condition the aggregation
- Mask = explicit missing-channel masking
- Fin = financial or fraud application
- Temp = temporal generalisation evaluation
- Rob = structural robustness evaluation
- PM = parameter-matched controls

| ID | Method | Ver. | Dir | Ch | NG | Deg | Sim | Disp | Mask | Fin | Temp | Rob | PM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L17 | Dir-SAGE / Dir-GNN (2023) | F | ✔ | ✔ (Ω, W_in, W_out) | ✘ (global α, grid-searched) | ✘ | ✘ | ✘ | implicit (0-mean) | ✘ | ✘ | ✘ | ✘ |
| L16 | edGNN (2019) | A | ✔ | ✔ | ✘ | ✘ | ✘ | ✘ | ? | ✘ | ✘ | ✘ | ✘ |
| L15 | R-GCN, inverse relations (2018) | A | ✔ | ✔ | ✘ | normalisation only | ✘ | ✘ | ? | ✘ | ✘ | ✘ | ✘ |
| L08 | Reverse MP for AML (2024) | A | ✔ | ✔ | ✘ | ✘ | ✘ | ✘ | ? | ✔ (synthetic AML) | ? | ✘ | ✘ |
| L42 | DEDGAT (2023) | A | ✔ (separate in/out attention) | ✔ (dual embedding) | edge-level attention, not channel gate | ✘ | attention | ✘ | ? | ✔ (financial risk) | ? | ? | ? |
| L18 | Dir-Poly (2025) | F | ✔ | ✔ | ✘ (feature-wise σ gate, per-layer β) | ✘ | ✘ | ✘ | ✘ | ✘ | ✘ | ✘ | ✘ |
| L21 | ACM-GNN (2022) | A | ✘ (undirected) | ✔ (identity / low-pass / high-pass) | **✔ node-wise mixing** | ✘ | ✘ | ✘ | ? | ✘ | ✘ | ✘ | ✘ |
| L39 | FAGCN (2021) | A | ✘ | low/high-frequency | edge-level self-gating | ✘ | implicit | ✘ | ✘ | ✘ | ✘ | ✘ | ✘ |
| L33 | GNNGuard (2020) | A | ✘ | ✘ | edge-level weights | ✘ | **✔ cosine (hidden states)** | ✘ | pruning | ✘ | ✘ | ✔ (adversarial) | ✘ |
| L34 | SimP-GCN (2021) | A | ✘ | graph vs feature-kNN propagation | node-adaptive balance (formula ?) | ✘ | **✔ feature similarity** | ✘ | ✘ | ✘ | ✘ | ✔ (adversarial) | ✘ |
| L37 | Mowst (2024) | A | ✘ | MLP expert vs GNN expert | **✔ node-wise gate** | ✘ | ✘ | **✔ dispersion of weak-expert logits** | ✘ | ✘ | ✘ | ✘ | ✘ |
| L35 | CARE-GNN (2020) | A | relation-wise | relation channels | RL-tuned neighbour filtering | ✘ | **✔ label-aware similarity** (uses labels) | ✘ | filtering | ✔ (fraud) | ✘ | camouflage | ✘ |
| L36 | PC-GNN (2021) | A | relation-wise | relation channels | neighbour choosing | ✘ | ✔ distance-based | ✘ | ? | ✔ (fraud, imbalance) | ✘ | ✘ | ✘ |
| L38 | Tail-GNN (2021) | A | ✘ | ✘ | node-wise "localised" translation | **✔ degree (tail nodes)** | ✘ | ✘ | ✘ | ✘ | ✘ | ✘ | ✘ |
| L43 | HU-GNN (2025, preprint) | A | ✘ | ? | per-neighbour weights | via uncertainty | ✔ feature similarity | uncertainty | ? | ✘ | ✘ | ? | ? |
| L10 | Maganti (2026, preprint) | A | ✘ (undirected) | n/a | ✘ | ✘ | ✘ | ✘ | ✘ | ✔ Elliptic | ✔ | edge shuffle (training-time) | ✘ |
| **ours** | **RA-DirSAGE** | n/a | ✔ | ✔ | ✔ masked softmax over {self, in, out} | ✔ log in/out-degree as gate input | ✔ input-space cosine, per direction | optional | ✔ | ✔ Elliptic | ✔ | ✔ inference-time P1/P2 | controls (C7, optional PM) |

## 2. Closest relatives and differences

1. **Dir-SAGE (L17).** Same channel structure. The difference is that Dir-SAGE combines channels by a fixed sum
   (a dataset-level α at most). Ours uses node-wise, masked, proxy-conditioned convex weights.
2. **ACM-GNN (L21).** Same idea of node-wise adaptive channel mixing. The differences: ACM's channels are frequency
   filters on an undirected graph, ours are direction channels. Our gate is additionally conditioned on explicit
   label-free neighbourhood proxies. *ACM's exact gate equation has not been read (A-level); if it already takes
   extra node descriptors as input, the difference narrows.*
3. **Mowst (L37).** Node-wise gating between "self-only" (MLP) and "neighbourhood" (GNN) computation, conditioned on
   a dispersion or confidence signal. Conceptually the closest "reliance gate". Differences: an expert-level
   mixture of two whole models, no direction channels, and the conditioning signal is the weak expert's
   prediction dispersion, not input-space neighbourhood descriptors.
4. **GNNGuard (L33) and SimP-GCN (L34).** Similarity used to down-weight unreliable structure. The differences are
   edge-level weighting (GNNGuard) or graph-vs-kNN balancing (SimP-GCN) instead of a channel-level direction gate.
   Their evaluation targets adversarial poisoning, not temporal shift.
5. **CARE-GNN / PC-GNN (L35, L36).** Fraud-domain neighbour selection by (label-aware) similarity. We deliberately
   use **no labels** in the gate inputs.

## 3. Name check

A web search found **no model named "RA-DirSAGE", "RA-SAGE" or "RA-GNN"**. Related names exist:
- RAU-GNN ("relevance-aware"; different meaning).
- DPR-GM (2026 preprint) uses a "CV-based node reliability weighting (Node-W)" on a weighted-GraphSAGE backbone, for cyber-physical anomaly detection (L44, A-level).

The working name is not taken as far as the search shows, but "reliability-aware" is a common phrase. The paper
must define it precisely and avoid implying validated reliability.

## 4. Summary statement (for the paper, draft)

"RA-DirSAGE combines Dir-SAGE's separate self/in/out transforms [L17] with node-wise adaptive channel mixing in
the spirit of ACM-GNN [L21]. It conditions the mixing on label-free, direction-specific neighbourhood descriptors
(log-degree, input-space cosine similarity), related to similarity-based structure down-weighting [L33, L34] and
confidence-conditioned reliance gating [L37]. We do not claim that each component is new; we evaluate whether
this specific combination changes reliance on neighbourhood channels under temporal shift and structural perturbation."
