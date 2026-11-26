# Reliability Proxy Specification

Status: **DONE (Phase 3).** Code: `src/elliptic_gnn/graphs/proxies.py`. Committed summary:
`artifacts/manifests/graphs/proxy_scaler_manifest.json`, which holds aggregate statistics only: 4 means and 4 SDs per
scaler.

These are **neighbourhood descriptors used as proxies**, not true or validated reliability scores (T24).

## 1. Definition (per snapshot, on the active graph)

r_v = [log1p(d_in(v)), log1p(d_out(v)), s_in(v), s_out(v)].

- s_in(v) is the mean cosine similarity between x_v and each **in-neighbour** u (u → v). s_out(v) is the same over
  **out-neighbours** (v → u).
- x are the **fold-standardised features of the active feature set** (float64). TX experiments use TX features only;
  LOCAL and FULL proxies exist only for the F3 secondary benchmark (S3).
- **Inputs:**
  - Used: the features and edges of the same snapshot, computed snapshot-locally.
  - Not used: labels, predictions, validation labels, hidden representations or future snapshots.
- **Numerical conventions:**
  - a pair involving a zero-norm vector (‖x‖ ≤ 1e-12) gets similarity **0**, and the number of such pairs is reported
    (development: **0 pairs**);
  - cosine values are clipped to [−1, 1];
  - an empty neighbourhood gives s = 0 as a placeholder, and the availability masks keep that case separate from a real
    zero similarity;
  - every output is checked to be finite.

## 2. Normalisation (training-only, per fold and feature set)

| Component | Fit population | Missing values |
|---|---|---|
| log1p in-degree, log1p out-degree | all nodes of the clean training snapshots | none (degree 0 is a real value) |
| s_in | training nodes **with** an in-neighbourhood | after the transform, set to the neutral value **0** |
| s_out | training nodes **with** an out-neighbourhood | after the transform, set to **0** |

- An SD of 0 would be replaced by 1. This does not occur.
- Validation and perturbed graphs reuse the training-fitted proxy scaler; it is **never refitted** (S12).
- Proxies on perturbed graphs are **recomputed on the active perturbed graph**, using the same feature scaler and the
  same proxy scaler.

**Difference from the earlier design (reported, D-49).** MODEL_DESIGN §4.1 and the protocol's
`proxy_scaler.fit_scope` previously said "all nodes of the clean training snapshots" for all four components, with
empty neighbourhoods set to 0 before scaling. Including those placeholder zeros would bias the similarity mean and SD
towards 0 and would turn "no neighbourhood" into a non-zero standardised value. The policy above is the user's
preferred policy. It is applied and recorded as D-49, and it awaits user confirmation.

## 3. Fitted scalers (development)

| Fold / FS | Fit counts (d_in, d_out, s_in, s_out) | Mean | SD |
|---|---|---|---|
| F1 / TX | 77,604, 77,604, 59,809, 65,281 | 0.620, 0.698, 0.508, 0.418 | 0.456, 0.392, 0.542, 0.513 |
| F2 / TX | 100,193, 100,193, 76,105, 83,150 | 0.611, 0.688, 0.500, 0.410 | 0.459, 0.396, 0.539, 0.507 |
| F3 / TX | 116,529, 116,529, 87,456, 96,249 | 0.604, 0.683, 0.486, 0.394 | 0.462, 0.396, 0.550, 0.514 |
| F3 / LOCAL | same counts | 0.604, 0.683, 0.374, 0.308 | 0.462, 0.396, 0.474, 0.431 |
| F3 / FULL | same counts | 0.604, 0.683, 0.374, 0.315 | 0.462, 0.396, 0.357, 0.325 |

The degree components are identical across feature sets: they are topological. The similarity components differ:
they depend on the feature set.

## 4. Availability masks

`self = true`, `incoming = in_degree > 0` and `outgoing = out_degree > 0` are computed **from the active graph**.
- Development (clean): 34,738 nodes have no incoming channel and 24,018 have no outgoing channel; 0 are isolated.
- The original graph has no isolated nodes, but perturbed graphs do: under P1, an average of 828 / 2,484 / 6,305 nodes
  per condition become isolated at ρ = 0.10 / 0.25 / 0.50.
- Isolated nodes are never removed. Masked softmax belongs to Phase 5.

**Tested cases:** both directions, incoming only, outgoing only, isolated, a node becoming isolated after deletion, the
empty graph and a single-node graph.
