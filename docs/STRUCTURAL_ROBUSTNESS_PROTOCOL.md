# Structural Robustness Protocol (synthetic, inference-time)

Status: **DRAFT / PENDING_APPROVAL** (added in Phase 0-R1; revised in Phase 1 and Phase 1-R1). Serves RQ4. Experiment ID: **E5-ROB**.

## 1. Scope

This experiment measures how much trained GNNs degrade when the **graph given at inference** is perturbed in a
controlled, synthetic way. It is an **inference-time structural robustness** test:

- Models are trained once, on **clean** development graphs (fold F3: steps 1–28).
- Models are evaluated on clean and on perturbed versions of the evaluated snapshots.
  - During development: validation snapshots 29–34.
  - Phase 9 only: the locked test snapshots 35–49.
- There is **no** retraining per perturbation level, **no** threshold re-tuning per condition, and **no** test-time adaptation.
- Training-time corruption and adversarial training are out of scope unless the user approves them.

These perturbations are synthetic. They are not adversarial attacks and are not claimed to model real-world graph errors.

## 2. Feature set

The experiment uses **TX** features only (Phase 1-R1, D-37). The reliability proxies are recomputed on each
perturbed graph **from TX features**. Computing proxies from LOCAL or FULL features is forbidden here.

FULL features contain statistics pre-aggregated over the *original* neighbourhood (L01). Perturbing the graph while
keeping those statistics would mix clean and corrupted structural information. LOCAL robustness (O-SECROB) is optional
and inference-only.

**Not a simulation of truncated neighbourhoods.** Synthetic deletion (P1) is **not** a validated simulation of the
real missing-neighbourhood mechanism in Elliptic (L09 M4, time-window truncation).

## 3. Perturbation types

All perturbations act **within one snapshot** at a time. They never create cross-snapshot edges. Every node of
the snapshot (labelled and unknown) can be an endpoint, because unknown nodes are part of the message-passing graph.

### P1: random directed edge deletion
- Given the directed edge set E_t of snapshot t and a level ρ, remove k_t = round(ρ · |E_t|) edges, sampled
  uniformly without replacement.
- **Realised ratio** = k_t / |E_t|. It differs from ρ only by rounding, and is reported.
- Degrees decrease, so the degree-based reliability proxies change. This is intended: P1 tests whether models
  cope with missing information.

### P2: degree-preserving directed rewiring (primary)
- Directed double-edge swap: pick two distinct edges (a→b) and (c→d) uniformly and replace them with (a→d) and (c→b).
- A swap is rejected if it would create a self-loop (a = d or c = b), or an edge already present in the current
  edge set (no duplicates).
- Every accepted swap keeps **each node's in-degree and out-degree exactly**.
- **Target:** at least ⌈ρ · |E_t|⌉ original edges are no longer present.
- **Realised ratio** ρ̂_t = |E_t \ E'_t| / |E_t|. Each accepted swap can remove up to 2 original edges, and later
  swaps can restore earlier ones, so ρ̂_t ≠ ρ in general.
- Swapping stops when ρ̂_t ≥ ρ, or after A_max = 100 · |E_t| attempts. **Snapshots that do not reach the target are
  reported, never silently accepted.** Hub-dominated or very small snapshots may not reach it.
- **Verification:** the in- and out-degree vector of every node equals the clean one (exact assertion), there are
  no self-loops or duplicates, and every endpoint lies in V_t.

### Levels
ρ ∈ {0 (clean), 0.10, 0.25, 0.50}. Six perturbed conditions in total (two types × three non-zero levels).

## 4. Determinism and manifests

- Perturbation seeds: **R = 3 realisations**, with base seeds {101, 202, 303}.
- The per-snapshot generator is `numpy.random.default_rng(SeedSequence([base_seed, type_id, int(1000·ρ), t]))`.
  The same graph is therefore produced on every run and machine (same numpy version).
- **Identical perturbed graphs are given to all compared models.** Graphs are generated once, stored under
  `artifacts/perturbations/`, and loaded by hash.
- The original graphs are never modified in place. The clean edge index is read-only, and a test checks it is
  unchanged after perturbation.
- Manifest `artifacts/manifests/perturbations.json`, one entry per (type, ρ, seed, t), with fields:
  `edge_hash` (SHA-256 of the sorted int64 edge array), `n_edges`, `target_ratio`, `realised_ratio`, `target_reached`,
  `condition_status` (ACHIEVED / PARTIAL / FAILED_REWIRING, at the condition level),
  `degree_check` (P2), `self_loops = 0`, `duplicates = 0`.
- Perturbed **test** graphs (steps 35–49) are generated only after Phase 9 authorisation. The generator code and the
  seeds are frozen beforehand.

## 5. Topology-dependent inputs

All topology-dependent quantities are **recomputed** on every perturbed graph:
- neighbourhood means;
- availability masks;
- the RA-DirSAGE reliability proxies (degrees, similarities);
- the undirected graph for GraphSAGE (symmetrised from the perturbed directed graph).

Scalers for the reliability proxies stay the ones fitted on the clean training fold. Proxies outside the training
range are **not** clipped; their range is reported.

**Phase 3 implementation.** The generators are implemented and validated (PERTURBATION_GENERATOR_VALIDATION):
- the 108 development perturbed graphs (F3 validation snapshots 29–34) are stored once and shared by every model and
  feature set;
- all 9 P2 conditions are ACHIEVED, with exact degree preservation;
- P1 deletion counts are exact.

Proxies on perturbed graphs are recomputed at evaluation time with the clean-trained feature and proxy scalers. Two
artifact types are kept apart:
- **inference-time robustness**: this protocol;
- **training-time topology ablation** (E2-TOPO): a separate seed stream, not materialised in Phase 3.

**P1 limitation.** Synthetic deletion is not a validated simulation of the truncated neighbourhoods in Elliptic
(L09 M4; T34).

## 6. Models evaluated

GNNs trained on clean TX F3 graphs, with all 5 seeds each:

| Model | Description |
|---|---|
| GraphSAGE | undirected reference |
| Dir-SAGE | direction-aware reference |
| Dir-SAGE-G | node-specific gated directional aggregation |
| RA-DirSAGE | reliability-aware gated candidate |
| RI-DirSAGE-G | reliability-input control |
| SP-DirSAGE | shuffled-proxy control: proxies are recomputed on the perturbed graph first, then the fixed per-snapshot permutation π_{s,t} (the same as on the clean graph) is applied (MODEL_DESIGN §5.1) |

MLP, RF and XGBoost do not use the graph, so they are **flat reference lines**. They are not re-evaluated.

## 7. Thresholds

Thresholds τ_F1 and τ_lowFPR are frozen from the **clean validation** predictions. They are applied unchanged
under every perturbation, so the realised FPR under perturbation is part of the result.

## 8. Metrics

- **Primary robustness metric (pre-registered): RDA, Robustness Degradation Area, under P2.**
  - AUPC = (1/0.5) ∫₀^0.5 AP(ρ) dρ, the trapezoidal rule over ρ ∈ {0, 0.1, 0.25, 0.5}, with AP(ρ) averaged over the
    R realisations.
  - The normalised weights are w = (0.10, 0.25, 0.40, 0.25), so
    RDA = 0.25·ΔAP(0.10) + 0.40·ΔAP(0.25) + 0.25·ΔAP(0.50).
  - RDA is the average AP lost over the perturbation range. A lower RDA means less degradation.
  - **RDA can be negative** if perturbed graphs give higher AP. That is reported as a finding (cf. L10), not as an error.
  - RDA is computed **per seed** and then averaged over the 5 seeds (single-model primary; STATISTICAL_ANALYSIS_PLAN §4).
- **Mandatory companions (Phase 1 revision; definitions in STATISTICAL_ANALYSIS_PLAN §6.1):**
  - clean AP;
  - AP per corruption level;
  - mean perturbed AP;
  - worst-condition AP;
  - absolute AP degradation;
  - the performance–corruption curve.
- **Interpretation rule.** A model with a lower RDA is called more robust only if its mean perturbed AP is not lower
  as well. A low RDA that comes from a low clean AP is never reported as robustness (STATISTICAL_ANALYSIS_PLAN §6.1).
- **Secondary:**
  - relative degradation (AP(0) − AP(ρ)) / AP(0), only if AP(0) ≥ 2× the illicit prevalence (otherwise not reported);
  - illicit F1 and realised FPR at the frozen per-seed thresholds;
  - RDA under P1.
- **Gate diagnostics (descriptive):** change in mean α_self/α_in/α_out between clean and perturbed graphs, per
  degree bin. **Not evidence of causal robustness.**
- No assumption that performance falls monotonically with ρ. Non-monotone curves are reported as observed.

## 9. Statistics

See STATISTICAL_ANALYSIS_PLAN §6.
- Model seeds: metrics are computed per seed and averaged over seeds (primary). The seed ensemble is a secondary analysis.
- Perturbation realisations: metrics are averaged over the R = 3 realisations (fixed Monte-Carlo replicates, not independent observations).
- Inference: paired time-step bootstrap of ΔRDA between models, with identical realisations for both models.

## 10. Cost

0 additional training runs. Inference-only evaluations (development, on validation):
6 models × 5 seeds × 6 conditions × 3 realisations = **540**. The same number again on test in Phase 9.
Realised ratios and the ACHIEVED / PARTIAL / FAILED_REWIRING classification follow STATISTICAL_ANALYSIS_PLAN §6.1.
Graph generation: 6 conditions × 3 realisations × 6 validation snapshots (development).

## 11. Phase 4 implementation status

- The RDA, realisation-averaging and comparability rules (§8–§9) are implemented in
  `src/elliptic_gnn/statistics/robustness.py` and unit-tested on synthetic values:
  - RDA example = 0.18;
  - negative RDA allowed;
  - nominal RDA withheld under FAILED_REWIRING (`NOT_ESTIMABLE_NOMINAL`);
  - realised-ratio RDA on the nominal grid reproduces the nominal weights;
  - nominal vs realised comparison refused.
- Thresholds for perturbed evaluation are those frozen on clean validation (§7; THRESHOLD_SELECTION.md).
- Sentinel M11 checks that perturbation keys do not depend on model, fold or feature set, so all models are
  evaluated on the same perturbed graphs.
- No model has been evaluated under perturbation. The E2-TOPO training graphs are still not materialised (deferred,
  D-52, D-61).

## 12. FROZEN robustness protocol (FAZ 6C, protocol v1.0.0)

Machine-readable version: `protocol_policies_v1.0.0.yaml`, section `robustness_protocol`.

**Fixed design.**
- Perturbation types: P1 directed edge deletion and P2 directed degree-preserving rewiring.
- Nominal levels 0, 0.10, 0.25 and 0.50; base seeds 101, 202 and 303.
- Training on clean graphs only; perturbations are applied at inference only, with no retraining or adaptation.
- Perturbed graph identities are shared across models.
- Proxies are recomputed through the common float64 path (D-74) with the training-fitted proxy scaler.
- Thresholds are fixed from clean validation data.

**Frozen rules.**
- **Achieved corruption ratio:** the edge-weighted pooled realised ratio per condition; per-snapshot ratios are in the
  perturbation manifest.
- **Status:** ACHIEVED if every snapshot reaches its target; PARTIAL if the pooled ratio is ≥ ρ − 0.02;
  FAILED_REWIRING if it is < ρ − 0.02.
- **FAILED_REWIRING:** the nominal RDA is not estimable; the realised-ratio RDA is reported as a sensitivity result.
- **Comparability (D-48):** nominal and realised RDA are never compared.
- **Reporting:** per snapshot and pooled.

**RDA (normalised trapezoid; negative values allowed):**

RDA = 0.25·ΔAP(0.10) + 0.40·ΔAP(0.25) + 0.25·ΔAP(0.50)

**Reported quantities.** Clean AP, per-level perturbed AP, absolute AP degradation, mean perturbed AP, worst perturbed
AP, RDA and the paired Method D uncertainty. A lower RDA alone is insufficient to claim improved robustness: the
mean perturbed AP must not be lower (SAP §6.1).

**Gate analysis.** It separates:
- changes in availability patterns;
- changes within unchanged availability patterns;
- learned weight changes;
- mechanical masking effects (a channel whose neighbours were removed gets weight 0 by construction).

## 13. E2-TOPO protocol (frozen for FAZ 7; no graph generated in FAZ 6C)

Machine-readable version: `protocol_policies_v1.0.0.yaml`, section `e2_topo_protocol` (D-93).

**Purpose.** RQ1(b) / PF2 topology utility. This is a **training-topology intervention**, kept separate from the
inference-time robustness evaluation in §12.

**Experimental unit.**

| Item | Setting |
|---|---|
| Models | GraphSAGE and Dir-SAGE, each with its selected configuration |
| Feature set and fold | TX, F3 |
| Seeds | 42, 123, 2026, 3407, 5678 (10 training runs) |

**Graph treatment.**
- Every development snapshot the model uses (training 1–28 and validation 29–34) is replaced by its rewired version.
- Features, labels, node sets, scalers and thresholds follow the normal pipeline on these graphs.
- Test-period rewired graphs are built only in Phase 9 under the test authorisation.

**Algorithm.** `graphs.perturb.rewire_edges`: a directed double-edge swap that preserves every node's in- and
out-degree and rejects self-loops and duplicate edges.
- Target ratio 1.0, with at most 100 × |E_t| attempts per snapshot.
- Seed `perturbation_rng(404, "P2", 1.0, t)`: one realisation shared by both models and all seeds.
- Maximum feasible rewiring **need not replace 100 % of the original edges**. The per-snapshot and pooled replaced
  fractions are reported, never hidden.

**Failure policy.** A generator error or an invalid graph is FAILED, with no fallback.

**Artifacts.**
- Graphs: `artifacts/graphs/<root>/e2_topo/seed404/snapshot_XX.npz`.
- `e2_topo_manifest.json`: edge hashes, replaced fractions and status.
- Dependencies: the selections of GraphSAGE and Dir-SAGE.
- Generation is authorised only in FAZ 7.
