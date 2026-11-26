# Perturbation Generator Validation (P1, P2, SP permutations)

Status: **VALIDATED (Phase 3).** Code: `src/elliptic_gnn/graphs/perturb.py`, `permutation.py`.
Machine-readable: `artifacts/manifests/graphs/perturbation_manifest.json` (per-record and per-condition) and
`sp_permutation_manifest.json`.

## 1. Scope and fairness

- **Inference-time robustness artifacts:** F3 validation snapshots 29–34 (development evaluation of E5-ROB).
  - Grid: 2 types × 3 levels {0.10, 0.25, 0.50} × 3 seeds {101, 202, 303} × 6 snapshots = **108 perturbed graphs**.
  - Level 0 is the original graph; generating it was checked to reproduce the original exactly.
- **Seeds:** `default_rng(SeedSequence([base_seed, type_id, int(1000·ρ), t]))`, the protocol seeds. No new seeds were
  introduced.
- **Independence:** generation does not depend on the model seed, architecture, feature set, labels or performance
  (S6). The generator receives only the edge index, the node count, the level and the RNG. Topology is stored once and
  shared by every model and feature set.
- The original graph is immutable: topology hashes are unchanged after generation (S7).
- Perturbed test graphs (35–49) are **not** generated before Phase 9.
- **Topology ablation (E2-TOPO, training-time):** a separate artifact type with its own seed stream
  `derive_seed(model_seed, "topo", t)` and ρ = 1.0. The generator support is ready and tested; **nothing was
  materialised in Phase 3**, because no training is authorised. It is never mixed with inference perturbations.

## 2. P1: directed edge deletion

k = round(ρ·|E|) edges are deleted uniformly without replacement within each snapshot. The deleted indices are
recorded, and nodes, features and labels are unchanged.

| ρ | Records | Realised ratio min / mean / max | Exact count | Undirected effective | Isolated nodes after (mean per condition) |
|---|---|---|---|---|---|
| 0.10 | 18 | 0.0999 / 0.1000 / 0.1001 | ✔ | 0.1000 | 828 |
| 0.25 | 18 | 0.2499 / 0.2500 / 0.2501 | ✔ | 0.2500 | 2,484 |
| 0.50 | 18 | 0.4998 / 0.4999 / 0.5000 | ✔ | 0.4999 | 6,305 |

The ratios deviate from ρ only by rounding.

## 3. P2: directed degree-preserving rewiring

- **Swap:** (a→b, c→d) → (a→d, c→b).
- **Rejected:**
  - same edge drawn twice;
  - no change (a = c or b = d);
  - a self-loop would result (a = d or c = b);
  - a duplicate would result (the new edge already exists).
- **Corruption ratio:** |E \ E′| / |E|, computed from the edge sets. Swaps that restore original edges are subtracted.
  The number of accepted swaps is not used.
- **Stopping rule:** stop at ⌈ρ·|E|⌉ removed original edges or after 100·|E| attempts (bounded; no infinite loop).
- **Checks after every run:** every node's in- and out-degree is exactly equal; edge count and node set are preserved;
  there are no self-loops or duplicates.

| ρ | Conditions (seeds) | Status | Realised min / mean / max | Undirected effective | Attempts / accepted | Rejections (same / no-change / self-loop / duplicate) | Degree preservation |
|---|---|---|---|---|---|---|---|
| 0.10 | 3 | **3 ACHIEVED** | 0.1000 / 0.1004 / 0.1007 | 0.1004 | 3,399 / 3,364 | 0 / 12 / 3 / 20 | exact ✔ |
| 0.25 | 3 | **3 ACHIEVED** | 0.2500 / 0.2502 / 0.2507 | 0.2502 | 9,217 / 9,117 | 6 / 36 / 2 / 56 | exact ✔ |
| 0.50 | 3 | **3 ACHIEVED** | 0.5000 / 0.5002 / 0.5006 | 0.5002 | 22,258 / 22,035 | 8 / 61 / 8 / 146 | exact ✔ |

All 9 P2 conditions are ACHIEVED, and none are PARTIAL or FAILED_REWIRING. The maximum number of attempts in one
snapshot was 1,736, far below the 100·|E| budget. Total P2 runtime was 0.74 s. Every record also stores the runtime,
the attempt and rejection counts, `target_reached` and the edge hash.

**Unattainable targets** are reported, never hidden. On synthetic constrained graphs, a star 0 → {1, 2, 3} uses up the
budget of exactly 300 attempts with 0 accepted swaps and is classified FAILED_REWIRING (or PARTIAL when pooled with
achievable snapshots). A 2-cycle can only produce self-loops. These cases are tested. The 0.02 tolerance is applied
only in the protocol's condition-level PARTIAL rule (STATISTICAL_ANALYSIS_PLAN §6.1).

## 4. SP-DirSAGE permutations

- **Formula:** π_{s,t} = `default_rng(derive_seed(s, "sp", t)).permutation(n_t)`.
- **Grid:** model seeds {42, 123, 2026, 3407, 5678} × snapshots 1–34 = **170 permutations**.
- **Manifest fields:** snapshot, model seed, derived seed, node-order hash, permutation hash, source-graph hash, feature
  set TX, fold F3, and the number of fixed points (175 in total, as expected for random permutations).
- **Behaviour:**
  - the four proxy dimensions move together (a joint permutation);
  - the same π is used on clean and perturbed versions of a snapshot, as recompute → normalise → permute;
  - availability masks stay those of the real active graph and are **not** permuted.
- **Limitation (T33):** this creates a possible proxy–mask inconsistency. For example, a node can carry a proxy vector
  with d_in = 0 while its incoming channel is available. It is part of the control's design.
- The SP model itself is not implemented (Phase 5).

## 5. Clarifications (Phase 4 follow-up; numbers unchanged)

- **Scope of all P1/P2 numbers:** F3 validation snapshots 29–34 only (D-52). No training, F1/F2 or test snapshot
  was perturbed.
- **P1 "Isolated nodes after (mean per condition)":** for each condition (ρ, seed), the number of isolated nodes
  after deletion is **summed over the 6 validation snapshots**. The table reports the mean of these sums over the
  3 seeds; each row covers 18 records = 6 snapshots × 3 seeds. The clean graphs have no isolated nodes
  (GRAPH_CONSTRUCTION.md).
- **P2 "9/9 ACHIEVED":** the 9 conditions are (3 levels × 3 seeds), each pooled over the 6 validation snapshots.
  ACHIEVED is a condition-level status. Here it also holds at snapshot level: every one of the 54 snapshot records
  reached its target (`target_reached = true`), so no condition relied on pooling.
- **E2-TOPO:** topology-ablation training graphs (PF2) are **not** materialised. They are deferred until training
  is authorised (D-52, D-61).
