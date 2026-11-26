# Graph Artifact Management

Status: **DONE (Phase 3).** Code: `src/elliptic_gnn/graphs/artifacts.py`.

## 1. Format and safety

- NumPy `.npz` written with `np.savez` and read with `np.load(..., allow_pickle=False)`. There is **no pickle and no
  `torch.load`**.
- Every file embeds its cache key, key hash and content hash as a JSON string array (`__meta__`).
- Writes are atomic and never overwrite (`atomic_write_bytes(..., overwrite=False)`).
- Artifacts stay on the CPU (NumPy). Nothing is loaded onto the GPU in Phase 3.
- Location: `artifacts/graphs/<root_hash>/`, which is **git-ignored**. This covers feature tensors, proxy values,
  perturbed edge sets, permutation arrays and per-feature scaler statistics.

## 2. Versioning and cache keys

- `root_hash` = hash of (dataset manifest hash, feature-mapping hash, partition-manifest hash, builder version
  `graph-builder/1`). Any upstream change therefore gives a new root, and old artifacts are never reused.
- Required cache-key fields:
  - `kind`, fold, feature set, snapshot;
  - scaler hash and proxy scaler hash;
  - graph representation;
  - perturbation type, level and seed;
  - builder version;
  - the three upstream hashes.
- **save:** an existing file with an identical key and an intact hash is **reused** (counted). Anything else raises
  `StaleCacheError`. Changed scaler records are refused the same way.
- **load:** checks the file SHA-256 against the index, the embedded key against the expected key, and the content hash
  of the arrays. A wrong fold, feature set or scaler is refused (S10), and so is tampering.

## 3. What is stored (real development build)

| Kind | Count | Shared across |
|---|---|---|
| Topology (tx_ids, edge_index, labels) | 34 | all folds, feature sets and models |
| Features | 22 + 28 + 34 (TX F1/F2/F3) + 34 + 34 (LOCAL/FULL F3) = 152 | one (fold, feature set) |
| Proxies (normalised r + masks) | 152 | one (fold, feature set) |
| Perturbed edge sets (P1/P2) | 108 | all models and feature sets |
| SP permutations | 170 | feature sets (the permutation depends only on node order) |
| **Total** | **616** | |

- There is no Cartesian expansion. Proxies on perturbed graphs are recomputed at evaluation time from the stored
  perturbed edges, the fold features and the fitted proxy scaler, instead of being stored for every model × condition.
- Disk usage: 198.7 MB (192 MB on disk).
- `elliptic-gnn graph manifest` re-hashes all 616 artifacts.

## 4. Committed metadata (aggregate only)

`artifacts/manifests/graphs/`:
- `graph_construction_manifest.json`;
- `scaler_manifest.json` (no per-feature statistics);
- `proxy_scaler_manifest.json` (4 means and 4 SDs per scaler);
- `perturbation_manifest.json`;
- `sp_permutation_manifest.json` (hashes only);
- `graph_validation.json`, `leakage_sentinels.json`, `resource_profile.json`.

## 5. Resources (preprocessing only; not a training estimate)

| Run | Wall-clock | Artifacts written / reused | Peak sampled RSS |
|---|---|---|---|
| First build | 16.1 s | 616 / 0 | ≈1.1 GB |
| Rebuild (cache) | 11.8 s | 0 / 616 | 1.13 GB |

Stages of the cached rebuild:
- load and graph construction: 6.6 s;
- features and proxies: 3.7 s;
- perturbation generation: 1.4 s (always recomputed so that it can be compared with the cached artifacts);
- SP permutations: 0.4 s.

The resource profile file records the most recent run.
