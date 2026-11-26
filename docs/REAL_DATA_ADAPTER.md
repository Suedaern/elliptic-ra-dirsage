# Real-Data Adapter (Phase 6A)

Code: `src/elliptic_gnn/models/adapter.py` (interface, checks), `models/pipeline_source.py` (real source),
`models/adapter_validation.py` (development validation). CLI: `elliptic-gnn research adapter-validate`.

## 1. Purpose and authorisation

The adapter turns the Phase 3 development artifacts into `FoldData` for the shared training engine. Two purposes exist:

| Purpose (`AdapterRequest.purpose`) | Authorisation request | Allowed in Phase 6A | Result |
|---|---|---|---|
| `adapter_validation` | `adapter_validation` | **yes** | a development `FoldData` for integrity checks; every fit/predict on it is refused by `assert_fold_allowed` (sentinel R5) |
| `training` (default) | `real_fit` | no | refused before any artifact is read (sentinel A11) |

Adapter validation never issues a model-execution grant. A development fold is accepted by a model only inside
`active_grant(...)` with a pilot grant for exactly its fold, feature set, dataset manifest and graph artifact root
(PILOT_AUTHORIZATION_POLICY.md); no such grant exists in Phase 6A.

## 2. Real source (`PipelineArtifactSource`)

- Built on `GraphPipeline` and the committed manifests (scaler, proxy-scaler, perturbation, SP-permutation).
- Every read goes through `GraphArtifactStore.load` (file SHA-256 against the index, embedded key against the expected
  key, content hash). Perturbations are additionally checked against the perturbation manifest's edge hash; SP
  permutations against the SP manifest hash.
- Steps ≥ 35 are refused before any read (`TestAccessDenied`).
- Audit: one `development_artifact_access` event when the source opens and one when it closes (artifact-read count,
  `grants_training_or_evaluation: false`); raw development features for the float64 proxy path are read only through
  the audited `load_development_data` (`development_access` event).
- Feature and proxy scalers are rebuilt from their stored records and must reproduce their manifest hashes
  (`rebuild_feature_scaler`, `rebuild_proxy_scaler`).

## 3. Checks performed by `build_fold`

1. authorisation (before any read);
2. dataset-manifest hash; feature set allowed for the fold (TX: F1–F3; LOCAL/FULL: F3 only);
3. snapshot membership: training and validation ranges contiguous and below step 35;
4. directed representation only;
5. node order: strictly increasing transaction IDs with the recorded node-order hash;
6. feature-scaler and proxy-scaler hashes equal the manifests;
7. proxy alignment: row count; stored availability masks equal the masks recomputed from the edge index; degree
   proxies equal (log1p(degree) − mean)/std; similarity proxies equal a recomputation — with the float64 path
   (PROXY_NUMERICAL_CONSISTENCY.md) within 1e-6, otherwise within 1e-4;
8. perturbation: recorded hash, unchanged node set, proxies recomputed on the active graph with the training scaler
   and the float64 path;
9. SP permutations: recorded hashes.

## 4. Development validation results (2026-11-26, no model execution)

| Fold / feature set | Steps (train / val) | Nodes | Edges | Labelled train (illicit / licit) | Labelled val (illicit / licit) | Dim | Array memory |
|---|---|---|---|---|---|---|---|
| F1 / TX | 1–16 / 17–22 | 100,193 | 117,780 | 1,280 / 14,764 | 749 / 4,500 | 21 | 12.8 MB |
| F2 / TX | 1–22 / 23–28 | 116,529 | 135,682 | 2,029 / 19,264 | 513 / 3,401 | 21 | 14.9 MB |
| F3 / TX | 1–28 / 29–34 | 136,265 | 156,843 | 2,542 / 22,665 | 920 / 3,767 | 21 | 17.4 MB |
| F3 / LOCAL | as F3 | 136,265 | 156,843 | as F3 | as F3 | 93 | 56.6 MB |
| F3 / FULL | as F3 | 136,265 | 156,843 | as F3 | as F3 | 165 | 95.9 MB |

- Labels, node counts and node-order hashes match the graph construction manifest for every snapshot; unknown labels
  stay in the graph as context (F3: 91,322 train and 15,049 validation unknown nodes) and are excluded from losses and
  metrics by the engine.
- TX uses exactly the approved 21 transaction-specific columns (CSV 2–22); LOCAL and FULL their approved columns. A TX
  model refuses LOCAL/FULL folds (sentinel A3).
- P1 and P2 (ρ = 0.25, seed 101) graphs and the seed-42 SP permutations load and verify; proxies are recomputed on the
  active graphs and are finite.
- Step 35 is refused. Every development fold is refused for model execution.
- F3/TX tensors on the GPU: 16.2 MB allocated (no model). Whole validation: 44 s, 854 artifact reads.
