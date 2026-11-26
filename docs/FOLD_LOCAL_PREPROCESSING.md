# Fold-Local Preprocessing

Status: **DONE (Phase 3).** Code: `src/elliptic_gnn/graphs/preprocessing.py`. Committed summary:
`artifacts/manifests/graphs/scaler_manifest.json`. The full records, which include the per-feature mean and variance,
are kept in git-ignored `artifacts/graphs/<root>/scalers/`.

## 1. Policy

- **One scaler per (fold, feature set)**, fitted on the fold's **training snapshots only**. Validation snapshots,
  perturbed graphs and the locked test period never contribute to the fit, and the scaler is never refitted on them.
- **Fit population: all observable nodes (labelled and unknown)** of the training snapshots. This is label-free
  graph-context preprocessing; labels are never used.
- Every compared model uses the same scaler for the same (fold, feature set).
- Statistics are computed in float64 (population variance, ddof = 0). Model-ready tensors are float32.
- **Constant feature policy:** a feature with zero training variance is mapped to 0 everywhere and counted. No feature
  is constant in any fold.
- NaN/Inf are checked before and after the transform (fail closed). Numerical overflow is caught by the
  finiteness check.
- There is no feature selection, PCA, engineering or dimensionality reduction. txId and the time step never enter a
  feature matrix (S9).

## 2. Scalers built

| Fold | Feature set | Training steps | Fit population | Features | Constant | Scaler hash |
|---|---|---|---|---|---|---|
| F1 | TX | 1–16 | 77,604 | 21 | 0 | `33a2aabf4593…` |
| F2 | TX | 1–22 | 100,193 | 21 | 0 | `f0ef5c857531…` |
| F3 | TX | 1–28 | 116,529 | 21 | 0 | `9ac5f5dd99d6…` |
| F3 | LOCAL | 1–28 | 116,529 | 93 | 0 | `9672242cf896…` |
| F3 | FULL | 1–28 | 116,529 | 165 | 0 | `01681e4f49e3…` |

Each record holds:
- the fold, feature set and training steps;
- the fit population count and the SHA-256 of the sorted fit-population IDs;
- the feature order (CSV columns) and the constant policy;
- the statistics hash and the scaler hash;
- the source dataset manifest hash.

## 3. Scope

TX is built for F1–F3, because HPO and the primary analyses need it. LOCAL and FULL are built for F3 only, because the
secondary benchmark E7-FS uses F3. Features are materialised for the training and validation snapshots of each fold
(F1: steps 1–22; F2: 1–28; F3: 1–34).

## 4. Checks

- **S2:** fit populations equal the training snapshots exactly.
- **S5:** shifting the validation features by +100 leaves the scaler and the training tensors unchanged.
- **Inverse consistency:** F1 and F3 recover the same raw values.
- **Cross-fold artifacts cannot be substituted (S10):** each artifact embeds its fold and scaler hash in its cache key.
