# Feature Mapping (TX / LOCAL / FULL)

Status: **TX mapping VERIFIED (structural) with semantic signatures SUPPORTED**; Phase 2, 2026-11-26.
Machine-readable: `data/manifests/feature_mapping.json`. Code: `src/elliptic_gnn/data/feature_mapping.py`.

Two kinds of evidence are kept separate throughout:
- **mapping verification**: which CSV column a published feature number refers to;
- **semantic verification**: what a column means.

The second cannot be established from anonymised values.

## 1. Sources compared

| Source | What it says |
|---|---|
| Kaggle description (official) | 166 features per node. "The first 94 features represent local information about the transaction – including the time step"; the remaining 72 are aggregated one-hop features. |
| Weber et al. 2019 (L01) | Same split: 94 local (time step included) + 72 aggregated. |
| Šafář et al. 2026 (L09) and companion repository | Feature 1 = time step; Features 2–22 transaction-scoped; Features 23–94 address aggregates at block 575,059; Features 95–166 aggregated neighbourhood features. |
| Actual CSV | No header. 167 columns: column 0 = txId, column 1 = time step, columns 2–166 = 165 numeric features. |

## 2. Structural verification (from the file)

| Check | Result |
|---|---|
| 167 columns = txId + 166 features | ✔ |
| Column 0: unique non-negative integers that join every edge endpoint and every label record | ✔ |
| Column 1: integers taking exactly the values 1–49 | ✔ |
| Column 1 is constant along every one of the 234,355 edges (the defining property of the time step: no cross-step edges) | ✔ |
| TX range excludes the address-aggregate range 23–94 | ✔ |

So column 1 is the time step (= L09 Feature 1), and the 166 features appear in published order. Under L09's numbering,
**published Feature k = zero-based CSV column k** for k = 1…166.

## 3. Index correspondence (verified)

| Item | Published number | Zero-based CSV column | Index after dropping txId | Index after dropping txId and time |
|---|---|---|---|---|
| txId | (none) | 0 | n/a | n/a |
| Time step | Feature 1 | 1 | 0 | n/a |
| **TX** (21) | Features 2–22 | 2–22 | 1–21 | **0–20** |
| Address aggregates (72; excluded from TX) | Features 23–94 | 23–94 | 22–93 | 21–92 |
| Aggregated neighbourhood features (72) | Features 95–166 | 95–166 | 94–165 | 93–164 |

| Feature set | Included CSV columns | Count | Excluded | Role |
|---|---|---|---|---|
| **TX** | 2–22 | **21** | 0, 1, 23–166 | primary |
| **LOCAL** | 2–94 | **93** | 0, 1, 95–166 | secondary benchmark |
| **FULL** | 2–166 | **165** | 0, 1 | secondary benchmark |

txId (column 0) and the time step (column 1) are never model features. `feature_columns()` raises if either would be
included (tested).

## 4. Semantic-signature checks (development rows, steps 1–34 only)

L09's semantics imply properties that can be tested on anonymised values. Passing these tests is **consistent with**
L09's mapping. It does not prove it.

| Signature | Columns | Result |
|---|---|---|
| Count features lie on an integer lattice: the gaps between distinct z-values are exact integer multiples of the smallest gap | 5 (inputs), 6 (outputs), 7 (unique input addresses), 15 (unique output addresses) | residual **0.0** for all four ✔ |
| Unique input addresses ≤ inputs, on the reconstructed lattice | 7 vs 5 | **100%** of rows ✔ |
| Unique output addresses ≤ outputs | 15 vs 6 | **100%** of rows ✔ |
| Correlation features are bounded (span of standardised values < 6) | 13, 14, 21, 22 | spans 4.98, 4.90, 2.26, 2.26 ✔ |

The order checks assume that each pair of count features has the same minimum on the raw scale. They were computed
after `development_view()`, so no test-period row contributed.

## 5. Verification status and limits

- **TX mapping status: VERIFIED.** The index mapping is verified structurally, and all L09-implied signatures hold.
- **What is not verified:**
  - The semantics of Features 2–22 rest on L09's reverse engineering, which reports exact end-to-end reconstruction.
    They cannot be established independently from the release.
  - L09 did not recover the meanings of Features 4, 8 and 16; they stay in TX because L09 classifies them as
    transaction-scoped.
- **LOCAL and FULL:** structurally verified; semantics `NOT_INDEPENDENTLY_VERIFIABLE`.
- **Leakage limitations:**
  - TX is **not leakage-free**: M3 (entity overlap) and M4 (truncated neighbourhoods) remain.
  - LOCAL contains the 72 reported future address aggregates (M2).
  - FULL contains M2 plus precomputed neighbourhood aggregates (forward neighbours, and neighbours outside the release).

The provisional mapping in the protocol YAML matched the verified mapping exactly. Its status is now `verified` (D-47).
