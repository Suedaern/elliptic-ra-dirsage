# Temporal Partition Report

Status: **VALIDATED (all checks pass)**, 2026-11-26. Machine-readable: `data/manifests/partition_manifest.json`
(self-hash `676d8b57c1ca8def12a784df17da8c3dbd43dba48532eed9926697b561c32068`; it references the dataset manifest
`4c8ceeb0…`). Code: `src/elliptic_gnn/data/partitions.py`.

The protocol is unchanged (final checkpoint policy A):

| Fold | Role | Steps | Transactions | Labelled |
|---|---|---|---|---|
| F1 | train | 1–16 | 77,604 | 16,044 |
| F1 | val | 17–22 | 22,589 | 5,249 |
| F2 | train | 1–22 | 100,193 | 21,293 |
| F2 | val | 23–28 | 16,336 | 3,914 |
| F3 | train | 1–28 | 116,529 | 25,207 |
| F3 | val | 29–34 | 19,736 | 4,687 |
| **Locked test** | test | **35–49** | 67,504 | *not reported* |

Development (1–34) and test (35–49) together account for 136,265 + 67,504 = 203,769 transactions.

## Checks

| Check | Result |
|---|---|
| Train ∩ validation = ∅ within each fold (F1, F2, F3) | ✔ |
| Train ∩ test = ∅ and validation ∩ test = ∅ (all folds) | ✔ |
| Every transaction belongs to some partition; no duplicate IDs | ✔ |
| **Expected** rolling-origin overlap: F1 train ⊂ F2 train ⊂ F3 train | ✔ (allowed, by design) |

The allowed overlap *across* folds (rolling origin) is kept separate from the forbidden overlap *within* a fold.

**Validation-fold class counts (D-05).** Illicit / licit counts are 749 / 4,500 (F1), 513 / 3,401 (F2) and
920 / 3,767 (F3). Every fold is well above the ~50-illicit threshold, so no boundary change is needed.

## ID lists and access

- The membership ID lists are written to `data/manifests/splits/` (`F1_train.txt`, …, `TEST_locked.txt`).
- That directory is **git-ignored** (licence policy D-21). Only their SHA-256 hashes are committed, in the manifest.
- Test membership was computed from the time-step column alone, under audited integrity-only access. For the test
  partition only the transaction count and the list hash are recorded: no labels and no features.
- The chronological partition does **not** by itself solve M2 or M3 (LEAKAGE_PAPER_ASSESSMENT).
