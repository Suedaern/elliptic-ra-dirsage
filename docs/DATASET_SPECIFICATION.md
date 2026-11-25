# Dataset Specification

Status: **DRAFT**. The dataset has **not** been downloaded. Every number here is a reference value to be
verified against the real files in Phase 2.

## 1. Source, licence, citation

| Item | Status |
|---|---|
| Original publication | Weber et al., 2019, arXiv:1908.02591 (L01). Verified. |
| Official distribution | Kaggle, `ellipticco/elliptic-data-set`, linked from Elliptic's own page (elliptic.co, 2019 post by T. Robinson). Link verified. |
| Licence | **NOT VERIFIED.** The Kaggle page body did not render for automated fetching. A Hugging Face mirror states MIT, but that is the mirror's own claim and is **not** accepted. The paper states only that "Elliptic has agreed to share this data set publicly". |
| Access | Kaggle requires an account (and an API token for CLI download). The user must download the files or provide credentials **outside the repository**. Credentials are never committed. |
| Alternatives | PyTorch Geometric ships an `EllipticBitcoinDataset` loader. Its download origin, and whether its files are byte-identical to Kaggle's, are **not verified**. It will be used, if at all, only after a hash comparison with the Kaggle files. |

**Action for the user:** open the Kaggle page, record the licence field, and confirm the terms permit academic use and publication of derived results.

## 2. Reference statistics (to verify)

| Quantity | Expected |
|---|---|
| Nodes (transactions) | 203,769 |
| Directed edges | 234,355 |
| Feature columns | 166, per L01, *including the time step*. A 2026 preprint (L10) reports 165 raw features (94 local + 71 aggregated). **There is a discrepancy to resolve in Phase 2.** |
| Time steps | 49, about two weeks apart; each is a connected component of transactions within about 3 hours (L01) |
| Licit / illicit / unknown | 42,019 / 4,545 / 157,205 |
| Cross-time-step edges | 0 (L01: "no edges connecting different time steps") |

## 3. Expected file layout (to verify; nothing is assumed in code)

| File | Expected content |
|---|---|
| `elliptic_txs_features.csv` | No header (expected). Column 0 = txId; column 1 = time step; then the remaining features. |
| `elliptic_txs_classes.csv` | `txId,class` with values `1` (illicit), `2` (licit), `unknown` (expected encoding) |
| `elliptic_txs_edgelist.csv` | `txId1,txId2`, directed. The direction semantics (payer → payee, i.e. output of tx1 spent by tx2) must be confirmed from the documentation or L09. |

Phase 2 will check the column positions against L01 (time step in the 94 local features) and against L09's
reverse-engineered semantics.

## 4. Feature sets (definitions PENDING_APPROVAL; see DECISION_LOG D-03)

Let `T` = the time-step column, `Lx` = the 93 non-time local columns, and `A` = the aggregated columns
(72 or 71, to verify).

| Name | Columns | Role |
|---|---|---|
| `LOCAL` | `T ∪ Lx` (94, as in L01) | As specified in the master instruction |
| `LOCAL_NO_TIME` | `Lx` (93) | Sensitivity analysis in the master instruction |
| `FULL` | `T ∪ Lx ∪ A` | As specified |
| `FULL_NO_TIME` | `Lx ∪ A` | **Proposed addition** (see below) |

**Issue raised for decision.** Under the chronological split, every test value of `T` (35–49) lies outside
the training range (1–28 or 1–34). Within a snapshot `T` is constant. So `T` cannot carry transferable
information about the class. It can only encode a time-specific prevalence prior that tree models
extrapolate as a constant and linear/neural models extrapolate linearly. **Recommendation:** use
`LOCAL_NO_TIME` and `FULL_NO_TIME` as the *primary* feature sets, and run time-included variants as the E9
sensitivity analysis. This changes the master instruction, so it needs user approval (D-03).

**Feature semantics.** Features are anonymised. No financial meaning is attributed to any column unless L09
documents it, and even then it will be used only descriptively.

## 5. Aggregated-feature caveat

L01: the aggregated features use **one-hop backward and forward** neighbours. "Forward" neighbours are
transactions that spend the outputs of the centre transaction, so they happen later. FULL features
therefore contain information that is **not available when the transaction is made**. Using FULL is valid for
**snapshot-level retrospective classification** only. It also confounds topology analyses, because FULL
already encodes neighbourhood information. The primary topology analysis (E2) uses LOCAL features (§9 of the
master instruction).

## 6. Unknown-node policy

- Never labelled licit or illicit; no pseudo-labels; no label propagation.
- Excluded from the supervised loss and from every metric.
- Kept in their own snapshot's graph and used for message passing (default).
- Sensitivity analysis (E9, optional): remove unknown nodes and their incident edges, then rerun the selected GNNs.
- Unknown-node features enter the normalisation statistics only through the policy in RESEARCH_PROTOCOL §5.3.

## 7. Integrity checks (implemented in Phase 2; listed here as the specification)

| Check | Pass condition | On failure |
|---|---|---|
| SHA-256 of the three raw files | Recorded in `data/manifests/raw_hashes.json` | n/a (first record) |
| Node ID uniqueness | No duplicate txId in features or classes | Report; no silent dedup |
| Feature–label alignment | The txId sets of features and classes are equal | Report |
| Missing node references | Every edge endpoint exists in features | Report count; no silent drop |
| Duplicate edges | Count reported | Policy decided and logged |
| Self-loops | Count reported | Policy decided and logged |
| Missing / NaN / Inf | 0 expected | Report |
| Label values | ⊆ {1, 2, unknown} | Report |
| Feature dimension | Matches the verified count | Report (resolves the 165/166 discrepancy) |
| Class distribution (overall and per step) | Recorded | n/a |
| Time-step distribution | 49 steps | Report |
| Cross-time edges | 0 expected | Report; affects the leakage design |
| Connectivity per snapshot | Number of weakly connected components per step | Report (L01 claims one per step) |
| In/out-degree distributions | Recorded per step | n/a |

**Test-period checks.** The integrity checks read structure only: IDs, counts, hashes, edges, degree
distributions, and NaN checks on features. **Test-period labels are counted only in aggregate (class counts per
step) for the dataset report.** The counts are allowed because they are already published (L01 figures) and are
needed to plan the undefined-metric policy. No model output on the test period is computed before Phase 9.
This exception needs approval (D-07).
