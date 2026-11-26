# Dataset Specification

Status: **DRAFT** (revised in Phase 0-R1). The dataset has **not** been downloaded. Every number here is a reference
value to verify in Phase 2.

## 1. Source and citation

| Item | Status |
|---|---|
| Original publication | Weber et al., 2019, arXiv:1908.02591 (L01). Verified (full text). |
| Official distribution | Kaggle `ellipticco/elliptic-data-set` (owner "Elliptic"; creator listed as Claudio Bellei; version 1, last updated 2019-07-31; total size 697,459,499 bytes per Kaggle API metadata). Linked from elliptic.co. |
| Acquisition | Manual download by the user from the official Kaggle page in Phase 2 (D-13 approved). **Not started.** |
| Alternatives | PyG `EllipticBitcoinDataset`: origin unverified. Used only if its files are byte-identical (SHA-256) to the Kaggle files. |

## 2. Licence

| Evidence | Level |
|---|---|
| Kaggle public API (`/api/v1/datasets/view/ellipticco/elliptic-data-set`, fetched 2026-11-25, no authentication): `licenseName` = **"Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)"**. The description's License section states the data set is "distributed under the Creative Commons Attribution-NonCommercial-NoDerivatives License 4.0 International." | **Official-platform metadata (primary, machine-read).** The rendered Kaggle page was not visible to the automated fetch. |
| Third-party mentions of CC BY-NC-ND 4.0 | secondary |
| Hugging Face mirror claiming MIT | **rejected** (the mirror's own claim, contradicted by the official metadata) |

**Status: VERIFIED-PENDING-USER-CONFIRMATION.** The licence is considered verified from Kaggle's official API
metadata. The user's own confirmation from the rendered page is still to be recorded (procedure below).

### 2.1 Recording the user's licence evidence (Phase 2, before download)
1. Open the Kaggle dataset page while logged in, and take a screenshot of the licence field and the date.
2. Save it as `docs/evidence/kaggle_license_<YYYY-MM-DD>.png`. Small, committed. It is not the data.
3. Fill `data/manifests/license_record.json` with: `dataset`, `source_url`, `license_name`, `license_url`
   (https://creativecommons.org/licenses/by-nc-nd/4.0/), `retrieved_on`, `retrieved_by` (role, not personal
   data), `evidence_file`, `api_metadata_sha256` (hash of the saved API JSON).
4. Phase 2 starts only after this record exists.

### 2.2 Consequences of CC BY-NC-ND 4.0 (working interpretation, not legal advice)
- **Attribution:** cite L01 and the Kaggle source in the paper and README.
- **Non-commercial:** an academic course project fits; no commercial use.
- **No derivatives:** **do not redistribute** raw files, processed or modified versions (feature matrices, cleaned
  CSVs, graph tensors, split files containing data values), perturbed graphs, or **dataset-derived prediction
  artifacts and model checkpoints**, unless the user decides otherwise after reviewing the licence.
- **Committed manifests contain only:** hashes, counts, and node-ID lists for splits. Node-ID lists are identifiers
  of public blockchain transactions in anonymised form. Whether they may be committed is decided by the user at
  Phase 2 (D-21). Default: hashes only, with ID lists git-ignored.
- **Data licence ≠ code licence.** The repository's source code can carry its own licence (D-21, user decision, for
  example MIT). The data are never covered by that licence.

## 3. Reference statistics (verified in Phase 2: all match; DATASET_VALIDATION_REPORT)

| Quantity | Expected |
|---|---|
| Nodes | 203,769 |
| Directed edges | 234,355 |
| Feature columns | 166 including the time step (L01). L10 reports 165 raw features (94 local + 71 aggregated). **Discrepancy to resolve in Phase 2.** |
| Time steps | 49, about two weeks apart; each a connected component of transactions within about 3 h (L01) |
| Licit / illicit / unknown | 42,019 / 4,545 / 157,205 |
| Cross-step edges | 0 (L01) |

## 4. File layout (verified in Phase 2: features without header, 167 columns; classes `txId,class`; edgelist `txId1,txId2`)

| File | Expected |
|---|---|
| `elliptic_txs_features.csv` | Column 0 = txId; column 1 = time step; then the features (no header expected) |
| `elliptic_txs_classes.csv` | `txId,class` with `1` = illicit, `2` = licit, `unknown` (expected) |
| `elliptic_txs_edgelist.csv` | `txId1,txId2`, directed. The direction semantics must be confirmed. |

## 5. Feature sets (D-03 approved)

| Name | Columns | Use |
|---|---|---|
| `TX` | the 21 transaction-specific features (L09 Features 2–22; provisional) | **primary** (Phase 1-R1) |
| `LOCAL` | the 93 non-time local features (L01's 94 local minus the time step); **contains the 72 reported future address aggregates** | secondary benchmark |
| `FULL` | `LOCAL` + aggregated features (72 per L01, or 71); future-information and precomputed-neighbourhood limitations | secondary benchmark |
| `LOCAL_T`, `FULL_T` | as above + the time step | optional sensitivity only (O-TIME) |

- **txId** is never an input.
- **The time step** is used only for splitting, snapshot construction, temporal evaluation and approved sensitivity
  analysis. Rationale: test-time values (35–49) lie outside the training range, and the value is constant within a snapshot.
- **Column positions** are confirmed against L01 and the real schema in Phase 2. Nothing is assumed in code.
- **Feature meanings (Phase 1, from L09 and its companion repository; to be verified against the CSV header in Phase 2):**
  - Feature 1 = time step.
  - Features 2–22 = transaction-scoped (21 features; the meanings of 4, 8 and 16 were not recovered).
  - Features 23–94 = address-level aggregates at block height 575,059 (after the test period).
  - Features 95–166 = aggregated neighbourhood features.
  - So LOCAL = 21 transaction-scoped + 72 address-level features. See LEAKAGE_PAPER_ASSESSMENT §5.
- **TX feature set (primary since Phase 1-R1, D-37).** It holds the 21 features that L09 describes as
  transaction-specific: Features 2–22. The indices are **provisional** and must be verified in Phase 2 against the
  real CSV schema and the paper's numbering. TX is not called leakage-free (M3 and M4 remain).

  **Index correspondence (verified structurally in Phase 2; FEATURE_MAPPING):**

  | Item | Published numbering (L09) | Zero-based CSV column (`elliptic_txs_features.csv`, no header) | Zero-based index after dropping txId | Zero-based index after dropping txId and time step |
  |---|---|---|---|---|
  | Transaction ID | (none) | 0 | n/a | n/a |
  | Time step | Feature 1 | 1 | 0 | n/a |
  | **TX** | Features 2–22 | 2–22 | 1–21 | **0–20** |
  | Address aggregates (excluded from TX) | Features 23–94 | 23–94 | 22–93 | 21–92 |
  | Aggregated neighbourhood features | Features 95–166 | 95–166 | 94–165 | 93–164 |

  The rule assumed is: the CSV column k (zero-based) equals published Feature k. The typed schema
  (`tx_feature_mapping` in the protocol YAML, `TxFeatureMapping`) checks the internal consistency of this table. Phase 2
  must check the column count (167 or 166), the position of the time-step column (integer values 1–49), and that
  columns 2–22 have the distributional signatures that L09 describes (e.g. counts of inputs and outputs). If the real
  layout differs, the mapping is corrected and recorded in ERRATA before any training.

## 6. Aggregated-feature caveat

The aggregated features use **one-hop backward and forward** neighbours (L01), so FULL contains information from
later transactions. The same holds for message passing over out-edges and for the out-direction reliability
proxies. Results are labelled **retrospective**.

The primary topology and robustness analyses use LOCAL, because FULL encodes the original neighbourhood.

## 7. Unknown-node policy

Unknown nodes are:
- never labelled;
- excluded from the loss and the metrics;
- kept for message passing and as perturbation endpoints;
- used, through their features, in the label-free proxies.

Optional sensitivity analysis: removing them (O-UNK).

## 8. Split isolation and entity overlap (L09 follow-up)

- **What L09 reports** (full text read in Phase 1 with pypdf; LEAKAGE_PAPER_ASSESSMENT):
  - dataset-wide z-score normalisation (M1, §4.1);
  - look-ahead address-level aggregates in the local features (M2, §4.2);
  - addresses shared across the training, validation and test splits, with entity-derived labels (M3, §4.3);
  - truncated per-step neighbourhoods (M4, §4.4).

  The size of M2 and M3 is not reported.
- **What we can audit:** cross-step edges (Phase 2), and temporal isolation of our own pipeline (Phase 3 tests).
- **What we cannot audit from the public release:** address or entity overlap between training and test
  transactions. Elliptic transactions are anonymised, and the release (expected) has no address, entity or
  original transaction hash. Confirmed in Phase 2 by inspecting the schema. A third-party "deanonymised" Kaggle
  dataset exists (referenced from the L09 record). Using it would change the data source and its licence status,
  so it is **out of scope** unless the user decides otherwise.
- **Consequence:** chronological splitting is **not** entity-disjoint evaluation. Entity overlap is a **reported
  mechanism of unknown size** (T21, updated in Phase 1), and look-ahead features are a reported mechanism (T28). Both
  are stated in the paper's threats section. No entity-disjoint or temporal-generalisation claim is made; the claim
  wording is pending D-37.
- **Licence record:** the schema is in `src/elliptic_gnn/config/license.py` and the template in
  `data/manifests/license_record.template.json` (status API_METADATA_ONLY). Phase 2 refuses to download unless the
  record has the status CONFIRMED_OFFICIAL_PAGE and reviewer approval.

## 9. Integrity checks (implemented and passed in Phase 2: DATASET_VALIDATION_REPORT)

Unchanged from Phase 0:
- SHA-256 of the raw files; ID uniqueness; feature–label alignment; missing edge endpoints; duplicate edges;
  self-loops; NaN/Inf; label values; feature dimension (resolves 165/166); class and time distributions;
  cross-step edges; weakly connected components per step; in/out-degree distributions.
- **Added in Phase 0-R1:**
  - presence or absence of any address/entity column (§8);
  - reciprocal-edge count (relevant to undirected construction);
  - the per-step degree sequence (relevant to whether P2 rewiring can reach its target).

Test-period labels are counted only in aggregate (D-07). No modelling uses test data before Phase 9.
