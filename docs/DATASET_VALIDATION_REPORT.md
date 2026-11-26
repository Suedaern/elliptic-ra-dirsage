# Dataset Validation Report

Status: **PASSED (33/33 checks)**, 2026-11-26. Machine-readable: `data/manifests/validation_report.json`. Access mode:
**integrity-only** (audited; TEST_ACCESS_POLICY §6). Code: `src/elliptic_gnn/data/reader.py`, `validation.py`.

All statistics were **computed from the files** and only then compared with the literature values (Kaggle description,
L01). Nothing was removed, repaired or reordered.

## 1. Expected versus observed

| Quantity | Expected (literature) | Observed | Match |
|---|---|---|---|
| Transactions (feature rows) | 203,769 | 203,769 | yes |
| Label records | 203,769 | 203,769 | yes |
| Directed edges | 234,355 | 234,355 | yes |
| Time steps | 49 | 49 (values 1–49) | yes |
| Licit (class `2`) | 42,019 | 42,019 | yes |
| Illicit (class `1`) | 4,545 | 4,545 | yes |
| Unknown | 157,205 | 157,205 | yes |
| Cross-time-step edges | 0 | 0 | yes |
| Feature-file columns | 166 features + txId | 167 = txId + 166 (the time step is Feature 1) | yes |

This resolves T20 (the "166 vs 165" ambiguity). The file has 166 feature columns including the time step. FULL =
165 = 166 − time step.

## 2. Schema checks

| File | Header | Delimiter | Encoding | Columns | Types |
|---|---|---|---|---|---|
| `elliptic_txs_features.csv` | **absent** | `,` | ASCII, no BOM | 167 | col 0 txId (decimal integers → int64), col 1 time step (integer), cols 2–166 float64 |
| `elliptic_txs_classes.csv` | `txId,class` | `,` | ASCII | 2 | txId int64; class ∈ {`1`, `2`, `unknown`} |
| `elliptic_txs_edgelist.csv` | `txId1,txId2` | `,` | ASCII | 2 | both int64 |

**Identifier precision.**
- IDs are read as strings, checked with `^[0-9]{1,18}$`, and only then converted to int64. There is no float round-trip.
- A synthetic test checks that an 18-digit ID survives intact.

**Integrity checks (all 0 = pass):**
- malformed rows (the parser stops on extra fields);
- missing or non-integer IDs, duplicate transaction IDs;
- time steps outside 1–49;
- NaN, ±Inf and empty rows;
- duplicate label records, conflicting labels, unexpected class values;
- feature rows without a label record, and label records without a feature row.

Joins use the explicit `txId`, never row position.

## 3. Label mapping (official)

The Kaggle description and L01 give: class `1` = **illicit**, class `2` = **licit**, `unknown` = not labelled.

| Code | Meaning | Count | Use |
|---|---|---|---|
| `1` | illicit (positive class) | 4,545 | supervised target |
| `2` | licit | 42,019 | supervised target |
| `unknown` | not labelled | 157,205 | **never a negative label**; excluded from loss and metrics; may stay in the graph context |

The figures above are dataset-wide totals, published by Kaggle. No test-period label breakdown is reported (§5).

## 4. Edge integrity (structural only)

| Check | Result |
|---|---|
| Unknown source / target IDs | 0 / 0 |
| Duplicate directed edges | 0 |
| Self-loops | 0 |
| Reverse-edge pairs (both u→v and v→u) | 0 (reported; not an error) |
| Cross-time-step edges | 0 |

**Direction semantics.** The Kaggle description says that "an edge can be viewed as a flow of Bitcoins between one
transaction and the other". `txId1 → txId2` is therefore read as the direction of the flow; L09 §3 calls the edges
"directed payment flows". Edges were **not** symmetrised, de-duplicated, rewired or deleted, and no self-loops were
added. Graph construction belongs to Phase 3.

## 5. Test-period handling

These dataset-wide checks read all rows, including steps 35–49. They ran under `integrity_only_access`, which wrote
started and completed events to `artifacts/manifests/test_access_audit.jsonl`.

The report holds pass/fail flags and published dataset-wide totals only. It contains no test-period per-step counts,
feature values, label distributions or identifiers. The test lock stays **LOCKED** (0 campaigns used).

## 6. Dataset manifest

`data/manifests/dataset_manifest.json` (schema `dataset-manifest/v1`) records:
- the source and endpoint, the acquisition date and the licence record with its hash;
- the archive and the three files: size, SHA-256, rows, columns, header, delimiter and encoding;
- the parser configuration;
- the validation status and the hash of the validation report;
- the git commit `c1ca471` (with `git_dirty: true`, because the manifest was built during the Phase 2 work, before
  this commit);
- the environment fingerprint.

Canonical self-hash: `manifest_sha256 = 4c8ceeb0f1e309a6dda1965d24792cc7b80fc0d86107eb8e24ff694292deadfd`.
`elliptic-gnn data manifest --verify` re-hashes every file and the manifest itself, and detects any edit (tested).
