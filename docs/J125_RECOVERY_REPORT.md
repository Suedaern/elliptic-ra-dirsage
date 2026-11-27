# J125 Recovery Report (FAZ 7A-R2)

**Result: RECOVERED_VALIDATED.** No replacement training was performed. The historical attempt stays FAILED.
**DEVELOPMENT / HPO** results only.

| Item | Value |
|---|---|
| Job | J125 = `HPO-G:ra_dirsage:TX:F2:s42:hpo-ra_dirsage-4:clean:hpo` (RA-DirSAGE, GNN-C5 anchor, F2, TX, seed 42, CUDA) |
| Original attempt | `20261127T122024082539Z-bc5730de788d` (ledger status FAILED, unchanged) |
| Original failure | INTEGRITY_FAILURE under v1.0.1: round-trip difference 1.70e-6 > 1e-6 with bitwise-identical parameters |
| Recovery authority | continuation `FAZ7A-HPO-R2` (issued `4a6df359…`), protocol v1.0.2 (`87af1817…`) |
| Recovery record | `artifacts/campaigns/FAZ7A-HPO/recoveries/J125_ra_dirsage_F2_GNN-C5.recovery.json` (write-once; tracked copy `artifacts/metrics/phase7a/j125_recovery_record.json`), `record_sha256` `6d4a92bd…`; append-only ledger event on the original attempt |
| Training fits used | 0 (validation inference only, 8.0 s) |

## 1. Root-cause assessment of the preserved artifacts (before any inference)

| Question | Finding |
|---|---|
| Did training fully complete? | Yes. The failure was raised after training, validation prediction, checkpoint saving, threshold selection, metric evaluation and prediction saving (the round trip is the last step before the run record). |
| Was the selected checkpoint saved correctly? | Yes. `model.pt` SHA-256 `28bb1e71…` equals the hash in `model.meta.json` and the hash bound in the continuation authorisation. |
| Is best-epoch metadata complete? | Partly. `best_epoch` = 287 is in the checkpoint metadata; `epochs_run` was not persisted, but with patience 25 and the 300-epoch cap it can only be 300 (recorded as inferred). The loss and validation-AP trajectories were not persisted, because the run record is written only after a successful round trip. |
| Are the original validation predictions complete? | Yes. `predictions_val.npz` (SHA-256 `c24083ab…`) has 16,336 rows (the whole F2 validation population, steps 23–28), all finite, linked to the checkpoint hash and to the original attempt ID. There was no earlier recorded prediction hash; the hash was bound at authorisation and its correspondence was established by the checks below. |
| Are all expected nodes aligned? | Yes (`canonical_alignment_with_fold`: steps, transaction IDs and labels equal the frozen F2 validation population). |
| Can metrics be reproduced from the saved predictions? | Yes (§3). |
| Was parameter and buffer equality verified? | Yes, twice: two independent loads of the checkpoint have identical state-dict hashes, and the original failure record states `parameters_bitwise_equal: true`. |
| Was the numerical difference the only failed criterion? | Yes. The alignment, positive-class and gate checks that the v1.0.1 code never reached (they run after the round trip) were executed during recovery and pass. |

## 2. Validation inference and integrity

Two independent checkpoint loads; one inference repeated without reload; one inference after the second load. All 23
integrity checks pass: checkpoint hash, configuration, architecture, parameters and buffers, evaluation mode, device,
dtype, inputs identical across inferences, original inputs equal to the current fold (dataset manifest, graph root,
preprocessing hash, training population), prediction metadata (checkpoint link, original attempt, job identity,
not synthetic), row count, alignment, finiteness, probability range, positive-class convention. Gate diagnostics:
masked channels exactly 0, weights in [0, 1], sums to 1 (max deviation 1.3e-7), finite.

| Comparison | Max abs diff | Mean abs diff | Rows differing | AP change | Rank changes | Threshold crossings |
|---|---|---|---|---|---|---|
| Original saved vs first load | 1.703e-6 | 2.2e-9 | 796 | 0 | 0 | 0 at default, F1-opt, low-FPR |
| Original saved vs second load | 1.703e-6 | 2.4e-9 | 838 | 0 | 0 | 0 |
| Repeat without reload | 2.4e-7 | 1.5e-9 | 809 | 0 | 0 | 0 |
| First vs second load | 3.4e-7 | 1.6e-9 | 849 | 0 | 0 | 0 |

The 99.9 % quantile of every difference is ≤ 2.3e-7; Spearman correlation of the rankings is 1 and the top-k overlap
of labelled rows is 1. The largest difference (1.703e-6) is between the inference made in the training process and
any later one, and equals the value originally observed; it is below the frozen 1e-5 tolerance. Decision:
**RECOVERED_VALIDATED**. The tolerance was not changed after this assessment.

## 3. Metrics recomputed from the original saved predictions (canonical HPO result)

| Metric | Value |
|---|---|
| Pooled validation AP | **0.7565** (identical, to every printed digit, from the reloaded inference) |
| Macro snapshot AP | 0.7288 |
| ROC-AUC | 0.9355 |
| Labelled / unknown rows | 3,914 / 12,422 (unknown excluded) |
| F1-optimal threshold 0.9056: F1, precision, recall | 0.659, 0.857, 0.536 (TN 3,355, FP 46, FN 238, TP 275) |
| Low-FPR threshold | 0.9354 (status OK) |

These are development diagnostics; thresholds are selected and evaluated on the same validation data.

## 4. Consequences

- J125 contributes to HPO selection only through this recovery record (`result_source: recovered`); the historical
  attempt remains FAILED and is listed in the selection manifest as `historical_attempts: ["FAILED"]`.
- No replacement was performed (the guard now refuses it: RECOVERY_SUCCEEDED). The replacement budget (one
  attempt) was not used: total HPO training attempts 132, total research training attempts on budget 265.
- With J125 recovered, RA-DirSAGE has six eligible candidates like the other GNNs. GNN-C5 (mean 0.6719) is not the
  selected configuration; GNN-C6 (0.6766) is (HPO_CONFIGURATION_SELECTION.md).
