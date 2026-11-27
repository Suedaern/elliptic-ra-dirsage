# Numerical Validation Assessment (amendment v1.0.2)

Status: **evidence supports the approved policy** (FAZ 7A-R2 §5–§7). Synthetic graphs were used for every
experiment in this assessment; the real-data figures in §3 are read from the existing FAZ 7A run records (no new
real-data execution). Machine-readable result: `artifacts/metrics/phase7a/numerical_validation_synthetic.json`
(produced by `elliptic-gnn research numerical-assess`).

## 1. Question

After training, every campaign job saves its checkpoint, reloads it and predicts the validation split again. Under
protocol v1.0.1 any prediction difference above 1e-6 (D-87) was an integrity failure and stopped the campaign. J125
(RA-DirSAGE, F2, GNN-C5) differed by 1.70e-6 while its reloaded parameters were bitwise identical. Two questions:

1. Is a difference of this size natural CUDA variability, or a serialization / data-integrity defect?
2. Can a tolerance of 1e-5 for CUDA message-passing models be adopted without weakening the detection of real
   defects?

## 2. Synthetic experiment

- **Data.** F3-sized synthetic fold (28 training and 6 validation snapshots, 4,000 nodes each, TX width 21) with
  proxies. A second synthetic fold (different seed) serves as the "wrong graph input".
- **Models.** MLP, GraphSAGE, Dir-SAGE, Dir-SAGE-G and RA-DirSAGE, hidden dimensions 64 and 128, CUDA, 20 epochs
  (early stopping disabled), the existing non-deterministic CUDA policy (D-91; deterministic mode **not** activated).
- **Per case.** One trained model; 10 repeated inferences without reload; save, reload and 10 inferences after the
  reload; CPU inference of the trained and of the reloaded network; then 11 injected cases through the production
  validation function (`numerical_validation.roundtrip_validation`).

### 2.1 Natural variability (maximum absolute probability difference)

| Model / hidden | Repeat, no reload | After reload | CPU round trip | CPU vs CUDA | Policy |
|---|---|---|---|---|---|
| MLP / 64 | 0 | 0 | 0 | 3.6e-8 | strict 1e-6 |
| MLP / 128 | 0 | 0 | 0 | 6.7e-8 | strict 1e-6 |
| GraphSAGE / 64 | 5.3e-8 | 5.3e-8 | 0 | 7.2e-8 | CUDA message passing 1e-5 |
| GraphSAGE / 128 | 6.8e-8 | 6.5e-8 | 0 | 9.2e-8 | CUDA message passing 1e-5 |
| Dir-SAGE / 64 | 4.8e-8 | 4.7e-8 | 0 | 6.0e-8 | CUDA message passing 1e-5 |
| Dir-SAGE / 128 | 5.5e-8 | 5.5e-8 | 0 | 9.0e-8 | CUDA message passing 1e-5 |
| Dir-SAGE-G / 64 | 2.9e-8 | 2.9e-8 | 0 | 5.6e-8 | CUDA message passing 1e-5 |
| Dir-SAGE-G / 128 | 4.1e-8 | 3.9e-8 | 0 | 6.8e-8 | CUDA message passing 1e-5 |
| RA-DirSAGE / 64 | 1.5e-8 | 1.5e-8 | 0 | 4.3e-8 | CUDA message passing 1e-5 |
| RA-DirSAGE / 128 | 4.9e-8 | 4.8e-8 | 0 | 1.2e-7 | CUDA message passing 1e-5 |

(CPU round-trip column: logit difference between the trained and the reloaded network on CPU.)

Findings:

- Parameters and buffers were bitwise identical after every reload.
- Repeated CUDA inference **without any reload** varies exactly as much as inference after a reload. The variability
  therefore comes from CUDA inference itself (non-deterministic scatter summation in message passing, D-91), not
  from serialization.
- On CPU the round trip is exact (0). The MLP, which has no scatter aggregation, is exact on CUDA too.

### 2.2 Injected cases (all 10 cases × 11 situations classified as expected: 110/110)

| Situation | Expected | Observed |
|---|---|---|
| Exact equality | PASS | PASS (10/10) |
| Difference below 1e-6 (+5e-7) | PASS | PASS (10/10) |
| Difference between 1e-6 and 1e-5 (+5e-6) | PASS for message-passing models; NUMERICAL_TOLERANCE for the MLP | as expected (10/10) |
| Difference above 1e-5 (+5e-5) | NUMERICAL_TOLERANCE | NUMERICAL_TOLERANCE (10/10) |
| Corrupted parameters (one weight +1e-7) | SYSTEMIC | SYSTEMIC (10/10) |
| Corrupted buffers (one buffer element +1e-7) | SYSTEMIC | SYSTEMIC (10/10) |
| Non-finite predictions | SYSTEMIC | SYSTEMIC (10/10) |
| Incorrect node alignment | SYSTEMIC | SYSTEMIC (10/10) |
| Wrong configuration hash | SYSTEMIC | SYSTEMIC (10/10) |
| Wrong graph input (other synthetic fold) | SYSTEMIC | SYSTEMIC (10/10) |
| Corrupted checkpoint file (one byte) | SYSTEMIC | SYSTEMIC (10/10) |

A corruption of a single parameter or buffer element by 1e-7 is caught by the integrity checks (bitwise state-dict
hash) regardless of how small its effect on the predictions is. Detection of real defects does not depend on the
numerical tolerance.

## 3. Real-data evidence (existing FAZ 7A records, read only)

| Model | Jobs | Median | Maximum | > 1e-7 | > 5e-7 | > 1e-6 | Parameters bitwise equal |
|---|---|---|---|---|---|---|---|
| RF (CPU) | 18 | 6.9e-17 | 3.3e-16 | 0 | 0 | 0 | n/a |
| XGBoost (CPU) | 24 | 0 | 0 | 0 | 0 | 0 | n/a |
| MLP (CUDA) | 18 | 0 | 0 | 0 | 0 | 0 | 18/18 |
| GraphSAGE (CUDA) | 18 | 5.0e-8 | 2.3e-7 | 5 | 0 | 0 | 18/18 |
| Dir-SAGE (CUDA) | 18 | 7.7e-8 | 3.7e-7 | 5 | 0 | 0 | 18/18 |
| Dir-SAGE-G (CUDA) | 18 | 9.8e-8 | 5.9e-7 | 9 | 1 | 0 | 18/18 |
| RA-DirSAGE (CUDA, 10 completed) | 10 | 7.5e-8 | 2.6e-7 | 4 | 0 | 0 | 10/10 |
| RA-DirSAGE J125 (FAILED) | 1 | – | 1.70e-6 | 1 | 1 | 1 | bitwise equal |

Real Elliptic snapshots are larger and denser than the synthetic ones, so the differences are about an order of
magnitude larger; the pattern is the same (zero for CPU models and the MLP, non-zero only for CUDA message-passing
models, parameters always identical). The largest observed value, 1.70e-6, is 5.9 times below 1e-5.

## 4. Approved policy (D-100)

- **Integrity requirements (systemic when violated, for every model):** identical architecture (state-dict keys,
  shapes and network class), identical configuration hash, bitwise-identical parameters and buffers, valid checkpoint
  hash, evaluation mode, correct device and identical dtypes, identical graph and feature inputs (hash of the exact
  split inputs), prediction alignment, finite predictions and the probability range.
- **Tolerances:** 1e-5 for CUDA message-passing models (GraphSAGE family and directional models); 1e-6 unchanged for
  RF, XGBoost, the MLP and every CPU path. There is no global relaxation.
- **Classification:** an isolated tolerance breach with every integrity requirement passing is a job-level failure
  (`NUMERICAL_TOLERANCE`, exit 10), recorded with diagnostics and never retried automatically. A campaign stops for
  review at the second numerical failure. Integrity failures stay systemic.
- **Diagnostics recorded for every job:** maximum, mean and quantiles of the absolute difference, pooled AP
  difference, ranking changes (rows whose rank changed, maximum rank shift, Spearman correlation, top-k overlap),
  threshold crossings and confusion-matrix differences at the default, F1-optimal and low-FPR thresholds.
- **Canonical prediction:** the first inference, saved before the reload, is always the scored prediction. The
  validation never chooses between prediction vectors, and never by AP.

## 5. Decision

The evidence supports the policy: the observed variability is natural CUDA behaviour (present without any reload,
absent on CPU and for the MLP, parameters always identical), its largest real value is well below 1e-5, and every
injected defect is classified as systemic independently of the tolerance. The tolerance was not increased beyond
1e-5, deterministic CUDA mode was not activated, and the policy was frozen in protocol v1.0.2 before any further
real-data execution.

## 6. Limitations

- Synthetic graphs are smaller than the Elliptic snapshots; the real-data distribution (§3) is the stronger evidence
  for the size of natural differences.
- The tolerance applies to probabilities after the sigmoid. Very large logits saturate to exactly 0 or 1 (an
  `overflow in exp` warning is printed by NumPy in some jobs); saturated rows have zero difference.
- 1e-5 is an absolute bound and was fixed before any continuation job ran (§17 of the FAZ 7A-R2 instruction forbids
  changing it after the J125 assessment).
