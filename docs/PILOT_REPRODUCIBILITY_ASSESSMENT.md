# Pilot Reproducibility Assessment (Phase 6B)

Status: §1 was written and committed **before** any real pilot job ran; §2 onwards holds the observed results.

## 1. Pre-specified assessment (before execution)

**Compared runs.** Run 7 (`PIL:ra_dirsage:…:pilot`, experiment ID `PIL`) and run 10
(`PIL:ra_dirsage:…:pilot_repeat`, experiment ID `PIL-REPEAT`). Run 10 is an explicitly authorised repeat with its own job
ID, ledger run key and artifact directory. It is never deduplicated, replaced by checkpoint reuse, or counted as an
independent model seed.

**Identity checks.** Both runs must have identical values for:
- the configuration hash (architecture, hidden size, dropout, optimiser settings, epochs, patience, device, loss);
- the seed (42);
- the training and validation population hashes;
- the dataset manifest hash and graph artifact root;
- the feature-scaler and proxy-scaler hashes.

A mismatch here is an execution error, not a reproducibility finding.

**Reported differences**, all descriptive:
- initial-parameter hash, i.e. equality of the parameters after seeded construction;
- best epoch and stopping epoch;
- per-epoch training-loss and validation-AP trajectories: maximum absolute difference and the first epoch with any
  difference;
- best validation AP;
- validation prediction vectors (probabilities): maximum and mean absolute difference, and the share of rows that
  differ at all;
- gate weights per layer: maximum and mean absolute difference;
- runtime and peak GPU memory.

**No passing tolerance is defined.** No tolerance for training-level reproducibility was pre-specified anywhere in the
protocol, and none is defined after seeing the results. The 1e-5 relative tolerance in TRAINING_ENGINE §7 belongs to
the test suite (grouping equivalence of the loss) and is not reused as a pass criterion here. The outcome is reported
as one of:
- "bitwise identical";
- "numerically different" (with the magnitudes);
- "trajectory diverged" (different best or stopping epoch).

**Determinism settings.** The existing convention is unchanged: `seed_everything(42)` without
`torch.use_deterministic_algorithms`, cuDNN benchmark off, mixed precision off. REPRODUCIBILITY §4 makes deterministic
algorithms conditional on a feasibility check. Enabling them now would change the approved pilot configuration, so it
is not done. Known CUDA nondeterminism comes from atomic scatter-add in mean aggregation, which affects summation order
in float32.

**Checkpoint round trip** (every run): the reloaded parameters must be bitwise identical to the saved ones (state
hash). Reloaded predictions may differ only by CUDA scatter ordering, bounded by an absolute tolerance of **1e-6** on
probabilities (`pilot_runner.ROUNDTRIP_ATOL`). CPU tabular models must reproduce exactly. This tolerance was fixed
during the synthetic rehearsal, before any real job, after observing differences of about 2–5e-8 for the graph models
on CUDA with identical parameters.

## 2. Results (run 7 vs run 10)

**Outcome: "numerically different".** The trajectories did not diverge: best epoch 48 and stopping epoch 68 in both
runs. Source: `artifacts/metrics/phase6b/determinism_run7_run10.json`.

**Identity.** Every identity check is equal:
- configuration hash `d38ef2ab…`;
- seed 42;
- training and validation population hashes;
- dataset manifest `4c8ceeb0…`;
- graph root `629a2117083fbf1e`;
- feature scaler `9ac5f5dd…` and proxy scaler `c24c3263…`;
- device CUDA.

The experiment IDs differ by design (`PIL` vs `PIL-REPEAT`).

| Quantity | Run 7 | Run 10 | Difference |
|---|---|---|---|
| Initial parameter hash | – | – | identical |
| Initial training loss | 1.257577 | 1.257577 | 0 |
| Training-loss trajectory | 68 epochs | 68 epochs | max 3.8e-6; first difference at epoch 3 |
| Validation-AP trajectory | – | – | max 1.8e-5; first difference at epoch 1 |
| Best / stopping epoch | 48 / 68 | 48 / 68 | identical |
| Best validation AP (= pooled AP) | 0.6752694 | 0.6752677 | 1.6e-6 |
| Best parameter hash | – | – | different |
| Predictions (19,736 rows, aligned) | – | – | max 1.0e-4, mean 2.6e-6; 99.7 % of rows differ |
| Gate weights (2 layers) | – | – | max 8.5e-5, mean 2.7e-6 |
| Thresholds f1_opt / low_fpr | 0.57165 / 0.72614 | 0.57165 / 0.72614 | < 1e-6 |
| Confusion matrix at f1_opt | 3106 / 661 / 147 / 773 | identical | 0 |
| Training wall time | 8.30 s | 8.09 s | −0.21 s |
| Peak GPU allocated | 200.4 MB | 200.4 MB | 0 |

**Why the runs differ.** Seeded construction gives identical initial parameters and an identical first-epoch loss. In
the very first validation pass, and from epoch 3 in training, CUDA scatter-add summation order introduces float32
differences of order 1e-7. They accumulate to about 1e-4 in individual probabilities but do not change the selected
epoch, the decisions at the selected thresholds, or the pooled AP beyond the sixth decimal.

**Implications** (for the user's FAZ 6C decision; nothing is changed now):
- Seed-to-seed variation in the main experiments is expected to be much larger than this run-to-run noise (not measured in the pilot; one seed).
- Bitwise reproducibility is not available on CUDA with the current settings. REPRODUCIBILITY §4 already states this.
- Whether to enable `torch.use_deterministic_algorithms` (with its runtime cost, not measured here) is an open decision
  for FAZ 6C.
- The two runs are not independent seeds and are not counted as such.
