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
