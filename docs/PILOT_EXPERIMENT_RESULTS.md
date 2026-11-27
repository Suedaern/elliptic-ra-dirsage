# Pilot Experiment Results (Phase 6B)

Status: §1 was written and committed **before** any real pilot job ran. The results sections are added after
execution. Every pilot result is a development-only feasibility observation (`PILOT_ONLY`): it is not a research
result, not used for model selection, and the pilot checkpoints are never reused as final checkpoints.

## 1. Execution design (pre-specified)

**Jobs.** The approved plan (`configs/experiments/pilot_plan_draft.yaml`, full SHA-256
`55b81e77a25b3870792306af419652361d68bf89ae083ee14ac09c246d76c4eb`) has 12 jobs:
- 10 training jobs on F3/TX with seed 42 (runs 1–10);
- 2 structural perturbation evaluations of run 7's checkpoint: eval 1 is P2 at ρ = 0.25 with base seed 101; eval 2
  is P1 at ρ = 0.25 with base seed 101.

Ledger experiment IDs:

| Experiment ID | Jobs |
|---|---|
| `PIL` | runs 1–9 |
| `PIL-REPEAT` | run 10 |
| `PIL-PERT` | evals 1–2, graph variants `P2-r025-s101` and `P1-r025-s101` |

The normal validation during training and the checkpoint round trip belong to the training job. The two perturbation
evaluations are separate ledger attempts.

**Authorisation.** `configs/authorizations/pilot_authorization.json` is created by
`research pilot-authorize`. It is sealed with its own SHA-256 and binds:
- phase FAZ_6B and the full plan hash;
- the 12 job IDs, with the configuration hash and device of each;
- fold F3, feature set TX and seed 42;
- at most 10 training jobs and 2 inference evaluations;
- the dataset manifest hash, graph artifact root and graph index hash;
- an expiry time and the user's approval statement.

It never covers HPO, main experiments or the final test. Every job is checked by `PilotGuard`; the configuration hash
actually built is checked against the bound hash. Development artifacts are loaded through the audited adapter (purpose
`pilot`) only inside `active_grant` for exactly that fold, feature set, dataset and graph root. When the pilot ends,
the authorisation is closed and revoked (`research pilot-close`).

**Execution.** `research pilot-execute` runs the jobs strictly one after another, each in its own process
(`research pilot-run --job N`), with a wall-clock limit of 7,200 s per job. On timeout the job is killed and recorded
as FAILED (TIMEOUT). Before each job:
- authorisation and job identity are checked;
- the configuration hash is checked against the bound one;
- the dataset and graph hashes are checked;
- a preflight checks available RAM ≥ 2 GiB, free disk ≥ 2 GiB, free VRAM ≥ 1 GiB for CUDA jobs, the expected device,
  an exclusive execution lock and a fresh output directory.

A failed preflight writes no ledger record. Then the ledger records PLANNED → RUNNING → COMPLETED | FAILED.

**Failure policy.**

| Failure | Exit code | Effect on the campaign |
|---|---|---|
| Out of memory, or non-finite loss or gradients (job level) | 10 | Later independent jobs continue |
| Authorisation, integrity or leakage failure, or an unexpected execution error (systemic) | 20 | Campaign stops |

- No retry, no batch change, no CPU fallback, no hyperparameter change.
- A job that already has an attempt is never re-run without a new approval.
- An evaluation whose source run did not complete is skipped.
- Low AP is not a failure.

**Artifacts.** Each attempt is written once to `artifacts/pilots/phase6b/<run>_<model>/<attempt>/` (git-ignored):
- `job_header.json`: authorisation hash, identity, git state, environment fingerprint, preflight;
- the checkpoint and its metadata;
- validation predictions;
- gate weights (directional models);
- `run_record.json`, or `failure.json` for a failed attempt.

Only aggregate summaries are committed.

**Pre-specified descriptive rules.**
- Thresholds: `default` = 0.5, plus `f1_opt` and `low_fpr` (target FPR 0.01) selected on the same validation
  predictions. Their metrics are descriptive and optimistic. The perturbation evaluations reuse run 7's clean
  thresholds.
- Gate saturation indicator: a node with at least 2 available channels is saturated if its largest weight is ≥ 0.99.
  "Collapse" is flagged if more than 90 % of such nodes are saturated or the mean normalised entropy is below 0.1. It
  is a pilot observation, never an automatic redesign trigger.
- Checkpoint round trip and run 7 vs run 10: see PILOT_REPRODUCIBILITY_ASSESSMENT §1.

**Rehearsal.** `tests/integration/test_phase6b_pilot.py` runs the whole path (all 12 jobs, audit, closure) on synthetic
fixtures with a temporary ledger and authorisation, before any real job.
