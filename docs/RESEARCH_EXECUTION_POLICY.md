# Research Execution Policy (Phase 6A)

Code: `src/elliptic_gnn/experiments/plan.py`, `experiments/executor.py`, `experiments/pilot.py`,
`training/pilot_authorization.py`. CLI: `elliptic-gnn research …`.

## 1. Execution plan

`build_plan(matrix)` expands every training key of the experiment matrix (no other source of jobs; no Cartesian
expansion beyond the matrix) into deterministic jobs:

| Field | Content |
|---|---|
| `job_id` | `<group>:<model>:<feature set>:<fold>:s<seed>:<config ref>:<graph>:<tag>` |
| `operation` | `train`, `reuse_checkpoint` or `inference` (never mixed in counts) |
| `stage` / `required_authorization` | pilot → `pilot`; hpo → `hpo`; dev → `main_experiment` |
| `config_ref` | `pilot:<m>`, `hpo:<m>:<i>`, `selected:<m>`, `inherits:<parent>` (hashes exist only after the Phase 6C freeze) |
| `device` | `cpu` for RF and XGBoost, `cuda` for neural models |
| `depends_on` | selections, the HPO seed-42 checkpoint (reuse), deferred E2-TOPO graphs (D-61) |
| `expected_outputs` | checkpoint, metadata, validation predictions, ledger record |

Current plan (matrix 0.4.0-draft, plan SHA-256 `8ecea0a9…`): **265 training jobs** (pilot 10, HPO 132, development 123),
**7 reuse jobs** (seed-42 final checkpoints of the tuned models), **549 development inference jobs** (E5-ROB 540, S-COST 9),
plus 2 pilot inference evaluations. Final eligible checkpoints 130; locked-test evaluations 670 (Phase 9, not planned
as jobs). Validation: training-job count equals the matrix, job IDs unique, training keys unique (a deliberate pilot
determinism repeat has its own tag), inference and reuse counts equal the matrix.

**Checkpoint reuse** is allowed only on an exact provenance match: model, feature set, fold, seed, configuration hash,
graph variant, dataset manifest hash and graph artifact root (`reuse_allowed`).

## 2. Authorisation per job

| Required authorisation | Phase 6A decision |
|---|---|
| `pilot` | denied (`NO_PILOT_AUTHORIZATION`); with a valid pilot authorisation, `PilotGuard` decides |
| `hpo` | denied (`HPO_NOT_AUTHORIZED`) |
| `main_experiment` | denied (`MAIN_EXPERIMENT_NOT_AUTHORIZED`) |
| final test | separate test lock (LOCKED); never part of the plan |

`train`, `optimize` and `evaluate` remain non-executable (exit code 3, nothing done).

## 3. CLI (exit codes: 0 success, 1 check failed, 2 usage, 3 not implemented, 4 internal error)

| Command | Purpose |
|---|---|
| `research plan-validate` | expand the matrix, check counts and the pilot plan |
| `research expand [--out FILE]` | full machine-readable job list |
| `research pilot-plan` | pilot runs with model, fold, seed, device, configuration and caps |
| `research dry-run [--stage pilot\|hpo\|dev]` | authorisation decision per job; trains and predicts nothing; writes no ledger record |
| `research adapter-validate [--no-device]` | development adapter integrity validation (no model execution) |
| `research authorization-status` | policy and pilot-authorisation state |
| `research resources` | hardware and development-artifact memory footprint |
| `research readiness-validate` | readiness sentinels R1–R14 |
| `statistics calibration-report` | summary of the synthetic calibration campaign |

## 4. Dry run

Phase 6A result: 821 jobs, 0 would execute (`NO_PILOT_AUTHORIZATION` 10, `HPO_NOT_AUTHORIZED` 132,
`MAIN_EXPERIMENT_NOT_AUTHORIZED` 679); no training, no prediction, no ledger record (sentinel R12).

## 5. Synthetic execution

`execute_synthetic` runs jobs on synthetic folds with a separate synthetic ledger (`SYNTH-` experiment IDs): plan → start →
fit → checkpoint → complete. A duplicate execution is refused by the ledger (`DuplicateRunError`). The research ledger is
never created.

## 6. Memory and failure policy (4 GB VRAM)

- Snapshot grouping stays as configured (`batch_snapshots`, D-57). A change of grouping would keep the objective
  (node-level mean, TRAINING_ENGINE §7) but change dropout streams and summation order, so it is a recorded protocol
  change, never automatic.
- Out of memory or a training failure: status FAILED with the reason and GPU diagnostics (allocated, reserved, peak,
  device total) recorded in the ledger and in `failure.txt`; partial artifacts kept.
- No silent CPU fallback, no silent batch reduction, no silent retry. A new attempt needs a recorded authorisation (and
  the ledger records it as a retry).

## 7. Phase 6B: real pilot execution

Code: `experiments/pilot_runner.py` and `experiments/pilot_audit.py`; analysis in `experiments/pilot_analysis.py`.

**CLI.**

| Command | Purpose |
|---|---|
| `research pilot-authorize --statement …` | Write the sealed authorisation once (never overwritten) |
| `research pilot-execute [--timeout 7200]` | Run the jobs strictly sequentially, one process each |
| `research pilot-run --job N` | Child process for one job |
| `research pilot-status` | Ledger attempts and consumed budget |
| `research pilot-audit` | Authorisation, ledger, checkpoints, predictions, resource profiles, test lock, git-ignore |
| `research pilot-close --reason …` | Close and revoke the authorisation |

**Budget accounting.** The budget is counted from the research ledger (`artifacts/manifests/ledger.sqlite`; JSON
Lines export committed), and every attempt counts. A job with an existing attempt is never re-run (`NOT_RETRIED`).
Read-only commands never create the ledger.

**Execution policy** (PILOT_EXPERIMENT_RESULTS §1):
- failure classes: job-level (exit 10) and systemic (exit 20);
- a preflight runs before any ledger record;
- per-job wall-clock limit enforced with process termination;
- exclusive execution lock;
- dependent evaluations are skipped if their source run did not complete.
