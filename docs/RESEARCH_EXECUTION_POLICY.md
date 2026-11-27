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

## 8. FAZ 6C: campaign provenance (D-95)

Code: `infrastructure/provenance.py`; command `research provenance`.

**Historical records.** Phase 6B pilot records keep their `git_dirty = true`, explained in ERRATA: only the runtime
audit log had changed.

**Classification for future campaigns.**

| Class | Paths | Effect |
|---|---|---|
| Source | `src/`, `tests/`, `scripts/`, `pyproject.toml`, `requirements/` | Blocks the campaign |
| Configuration | `configs/` | Blocks the campaign |
| Approved runtime paths | Exact files only: the test-access audit log, the ledger export and the campaign's own output directory, listed per campaign | Never block |
| Other | Documentation and README | Allowed |
| Other | Any other changed artifact | Blocks the campaign |

No broad directory tree is ignored to obtain a clean status.

**What each campaign records.** The git HEAD, all four classes, the source fingerprint (`src/`) and the configuration
fingerprint (`configs/`). Both fingerprints are content hashes independent of line endings.
`require_clean_for_campaign` raises before any job if source or configuration is dirty or an unexpected artifact
changed.

**Test isolation.** During the test suite, audited accesses to the real repository are logged to a session file
(`ELLIPTIC_GNN_AUDIT_LOG`, scoped by `ELLIPTIC_GNN_AUDIT_REDIRECT_ROOT`). `research adapter-validate` writes a report
only to an explicit new `--out` file. A session guard (`tests/conftest.py`) hashes graph artifacts, pilot artifacts,
manifests (including the ledger export and the audit log), metrics, data manifests and configurations before and after
the run, and fails the run on any difference.

## 9. FAZ 7 execution infrastructure (prepared in FAZ 6C; nothing executed)

**Authorisation.** Code: `training/campaign_authorization.py`, schema `campaign-authorization/v1`. It binds:
- the phase and scope: FAZ_7A → `hpo`, FAZ_7B and FAZ_8 → `main_experiment`; the final test is never a scope;
- the frozen protocol manifest hash and the plan hash;
- an exact job allowlist with the configuration hash and device of each job;
- folds, feature sets, models and seeds;
- training and inference limits;
- the dataset and graph hashes;
- expiry, revocation and closure;
- an explicit approval and a self-hash.

**Guard.** `CampaignGuard` refuses with these codes: NO_CAMPAIGN_AUTHORIZATION, TAMPERED, REVOKED, CLOSED, EXPIRED,
SCOPE, PROTOCOL_HASH, PLAN_HASH, DATASET_HASH, GRAPH_HASH, JOB, DEVICE, CONFIG_HASH, FOLD, FEATURE_SET, MODEL, SEED,
DEPENDENCY, DUPLICATE, NOT_RETRIED, TRAINING_COUNT, INFERENCE_COUNT and REUSE_NOT_A_RUN.
- Its grant has the pilot grant's `allows_fold` contract, so `active_grant` and every fit/predict guard work
  unchanged.
- Failure handling stays as in §6: recorded, preserved, no silent retry, no batch change, no CPU fallback.
- The test lock is separate.
- Tested with synthetic fixtures (sentinels F3–F8; `tests/unit/test_phase6c.py`). **No real authorisation was
  created.**

**Staged FAZ 7 plan.** It keeps the 265-run budget and all dependencies.

| Stage | Scope | Jobs | Dependencies |
|---|---|---|---|
| FAZ 7A | HPO (`HPO-B`, `HPO-G`) | 132 training | frozen candidates; per-model selection (HPO_PROTOCOL) |
| FAZ 7B | selected-configuration development training: E1-TX (28 new + 7 reuse checks), E7-FS (70) | 98 training | selections; reuse provenance |
| FAZ 8 | controlled ablations and robustness: E2-TOPO (10; graphs generated under authorisation), E4-REL (5), E4-SP (5), E-UNI (5); E5-ROB (540) and S-COST (9) inference | 25 training + 549 inference | FAZ 7B checkpoints; E2-TOPO protocol |
| Phase 9 | locked test (670) | inference only | test lock and key; separate authorisation |

**Totals.** 132 + 98 + 25 = 255 remaining training jobs, plus the 10 completed pilot runs: 265. Each stage needs its own
user-approved campaign authorisation bound to protocol freeze record r2 `c9d8c754…`.
