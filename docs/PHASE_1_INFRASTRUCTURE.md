# Phase 1: Research Infrastructure

Status: **COMPLETE (technical)**; academic gate D-37 is open. Date: 2026-11-26. Starting commit: `d0d548d`.

Phase 1 builds infrastructure only. No dataset loader, graph builder, model, training loop or evaluation code exists.
The package boundaries for later phases (`data`, `graphs`, `models/tabular`, `models/gnn`, `training`, `evaluation`,
`statistics`, `experiments`, `visualization`) contain only a docstring. They are excluded from coverage.

## 1. Components

| Component | Module | Specification |
|---|---|---|
| Typed configuration and validation | `config/schema.py`, `config/protocol.py`, `config/loader.py`, `config/license.py` | CONFIGURATION_SCHEMA |
| Canonical hashing | `config/hashing.py` | CONFIGURATION_SCHEMA §3 |
| Safe paths and atomic writes | `infrastructure/paths.py`, `infrastructure/atomic.py` | ARTIFACT_MANAGEMENT §2 |
| Experiment ledger | `infrastructure/ledger.py` | EXPERIMENT_LEDGER |
| Artifact manager | `infrastructure/artifacts.py` | ARTIFACT_MANAGEMENT |
| Locked-test guard | `infrastructure/test_access.py` | TEST_ACCESS_POLICY |
| Seeding and determinism | `infrastructure/seeds.py` | REPRODUCIBILITY §4 |
| Resource profiling and hardware metadata | `infrastructure/resources.py`, `infrastructure/environment.py` | RESOURCE_PROFILING |
| Structured logging | `infrastructure/logging.py` | §3 below |
| GPU/PyG feasibility checks | `infrastructure/gpu_smoke.py` | ENVIRONMENT_SETUP |
| CLI | `cli/main.py` (`elliptic-gnn`) | README |
| Errors | `errors.py` (one hierarchy; CLI exit code 1 for deliberate refusals) | n/a |

## 2. How the parts connect (for later phases)

1. Load `configs/project.yaml`, the protocol and the matrix through the typed loaders (fail-closed). Build the
   `ExperimentSpec` objects from the matrix.
2. For each run, `ledger.plan(RunIdentity(...))` refuses duplicates. Then `seed_everything(seed)` records a
   `SeedReport`.
3. Create the run directory exclusively (`ArtifactStore.create_run_dir`). Write the artifacts atomically and measure
   with `ResourceMonitor`.
4. Write the manifest, then `ledger.complete(...)` with the relative artifact references. On error, call
   `ledger.fail(...)`; the failed attempt is kept.
5. Before skipping a run, `check_resume_eligibility` compares the identity and verifies the artifacts.
6. Any code that touches steps 35–49 must call `assert_test_access(grant, config_hash)`. A grant exists only after
   `TestAccessGuard.request_access` succeeds in Phase 9.

## 3. Logging

`configure_logging(level, json_log_path=..., console=True)` sets up two handlers:
- **console:** human-readable, `[LEVEL] component event: message`;
- **file:** JSON Lines, rotating (default 5 MB × 3 backups). Each line carries `ts` (UTC), `level`, `component`,
  `event`, `message`, `run_id`, `experiment_id` and any structured fields.

`bind_context(run_id=..., experiment_id=...)` attaches the IDs to every record logged inside the block. A redacting
filter on every handler masks:
- fields whose names look like secrets (token, secret, password, signature, authorization, credential, API or private
  key, HMAC);
- `key=value` secrets inside messages.

*Bug found and fixed during Phase 1:* the filter was first attached to the logger, where it does not run for records
from child loggers. It was moved to the handlers before the commit. A test now covers child-logger records.

## 4. Quality gates

| Gate | Command |
|---|---|
| Tests and coverage | `python -m pytest --require-gpu --cov` |
| Lint and format | `ruff check src tests scripts` · `ruff format --check src tests scripts` |
| Types | `mypy` (strict, with the pydantic plugin) |
| Dependencies | `pip check` |
| Documentation | `python scripts/validate_docs.py` (also run on temporary copies by the negative tests) |
| CLI smoke | `tests/integration/test_cli.py` (in-process and through the installed console script) |
| GPU/PyG | `elliptic-gnn doctor --smoke --require-gpu`; `tests/integration/test_gpu_smoke.py` |
| Git hygiene | `git check-ignore` rules in the validator; `git diff --check` |

The results are in PHASE_1_REPORT.

## 5. Determinism findings

- **CPU:** a seeded small training run is bitwise identical within the same process and environment (tested).
- **GPU:** the same run matches within an absolute tolerance of 1e-6 between repetitions and 1e-4 against the CPU
  (tested). Bitwise identity is not claimed.
- **PyG:** scatter-based aggregation on CUDA uses atomic additions (KNOWN_NONDETERMINISTIC_OPS in `seeds.py`). The
  Phase 6 pilot measures run-to-run variation on real graphs.
