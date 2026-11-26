# Dependency Management

Status: **APPLIED IN PHASE 1** (D-35).

## 1. Policy

- **Exact pins** for every direct dependency in `pyproject.toml`.
- **Runtime and development are separated:** `[project.dependencies]` versus the `dev` extra.
- **Full resolved environment** in `requirements/lock-win-py312-cu124.txt`, generated with `pip freeze --exclude-editable`
  from the verified venv: 72 pinned distributions, with torch installed separately.
- **One index per purpose:** torch comes from `download.pytorch.org/whl/cu124` and is installed on its own; everything
  else comes from PyPI. The lock file contains no `--extra-index-url`, so no package can be resolved from an
  unintended index.
- **No compiled PyG extensions.**
- **No new dependency without a DECISION_LOG entry.** Updating a pin means regenerating the lock, re-running all quality
  gates and recording the change.

## 2. Direct dependencies and their purpose

| Package | Version | Kind | Used for |
|---|---|---|---|
| torch | 2.6.0+cu124 | runtime | tensors, autograd, CUDA; the newest release with CUDA 12.4 wheels, which driver 552.44 supports (ENVIRONMENT_REPORT §5) |
| torch-geometric | 2.7.0 | runtime | message passing (GraphSAGE, directional layers); the only 2.7.x release; officially supports torch 2.6 |
| numpy | 2.5.5 | runtime | arrays, seeding, bootstrap (Phases 4 and 10) |
| pandas | 3.1.1 | runtime | reading the Elliptic CSVs and tabular reports (Phase 2+) |
| scipy | 1.18.1 | runtime | statistics (Theil–Sen, Spearman, Kruskal–Wallis; STATISTICAL_ANALYSIS_PLAN) |
| scikit-learn | 1.9.1 | runtime | Random Forest, MLP utilities, AP and other metrics |
| xgboost | 3.4.1 | runtime | XGBoost baseline |
| matplotlib | 3.11.2 | runtime | figures (Phases 10–11) |
| optuna | 5.1.0 | runtime | seeded sampling of the pre-registered configuration lists (Phase 7); no dashboard or server |
| pydantic | 2.14.4 | runtime | typed, fail-closed configuration schemas |
| PyYAML | 6.0.4 | runtime | configuration files (safe loader with duplicate-key rejection) |
| psutil | 7.2.2 | runtime | RSS sampling and hardware metadata |
| pytest | 9.2.0 | dev | tests |
| pytest-cov | 7.1.0 | dev | coverage |
| ruff | 0.17.6 | dev | lint and format checks |
| mypy | 2.4.1 | dev | static type checking (`--strict`) |
| pypdf | 7.1.1 | dev | text extraction of legally obtained papers for literature verification (user-approved); not imported by the package |

pandas, scipy, scikit-learn, xgboost, matplotlib and optuna are pinned now so that the environment is fixed before any
data is seen, but they are not imported by Phase 1 code.

## 3. Verification performed (Phase 1)

- The official wheel was confirmed before installation: `pip index versions torch --index-url .../cu124` lists
  `2.6.0+cu124`.
- `pip check`: *No broken requirements found.*
- `pip install --dry-run -r requirements/lock-win-py312-cu124.txt` in the venv: nothing to install (lock = environment).
- Import and CUDA smoke checks: `elliptic-gnn doctor --smoke --require-gpu` (all OK).
- Editable install: `pip show elliptic-gnn` reports `Editable project location: C:\yz`.

## 4. Known limitations

- **No hash pinning.** Hashes are not recorded. Generating them would require re-downloading every wheel (about
  2.5 GB for torch). Integrity therefore relies on HTTPS and the official indexes. Upgrading to `--require-hashes` is
  possible later without changing versions.
- **Platform-specific lock.** The lock file covers Windows x64 and CPython 3.12. Other platforms need their own lock.
- **numpy 2.5 with torch 2.6.** torch 2.6 wheels are built against the numpy 2.x ABI, and numpy keeps backward ABI
  compatibility within 2.x. Interop was exercised by the test suite (the seeded NumPy/torch tests). Any problem found
  later is an ERRATA entry, with a pin downgrade as the fix.
