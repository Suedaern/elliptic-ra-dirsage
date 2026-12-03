# elliptic-adaptive-gnn

**Working title (Phase 1-R1):** Reliability-Aware Directional Graph Learning for Illicit Bitcoin Transaction
Classification: A Leakage-Conscious Evaluation of Structural Robustness
**Çalışma başlığı (TR):** Yasa Dışı Bitcoin İşlemlerinin Sınıflandırılması için Güvenilirlik Duyarlı Yönlü Çizge Öğrenimi: Yapısal Dayanıklılığın Sızıntı Bilinçli Bir Değerlendirmesi

> **Status: FAZ 11 (final IEEE manuscript, publication artifacts and reproducibility package) complete; protocol
> v1.0.6 (freeze `a0d2bd8c…`).** The single locked test campaign (FAZ9-FINAL) is closed (1/1); the frozen Method D
> analysis ran once in FAZ 10 (output manifest `72bbba4a…`). Manuscript: `paper/main.tex` (IEEEtran conference) and
> `paper/supplementary.tex`; final reports: PHASE_11_REPORT, FINAL_PROJECT_ACCEPTANCE, FINAL_REPRODUCIBILITY_GUIDE,
> PUBLIC_RELEASE_CHECKLIST. No LaTeX toolchain is installed in the development environment, so the PDF must be
> compiled where one is available (PHASE_11_REPORT §7). Phase history: docs/PHASE_PLAN.md and the phase reports.

## What this project is

A graduate AI course project, to be written up as an IEEE-format conference paper.

- **Task:** supervised binary node classification on the Elliptic Bitcoin transaction graph. The positive class is
  illicit; unknown nodes are excluded from the loss and the metrics.
- **Research questions:**
  - **RQ1** topology utility beyond local and precomputed features;
  - **RQ2** directional and gated aggregation;
  - **RQ3** reliability-conditioned gating versus input and capacity controls;
  - **RQ4** inference-time structural robustness;
  - **RQ5** chronological benchmark performance (descriptive);
  - **RQ6** feature-set sensitivity (TX / LOCAL / FULL; descriptive).
- **Feature sets:** **TX** (21 transaction-specific features) is primary. LOCAL and FULL are secondary benchmark sets.
- **Models:** RF, XGBoost, MLP, GraphSAGE, Dir-SAGE, Dir-SAGE-G, RA-DirSAGE, and the RI-DirSAGE-G and SP-DirSAGE
  controls.
- **Novelty position:** RA-DirSAGE is an incremental architectural adaptation inside a controlled empirical study
  (docs/NOVELTY_ASSESSMENT.md).
- **Validity caveat:** L09 reports look-ahead address features (excluded from TX) and addresses shared across splits
  (not resolvable) in the released features. The evaluation is not leakage-free (docs/LEAKAGE_PAPER_ASSESSMENT.md).

## Setup and verification (Windows PowerShell)

Requires Python 3.12 and, for GPU use, an NVIDIA driver ≥ 551.61. Nothing global is modified. Full guide:
docs/ENVIRONMENT_SETUP.md.

```powershell
& C:\Python312\python.exe -m venv .venv
& .venv\Scripts\python.exe -m pip install pip==25.3
& .venv\Scripts\python.exe -m pip install "torch==2.6.0+cu124" --index-url https://download.pytorch.org/whl/cu124
& .venv\Scripts\python.exe -m pip install -r requirements\lock-win-py312-cu124.txt
& .venv\Scripts\python.exe -m pip install --no-deps -e .

# verification
& .venv\Scripts\python.exe -m pip check
& .venv\Scripts\elliptic-gnn.exe doctor --smoke --require-gpu
& .venv\Scripts\elliptic-gnn.exe protocol validate
& .venv\Scripts\python.exe -m pytest --require-gpu --cov
& .venv\Scripts\ruff.exe check src tests scripts
& .venv\Scripts\ruff.exe format --check src tests scripts
& .venv\Scripts\mypy.exe
& .venv\Scripts\python.exe scripts\validate_docs.py
```

The CUDA wheel comes **only** from the official PyTorch index (`download.pytorch.org/whl/cu124`). Every other package
comes from PyPI at the versions in `requirements/lock-win-py312-cu124.txt`.

## CLI

| Command | Purpose |
|---|---|
| `elliptic-gnn version` | package version |
| `elliptic-gnn doctor [--smoke] [--require-gpu] [--json]` | environment checks (+ synthetic GPU/PyG smoke checks) |
| `elliptic-gnn config validate [path]` · `config hash <file> [--kind]` | typed validation and canonical SHA-256 |
| `elliptic-gnn protocol validate` | strict validation of the protocol and experiment matrix |
| `elliptic-gnn ledger status` | experiment-ledger counts |
| `elliptic-gnn artifacts verify <run_dir>` | manifest and SHA-256 integrity check |
| `elliptic-gnn test-lock status` | locked-test guard state |
| `elliptic-gnn data status · download · validate · manifest [--verify] · feature-mapping · split-validate · eda` | Phase 2 dataset commands (licence gate first; integrity-only access audited) |
| `elliptic-gnn graph status · build · validate · manifest · proxies · perturb · leakage-check` | Phase 3 development graph commands (steps 1–34 only; `--include-test` is refused) |
| `elliptic-gnn models list · describe <id> · validate · math-check · parameters · synthetic-check [--device cpu\|cuda] [--model ID] [--phase 4\|5]` | Phase 4–5 models: status, architecture/parameters, sentinels M1–M13 and A1–A12, synthetic mathematical checks, parameter table, synthetic end-to-end check (no real data) |
| `elliptic-gnn research campaign-plan-validate · campaign-authorize · campaign-dry-run · campaign-execute · campaign-run · campaign-status · campaign-audit · hpo-select · reuse-audit · campaign-close · freeze-compare` | Amendment v1.0.1 campaign execution (CAMPAIGN_EXECUTION_GUIDE) |
| `elliptic-gnn research numerical-assess · compatibility-build · compatibility-verify · continuation-authorize · continuation-dry-run · campaign-recover · continuation-execute · continuation-run · continuation-status · continuation-close · historical-inventory` | Amendment v1.0.2: synthetic numerical validation, cross-version compatibility, restricted continuation, single recovery assessment, historical-artifact inventory (CAMPAIGN_EXECUTION_GUIDE §5) |
| `elliptic-gnn research hpo-candidates · freeze-validate · freeze-build · freeze-verify · provenance · determinism-assess` | FAZ 6C candidate lists, freeze sentinels F1–F13, protocol freeze manifest, campaign provenance, synthetic determinism benchmark |
| `elliptic-gnn research pilot-authorize · pilot-execute · pilot-run · pilot-status · pilot-audit · pilot-close` | Phase 6B pilot authorisation, sequential pilot execution, ledger status, integrity audit, closure |
| `elliptic-gnn research plan-validate · expand · pilot-plan · dry-run · adapter-validate · authorization-status · resources · readiness-validate` | Phase 6A execution plan, pilot plan, dry run (no execution), development adapter validation (no model), readiness sentinels |
| `elliptic-gnn metrics validate` · `statistics validate · calibrate · calibration-report` | known-value checks of the metric and statistics code; synthetic size/power study of the bootstrap tests |
| `train`, `optimize`, `evaluate` | **not implemented**: exit code 3, nothing is done |

Exit codes: 0 success, 1 check failed, 2 usage error, 3 not implemented, 4 internal error.

## Licences

- **Code:** MIT (`LICENSE`). It applies to this repository's own source code only.
- **Data:** the Elliptic Data Set is distributed on Kaggle under **CC BY-NC-ND 4.0** (official Kaggle API metadata,
  recorded in `data/manifests/license_record.json`).
- Raw data, processed data and dataset-derived artifacts (perturbed graphs, split ID lists, predictions, checkpoints)
  are **not** redistributed.
- The MIT licence does not apply to the dataset, derived data, third-party publications or other external resources.

## Repository layout

```
src/elliptic_gnn/      config/ (schemas, hashing, loaders) · infrastructure/ (ledger, artifacts, test access,
                       seeds, resources, logging, environment, GPU smoke) · cli/ · package boundaries for later phases
tests/                 unit/ · integration/ · leakage/ · reproducibility/   (synthetic fixtures only)
configs/               project.yaml · protocols/ · experiments/ · data/ · models/
data/                  raw/ · processed/ (git-ignored) · manifests/
artifacts/             manifests/ (committed) · checkpoints/ · predictions/ · pilots/ (git-ignored) · metrics/ · figures/ · tables/
requirements/          lock-win-py312-cu124.txt
scripts/validate_docs.py
docs/                  protocols, reports, decisions (map below)
```

## Documentation map

| File | Content |
|---|---|
| `docs/PHASE_1_INFRASTRUCTURE.md` | What Phase 1 built, and how the parts fit together |
| `docs/ENVIRONMENT_SETUP.md` · `docs/DEPENDENCY_MANAGEMENT.md` | Installation and dependency policy |
| `docs/CONFIGURATION_SCHEMA.md` · `docs/EXPERIMENT_LEDGER.md` · `docs/ARTIFACT_MANAGEMENT.md` | Infrastructure specifications |
| `docs/TEST_ACCESS_POLICY.md` · `docs/RESOURCE_PROFILING.md` | Locked-test guard; resource measurements |
| `docs/LEAKAGE_PAPER_ASSESSMENT.md` | Full-text assessment of the L09 leakage paper (+ real-data checks) |
| `docs/DATASET_ACQUISITION.md` · `docs/DATASET_VALIDATION_REPORT.md` | Licence gate, download, integrity validation |
| `docs/FEATURE_MAPPING.md` · `docs/TEMPORAL_PARTITION_REPORT.md` · `docs/DEVELOPMENT_EDA_REPORT.md` | Feature sets, partitions, development-only EDA |
| `docs/GRAPH_CONSTRUCTION.md` · `docs/GRAPH_REPRESENTATIONS.md` · `docs/FOLD_LOCAL_PREPROCESSING.md` | Snapshot graphs, views, scalers |
| `docs/RELIABILITY_PROXY_SPECIFICATION.md` · `docs/PERTURBATION_GENERATOR_VALIDATION.md` | Proxies; P1/P2 and SP permutations |
| `docs/LEAKAGE_SENTINELS.md` · `docs/GRAPH_ARTIFACT_MANAGEMENT.md` | Sentinels S1–S12, M1–M13 and A1–A12; artifact store and caching |
| `docs/BASELINE_MODELS.md` · `docs/MODEL_INTERFACE.md` · `docs/TRAINING_ENGINE.md` | Phase 4 baselines, data contract, shared training engine |
| `docs/PROTOCOL_FREEZE.md` · `docs/HPO_PROTOCOL.md` · `docs/HPO_CANDIDATE_MATRIX.md` · `docs/CUDA_DETERMINISM_ASSESSMENT.md` | FAZ 6C protocol freeze, HPO protocol and candidates, CUDA determinism assessment |
| `docs/PILOT_EXPERIMENT_RESULTS.md` · `docs/PILOT_REPRODUCIBILITY_ASSESSMENT.md` · `docs/COMPUTATIONAL_FEASIBILITY.md` | Phase 6B pilot results, run-to-run reproducibility, runtime and disk projection |
| `docs/PRE_PILOT_READINESS.md` · `docs/STATISTICAL_CALIBRATION_REPORT.md` · `docs/REAL_DATA_ADAPTER.md` · `docs/PROXY_NUMERICAL_CONSISTENCY.md` · `docs/RESEARCH_EXECUTION_POLICY.md` · `docs/PILOT_EXPERIMENT_PLAN.md` · `docs/PILOT_AUTHORIZATION_POLICY.md` | Phase 6A readiness, calibration, adapter, execution and pilot policies |
| `docs/PROPOSED_ARCHITECTURE.md` · `docs/CONTROLLED_ABLATION_MODELS.md` · `docs/MASKED_DIRECTIONAL_GATING.md` · `docs/GATE_DIAGNOSTICS.md` | Phase 5 RA-DirSAGE, controls, masked gating, gate diagnostics, adapter contract |
| `docs/CLASS_IMBALANCE_POLICY.md` · `docs/EVALUATION_METRICS.md` · `docs/THRESHOLD_SELECTION.md` · `docs/CHECKPOINT_MANAGEMENT.md` | Imbalance, metrics, thresholds, checkpoints |
| `docs/PROJECT_SCOPE.md` | Scope, contributions, optional and out-of-scope items |
| `docs/ENVIRONMENT_REPORT.md` | Hardware/software audit and the installed environment |
| `docs/LITERATURE_REVIEW.md` | 44 sources with verification levels |
| `docs/NOVELTY_ASSESSMENT.md` · `docs/RELATED_METHODS_COMPARISON.md` | Novelty and the closest methods |
| `docs/RESEARCH_PROTOCOL.md` · `docs/DATASET_SPECIFICATION.md` | Protocol, dataset facts, licence |
| `docs/MODEL_DESIGN.md` · `docs/STRUCTURAL_ROBUSTNESS_PROTOCOL.md` | Models, controls, perturbation protocol |
| `docs/EXPERIMENT_MATRIX.md` · `docs/STATISTICAL_ANALYSIS_PLAN.md` | Budget (260 runs, TX primary) and statistics (single-model primary, PF1–PF8) |
| `docs/THREATS_TO_VALIDITY.md` · `docs/REPRODUCIBILITY.md` | Risk register; reproducibility requirements |
| `docs/PHASE_PLAN.md` · `docs/ACCEPTANCE_CRITERIA.md` | Phases and acceptance criteria |
| `docs/DECISION_LOG.md` · `docs/ERRATA.md` | Decisions and deviations |
| `docs/CAMPAIGN_EXECUTION_GUIDE.md` · `docs/MAIN_CAMPAIGN_EXECUTION_GUIDE.md` · `docs/FINAL_TEST_EXECUTION_GUIDE.md` | FAZ 7–9 campaign execution (HPO, main development, FAZ 8, locked test) |
| `docs/FINAL_SCIENTIFIC_ANALYSIS.md` · `docs/PF1_PF8_RESULTS.md` · `docs/RESEARCH_QUESTION_ANSWERS.md` · `docs/NEGATIVE_RESULTS_AND_INTERPRETATION.md` · `docs/SCIENTIFIC_CLAIM_AUDIT.md` | FAZ 10 results and claim boundaries |
| `docs/RANDOMIZATION_ENUMERATION_AUDIT.md` · `docs/FINAL_ERRATA_RESOLUTION.md` · `docs/PUBLICATION_FIGURE_VALIDATION.md` · `docs/FINAL_MANUSCRIPT_CLAIM_AUDIT.md` | FAZ 11 audits |
| `docs/FINAL_REPRODUCIBILITY_GUIDE.md` · `docs/PUBLIC_RELEASE_CHECKLIST.md` · `docs/FINAL_PROJECT_ACCEPTANCE.md` | Reproduction, release rules, final acceptance |
| `paper/` | IEEE manuscript (`main.tex`, `sections/`, `references.bib`), supplementary material, generated tables and figures, tools (`build_tables.py`, `render_figures.py`, `check_palette.py`, `verify_manuscript.py`) |
| `docs/PHASE_0_REPORT.md` · `docs/PHASE_0_R1_REPORT.md` · `docs/PHASE_1_REPORT.md` · `docs/PHASE_1_R1_REPORT.md` · `docs/PHASE_2_REPORT.md` · `docs/PHASE_3_REPORT.md` · `docs/PHASE_4_REPORT.md` · `docs/PHASE_5_REPORT.md` · `docs/PHASE_6A_REPORT.md` · `docs/PHASE_6B_REPORT.md` · `docs/PHASE_6C_REPORT.md` … `docs/PHASE_11_REPORT.md` | Phase reports |

## Ground rules

- The final test set (time steps 35–49) was evaluated once (FAZ 9B); the lock is closed and must not be reopened.
- Each phase starts only with user approval.
- No remote Git operations.
