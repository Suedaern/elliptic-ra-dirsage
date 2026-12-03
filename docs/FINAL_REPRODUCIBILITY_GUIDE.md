# Final Reproducibility Guide

Status: FAZ 11, final. This guide describes how an independent researcher can reproduce the study in a **fresh
workspace**. It was written without executing any training, inference or graph generation; the commands are those of
the existing CLI and phase guides. The final test campaign of this repository (`FAZ9-FINAL`) is **closed**
(`LOCKED_CAMPAIGN_LIMIT_REACHED`, campaign count 1/1); it must not and cannot be reopened. A reproduction is a new,
separate study with its own data copy, ledger, keys and authorisations.

## 1. Purpose and scope

The project evaluates reliability-conditioned directional graph learning (RA-DirSAGE) against controls and baselines on
the Elliptic data set under a pre-registered, leakage-conscious protocol (RESEARCH_PROTOCOL.md, protocol v1.0.6). The
reproducible units are: data acquisition and validation, development graph construction, the HPO campaign, the main
multi-seed development, the FAZ 8 controls and robustness graphs, a single locked test campaign, the Method D analysis
and the publication material.

## 2. Environment

| Item | Requirement |
|---|---|
| OS | developed on Windows 10 (PowerShell 5.1); Python code is platform-neutral, but the lock file targets win-py312-cu124 |
| Python | 3.12 (3.12.3 used), project virtual environment only; nothing global is modified |
| PyTorch | 2.6.0+cu124 from `download.pytorch.org/whl/cu124`; PyG 2.7.0 |
| Locked dependencies | `requirements/lock-win-py312-cu124.txt` (pip 25.3); `pip check` must pass |
| Hardware used | Intel Core i5-10300H (4 cores), 15.9 GB RAM, NVIDIA GTX 1650 4 GB (driver ≥ 551.61); ENVIRONMENT_REPORT.md |
| Determinism | CUDA results are reproducible within the tolerance documented in CUDA_DETERMINISM_ASSESSMENT.md; bit-identical GPU training across hardware is not guaranteed |

Installation (README "Setup and verification"):
```powershell
& C:\Python312\python.exe -m venv .venv
& .venv\Scripts\python.exe -m pip install pip==25.3
& .venv\Scripts\python.exe -m pip install "torch==2.6.0+cu124" --index-url https://download.pytorch.org/whl/cu124
& .venv\Scripts\python.exe -m pip install -r requirements\lock-win-py312-cu124.txt
& .venv\Scripts\python.exe -m pip install --no-deps -e .
& .venv\Scripts\python.exe -m pip check
& .venv\Scripts\elliptic-gnn.exe doctor --smoke --require-gpu
```

## 3. Data acquisition and licence

- Source: Kaggle `ellipticco/elliptic-data-set`, version 1 (DATASET_SPECIFICATION.md §1). Download it yourself after
  accepting the terms; this repository does not and must not redistribute it.
- Licence: CC BY-NC-ND 4.0 (official Kaggle API metadata, `data/manifests/license_record.json`,
  `docs/evidence/kaggle_api_dataset_view_2026-11-26.json`). Non-commercial use; no redistribution of the data or of
  derived node-level artifacts. Attribute Elliptic and cite Weber et al. (2019).
- Commands (DATASET_ACQUISITION.md):
```powershell
elliptic-gnn data status          # licence gate, raw files, manifest state
elliptic-gnn data download        # licence gate -> official download -> safe extraction
elliptic-gnn data validate        # integrity validation (integrity-only access, audited)
elliptic-gnn data manifest --verify
elliptic-gnn data feature-mapping
elliptic-gnn data split-validate
```
- Integrity: the reproduced files must match the SHA-256 values of the committed dataset manifest (aggregate hashes
  only; 203,769 nodes, 234,355 edges, 166 feature columns plus identifier).

## 4. Development graphs (steps 1–34 only)

```powershell
elliptic-gnn graph build            # snapshots, fold scalers, proxies, perturbations, SP permutations
elliptic-gnn graph validate
elliptic-gnn graph manifest
elliptic-gnn graph leakage-check    # sentinels S1-S12
```
`--include-test` is refused; test graphs are built only inside an authorised final campaign (§7).

## 5. Frozen experiment definitions

| Definition | File |
|---|---|
| research protocol, hypotheses, PF1–PF8 | `configs/protocols/research_protocol_v1.0.0.yaml`, RESEARCH_PROTOCOL.md, STATISTICAL_ANALYSIS_PLAN.md |
| policies (training limits, selection, robustness) | `configs/protocols/protocol_policies_v1.0.0.yaml` |
| HPO candidates (44) | `configs/experiments/hpo_candidates_final.yaml`, HPO_PROTOCOL.md, HPO_CANDIDATE_MATRIX.md |
| experiment matrix | EXPERIMENT_MATRIX.md |
| freeze records | `artifacts/manifests/protocol_freeze/protocol_freeze_v1.0.*.json` (authoritative v1.0.6 `a0d2bd8c…`), compatibility chain v1.0.1 → v1.0.6 |
| analysis plan | `artifacts/manifests/analysis/faz10_analysis_plan.json` (`12f91323…`) |

Verify before any execution: `elliptic-gnn research freeze-verify`, `research compatibility-chain`,
`research freeze-validate`, `research readiness-validate`.

## 6. Training campaigns (fresh workspace, with your own authorisations)

Every real-data execution requires an explicit, recorded authorisation; a frozen protocol is not an authorisation.

| Stage | Commands (guide) | Budget |
|---|---|---|
| Pilot (optional for reproduction) | `research pilot-authorize · pilot-execute · pilot-audit · pilot-close` (PILOT_EXPERIMENT_PLAN.md) | 10 fits |
| HPO | `research campaign-plan-validate · campaign-authorize · campaign-dry-run · campaign-execute · campaign-audit · hpo-select · campaign-close` (CAMPAIGN_EXECUTION_GUIDE.md) | 132 fits (44 × F1–F3) |
| Main development | `research main-plan-validate · main-authorize · main-dry-run · main-execute · main-aggregate · main-audit · main-close` (MAIN_CAMPAIGN_EXECUTION_GUIDE.md) | 98 fits + 7 reused seed-42 HPO runs |
| Controls, E2 graphs, robustness graphs | `research phase8-plan-validate · phase8-authorize · phase8-dry-run · phase8-execute · phase8-aggregate · phase8-audit · phase8-close`; `research e2-verify` | 25 fits |

Failed jobs are never retried silently; interruptions resume with never-attempted jobs only.

## 7. Final test campaign (only in a new, independent study)

`research final-plan-validate · final-sign · final-authorize · final-dry-run · final-execute · final-status ·
final-aggregate · final-audit · final-close · final-lock-close` (FINAL_TEST_EXECUTION_GUIDE.md). A fresh workspace
has its own lock and campaign counter. In **this** repository the lock is closed after its single campaign; do not
reset, delete or edit the lock, the ledger or the authorisation files. Reproducing the test evaluation means running a
separate campaign on an independent copy, with a new signing key held outside the repository, and reporting it as a
new evaluation.

## 8. Analysis and publication material

| Step | Command | Note |
|---|---|---|
| analysis plan | `research analysis-plan-validate` | hash-bound plan |
| authorise / dry run / run | `research analysis-authorize · analysis-dry-run · analysis-run` | no execution rights; reads stored artifacts only |
| verify | `research analysis-verify [--recompute]` | hashes, tables vs results, figures vs tables; `--recompute` repeats the full analysis deterministically (≈ 4.4 h here) |
| close | `research analysis-close` | |
| publication tables | `python paper/tools/build_tables.py` | from the analysis outputs only |
| publication figures | `python paper/tools/render_figures.py`; `python paper/tools/check_palette.py` | exact-equality and layout checks |
| manuscript checks | `python paper/tools/verify_manuscript.py` | LaTeX integrity, claim registry, wording |
| compile | `pdflatex main; bibtex main; pdflatex main; pdflatex main` (and `supplementary`) in `paper/` | requires a TeX distribution with IEEEtran, booktabs, longtable, float, hyperref |

Expected output structure: `artifacts/analysis/FAZ10/{results.json, consistency_audit.json, tables/T01–T17.{json,tex},
figures/F01–F16.{svg,png,json}}`, `artifacts/manifests/analysis/faz10_analysis_output_manifest.json`,
`paper/{tables,figures}/…` with their manifests.

## 9. Historical runtimes (recorded, this hardware)

| Stage | Recorded duration |
|---|---|
| Final test campaign execution | 5 h 14 min (FINAL_CAMPAIGN_CHRONOLOGY_AUDIT.md) |
| Method D analysis run | 14:13–18:30 UTC (≈ 4 h 17 min) |
| `analysis-verify --recompute` | 262 min |
| Full regression (783 tests) | ≈ 2 h 20 min |
| Development stages | see PHASE_7A_R2_REPORT, PHASE_7B_R1_REPORT, PHASE_8_REPORT; planning projection ≈ 9.2 h central for all training (COMPUTATIONAL_FEASIBILITY.md, a projection, not a measurement) |

Disclosure (ERRATA E-06): in Phase 2 an exploratory signature check parsed the raw files, test rows included, before
the audited integrity-only path existed; no test statistic was computed or printed, and all later access was audited.

## 10. Known limitations and errata

THREATS_TO_VALIDITY.md; the manuscript's Section VIII; ERRATA.md (E-01–E-26) and FINAL_ERRATA_RESOLUTION.md. Key
limitations for reproduction: entity overlap is not auditable; TX is not proven free of leakage; one rewiring
realisation; five model seeds; 15 test steps; nominal (unvalidated) bootstrap intervals; hardware-specific timings.

## 11. Verification commands (existing repository)

```powershell
& .venv\Scripts\python.exe -m pytest                     # 783 tests
& .venv\Scripts\ruff.exe check src tests scripts paper\tools
& .venv\Scripts\ruff.exe format --check src tests scripts
& .venv\Scripts\mypy.exe
& .venv\Scripts\python.exe scripts\validate_docs.py
& .venv\Scripts\elliptic-gnn.exe research freeze-verify
& .venv\Scripts\elliptic-gnn.exe research compatibility-chain
& .venv\Scripts\elliptic-gnn.exe research analysis-verify
& .venv\Scripts\elliptic-gnn.exe research final-status --authorization FAZ9-FINAL-A1
& .venv\Scripts\elliptic-gnn.exe research historical-inventory --compare <recorded inventory>
```
