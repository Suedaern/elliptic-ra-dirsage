# Phase Plan

Status: **DRAFT**. Each phase starts only with explicit user approval. No phase starts the next automatically.

| Phase | Name | Main outputs | Test set | Gate |
|---|---|---|---|---|
| 0 | Research design and environment audit | `docs/*`, draft YAMLs, local git repository | locked | user approval of scope and decisions |
| 1 | Research infrastructure | venv + lock, package skeleton, config system, CLI skeleton, ledger, logging, artifact manager, test-lock token mechanism (stub), pytest + ruff | locked | quality gates pass |
| 2 | Dataset acquisition and validation | raw hashes, schema and integrity report, feature-semantics verification, EDA (development period only plus aggregate test counts), split manifests, dataset report | locked (structure-only checks) | resolution of D-03, D-05, D-07 |
| 3 | Graph construction and leakage prevention | per-snapshot directed graphs, masks, preprocessing, undirected builder, synthetic graph tests, leakage sentinels | locked | all leakage tests pass |
| 4 | Baseline models | LR, RF, XGB, MLP, GCN, SAGE; unified train/eval interface; smoke tests on tiny or synthetic data | locked | smoke tests pass |
| 5 | Proposed architecture | Dir-SAGE, gated model, uniform and parameter-matched controls, in/out-only variants, gate diagnostics, gradient and masking tests | locked | correctness tests pass |
| 6 | Pilot and protocol freeze | dry run, ~46 pilot fits, profiling, HPO cost, final HPO spaces, runtime estimate, frozen protocol v1.0 | locked | user approves the frozen protocol |
| 7 | Main development experiments | HPO, E1 on the development folds, configuration selection | locked | development results report |
| 8 | Ablations and sensitivity | E2–E5, approved E9 parts | locked | development-only analysis report |
| 9 | Final freeze and locked test | frozen manifest + hash, thresholds frozen, authorisation file, **single** test campaign, archived predictions | **opened once** | **separate explicit user approval** |
| 10 | Statistical and scientific analysis | SAP execution, E6, E7, E8, error analysis, negative results | read-only | no new experiments without approval |
| 11 | IEEE paper and reproducibility package | `paper/main.tex`, `references.bib`, figures, tables, reproduction instructions; abstract written last | read-only | user review |

Rules carried throughout: see the master instruction §18 (approval gates, no remote git operations, ERRATA for deviations, no post-hoc benchmark changes).
