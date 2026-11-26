# Phase Plan

Status: **DRAFT** (revised in Phase 0-R1 and Phase 1). Each phase starts only with explicit user approval. No phase starts the next automatically.

| Phase | Name | Main outputs | Test set | Gate |
|---|---|---|---|---|
| 0 / 0-R1 | Research design and environment audit; revision | `docs/*`, draft YAMLs, `scripts/validate_docs.py`, local git repository | locked | user approval of scope and open decisions |
| 1 / 1-R1 | Research infrastructure (**done**, PHASE_1_REPORT); leakage-conscious protocol revision (PHASE_1_R1_REPORT) | venv (Python 3.12.3, torch 2.6.0+cu124, PyG 2.7.0) and lock file; package skeleton; typed config and hashing; CLI skeleton; SQLite ledger; logging; artifact manager; HMAC test-access guard; pytest, ruff, mypy; L09 assessment | locked | quality gates pass; GPU smoke test |
| 2 | Dataset acquisition and validation | **blocked until the user approves Phase 2 and the licence screenshot is recorded** (D-37 decided in Phase 1-R1); TX index mapping verification (DATASET_SPECIFICATION §5); licence record (screenshot + JSON); manual Kaggle download; SHA-256 manifest; schema check (feature count, time column, entity identifiers present or absent); integrity checks; EDA (development period plus aggregate test counts); split manifests; dataset report | locked (structure only) | licence record exists before download |
| 3 | Graph construction and leakage prevention | per-snapshot directed graphs; undirected builder; masks; preprocessing; **reliability-proxy computation**; **perturbation generator (P1/P2) with manifests**; synthetic graph tests; leakage sentinels | locked | all tests pass |
| 4 | Baselines | RF, XGBoost, MLP, GraphSAGE; unified train/eval interface; metric, undefined-metric and bootstrap/RDA code with unit tests | locked | smoke tests pass |
| 5 | Directional and reliability-aware models | Dir-SAGE, Dir-SAGE-G, RA-DirSAGE, RI-DirSAGE-G, SP-DirSAGE (+ optional controls); gate diagnostics; masking and gradient tests; parameter counts | locked | correctness tests pass |
| 6 | Pilot and protocol freeze | 10 pilot fits; perturbation dry run; timing and memory; determinism; frozen search spaces, early stopping and thresholds; runtime estimate; protocol v1.0 hash | locked | user approves the frozen protocol |
| 7 | Development: HPO + main | HPO-B, HPO-G; E1-L, E1-F; configuration selection | locked | development report |
| 8 | Development: ablation and robustness | E2-TOPO, E4-REL, E5-ROB on validation; approved optional groups | locked | development analysis report |
| 9 | Final freeze and locked test | frozen manifest; authorisation file; perturbed test graphs generated after authorisation; **single** campaign (125 clean + 540 perturbed evaluations); archived predictions | **opened once** | **separate explicit user approval** |
| 10 | Analysis | SAP execution (PF1–PF7, E6-TEMP, S-COST, S-GATE), negative results | read-only | no new experiments without approval |
| 11 | Paper and reproducibility package | IEEE paper (abstract last); rebuild-from-source instructions (no data redistribution) | read-only | user review |
