# Phase Plan

Status: **DRAFT** (revised in Phase 0-R1 and Phase 1). Each phase starts only with explicit user approval. No phase starts the next automatically.

| Phase | Name | Main outputs | Test set | Gate |
|---|---|---|---|---|
| 0 / 0-R1 | Research design and environment audit; revision | `docs/*`, draft YAMLs, `scripts/validate_docs.py`, local git repository | locked | user approval of scope and open decisions |
| 1 / 1-R1 | Research infrastructure (**done**, PHASE_1_REPORT); leakage-conscious protocol revision (PHASE_1_R1_REPORT) | venv (Python 3.12.3, torch 2.6.0+cu124, PyG 2.7.0) and lock file; package skeleton; typed config and hashing; CLI skeleton; SQLite ledger; logging; artifact manager; HMAC test-access guard; pytest, ruff, mypy; L09 assessment | locked | quality gates pass; GPU smoke test |
| 2 | Dataset acquisition and validation (**done**, PHASE_2_REPORT) | licence record (`CONFIRMED_OFFICIAL_API`); official download; SHA-256 dataset manifest; schema and integrity validation (33/33); TX/LOCAL/FULL mapping verified; partition manifest (ID lists git-ignored); development-only EDA; integrity-only audited access | locked (integrity-only access, audited) | licence verified before download |
| 3 | Graph construction and leakage prevention (**done**, PHASE_3_REPORT) | development snapshots 1–34 (directed + undirected views); fold-local scalers; reliability proxies and proxy scalers; P1/P2 generators with manifests (F3 validation); SP permutations; leakage sentinels S1–S12; graph artifact store | locked | all tests and sentinels pass |
| 4 | Baselines (**done**, PHASE_4_REPORT) | RF, XGBoost, MLP, GraphSAGE, Dir-SAGE; unified train/eval interface; shared neural engine; metrics, thresholds, bootstrap/RDA/Holm code; checkpoints; model sentinels M1–M13; synthetic checks only | locked | synthetic checks and all tests pass |
| 5 | Directional and reliability-aware models (**done**, PHASE_5_REPORT) | Dir-SAGE-G, RA-DirSAGE, RI-DirSAGE-G, SP-DirSAGE and the masked-uniform mode on one shared directional layer; masked softmax; gate diagnostics; architecture sentinels A1–A12; parameter accounting; adapter contract; O-STAT-2/3/4/5 implemented; synthetic checks only | locked | correctness tests pass |
| 6A | Pre-pilot readiness (**done**, PHASE_6A_REPORT) | real development adapter validated (no model execution); proxy float64 policy (T40 resolved); execution plan for 265 runs; pilot plan; pilot-authorisation mechanism; statistical calibration; readiness sentinels R1–R14 | locked | user decision on the statistical method |
| 6B | Real-data pilots (**done**, PHASE_6B_REPORT) | 10/10 pilot fits, 2/2 perturbation evaluations, resource profiling, determinism, runtime projection | locked | FAZ 6C authorisation |
| 6C | Protocol freeze (**done**, PHASE_6C_REPORT) | remediation (coverage, test isolation, provenance, XGBoost diagnostics); final HPO lists; selection policy; CUDA determinism assessment; Method D frozen; protocol v1.0.0 FROZEN (manifest r2 `c9d8c754…`); FAZ 7 authorisation infrastructure | locked | FAZ 7A authorisation |
| 7A | HPO campaign (**blocked before execution**, PHASE_7A_REPORT) | initial verification passed; no campaign executor in the frozen source; amendment request v1.0.1 | locked | user approval of the amendment |
| 7A-R1 | Amendment v1.0.1 and HPO campaign (PHASE_7A_R1_REPORT) | campaign execution infrastructure; synthetic end-to-end validation; freeze record v1.0.1; 132 HPO jobs | locked | FAZ 7B authorisation |
| 6 | Pilot and protocol freeze | 10 pilot fits; perturbation dry run; timing and memory; determinism; frozen search spaces, early stopping and thresholds; runtime estimate; protocol v1.0 hash | locked | user approves the frozen protocol |
| 7 | Development: HPO + main | HPO-B, HPO-G; E1-L, E1-F; configuration selection | locked | development report |
| 8 | Development: ablation and robustness | E2-TOPO, E4-REL, E5-ROB on validation; approved optional groups | locked | development analysis report |
| 9 | Final freeze and locked test | frozen manifest; authorisation file; perturbed test graphs generated after authorisation; **single** campaign (125 clean + 540 perturbed evaluations); archived predictions | **opened once** | **separate explicit user approval** |
| 10 | Analysis | SAP execution (PF1–PF7, E6-TEMP, S-COST, S-GATE), negative results | read-only | no new experiments without approval |
| 11 | Paper and reproducibility package | IEEE paper (abstract last); rebuild-from-source instructions (no data redistribution) | read-only | user review |
