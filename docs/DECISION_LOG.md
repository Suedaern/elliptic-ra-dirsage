# Decision Log

Status values: PROPOSED (awaiting user) · APPROVED · CONDITIONALLY APPROVED · REJECTED · SUPERSEDED.
Rows are never deleted. Superseded decisions point to their successor.

## Phase 0 decisions (2026-11-25; original text kept, status updated in Phase 0-R1)

| ID | Date | Decision | Options | Recommendation | Status |
|---|---|---|---|---|---|
| D-01 | 2026-11-25 | Novelty framing | (a) keep "novel DA-Gated architecture"; (b) **controlled empirical study + incremental adaptation (Dir-SAGE + ACM-style node-wise gate)** | (b), because Dir-SAGE (L17) and ACM (L21) exist | **SUPERSEDED → D-01R** |
| D-02 | 2026-11-25 | Model naming | keep "DA-Gated GraphSAGE" / rename to "Dir-SAGE-G" (or similar) and cite L17 and L21 | rename | **SUPERSEDED → D-02R** |
| D-03 | 2026-11-25 | Explicit time-step feature | (a) as in the master instruction; (b) **primary sets exclude time**, time-included as E9b | (b) | **APPROVED (option b)**; applied in Phase 0-R1 |
| D-04 | 2026-11-25 | Final-model training range | (A) **train 1–28, early stopping and thresholds on 29–34 (= F3 models)**; (B) retrain 1–34 | A | **APPROVED (A)**; selection procedure detailed in EXPERIMENT_MATRIX §2 |
| D-05 | 2026-11-25 | Fold boundaries | keep; revisit only if fewer than ~50 illicit nodes in a validation fold (before training) | keep | CONDITIONALLY APPROVED; re-evaluated in Phase 0-R1: unchanged |
| D-06 | 2026-11-25 | Scaler fitting population | **all nodes in training-range snapshots** / labelled only | all nodes | CONDITIONALLY APPROVED; extended in Phase 0-R1 to the proxy scaler (clean training graphs) |
| D-07 | 2026-11-25 | Aggregate test-label counts in the Phase 2 report | allow / forbid | allow | CONDITIONALLY APPROVED; unchanged |
| D-08 | 2026-11-25 | Low-FPR operating target | 1% / 0.5% / other | 1% | CONDITIONALLY APPROVED; unchanged (thresholds also frozen for perturbed conditions) |
| D-09 | 2026-11-25 | Bias inside W_in / W_out | none / per channel | none | CONDITIONALLY APPROVED; applies to Dir-SAGE, Dir-SAGE-G, RA-DirSAGE, RI-DirSAGE-G |
| D-10 | 2026-11-25 | HPO budget | 20 trials / 40 | 20 | **REJECTED by user → D-10R** |
| D-11 | 2026-11-25 | Control hyperparameters | inherit from parent / tune | inherit | CONDITIONALLY APPROVED; **revised → D-11R** |
| D-12 | 2026-11-25 | Optional E9 sub-experiments | E9a / E9b / E9c | E9b if D-03 = (b) | **SUPERSEDED → D-12R** |
| D-13 | 2026-11-25 | Dataset access | manual Kaggle download / API token | manual | **APPROVED (manual, Phase 2)**; gated on the licence record (DATASET_SPECIFICATION §2.1) |
| D-14 | 2026-11-25 | Documentation language | English docs, Turkish reports | English | **APPROVED**: technical docs, code and comments, and the paper in English; phase reports in Turkish |

## Phase 0-R1 decisions (2026-11-25)

| ID | Decision | Rationale | Status |
|---|---|---|---|
| D-01R | Research direction: **reliability-aware directional message passing under temporal distribution shift and structural perturbations**. Architectural novelty is unverified. Contribution framing per NOVELTY_ASSESSMENT §3 (incremental architecture + controlled empirical study). | User decision; L10 motivation treated as preprint evidence, not fact | **APPROVED (direction)**; Phase 1: focus title and incremental framing **APPROVED (user)**; the wording of the temporal claim is subject to D-37 |
| D-02R | Names: GraphSAGE (undirected reference), Dir-SAGE (directional reference), Dir-SAGE-G (gated), RA-DirSAGE (reliability-aware candidate, working name), RI-DirSAGE-G (control C7, working name) | User decision; name search found no "RA-DirSAGE" (RELATED_METHODS_COMPARISON §3) | **APPROVED** (RI-DirSAGE-G name PROPOSED) |
| D-10R | HPO budgets per family, on LOCAL, selection seed 42, F1–F3: RF 6, XGB 8, MLP 6, each GNN 6 (a **shared** configuration list); 132 HPO fits | User rejected 20 trials; small, equal opportunities across GNNs | PROPOSED |
| D-11R | RI-DirSAGE-G inherits RA-DirSAGE's configuration; optional controls (uniform, PM) inherit Dir-SAGE-G's | Changes only the factor of interest | PROPOSED |
| D-12R | Optional scope: O-LR, O-GCN, O-UNI, O-PM, O-DISP, O-LOSS, O-DEPTH, O-UNK, O-TIME, O-FROB, O-HPO+, O-SEED+ (EXPERIMENT_MATRIX §4) | Budget reduction; mandatory scope from the user's list | PROPOSED |
| D-15 | Core reliability proxies = {log in-degree, log out-degree, mean in-cosine, mean out-cosine} (4 dims, static, input-space, label-free); dispersion optional; masks used only as masks | Minimal and cheap; avoids covariance computation | **APPROVED (user, Phase 1)** |
| D-16 | Primary robustness perturbation = **P2** (degree-preserving directed rewiring); primary robustness metric = **RDA**; levels {0, 0.10, 0.25, 0.50}; 3 realisations; P1 secondary | P2 keeps degrees fixed, so it isolates neighbour identity; relates to L10 shuffling | PROPOSED |
| D-17 | HPO on LOCAL only; FULL runs inherit the LOCAL-selected configurations | Halves HPO; LOCAL is the primary feature set for topology and robustness | PROPOSED (threat T09) |
| D-18 | Shared GNN configuration list across the 4 tuned GNN variants | Equal tuning opportunity | PROPOSED |
| D-19 | LR and GCN moved to optional | RF and XGB are the strong baselines; GraphSAGE covers the undirected GNN; literature comparability is limited anyway | PROPOSED |
| D-20 | Uniform-fusion and parameter-matched controls moved to optional; **C7 (RI-DirSAGE-G) mandatory** | Gate overhead about 5%; Dir-SAGE is the fixed-fusion reference; C7 is needed to separate information from gating | PROPOSED |
| D-21 | Licence policy: CC BY-NC-ND 4.0 (Kaggle API metadata). No redistribution of raw or processed data, perturbed graphs, predictions or checkpoints; split ID lists git-ignored by default; code licence decided separately by the user | DATASET_SPECIFICATION §2.2 | PROPOSED (user must confirm the licence evidence and choose a code licence) |
| D-22 | Claim scope: chronological snapshot generalisation, retrospective classification; no entity-disjoint or real-time claims | L09; no identifiers in the release | PROPOSED |
| D-23 | Phase 1 environment: Python 3.12.3 venv; torch 2.6.0+cu124; torch_geometric 2.7.x without compiled extensions; CPU fallback documented (ENVIRONMENT_REPORT §5) | Matches driver 552.44 (CUDA ≤ 12.4) without changing the global system | PROPOSED |
| D-24 | Add a version-controlled documentation validator `scripts/validate_docs.py` (stdlib + PyYAML; no training code) | Repeatable consistency checks | APPLIED in Phase 0-R1 (reversible) |
| D-25 | RQ remapping: old RQ2 (topological contribution) + part of old RQ1 → new **RQ1**; old RQ3 (direction) + old RQ4 (gating) → new **RQ2**; new **RQ3** (reliability) and **RQ4** (structural robustness); old RQ5 → new **RQ5**; old RQ6 (imbalance) → optional O-LOSS; old RQ7 (efficiency) → supporting analysis S-COST (mandatory); old C4 (gates) → supporting S-GATE | User's revised RQ set | **APPROVED (user)**; mapping PROPOSED |
| D-26 | E2-TOPO: train and evaluate GraphSAGE and Dir-SAGE on maximally P2-rewired graphs (LOCAL, 5 seeds) as the topology-utility control for RQ1 (PF2) | Separates topology utility from capacity; links to L10 | PROPOSED |
| D-27 | Pre-registered primary family PF1–PF7 (STATISTICAL_ANALYSIS_PLAN §7) | One or two contrasts per confirmatory RQ | PROPOSED |

## Phase 1 decisions (2026-11-26)

User directions from the Phase 1 instruction are marked "user direction"; choices made while implementing them are PROPOSED or APPLIED (reversible).

| ID | Decision | Rationale | Status |
|---|---|---|---|
| D-28 | Primary evaluation = **single-model**: per-seed metrics, pre-registered aggregation = mean over the 5 final seeds; paired time-step bootstrap with the same draw for all models and seeds; per-seed paired differences and seed SD reported; seed ensemble secondary with separately reported inference cost; thresholds per seed (primary) | User direction (Phase 1 §3.1); STATISTICAL_ANALYSIS_PLAN §4–5 | **APPLIED** (user direction; details PROPOSED) |
| D-29 | Capacity-matched control **PM-Dir-SAGE-G** mandatory: RA-DirSAGE architecture with node-permuted proxies (parameter difference 0), LOCAL, F3, 5 final seeds, inherited RA configuration, clean graphs only; secondary contrast ra vs pm. Width matching rejected (cannot hit the 24-parameter gap, changes every layer); constant inputs rejected (equivalent to Dir-SAGE-G) | User direction (§3.2); MODEL_DESIGN §5.1 | **PROPOSED** (method choice awaits user confirmation) |
| D-30 | Mandatory robustness metrics: clean AP, AP per level, mean perturbed AP, worst-condition AP, absolute degradation, RDA (trapezoidal weights 0.10/0.25/0.40/0.25 over ρ = 0/0.10/0.25/0.50), performance–corruption curve; a robustness claim needs a lower RDA **and** a mean perturbed AP that is not lower | User direction (§3.3); STATISTICAL_ANALYSIS_PLAN §6.1 | **APPLIED** (user direction; interpretation rule PROPOSED) |
| D-31 | Budget 220 → **225** training runs (+5 for PM); 90 final checkpoints; 459 development and 540 Phase 9 inference evaluations; final compute approval after the Phase 6 pilot | User direction (§3.4) | **APPLIED** (subject to Phase 6 approval) |
| D-32 | Ledger: local **SQLite** with transactions and SQL triggers (no deletes, completed attempts immutable except invalidation), run identity separate from attempt identity; the committed record is a deterministic JSONL export; JSONL-only and MLflow rejected (weaker atomicity / server dependency) | Phase 1 §10; EXPERIMENT_LEDGER | APPLIED (reversible) |
| D-33 | Test lock: HMAC-SHA256-signed authorisation (phase, manifest SHA-256, frozen configuration hashes, explicit statement, expiry), key outside the repository, single campaign registry, JSONL audit log. Authorisation file moved to the git-ignored `artifacts/test_access/` (migration from `artifacts/manifests/test_authorization.json`). An application-level discipline control, not a security boundary | Phase 1 §12; TEST_ACCESS_POLICY | APPLIED (reversible) |
| D-34 | Code licence **MIT** for the repository's own source code only; it does not apply to the dataset, derived data, publications or external resources (LICENSE scope note) | User permission (§7) | **APPLIED (user permitted)** |
| D-35 | Dependencies: exact pins in `pyproject.toml` (runtime vs dev extras); full pip-freeze lock `requirements/lock-win-py312-cu124.txt`; torch only from the PyTorch cu124 index; no compiled PyG extensions (not required by the smoke checks); no hash pinning (documented limitation) | Phase 1 §4; DEPENDENCY_MANAGEMENT | APPLIED (reversible) |
| D-36 | Configuration: strict pydantic schemas for the project config and for **every key** of the protocol and matrix drafts (unknown keys rejected at every level; duplicate YAML keys rejected); protocol/matrix bumped to 0.3.0-draft with the D-28…D-33 revisions; canonical-JSON SHA-256 hashing | Phase 1 §9; CONFIGURATION_SCHEMA | APPLIED (reversible) |
| D-37 | **L09 response (open; Phase 2 blocked until decided).** Minimum: R1 claim scope ("chronological benchmark split of the released features"), R2 RQ5 as descriptive, R3 threats T21/T28–T31, R4 fold re-standardisation. Feature-set options: A (minimum only, 225 runs), **B (recommended: add the TX leakage-sensitivity set, features 2–22, 7 models × 5 seeds, secondary; 260 runs)**, C (TX as primary; new pre-registration), D (rebuild the dataset; out of scope) | LEAKAGE_PAPER_ASSESSMENT §9 | **PROPOSED (user decision required)** |
