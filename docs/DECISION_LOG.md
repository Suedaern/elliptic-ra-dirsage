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
| D-28 | Primary evaluation = **single-model**: per-seed metrics, pre-registered aggregation = mean over the 5 final seeds; paired time-step bootstrap with the same draw for all models and seeds; per-seed paired differences and seed SD reported; seed ensemble secondary with separately reported inference cost; thresholds per seed (primary) | User direction (Phase 1 §3.1); STATISTICAL_ANALYSIS_PLAN §4–5 | **APPROVED (user, Phase 1-R1)**; snapshot bootstrap does not remove entity-overlap dependence (SAP §4) |
| D-29 | Capacity-matched control **PM-Dir-SAGE-G** mandatory: RA-DirSAGE architecture with node-permuted proxies (parameter difference 0), LOCAL, F3, 5 final seeds, inherited RA configuration, clean graphs only; secondary contrast ra vs pm. Width matching rejected (cannot hit the 24-parameter gap, changes every layer); constant inputs rejected (equivalent to Dir-SAGE-G) | User direction (§3.2); MODEL_DESIGN §5.1 | **CONDITIONALLY APPROVED (user, Phase 1-R1)**, revised: renamed **SP-DirSAGE** (`sp_dirsage`), TX, also evaluated under perturbation (recompute proxies, then permute); see D-29 detail below |
| D-30 | Mandatory robustness metrics: clean AP, AP per level, mean perturbed AP, worst-condition AP, absolute degradation, RDA (trapezoidal weights 0.10/0.25/0.40/0.25 over ρ = 0/0.10/0.25/0.50), performance–corruption curve; a robustness claim needs a lower RDA **and** a mean perturbed AP that is not lower | User direction (§3.3); STATISTICAL_ANALYSIS_PLAN §6.1 | **APPROVED (user, Phase 1-R1 and Phase 2)**, including the unweighted mean perturbed AP and the 0.02 realised-ratio tolerance; comparability clause added in Phase 2 (SAP §6.1) |
| D-31 | Budget 220 → **225** training runs (+5 for PM); 90 final checkpoints; 459 development and 540 Phase 9 inference evaluations; final compute approval after the Phase 6 pilot | User direction (§3.4) | **SUPERSEDED → D-31R** |
| D-32 | Ledger: local **SQLite** with transactions and SQL triggers (no deletes, completed attempts immutable except invalidation), run identity separate from attempt identity; the committed record is a deterministic JSONL export; JSONL-only and MLflow rejected (weaker atomicity / server dependency) | Phase 1 §10; EXPERIMENT_LEDGER | APPLIED (reversible) |
| D-33 | Test lock: HMAC-SHA256-signed authorisation (phase, manifest SHA-256, frozen configuration hashes, explicit statement, expiry), key outside the repository, single campaign registry, JSONL audit log. Authorisation file moved to the git-ignored `artifacts/test_access/` (migration from `artifacts/manifests/test_authorization.json`). An application-level discipline control, not a security boundary | Phase 1 §12; TEST_ACCESS_POLICY | APPLIED (reversible) |
| D-34 | Code licence **MIT** for the repository's own source code only; it does not apply to the dataset, derived data, publications or external resources (LICENSE scope note) | User permission (§7) | **APPLIED (user permitted)** |
| D-35 | Dependencies: exact pins in `pyproject.toml` (runtime vs dev extras); full pip-freeze lock `requirements/lock-win-py312-cu124.txt`; torch only from the PyTorch cu124 index; no compiled PyG extensions (not required by the smoke checks); no hash pinning (documented limitation) | Phase 1 §4; DEPENDENCY_MANAGEMENT | APPLIED (reversible) |
| D-36 | Configuration: strict pydantic schemas for the project config and for **every key** of the protocol and matrix drafts (unknown keys rejected at every level; duplicate YAML keys rejected); protocol/matrix bumped to 0.3.0-draft with the D-28…D-33 revisions; canonical-JSON SHA-256 hashing | Phase 1 §9; CONFIGURATION_SCHEMA | APPLIED (reversible) |
| D-37 | **L09 response (open; Phase 2 blocked until decided).** Minimum: R1 claim scope ("chronological benchmark split of the released features"), R2 RQ5 as descriptive, R3 threats T21/T28–T31, R4 fold re-standardisation. Feature-set options: A (minimum only, 225 runs), **B (recommended: add the TX leakage-sensitivity set, features 2–22, 7 models × 5 seeds, secondary; 260 runs)**, C (TX as primary; new pre-registration), D (rebuild the dataset; out of scope) | LEAKAGE_PAPER_ASSESSMENT §9 | **APPROVED WITH MODIFICATION (user, Phase 1-R1): TX becomes the PRIMARY feature set**; R1–R4 approved; LOCAL/FULL secondary; see Phase 1-R1 rows |

## Phase 1-R1 decisions (2026-11-26)

| ID | Decision | Rationale | Status |
|---|---|---|---|
| D-31R | Budget **260 training runs**: pilot 10, tabular HPO 60, GNN HPO 72 (all TX), primary TX 28, secondary LOCAL/FULL 70, ablations 15, shuffled-proxy control 5; 125 final checkpoints; 549 development and 665 Phase 9 inference evaluations; checkpoint reuse kept | User target 250–300; EXPERIMENT_MATRIX §5 | **APPROVED (user, Phase 2)** as the initial budget; O-SEC-HPO optional and **not authorised** |
| D-38 | Research questions RQ1–RQ6 as given by the user (TX wording; RQ5 chronological benchmark, descriptive; RQ6 feature-set sensitivity, descriptive; TX–LOCAL gap not a leakage-inflation estimate) | User direction | **APPLIED (user direction)** |
| D-39 | Primary family **PF1–PF8 on TX** with Holm over 8: PF1–PF7 moved to TX (PF1 from FULL to TX); **PF8 = ra_dirsage vs sp_dirsage** added because RQ3 names the shuffled-proxy control | Align the confirmatory family with the TX-primary protocol | **APPROVED (user, Phase 2)**: PF8 added; Holm family PF1–PF8 |
| D-40 | TX index mapping (Features 2–22 ↔ zero-based CSV columns 2–22 ↔ indices 1–21 after dropping txId ↔ 0–20 after dropping txId and time) is **provisional**; Phase 2 verifies it against the CSV before any training; corrections go to ERRATA | User direction (§4); DATASET_SPECIFICATION §5 | **VERIFIED in Phase 2** (structural; L09 signatures hold): see D-47 |
| D-41 | Working title "Reliability-Aware Directional Graph Learning for Illicit Bitcoin Transaction Classification: A Leakage-Conscious Evaluation of Structural Robustness"; four contributions; prohibited claims (leakage-free, entity-disjoint, strict temporal, real-time AML, first-ever, SOTA without comparable evidence, causal gate interpretation, complete leakage elimination) | User direction (§3) | **APPROVED (user)** |
| D-42 | Secondary feature sets use each model's TX-selected configuration (**controlled configuration transfer**; no feature-set-specific optimality claim); optional equal-budget secondary tuning O-SEC-HPO (3 configs × 7 models × 2 sets = 42 fits) | User direction (§10) | APPLIED (policy); O-SEC-HPO **not authorised** (user, Phase 2) |
| D-43 | Reliability proxies computed from the **active feature set on the active graph** (TX in all primary experiments; never LOCAL/FULL proxies in TX experiments) | User direction (§4) | **APPLIED (user direction)** |

**D-29 detail (SP-DirSAGE permutation policy).** Within-snapshot permutation; joint permutation of all four proxy
dimensions; no cross-snapshot permutation; no label-conditioned permutation; π_{s,t} from `derive_seed(model_seed, "sp", t)`;
the same rule in training and evaluation; the same π_{s,t} on clean and perturbed graphs after recomputing the proxies
on the perturbed graph; separate hashed permutation manifest; identical architecture and optimizer policy; no
test-driven selection. It tests proxy–node alignment under equal capacity, not only parameter matching. Pure causal
isolation is not claimed (MODEL_DESIGN §5.1).

**D-30 detail (RDA).** RDA = normalised trapezoidal integral of absolute AP degradation over [0, 0.50], with levels
0 / 0.10 / 0.25 / 0.50 and normalised weights 0.10 / 0.25 / 0.40 / 0.25. ΔAP(0) = 0, so
RDA = 0.25·ΔAP(0.10) + 0.40·ΔAP(0.25) + 0.25·ΔAP(0.50). It can be negative. It is reported with clean AP, per-level AP,
mean perturbed AP (unweighted over the three non-zero levels, per perturbation type), worst-condition AP, absolute
degradation and the performance–corruption curve. Realised-ratio policy: ACHIEVED / PARTIAL / FAILED_REWIRING; no
silent inclusion of failed conditions; a realised-ratio RDA as sensitivity (SAP §6.1). A lower RDA alone is never
evidence of superiority.

## Phase 2 decisions (2026-11-26)

| ID | Decision | Rationale | Status |
|---|---|---|---|
| D-44 | Licence gate revised: accepted evidence = official page screenshot (`CONFIRMED_OFFICIAL_PAGE`), verifiable official Kaggle API metadata (`CONFIRMED_OFFICIAL_API`) or official page content with provenance. A CC link alone or a third-party source alone is insufficient. Re-verified via the official API (raw response hashed and stored; no credentials) → `CONFIRMED_OFFICIAL_API` | User direction (Phase 2 §2) | **APPLIED (user direction)** |
| D-45 | Integrity-only access path: dataset-wide hashing, schema, referential, duplicate, partition-membership and structural checks may read the test rows. Every run is audited as `integrity_only_access`, grants nothing and returns aggregates only. Development analyses use `development_view()` (steps 1–34) | User direction (Phase 2 §12) | **APPLIED** |
| D-46 | Data pipeline choices: anonymous download from the official endpoint (redirect restricted to Kaggle storage; signed URL not logged); safe extraction with an exact member list; IDs parsed as strings and then int64; no cleaning; committed outputs are metadata/aggregates only; split ID lists git-ignored; `pandas` typed via a mypy override instead of adding `pandas-stubs` (no new dependency) | Phase 2 §3–§14 | APPLIED (reversible) |
| D-47 | `tx_feature_mapping.status` set to `verified` (CSV column k = published Feature k; TX = columns 2–22). The structural checks pass and the L09-implied signatures hold on development rows; semantics are not independently verifiable | FEATURE_MAPPING | APPLIED (verification outcome) |
| D-48 | RDA comparability clause: nominal-grid and achieved-rate RDA values that use different corruption intervals or effective grids are **not compared directly**; compared models are always evaluated on the same perturbed graphs | User direction (Phase 2 §16) | **APPLIED (user direction)** |

## Phase 3 decisions (2026-11-26)

| ID | Decision | Rationale | Status |
|---|---|---|---|
| D-49 | Proxy normalisation: degree components over all clean training nodes; each similarity component over training nodes with that neighbourhood; unavailable similarities set to 0 after the transform; masks kept separately. **Differs** from the earlier text (all nodes for all four components, placeholders before scaling) | User's preferred policy (Phase 3 §12); avoids biasing similarity statistics with placeholder zeros | **APPROVED (user, Phase 4 instruction)** |
| D-50 | Development access boundary: `load_development_data` is the only entry point (manifest + hash verification, locked rows discarded at parse time, audited); the graph package never imports the raw reader | ERRATA E-06 discipline (Phase 3 §3) | **APPLIED (user direction)** |
| D-51 | Graph artifacts: `.npz` with `allow_pickle=False`, embedded cache keys, versioned root over upstream hashes, no overwrite, stale-cache refusal; topology and perturbations stored once and shared; perturbed-graph proxies recomputed at evaluation | Phase 3 §19; 4 GB VRAM / 16 GB RAM | APPLIED (reversible) |
| D-52 | Scope: TX features and proxies for F1–F3; LOCAL/FULL for F3 only (E7-FS); inference perturbations only for F3 validation snapshots 29–34 (2 types × 3 levels × 3 seeds); topology-ablation graphs not materialised before training is authorised | Avoid Cartesian expansion (Phase 3 §21) | APPLIED |
| D-53 | Undirected representation derived on load (both directions; reciprocal duplicates collapsed; sorted; no self-loops); effective undirected corruption reported per perturbed graph | Phase 3 §7, §17 | APPLIED |
| D-54 | E-07 provenance: the original dataset manifest is kept immutable; a separate verification record `data/manifests/dataset_manifest_verification_1941f45.json` was written at clean commit `1941f45` (PASSED) | Phase 3 §4 | **APPLIED (user direction)** |

## Phase 4 decisions (2026-11-26)

| ID | Decision | Rationale | Status |
|---|---|---|---|
| D-55 | Five baselines behind one contract (`fit(fold)`, `predict(fold, split)`, `complexity()`); shared neural skeleton of MODEL_DESIGN §2; GraphSAGE = PyG `SAGEConv` (mean, root weight) on the undirected view; Dir-SAGE = own `DirSAGEConv` (separate in/out means, sum fusion, no bias in W_in/W_out, empty neighbourhood → 0) | Phase 4 §3–§8; one interface for Phase 5 reuse | APPLIED |
| D-56 | XGBoost HPO value lists (max_depth {3,4,6,8}, learning_rate {0.03,0.05,0.1}, subsample {0.7,0.85,1.0}, colsample_bytree {0.6,0.8,1.0}); placeholders for max epochs 200, patience 20, XGBoost rounds 2000 / early stopping 50 | The approved protocol names the dimensions only | **PROPOSED**; to be frozen in Phase 6 |
| D-57 | Neural loss reduction: weighted BCE summed per snapshot group, divided by the fold's total labelled training nodes, gradients accumulated, one optimizer step per epoch (= full-batch node-level mean, independent of grouping); early stopping on pooled validation AP, ties keep the earlier epoch | Phase 4 §10–§12; avoids snapshot-size reweighting | APPLIED |
| D-58 | Checkpoint formats: torch `state_dict` with `weights_only=True` + strict load; XGBoost native UBJSON; RF pickle limited to locally written files with SHA-256 verified before loading (no new dependency) | Phase 4 §17; `skops` not installed | APPLIED; RF caveat T35 |
| D-59 | Synthetic runs use a separate ledger file and `SYNTH-` experiment IDs; never the research ledger; never counted in the 260 runs. Training authorisation guard: only `synthetic_test` is authorised in Phase 4 | Phase 4 §19–§20 | APPLIED |
| D-60 | No silent CPU fallback, including XGBoost's internal CUDA → CPU switch, which is detected from the booster configuration; in this environment XGBoost runs on CPU only (wheel CUDA 13.3 vs driver 12.4) | Phase 4 §11; T36 | APPLIED; a different XGBoost build would need dependency approval |
| D-61 | E2-TOPO topology-ablation graphs stay deferred until training is authorised | User direction (Phase 4 follow-up) | **APPLIED (user direction)** |
| D-62 | Statistical implementation choices left open for the Phase 6 freeze: p-value form (O-STAT-1), redraw rule for zero-licit draws (O-STAT-2), handling of a non-estimable PF test in the Holm family (O-STAT-3), PF7 bootstrap wrapper (O-STAT-4) | STATISTICAL_ANALYSIS_PLAN §12 | **PARTIALLY RESOLVED (Phase 5):** O-STAT-2/3/4/5 applied (D-65–D-67); O-STAT-1 candidate prepared (D-64), decision at the Phase 6 freeze |

## Phase 5 decisions (2026-11-26)

| ID | Decision | Rationale | Status |
|---|---|---|---|
| D-63 | XGBoost early stopping on the **exact scikit-learn AP** of the validation set: custom metric + `ExactAPEarlyStopping` callback (exact values; XGBoost's log rounds custom metrics to 6 significant digits); ties keep the earlier round; `best_iteration` stored as a booster attribute; default `eval_metric = "sklearn_ap"`, `aucpr` kept selectable | User direction (Phase 5 §3); aligns early stopping with the primary metric; verified on synthetic data (direction, positive class, exact agreement, best iteration, prediction range, checkpoint) | **APPLIED (user direction)**; changes the default XGBoost config hash (no real run exists) |
| D-64 | Candidate primary hypothesis test: centred paired temporal bootstrap, p = (1 + #{\|Δ*_b − Δ̂\| ≥ \|Δ̂\|}) / (B + 1); the SAP percentile p-value is still reported | User direction (Phase 5 §4, O-STAT-1); synthetic size/power study in STATISTICAL_ANALYSIS_PLAN §13; approximate, not exact, with 15 dependent test steps | **NOT RECOMMENDED as primary**: synthetic null rejection ≈ 0.09–0.10 at α = 0.05 (the SAP percentile form too); implemented and reported as a sensitivity value; see D-73 |
| D-65 | Bootstrap replicates lacking either class are invalid and redrawn; attempts bounded by 10 · B; valid/invalid counts, attempts and rejection rate recorded; fewer than B valid replicates → status INSUFFICIENT_VALID_REPLICATES with no CI or p-value; the conditional-bootstrap limitation is documented | User direction (Phase 5 §4, O-STAT-2) | **APPLIED (user direction)** |
| D-66 | Holm over the full PF1–PF8 family; a non-estimable hypothesis keeps the raw value NOT_ESTIMABLE and is represented by p = 1 only for multiplicity bookkeeping (never rejected; family size stays 8) | User direction (Phase 5 §4, O-STAT-3) | **APPLIED (user direction)** |
| D-67 | PF7 wrapper `paired_rda_bootstrap`: one step draw shared by both models, all seeds, levels and realisations; per-seed RDA from realisation-averaged AP; statistic −(RDA_ra − RDA_dirsage_g); NOT_ESTIMABLE_NOMINAL under FAILED_REWIRING; companion Δ clean AP and Δ mean perturbed AP with CIs | User direction (Phase 5 §4, O-STAT-4): implemented and validated before the Phase 6 freeze, without real results | **APPLIED** (synthetic validation) |
| D-68 | Directional-layer implementation: bias-free W_self/W_in/W_out and one bias after the fusion (gate sees bias-free channels); masks derived from the active edge index on every forward pass; masked softmax with exact zeros (refinement of MODEL_DESIGN's −1e9); the same static r_v in each layer's gate; the Phase 4 `DirSAGEConv` left unchanged | MODEL_DESIGN §3–§4; Phase 5 §6–§10 | APPLIED |
| D-69 | Masked-uniform fusion implemented as a mode of the shared layer (optional `dirsage_uniform`, group O-UNI); no experiment added; minimum-cost options in CONTROLLED_ABLATION_MODELS §4.1 | Phase 5 §7, §22 | **APPROVED (user, Phase 6A): option A** — 5 runs E-UNI, 265-run budget (D-75) |
| D-70 | Real-data adapter: interface, validation contract and synthetic tests in Phase 5; a development source is refused by the authorisation guard before any artifact access; execution on the real artifacts deferred to Phase 6 | Phase 5 §21 | APPLIED (contract); execution deferred |
| D-71 | Canonical model IDs stay `dirsage_g`, `ra_dirsage`, `ri_dirsage_g`, `sp_dirsage` (protocol YAML, experiment matrix); the hyphenated spellings of the Phase 5 instruction are accepted as aliases at the CLI and factory | Existing naming convention (Phase 5 §23); the spelling difference is reported, not silently resolved | APPLIED |
| D-72 | Phase 4 follow-ups: XGBoost stays CPU-only and its CUDA failure is an expected environment limitation (D-60 kept; no dependency, driver or system change); D-56 deferred to Phase 6 (no hyperparameter frozen without pilot results); RF keeps the locally generated trusted-pickle policy (hash verification is not presented as a security guarantee; external pickles never loaded; no new dependency) | User direction (Phase 5 §3) | **APPLIED (user direction)** |
| D-73 | Proposed replacement for the primary p-value (chosen without seeing real results): exact step-level paired randomization test of the pooled-AP contrast over all 2¹⁵ swap patterns (PF7: swap all levels/realisations of a step jointly); bootstrap percentile CI kept as the effect-size interval with an under-coverage caveat. Alternatives: exact sign-flip on per-step ΔAP (macro estimand) or t₁₄-studentised bootstrap | Synthetic study (SAP §13): bootstrap tests ≈ 2× nominal size; randomization 0.065, sign-flip 0.063 | **Implemented and calibrated in Phase 6A** (user approval for implementation and synthetic calibration only); not primary; see D-82 |

## Phase 6A decisions (2026-11-26)

| ID | Decision | Rationale | Status |
|---|---|---|---|
| D-74 | Proxy precision policy: float64 standardised features (`transform64`) → raw proxies on the active graph → training-fitted proxy scaler → one float32 conversion; identical functions for clean and perturbed graphs; scalers rebuilt from records and hash-verified. Reproduces the stored Phase 3 proxies bitwise, so no artifact is regenerated | T40; Phase 6A §9 | APPLIED (resolves T40) |
| D-75 | Experiment matrix: group E-UNI (`dirsage_uniform`, TX, F3, 5 final seeds, Dir-SAGE-G's selected configuration, no HPO, descriptive RQ2, outside PF1–PF8); `dirsage_uniform` mandatory, O-UNI removed; totals 265 runs / 130 final checkpoints / 549 development and 670 locked-test inference evaluations | User approval of D-69 option A (Phase 6A §3) | **APPLIED (user direction)** |
| D-76 | `adapter_validation` added to the authorised requests: development artifact loading, hashing, alignment checks, CPU tensors and device transfer without any model execution; development folds stay refused for fit/predict unless an explicit pilot grant is active | Phase 6A §11 | **APPLIED (user direction)** |
| D-77 | Research execution plan generated only from the matrix (job IDs, config references, devices, dependencies, reuse with exact provenance); dry run without ledger records; synthetic execution with a separate ledger; OOM/failure recorded without retry, re-batching or CPU fallback | Phase 6A §12, §15 | APPLIED |
| D-78 | Pilot plan: the existing PIL allocation (9 models + RA-DirSAGE determinism repeat; F3/TX; seed 42; provisional configurations; ≤ 200 epochs, patience 20; XGBoost ≤ 2000 rounds) as `configs/experiments/pilot_plan_draft.yaml`; uniform runs kept outside the pilot | Phase 6A §13 | PROPOSED (DRAFT; authorised only by a future pilot authorisation) |
| D-79 | Pilot authorisation mechanism (`PilotAuthorization`, `PilotGuard`, `active_grant`): binds phase, plan hash, scope, folds, feature sets, models, seeds, counts, dataset and graph hashes, expiry, revocation and an explicit approval; never covers HPO, main experiments or the final test; no authorisation created in Phase 6A | Phase 6A §16 | APPLIED (mechanism only) |
| D-80 | HPO candidate proposal (`configs/experiments/hpo_candidates_draft.yaml`): balanced, distinct 6-configuration designs over hidden {32, 64, 128} × lr {3e-4, 1e-3, 3e-3} × dropout {0, 0.2, 0.5} × weight decay {0, 1e-4, 1e-3} (shared GNN list; separate MLP list), RF 6 of 8 grid points, XGBoost 8 distinct draws; epochs {100, 150, 200} and patience {15, 20, 25} as candidates; optimizer stays Adam with coupled L2 (AdamW not adopted); SEARCH_SPACES unchanged until approval | D-56 provisional; Phase 6A §17 | PROPOSED (Phase 6C) |
| D-81 | Calibration design and acceptance criteria pre-specified and committed before the campaign (commit `7a0346e`); bounded campaign (B = R = 499; 1,000/500/300 repetitions) because the full targets need ≈ 16 CPU-hours | Phase 6A §6 | APPLIED |
| D-82 | **D-73 recommendation:** adopt the estimation-focused analysis (Method D, SAP §15) as the primary analysis of PF1–PF8, with exhaustive step-level randomization as a pre-specified sensitivity analysis interpreted only as a sharp-null test; do not use the SAP percentile, centred or block bootstrap p-values, nor block randomization (insufficient resolution), for confirmatory claims. Alternative for the user: exhaustive randomization as primary with the sharp-null interpretation (valid for that null, S1 0.041; liberal for equal expected AP: S2–S10 0.068–0.52, S11 0.061) | Pre-specified decision rule (calibration report §4.3, §10): no test meets C2 and C3; no interval meets C4 | **PROPOSED (user decision before Phase 6C)** |
