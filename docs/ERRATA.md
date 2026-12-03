# Errata and Protocol Deviations

Every deviation from an approved protocol, every error found after the fact, and every non-trivial rerun is recorded
here: date, phase, description, impact, action, affected runs.

| # | Date | Phase | Description | Impact | Action | Runs |
|---|---|---|---|---|---|---|
| E-01 | 2026-11-25 | 0 | Phase 0 consistency check: in `experiment_matrix_draft.yaml`, E9c lacked its depth factor (30 vs 60 fits). Found by the check before the Phase 0 commit. | None (fixed before commit) | Added `depths: [1, 3]` | none |
| E-02 | 2026-11-25 | 0-R1 | The Phase 0 report stated literature counts of 25 V-FULL/META, 3 V-SECONDARY and 3 PARTIAL (of 31). A recount from the entry tags gives 27 / 2 / 2. | Reporting error only; no source was misrepresented | Counts corrected in LITERATURE_REVIEW; the validator now derives counts from the tags | none |
| E-03 | 2026-11-25 | 0-R1 | An intermediate Phase 0-R1 draft of MODEL_DESIGN understated the gate overhead as 1.4–1.5%. Correct value: about 4.7% of a directional layer at d_h = 64 (579 / 12,352). The Phase 0 version gave only the formula, which was correct. | Affected the justification for making the PM control optional | Corrected before commit | none |
| E-04 | 2026-11-26 | 1 | Phase 0-R1 described L09's leakage mechanisms as unverified and listed address overlap as an unverified risk. Reading the full text (Phase 1) shows that L09 *reports* look-ahead address aggregates, addresses shared across splits, and dataset-wide normalisation (LEAKAGE_PAPER_ASSESSMENT). | Changes the validity assessment of the temporal claims, not any run | T21 updated; T28–T31 added; D-37 opened; Phase 2 blocked pending the user's decision | none |
| E-05 | 2026-11-26 | 1 | The Phase 0-R1 report mentioned a validator negative self-test that was not run (denied by the permission classifier). | Gap in Phase 0-R1 quality evidence | Done in Phase 1 with temporary copies (`tests/integration/test_validate_docs.py`, 13 negative cases) | none |

## Phase 0-R1 notes (design revisions, not deviations; no protocol had been approved)
- The research direction, RQs, model set, budget and statistics plan were revised at the user's request (DECISION_LOG D-01R … D-27) **before any data access or experiment**.
- The Phase 0 RQ1–RQ7 are mapped to the new RQ1–RQ5 plus supporting analyses (D-25).

## Phase 1 notes (design revisions requested by the user before any data access; not deviations)
- The primary evaluation became single-model (per-seed metrics, mean over seeds); the seed ensemble became secondary (D-28).
- The capacity-matched control became mandatory (D-29); robustness metrics were extended (D-30); the budget is 225 runs (D-31).
- The test-lock authorisation file moved from `artifacts/manifests/` (tracked) to `artifacts/test_access/` (git-ignored) (D-33).

## Phase 1-R1 notes (design revisions requested by the user before any data access; not deviations)
- TX became the primary feature set and LOCAL/FULL secondary (D-37 approved with modification). The primary family moved to TX; PF8 was proposed (D-39).
- The parameter-matched control `dirsage_g_pm` (PM-Dir-SAGE-G) was renamed and re-specified as `sp_dirsage` (SP-DirSAGE), with a pre-registered permutation policy (D-29).
- The budget changed from 225 to 260 training runs (D-31R).
- The Phase 1 statement that fold re-standardisation removes M1 "exactly" is now stated with explicit assumptions A1–A5 (LEAKAGE_PAPER_ASSESSMENT §4) and a synthetic test.

## Phase 2 notes
| # | Date | Phase | Description | Impact | Action | Runs |
|---|---|---|---|---|---|---|
| E-06 | 2026-11-26 | 2 | An exploratory signature check parsed the raw files in full (test rows included) before the audited integrity-only path existed. Statistics were computed only after `development_view()`; no test value was computed or printed. | Access was not audited at the time | Retrospective `integrity_only_access` record appended to the audit log; all later runs go through the audited path | none |
| E-07 | 2026-11-26 | 2 | The dataset manifest records `git_commit: c1ca471` with `git_dirty: true`, because it was built while the Phase 2 changes were uncommitted. | Provenance note only; the file hashes are unaffected | Documented; `data manifest --rebuild` after commit would record a clean state | none |

## Phase 3 notes
- E-06 is kept unchanged. Phase 3 development data access goes only through the audited `load_development_data` (D-50).
- E-07 is handled by a separate verification record at a clean commit (D-54); the original manifest was not rewritten.
- During the initial verification, an ad-hoc check script reported a partition self-hash mismatch because it opened the UTF-8 manifest with the platform default encoding (cp1252); re-reading as UTF-8 confirmed the hash. No artifact was affected; all project code reads JSON as UTF-8.
- The proxy normalisation policy changed relative to the earlier design text (D-49); the difference is documented in RELIABILITY_PROXY_SPECIFICATION §2.

## Phase 4 notes
- E-06 and E-07 are kept unchanged.
- **XGBoost CUDA results from the first synthetic run were CPU results.** During development, a first synthetic
  check with `device="cuda"` reported "XGBoost CUDA passed". The fitted booster had in fact switched to CPU, with
  only a warning (the wheel targets CUDA 13.3; the driver supports 12.4). The check now reads the device from the
  booster and fails closed (BASELINE_MODELS §6, D-60). No research result was affected; only synthetic data was
  used.
- **P1/P2 wording clarifications (PERTURBATION_GENERATOR_VALIDATION §5):** the isolated-node counts and the "9/9
  ACHIEVED" statement in the Phase 3 report now state their scope. The numbers are unchanged.

## Phase 5 notes
- E-06 and E-07 are kept unchanged.
- **Existing tests updated (assertions only, with reasons).** Three Phase 4 assertions stated that the Phase 5
  models were not implemented and are now outdated: `test_config_validation_and_search_space` expected
  `config_for("ra_dirsage")` to fail with "Phase 5" and `ra_dirsage` to have no search space (now: an unknown ID
  fails, an RA config without `in_dim` fails, and `ri_dirsage_g`, which inherits RA's configuration, has no search
  space; `SEARCH_SPACES` gained `dirsage_g` and `ra_dirsage`, the tuned GNNs of EXPERIMENT_MATRIX §3);
  `test_cli_models_metrics_statistics` expected the list status to start with "Phase 5" (now "implemented (Phase
  5"). No other existing test was changed.
- **XGBoost default early-stopping metric changed** from `aucpr` to the exact scikit-learn AP (D-63). The default
  XGBoost configuration hash therefore differs from Phase 4. No real-data run exists, so no result is affected.
- **Masking wording:** MODEL_DESIGN §3 says masked logits are set to −1e9; the implementation gives exactly zero
  weight by construction (D-68). The weights are identical in float32.
- **Sentinel A9 fixture:** the first version of A9 compared perturbations of two synthetic folds that had
  different random topologies, so it failed for a reason unrelated to the models. The fixture now builds the
  LOCAL fold on the same graph; the check passes. No model or generator code was changed for this.
- **Docstrings** in modules touched in Phase 5 were re-wrapped to the 110-column limit (text only).

## Phase 6A notes
- E-06 and E-07 are kept unchanged.
- **Phase 5 procedure deviation corrected:** in Phase 6A the initial verification (git, manifests, feature mapping,
  partitions, 616 graph artifacts, 37 sentinels, 505 regression tests, test lock) ran **before** any modification.
- **Existing tests updated because the approved budget changed (D-69/D-75), assertions only:**
  `tests/integration/test_cli.py::test_protocol_validate` (260 → 265 and the corresponding negative-edit string),
  `tests/integration/test_validate_docs.py` (two negative edits replace `training_runs: 265` instead of 260, otherwise
  the edits would silently not apply), `tests/unit/test_protocol_documents.py` (265 runs, 130 final checkpoints),
  `tests/unit/test_r1_protocol.py` (ablation 20, total 265, final checkpoints 130, test evaluations 670) and
  `tests/unit/test_directional_phase5.py` (the uniform model's status text now names E-UNI instead of "not in the
  260-run budget").
- Further assertion updates for the approved budget and policy: `tests/unit/test_protocol_documents.py::
  test_matrix_mutations_rejected` (the negative mutation of `ablation_training` uses 25, because 20 is now the correct
  value), `::test_cross_validation_feature_set_and_pm` (its derived totals after removing E4-SP are 260/125/665 instead of
  255/120/660), and `tests/unit/test_models_phase4.py::test_real_data_fit_and_inference_are_denied`
  (`AUTHORIZED_REQUESTS` now also contains `adapter_validation`, D-76; real fit and inference are still denied in the
  same test).
- `Totals` gained the optional field `previous_phase1r1_training` (260) to keep the history next to the new total.
- **Calibration campaign seeding:** the first draft of the campaign runner seeded scenarios with Python's `hash(name)`,
  which is randomised per process; it was replaced by CRC32 before any campaign run.
- **HPO candidate generator:** the first balanced design contained two identical configurations; the generator now
  redraws deterministically until all rows are distinct (before the proposal file was written).
- **S11 tuning residual:** the numerically tuned equal-AP scenario has a residual E[Δ] = −0.0028 (SE 0.0005); it is an
  approximate, not exact, null (STATISTICAL_CALIBRATION_REPORT).

## Phase 6B notes
- E-06, E-07 and the Phase 6A notes are kept unchanged.
- **Existing test changed (assertions only):**
  - `tests/integration/test_phase6a_cli.py::test_research_plan_commands` asserted that no pilot authorisation file
    exists and that the pilot dry run reports `NO_PILOT_AUTHORIZATION`.
  - Phase 6B creates the sealed authorisation (later closed and revoked), so the test now checks that the reported
    state matches the file's presence and that a present file is sealed.
  - The other assertions are unchanged.
- **Phase 6A artifact rewritten by the test suite (pre-existing behaviour):**
  - The integration test that runs `research adapter-validate` rewrites
    `artifacts/manifests/phase6a/adapter_validation.json` with new timings.
  - After the Phase 6B regression run only the `seconds` fields differed. The committed Phase 6A version was restored
    with `git checkout` before execution and again before the final commit.
  - The test is not changed in this phase.
- **Synthetic rehearsal findings, fixed before any real job:**
  - The perturbation job read a redundant index hash path.
  - The audit compared prediction steps with a hard-coded 29–34 range.
  - The round-trip check expected exactly zero differences for CUDA graph models. It now requires bitwise-equal
    parameters and prediction differences ≤ 1e-6 (pre-specified, D-87).
- **XGBoost diagnostic:**
  - The auxiliary field `all_rounds_prediction_differs` used `iteration_range=(0, 0)`. XGBoost interprets this as
    "default", which is the best iteration, so the field is uninformative (`false`).
  - Correct use of trees 0–best is shown by `prediction_uses_trees_0_to_best` (explicit range) together with
    `boosting_rounds_run = 82` and `best_iteration = 31`.
  - The field is kept in the records as written and is not used as evidence.
- **Line endings:** patch scripts on Windows had written CRLF into some files; they were normalised to LF before
  committing (git `core.autocrlf` handles the working copy).
- Every pilot job recorded `git_dirty = true`, because of the appended test-access audit log. The code state is commit
  `f06070f`.

## Phase 6C notes
- E-06, E-07 and the Phase 6A and 6B notes are kept unchanged. No historical pilot record, metric, prediction,
  checkpoint or ledger entry was modified.
- **Coverage statement correction.** The 99 % reported in Phase 6A and 6B excluded the `experiments` package through a
  package-level `omit` in `pyproject.toml`. It did not describe the complete research codebase. FAZ 6C removed the
  exclusion (only PyG's runtime-generated module stays excluded) and reports the full measurement.
- **Pragma audit.** 19 `# pragma: no cover` markers were reviewed.
  - Removed and tested: the defensive inference branch in `training/authorization.py` (a critical authorisation
    path) and the executor's `AUTHORIZED` branch.
  - Kept, with justification: entry points (`if __name__ == "__main__"`, the subprocess entry point), POSIX-only
    fsync, and branches unreachable by construction (validated earlier, guarded by type, or a race).
- **Test artifact isolation.**
  - The Phase 6A integration test rewrote `artifacts/manifests/phase6a/adapter_validation.json`, and every test run
    appended to the real test-access audit log.
  - Since FAZ 6C, `research adapter-validate` writes a report only with an explicit new `--out` path, and the suite
    logs audited accesses of the real repository to a session file.
  - A session guard fails the run if any protected file changes.
  - Audit entries appended by earlier test runs are kept: audit logs are append-only.
- **Existing tests changed** (no assertion weakened):
  - `tests/integration/test_phase6a_cli.py::test_development_adapter_validation`: the report goes to a temporary
    `--out`, and refusal to overwrite is asserted.
  - `tests/unit/test_data_phase2.py::synth_repo`: the fixture edits the protocol file named by `configs/project.yaml`,
    which is the frozen v1 file since FAZ 6C.
  - `tests/integration/test_phase6b_pilot.py`: the XGBoost assertion uses the new `iteration_diagnostics`, and the
    fixture body moved into `make_fake_repo` for reuse.
  - `tests/conftest.py`: the session isolation guard, and `repo_copy` now also copies the freeze manifest.
- **XGBoost diagnostic.** `all_rounds_prediction_differs` (Phase 6B records) stays in the historical records.
  `xgb_iteration_diagnostics` replaces it for future runs; it checks the best iteration within the rounds, the
  explicit-range prediction, exact-AP consistency and the round trip.
- **Bug fixed.** The pilot campaign log file name had one-second resolution, so two campaign invocations within the
  same second collided. It now includes microseconds. The real pilot was not affected.
- **Plan hash changed.** `8ecea0a9…` became `f3d955dd…` only because `matrix_version` (0.4.0-draft → 1.0.0) is part of
  the plan hash; the jobs are identical.
- **Draft files kept as history.** The 0.4.0-draft protocol and matrix files are unchanged.
  `configs/project.yaml` now points to the frozen v1.0.0 files, and the existing tests that read the drafts directly
  still do so.

## E-08 (FAZ 6C): freeze record source fingerprint
- **Finding.** After the first FAZ 6C commit (`2ea5971`), `research freeze-verify` reported a `source_fingerprint`
  mismatch for `protocol_freeze_v1.0.0.json` (`c97d8579…`).
- **Cause.** `tree_fingerprint` enumerated files with `git ls-files` (tracked only). Six new modules were untracked
  when the record was built: `config/freeze.py`, `experiments/determinism.py`, `experiments/hpo_selection.py`,
  `infrastructure/provenance.py`, `training/campaign_authorization.py` and `training/freeze_sentinels.py`.
  Committing them changed the value.
- **Not affected.** The bound protocol files, documents, policy sections, graph artifacts and architecture
  specification.
- **Fix.**
  - `tree_fingerprint` now uses `git ls-files --cached --others --exclude-standard`, so it no longer depends on commit
    state; regression test `test_fingerprint_independent_of_commit_state`.
  - A new record `protocol_freeze_v1.0.0_r2.json` (`c9d8c754…`) was written; the first record is not overwritten.
  - r2 records the first record's SHA-256 (`d3fe118b…`) and the reason, and its bound content is identical.
  - `FREEZE_MANIFEST` and the documentation validator point to r2.
- **Text left unchanged on purpose.** Bound documents and the frozen YAML headers still name the v1.0.0 file. Editing
  them would change bound content; PROTOCOL_FREEZE §5 explains the relationship.

## E-09 (FAZ 7A): missing campaign executor; FAZ 6C readiness overstated
- **Overstated claim.** The FAZ 6C report and PHASE_6C_REPORT stated FAZ 7 readiness. The campaign *authorisation*
  infrastructure existed (schema, guard, sentinels), but no executor could run HPO jobs.
  - The only real-data training path, `experiments/pilot_runner.py`, is hard-wired to F3/TX and the pilot experiment
    IDs.
  - There was no campaign authorisation writer, campaign runner, HPO aggregation or selection-manifest writer, or
    reuse-audit tool.
- **Effect on FAZ 7A.** Found during the initial review, before any authorisation or real-data execution.
- **Response.** No frozen source was changed. FAZ 7A stopped and AMENDMENT_REQUEST_v1.0.1 was prepared, as the
  change-control rule and the FAZ 7A instruction require.

## E-09 resolution (FAZ 7A-R1)
- AMENDMENT_REQUEST_v1.0.1 was approved with option A.
- The missing campaign execution infrastructure is implemented: `experiments/campaign_runner.py`,
  `experiments/hpo_campaign.py`, authorisation schema v2, the ledger context event and the CLI
  (AMENDMENT_IMPLEMENTATION_v1.0.1).
- It was validated by a complete synthetic campaign through the CLI and by negative end-to-end tests
  (SYNTHETIC_CAMPAIGN_VALIDATION).
- Bound by protocol freeze record v1.0.1 (PROTOCOL_FREEZE_v1.0.1). The scientific content is unchanged
  (SCIENTIFIC_EQUIVALENCE_AUDIT).
- **Existing tests changed** (assertions only, because the number of sentinels grew): `test_freeze_sentinels_pass`
  and `test_hpo_candidates_and_freeze_validate` now expect 16 freeze sentinels (F14–F16 added) instead of 13.
- **Defects found and fixed before the v1.0.1 freeze** (in the new code only):
  - the readiness check raised on a guard refusal instead of reporting it;
  - the reuse audit did not add the population reason to already-ineligible models;
  - the executor trusted a child's exit code without checking the ledger.
- **Baseline test run.** The first run started before the edits, but it overlapped them and showed 5 transient
  failures. The clean baseline was re-run on the stashed, unmodified tree `57c9f2d`: 585 passed.

## E-10 (FAZ 7A-R1): HPO campaign halted by the round-trip tolerance; stale pilot-audit check
- **What happened.** The FAZ 7A campaign under protocol v1.0.1 completed 124 of 132 jobs.
  - J125 (RA-DirSAGE, F2, GNN-C5) failed with an integrity error: its reloaded parameters were bitwise identical, but
    re-running CUDA inference differed by 1.70e-6, above the round-trip tolerance of 1e-6 (D-87).
  - The runner classifies that breach as systemic, so the campaign stopped as designed.
  - The seven remaining RA-DirSAGE jobs were never attempted. Nothing was retried, and the frozen code was not patched.
- **Pilot audit.** The FAZ 6B check `no_unauthorized_stages` counts the authorised FAZ 7A HPO attempts as
  unauthorised. `research pilot-audit` and `test_phase6c_cli.py::test_provenance_and_pilot_commands` therefore fail.
  Every check of the pilot artifacts themselves passes, and the test assertion was not weakened.
- **Test-only change.** `tests/unit/test_campaign_runner_unit.py::test_plan_readiness_reports_problems` now uses a
  temporary ledger. It had relied on the real research ledger containing no HPO attempts.
- **Session-guard message.** During the post-campaign regression run, the guard flagged
  `artifacts/metrics/phase7a/hpo_interim_results.json`. I wrote that file myself while the run was in progress; the
  test suite did not.
- **Response.** AMENDMENT_REQUEST_v1.0.2. The selection manifest, reuse audit and authorisation closure are deferred
  until the user decides.

## E-10 resolution (FAZ 7A-R2)
- **Approval.** AMENDMENT_REQUEST_v1.0.2 was conditionally approved in the FAZ 7A-R2 instruction (D-100).
- **Order of actions.** The v1.0.1 campaign authorisation was revoked before any source change (D-101). The issued
  record is kept byte-identical in `artifacts/manifests/authorizations/FAZ7A-HPO.issued.json`, with a revocation
  record listing the campaign state at revocation.
- **Implementation.** AMENDMENT_IMPLEMENTATION_v1.0.2: numerical validation policy (1e-5 for CUDA message-passing
  models only, integrity checks systemic), recovery, single conditional replacement, restricted continuation,
  cross-version provenance, corrected pilot audit. Evidence: NUMERICAL_VALIDATION_ASSESSMENT.
- **Pilot audit.** `no_unauthorized_stages` now classifies every ledger attempt by its authority. With the real
  ledger: 12 pilot, 125 authorised HPO, 0 unauthorised, 0 unknown. `test_provenance_and_pilot_commands` passes
  again with its assertion unchanged.
- **J125.** RECOVERED_VALIDATED by one validation-inference assessment (maximum difference 1.70e-6 ≤ 1e-5, every
  integrity check passing); no replacement training (J125_RECOVERY_REPORT, D-102). J126–J132 completed under v1.0.2;
  the campaign is complete (132 logical jobs, 132 training attempts).

## E-11 (FAZ 7A-R2): operational notes
- **Report timestamps rewritten by validation commands.** During the initial verification, `elliptic-gnn data
  validate` rewrote the tracked `data/manifests/validation_report.json` (only `generated_at` changed), which made
  the dataset-manifest hash check fail. `graph validate` and `graph leakage-check` likewise rewrote
  `artifacts/manifests/graphs/graph_validation.json` and `leakage_sentinels.json` with identical content. All three
  were restored to the committed bytes (LF line endings; a plain `git checkout` produced CRLF under
  `core.autocrlf=true` and still failed the hash check), after which every check passed. Nothing else was changed.
  Future verification runs should use the verify-only commands (`data manifest --verify`, `graph manifest`).
- **Test changes.**
  - `test_phase6c_cli.py::test_hpo_candidates_and_freeze_validate` and
    `test_phase6c_execution_paths.py::test_freeze_sentinels_pass` now expect 20 freeze sentinels (F17–F20 added), as
    previously done for F14–F16.
  - `test_campaign_failures.py::test_injected_failures_and_timeouts` injected `campaign_runner.ROUNDTRIP_ATOL = -1`
    to force a systemic round-trip failure. That constant no longer exists in the runner, and under the approved
    v1.0.2 policy a pure tolerance breach with intact integrity is job-level. The injection now forces a round-trip
    **integrity** violation (the validation inputs differ between the two inferences); the assertion (systemic
    `INTEGRITY_FAILURE`, not retried) is unchanged. A new check asserts that a pure tolerance breach is
    `NUMERICAL_TOLERANCE`, exit 10, not retried, with diagnostics in `failure.json`.
  - No assertion was weakened.
- **Session-guard message (FAZ 7A-R1).** The guard flagged `artifacts/metrics/phase7a/hpo_interim_results.json`
  because I wrote it during that regression run; no test writes it. The FAZ 7A-R2 regression runs were checked
  with `research historical-inventory` (see PHASE_7A_R2_REPORT).
- **External scratch directory.** An earlier coverage command with a bash-style path created `C:\c\Users\...`
  (two scratch coverage files, no project data). It is outside the repository and was not deleted; the user may
  remove it.
- **Campaign audit before the continuation.** With the parent revoked, v1.0.2 frozen and the compatibility record
  written, but before the continuation authorisation existed, `research campaign-audit` reported `authorization:
  FAIL`: without a continuation the audit uses its single-version rule (the authorisation must be bound to the current
  freeze record and source), and the revoked parent is bound to v1.0.1. Every integrity check (ledger, attempt
  provenance, artifacts, freeze record, test lock) passed. The cross-version rule applies once a continuation exists;
  after the continuation authorisation (which executes nothing) was written, the audit passed, before any real-data
  execution. The frozen code was not changed; a future amendment could apply the cross-version rule whenever a verified
  compatibility record binds the parent's freeze record.

## E-12 (FAZ 7B): no main-development campaign executor in the frozen v1.0.2 source
- **What was found.** The mandatory FAZ 7B executable readiness gate (§3) showed that the frozen runner cannot execute
  any FAZ 7B job: no `FAZ_7B` campaign kind, no resolution of `selected:<model>` configurations (with LOCAL/FULL input
  dimensions), `selection:<model>` dependencies never satisfied (every job refused with DEPENDENCY), no authorisation
  field for the selection manifest and reuse references, no reuse registration, single-step cross-version acceptance
  only, and no multi-seed aggregation or threshold manifests (AMENDMENT_REQUEST_v1.0.3 §1).
- **When.** Before any FAZ 7B authorisation, source change or real-data model execution; initial verification and the
  623-test baseline had passed.
- **Relation to E-09.** The same class of gap as E-09; this time the readiness gate required by the instruction
  caught it before execution. The FAZ 7A-R2 readiness statement ("FAZ 7B technically ready") covered the selected
  configurations and reuse eligibility, not the executable path; it was overstated in that respect.
- **Response.** STOP; AMENDMENT_REQUEST_v1.0.3. Frozen code unchanged; no authorisation created.

## E-12 resolution (FAZ 7B-R1)
- **Approval.** AMENDMENT_REQUEST_v1.0.3 approved in the FAZ 7B-R1 instruction (D-105).
- **Implementation.** AMENDMENT_IMPLEMENTATION_v1.0.3 (blockers B1–B7). Implementation only; the numerical validation
  policy of v1.0.2 is unchanged.
- **Acceptance.** Synthetic main campaign and negative paths (SYNTHETIC_MAIN_CAMPAIGN_VALIDATION), full real-plan dry
  run (98 training specs, 7 eligible reuses, 105 slots, no model executed), scientific equivalence
  (SCIENTIFIC_EQUIVALENCE_AUDIT_v1.0.3), compatibility chain (COMPATIBILITY_CHAIN_AUDIT), freeze v1.0.3
  (PROTOCOL_FREEZE_v1.0.3). Future-phase gaps are listed in REMAINING_PHASE_EXECUTABLE_READINESS before any further
  phase is authorised.

## E-13 (FAZ 7B-R1): test adaptations for v1.0.3
- `test_phase6c_cli.py::test_hpo_candidates_and_freeze_validate` and
  `test_phase6c_execution_paths.py::test_freeze_sentinels_pass` now expect 24 freeze sentinels (F21–F24 added).
- `test_continuation_synthetic.py`: the synthetic eras moved one version forward (initial campaign in the "1.0.2" era,
  continuation in the current "1.0.3" era) through the shared helper `tests/integration/synthetic_eras.py`, because
  child processes started by the CLI see the real freeze constants (now v1.0.3). Every assertion is unchanged.
- `test_cross_version.py`: `freeze_commit` takes the record path explicitly; with no records at all the first reported
  problem is now the missing current freeze record; DEV attempts can now be authorised by a main campaign, so a DEV
  attempt without a campaign context is UNKNOWN (previously UNAUTHORIZED); the counts gain `AUTHORIZED_MAIN`.
- No assertion was weakened; the classification change follows from the approved main-campaign authority.

## E-14 (FAZ 8 §3): inaccurate prose range in FEATURE_SET_SENSITIVITY.md §1
- **What was found.** The pre-FAZ 8 consistency audit (RESULT_CONSISTENCY_AUDIT_7B.md) recomputed every FAZ 7B value
  from the registered prediction artifacts. All tables, manifests, rankings, Kendall τ values, paired comparisons and
  threshold provenance reproduce exactly (105/105 pooled APs, difference 0). One prose sentence is inaccurate:
  "TX is lower than LOCAL and FULL for every model and every seed (−0.18 to −0.37 on average)". The per-model means of
  the seed-paired differences span −0.374 to −0.175 (TX − LOCAL) and −0.374 to −0.152 (TX − FULL); the correct
  summary is "−0.15 to −0.37". The claim "every model and every seed" is correct (all 70 differences negative).
- **Impact.** None on any number, table, manifest, ranking or decision; the underlying table in
  MAIN_DEVELOPMENT_RESULTS.md §2 is correct.
- **Response.** The original document is preserved unchanged; this entry and RESULT_CONSISTENCY_AUDIT_7B.md are the
  correction. No new inference was run.

## E-15 (FAZ 8): no FAZ 8 executor in the frozen v1.0.3 source
- **What was found.** As inventoried in REMAINING_PHASE_EXECUTABLE_READINESS.md (FAZ 7B-R1): no producer of the
  E2-TOPO rewired graphs, no rewired-graph training path, no `inherits:` configuration resolution, SP-DirSAGE jobs
  refused by the job body, no inference campaign kind or authorisation schema, no robustness aggregation.
- **Response.** Implementation-only amendment v1.0.4, approved in the FAZ 8 instruction (D-107):
  AMENDMENT_IMPLEMENTATION_v1.0.4.md (items R1–R11). `src/elliptic_gnn/models` and `src/elliptic_gnn/graphs` unchanged.
- **Test adaptations.** `tests/integration/synthetic_eras.py` gains the "1.0.4" era (the last era must be the current
  version) and binds per era the research artifacts of that version (v1.0.4 also binds the FAZ 7B manifests);
  `test_main_campaign_synthetic.py` builds its chain through a shared `build_chain` helper and therefore runs the main
  campaign in the current "1.0.4" era (three verified links, four accepted freeze records instead of two and three);
  freeze sentinels F25–F28 are added (28 instead of 24). DEV attempts may now also be authorised by an operations
  authority; the classification gains `AUTHORIZED_OPERATIONS`, and the pilot and HPO audits require
  `AUTHORIZED_MAIN + AUTHORIZED_OPERATIONS` = DEV attempts (`test_cross_version.py` expects the new zero count).
  `test_continuation_synthetic.py` moves its two eras one version forward ("1.0.3" → current "1.0.4"); the main
  negative path removes the oldest link of a now three-link chain (three accepted freeze records remain) and the head
  link `compatibility_v1.0.3_v1.0.4.json`. `test_campaign_runner_unit.py`: FAZ_8 is registered, so the
  "no campaign runner" example is FAZ_9; an SP-DirSAGE job is no longer refused by kind (the approved SP path) but is
  still refused before any data is loaded, now by the missing grant, and an unknown graph variant is refused.
  No assertion was weakened.

## E-16 (FAZ 8, after the v1.0.4 freeze): `main-audit` has no cross-version mode
- **What was found.** In the post-commit verification of v1.0.4, `research main-audit --campaign FAZ7B-MAIN` reports
  FAILED on a single check, `authorization`: the strict binding requires the FAZ 7B authorisation to be bound to the
  *current* freeze record, and it is (correctly) bound to v1.0.3. Every integrity check passes (ledger 98/98, attempt
  provenance 98 backed, artifacts and thresholds 0 failures, reuse 7/7, freeze record, compatibility chain 3 links,
  final test LOCKED 0/1). v1.0.3 added a cross-version mode for revoked campaigns to the HPO audit but not to the main
  audit; v1.0.4 did not add it either (an omission in the amendment).
- **Equivalent verification.** The HPO audit's cross-version rules applied read-only to FAZ7B-MAIN
  (`artifacts/metrics/phase8/main_cross_version_audit.json`): sealed; revoked and closed; bound freeze record v1.0.3
  is in the verified chain; its source fingerprint equals that record's; its chain head is a verified link; selection
  manifest, plan and matrix unchanged. PASSED.
- **Impact.** None on any FAZ 7B or FAZ 8 artifact: FAZ 8 consumes FAZ 7B checkpoints only through hash-verified
  manifests bound by the v1.0.4 freeze record and re-verifies every checkpoint and threshold before use.
- **Response.** The bound source is not edited after the freeze (a frozen record is never overwritten). The
  cross-version mode for `audit_main` is deferred to the next implementation amendment; until then the strict audit
  result and the equivalent verification are reported together.

## E-16 resolution (FAZ 9A, amendment v1.0.5)
- **Approval.** FAZ 9A instruction (D-109): separate active-execution and historical-audit semantics.
- **Implementation.** `experiments/historical_audit.py`; `audit_main` and `audit_phase8` audit a revoked authorisation
  bound to an earlier freeze record against that record (HISTORICAL_AUDIT_CORRECTION_E16.md). Active guards unchanged;
  no historical record rewritten; no new execution authorisation created.
- **Result.** Historical audits of FAZ7B-MAIN (v1.0.3) and FAZ8-GRAPH / FAZ8-CTRL / FAZ8-ROB (v1.0.4) pass.

## E-17 (FAZ 9A): test adaptations for v1.0.5
- `tests/integration/synthetic_eras.py` gains the "1.0.5" era (last era = current version) and binds the final test
  plan and checkpoint manifest only from 1.0.5 (FAZ 7B manifests from 1.0.4).
- `test_main_campaign_synthetic.py`: the chain ends at 1.0.5 (four links, five accepted records; after removing the
  oldest link four remain; head link `compatibility_v1.0.4_v1.0.5.json`).
- `test_continuation_synthetic.py`: eras "1.0.4" → current "1.0.5"; `test_phase8_synthetic.py`: the fixture moves on
  to the current "1.0.5" era before the CLI runs FAZ 8.
- Sentinels: 32 instead of 28 (F29–F32). `test_campaign_runner_unit.py`: FAZ_9 is registered, the "no campaign runner"
  example is FAZ_10. `test_cross_version.py`: the counts gain `AUTHORIZED_TEST` (0); a test-stage attempt without a
  campaign context remains UNAUTHORIZED.
- `test_test_access.py::test_valid_synthetic_authorization_and_single_campaign`: after the first grant the single
  campaign is now `OPEN` (consumed 1/1) until it is closed, instead of `LOCKED_CAMPAIGN_LIMIT_REACHED`; the test now also
  closes it and checks `LOCKED_CAMPAIGN_LIMIT_REACHED` and the refusal of a further campaign (stricter).
- No assertion was weakened.

## E-18 (FAZ 9A, after the v1.0.5 freeze): four bound source files not in `ruff format` layout
- **What was found.** The frozen-state quality gate `ruff format --check` reports that four bound files would be
  reformatted (`experiments/hpo_continuation.py`, `experiments/main_campaign.py`, `experiments/phase8_campaign.py`,
  `finaltest/campaign.py`): after the closure-timestamp change (`.replace(microsecond=0)` removed with a text
  substitution) a wrapped expression now fits on one line. `ruff check` (lint) and `mypy --strict` pass; the 707-test
  regression passes.
- **Impact.** Cosmetic only (whitespace / line breaks); no behaviour or semantic difference.
- **Response.** The bound source is not reformatted after the freeze (that would change the source fingerprint of a
  record that is never overwritten). Formatting is normalised in the next implementation amendment.

## E-18 resolution (FAZ 10, amendment v1.0.6)
- The four recorded files were formatted with `ruff format` as the first v1.0.6 change (4 insertions, 12 deletions;
  line breaks and indentation only). `ast.dump` SHA-256 identical before and after for all four files; no other file
  was reformatted. The v1.0.5 record keeps its source fingerprint; the v1.0.6 record binds the normalised files.
  Evidence: E18_FORMAT_NORMALIZATION.md. `ruff format --check` passes for the whole repository.

## E-19 (FAZ 10): test adaptations for v1.0.6
- `tests/integration/synthetic_eras.py` gains the "1.0.6" era (last era = current version) and binds the final metric
  and prediction manifests, the FAZ 10 analysis-input manifest and the analysis plan only from 1.0.6.
- `test_main_campaign_synthetic.py`: the chain ends at 1.0.6 (five links, six accepted records; after removing the
  oldest link five remain; head link `compatibility_v1.0.5_v1.0.6.json`).
- `test_continuation_synthetic.py`: eras "1.0.5" → current "1.0.6"; `test_phase8_synthetic.py` and
  `test_final_test_synthetic.py`: the fixture moves on to the current "1.0.6" era before the CLI runs.
- No assertion was weakened; the expected counts grow by the one new link.

## E-20 (FAZ 10): FAZ 9B "worst condition" was a within-type minimum
- **What was found.** FINAL_TEST_ROBUSTNESS_RESULTS.md and the FAZ 9B tables report "P1 worst" and "P2 worst"
  (minimum over the three levels of one perturbation type). SAP §6.1 defines worst-condition AP as the minimum over
  all six conditions (2 types × 3 levels) per seed, then the seed mean.
- **Impact.** The FAZ 9B values are correct for what they compute; the SAP quantity is missing. Values can differ when
  the minimising condition differs between seeds (Dir-SAGE 0.2778 vs within-type 0.2967 / 0.2796; RI-DirSAGE-G 0.2937;
  SP-DirSAGE 0.3836). No conclusion changes.
- **Response.** FAZ 10 computes the SAP quantity as a corrected derivative output (table T11, column "Worst cond.
  AP"; FINAL_RESULT_CONSISTENCY_AUDIT.md §5). FAZ 9B documents are not edited.

## E-21 (FAZ 10): two rounding errors in FAZ 9B prose
- **What was found.** PHASE_9B_REPORT.md (results summary) and FINAL_TEST_ABLATION_RESULTS.md §2 quote RA-DirSAGE −
  SP-DirSAGE as −0.069. The full-precision value is −0.068465 (−0.068 at three decimals, −0.0685 at four). The
  FAZ 10 consistency audit found this as the only discrepancy among 20 quoted values (167 table values: none).
- PHASE_9B_REPORT.md (results summary) gives the TX temporal degradation range as "0.33–0.59"; the lowest value
  (GraphSAGE) is 0.3248, i.e. 0.32 (double rounding of 0.325, as tabulated in FINAL_TEST_TEMPORAL_RESULTS.md).
- **Impact.** Third-decimal rounding errors in prose only; signs, seed counts (PF8: 1/5 positive, "four of five seeds"
  below SP) and all tables correct.
- **Response.** Correct values −0.068 and 0.32–0.59. FAZ 9B documents are not edited; FAZ 10 documents and FAZ 11 use
  the corrected values.

## E-22 (FAZ 10): analysis-plan operation destinations are logical
- **What was found.** The frozen analysis plan (`faz10_analysis_plan.json`, operations A01–A13) names a destination
  file per operation (`input_validation.json`, `descriptive.json`, `contrasts.json`, `method_d.json`,
  `secondary.json`, and the output manifest under `artifacts/analysis/FAZ10/`). The runner writes these operations as
  sections of `artifacts/analysis/FAZ10/results.json` (`input_validation`, `descriptive`, `primary` / `holm`,
  `secondary`; contrast definitions inside each contrast) and the output manifest to
  `artifacts/manifests/analysis/faz10_analysis_output_manifest.json`.
- **Impact.** Labelling only. Plan validation, authorisation and output verification do not use these names; every
  operation's output exists and is hashed in the output manifest.
- **Response.** The plan is bound by freeze v1.0.6 and is not rewritten; the mapping is documented here and in
  METHOD_D_EXECUTION_REPORT.md. A future amendment should align the names.

## E-23 (FAZ 10): figure layout defects
- **What was found.** Inspection of the rendered figures: overlapping direct labels in F04, F07 (unreadable at
  ρ = 0.5), F08 and slightly F09; clipped x-axis label in F05; legend over data in F13; F12 does not identify models.
- **Impact.** Presentation only; plotted values are correct and match the tables and source JSON.
- **Response.** The figures are write-once outputs and are not regenerated in FAZ 10. FAZ 11 re-renders the layout
  from the source JSON without changing values (PUBLICATION_TABLES_AND_FIGURES.md §3).

## E-24 (FAZ 10): FAZ 9B "lower on FULL than on LOCAL in every seed" does not hold for GraphSAGE
- **What was found.** PHASE_9B_REPORT.md (results summary) states that neural models are lower on FULL than on LOCAL
  in every seed. Seed-level LOCAL − FULL differences: Dir-SAGE, Dir-SAGE-G, RA-DirSAGE and MLP 5/5 positive;
  GraphSAGE 3/5 (FULL higher in seeds 2026 and 5678; seed mean +0.043).
- **Impact.** Overstatement in one prose sentence; the seed-mean statement (neural models lower on FULL than on LOCAL)
  holds for all five neural models. No table is affected.
- **Response.** Correct wording: "lower on FULL than on LOCAL on average for every neural model, and in every seed
  except two GraphSAGE seeds". FAZ 9B documents are not edited.

## E-23 resolution (FAZ 11)
- Corrected publication derivatives `paper/figures/<Fxx>_v2.{pdf,svg,png}` were rendered by
  `paper/tools/render_figures.py` from the immutable FAZ 10 figure sources: F04 (dumbbell plot), F05 (axis label),
  F07 and F08 (legend with colour, marker and line style), F09 (per-model markers, panels per type), F12 (panels per
  threshold policy, models identified), F13 (legend above the axes). Every plotted array equals the archived source
  exactly; automated text-overlap, clipping and legend checks pass for all figures (`paper/figures/figure_manifest.json`;
  PUBLICATION_FIGURE_VALIDATION.md). The archived FAZ 10 figures are unchanged.

## E-25 (FAZ 11): two double-rounding slips in FAZ 10 prose
- **What was found.** The FAZ 11 claim registry (`paper/tools/verify_manuscript.py`) found that FAZ 10 prose quotes
  the RF post-43 mean per-step AP as 0.073 (FINAL_SCIENTIFIC_ANALYSIS.md §4, NEGATIVE_RESULTS_AND_INTERPRETATION.md
  §1, RESEARCH_QUESTION_ANSWERS.md RQ5) and Dir-SAGE − RF on LOCAL as −0.216 (FINAL_SCIENTIFIC_ANALYSIS.md §4). Full
  precision: 0.072456 (→ 0.072) and −0.215483 (→ −0.215).
- **Impact.** Third-decimal prose only; tables T14 and the secondary results are correct; no conclusion changes.
- **Response.** The manuscript uses 0.072 and −0.215. FAZ 10 documents are not edited.

## E-26 (FAZ 11): literature-register bibliographic details superseded by index records
- **What was found.** Verifying the bibliography against Crossref and arXiv: L11's authors are Sy-Duy Dang, Duy Chien
  Nguyen, Kapil Dev and Jeff Nijsse (register: "Duy, Chien, Dev & Nijsse"); L28's pages are 2999–3007 (register
  2980–2988); the authors of L12, L20, L24 and L42 are now identified via arXiv.
- **Impact.** None on results. L28, L12, L20, L24 and L42 are not cited.
- **Response.** `paper/references.bib` uses the index records (FINAL_MANUSCRIPT_CLAIM_AUDIT.md §4). LITERATURE_REVIEW.md
  is not edited.
