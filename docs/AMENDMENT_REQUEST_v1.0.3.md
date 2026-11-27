# Amendment Request: protocol v1.0.3 (FAZ 7B main-development campaign execution)

Status: **REQUESTED, awaiting user approval.** Raised in FAZ 7B on 2026-11-28 by the mandatory executable readiness
gate (FAZ 7B §3), **before** any FAZ 7B authorisation, file change or real-data model execution. The frozen v1.0.2
source is unchanged (`freeze-verify` PASSED, HEAD `45c3182`). ERRATA E-12.

## 1. Finding: the frozen runner cannot execute FAZ 7B

The v1.0.1/v1.0.2 campaign infrastructure was built for the FAZ 7A HPO campaign. Checked in memory against the frozen
plan (no model executed, nothing written):

| # | Required capability (FAZ 7B §3) | Frozen v1.0.2 behaviour | Evidence |
|---|---|---|---|
| B1 | A main-development campaign kind | `SPEC_BUILDERS` contains only `FAZ_7A`; `load_specs(..., "FAZ_7B", ...)` raises `IntegrityError: no campaign runner is implemented for FAZ_7B` | `campaign_runner.py` |
| B2 | Selected-configuration resolution for `selected:<model>` jobs, with the feature-dependent input dimension for LOCAL (93) and FULL (165) | `config_for_ref` accepts only `hpo:<model>:<index>` (`ValueError: not an HPO reference: selected:ra_dirsage`); the selection manifest stores the TX configuration (`in_dim` 21) | `hpo_candidates.py` |
| B3 | Satisfied `selection:<model>` dependencies | Every one of the 98 jobs depends on `selection:<model>`; `campaign_context` never sets `satisfied_dependencies`, so the guard refuses every job with `DEPENDENCY` | `campaign_runner.campaign_context`, `CampaignGuard` |
| B4 | Authorisation bound to the selection manifest and the seven reuse references | The `campaign-authorization/v2` schema has no field for either; adding optional fields would change the body hash of every existing v2 record (the v1.0.2 continuation faced the same constraint and used a separate schema) | `campaign_authorization.py` |
| B5 | Registration of the seven TX/F3/seed-42 reuses as main-development checkpoint slots | No registration path; the reuse audit only reports eligibility | `hpo_campaign.reuse_audit` |
| B6 | Cross-version reuse under a further freeze record | The reuse audit and provenance accept the current freeze record plus **one** predecessor through one compatibility record; six reuse sources were trained under v1.0.1, so any v1.0.3 needs a chained acceptance v1.0.1 → v1.0.2 → v1.0.3 | `hpo_campaign.reuse_audit`, `cross_version` |
| B7 | Multi-seed aggregation, threshold manifests, main checkpoint manifest, time-step profiles | Not implemented (each job record already contains thresholds, per-snapshot AP, gate diagnostics and profiling; nothing aggregates them across slots) | – |

What already works and needs no change: the fold-parametrised job body (any fold and feature set, including LOCAL
and FULL with their own training-only feature and proxy scalers, all present for F3: 34 snapshots each), the
validated training engine, the v1.0.2 numerical validation, the ledger, provenance, preflight, the subprocess
executor and the `FAZ_7B` / `main_experiment` / `dev` scope in `PHASE_SCOPE`.

The frozen plan matches FAZ 7B §4 exactly: E1-TX 28 new runs plus 7 seed-42 reuses, E7-FS 70 new runs (35 LOCAL,
35 FULL), seeds 42, 123, 2026, 3407 and 5678, F3, devices RF/XGBoost CPU and neural CUDA; 25 runs remain for FAZ 8.

## 2. Proposed change (implementation only; no methodological change)

1. **Main campaign kind** (`experiments/main_campaign.py`, registered in `SPEC_BUILDERS` as `FAZ_7B`): the 98
   `dev`/`train` jobs of E1-TX and E7-FS from the frozen plan in frozen plan order (outcome-independent), plus the 7
   reuse references.
2. **Selected configuration resolution**: the configuration recorded in the immutable selection manifest
   (`8d3a07e4…`), with only `in_dim` (and `feature_set` for directional models) set from the frozen feature mapping
   and the job's seed; every other field verified identical to the manifest configuration; resolved hashes recorded.
3. **Dependencies**: `selection:<model>` is satisfied only when the bound selection manifest verifies (self-hash, file
   hash) and the model's status is SELECTED.
4. **Authorisation**: a separate sealed `campaign-authorization/v3` (or `main-campaign/v1`) schema that adds the
   selection-manifest hash, the reuse audit references, the compatibility chain and per-job artifact destinations to
   every v2 binding, leaving existing v2 records and their hashes untouched; maximum 98 training runs.
5. **Reuse registration**: write-once main-slot records for the 7 reuses after re-verifying every reuse condition
   (configuration, identity, populations, feature set, dataset, graph and scaler hashes, checkpoint and prediction
   hashes, alignment, original authorisation, compatibility chain). No copy of historical artifacts, no training fit.
6. **Compatibility chain**: accept a historical freeze record only through an unbroken chain of verified
   compatibility records (v1.0.1 → v1.0.2 → v1.0.3); provenance checks stay enabled.
7. **Aggregation and manifests** (read-only over verified records): main checkpoint manifest, validation threshold
   manifest (policy version, thresholds, achieved FPR and recall, checkpoint and prediction hashes), per-slot metrics,
   per-time-step AP, multi-seed summaries (mean, sample SD, median, min, max), paired seed-level differences,
   RQ6 feature-set summaries (including Kendall rank correlation if specified), gate and profiling summaries.
8. **Acceptance** before any real-data job: synthetic end-to-end FAZ 7B campaign through the production runner and
   CLI with all seven models and TX/LOCAL/FULL, at least one reuse and one new training; negative tests; full
   regression; ≥ 90 % line coverage of new modules; scientific equivalence; compatibility chain; freeze v1.0.3 and
   post-commit verification.

Not included: the optional cross-version audit improvement (E-11; not a blocker), any change to models, training,
optimiser, loss, class weights, checkpoint selection, AP, thresholds, numerical policy, feature mapping, seeds or the
experiment matrix.

## 3. Budget and state

No FAZ 7B job was attempted. Actual research training attempts stay at 142 (pilot 10, HPO 132); the planned budget
stays 265 (FAZ 7B 98 new runs + 7 reuses; FAZ 8 25). No authorisation was created; all earlier authorisations remain
revoked; the final test stays LOCKED (0/1).

## 4. Decision requested

Approve (or modify) amendment v1.0.3 as scoped in §2. On approval: implement, run the acceptance gates, freeze
v1.0.3, verify after commit, then execute FAZ 7B under a new FAZ7B-MAIN authorisation.
