# Amendment v1.0.1: Implementation Record

Request: AMENDMENT_REQUEST_v1.0.1. Approval: FAZ 7A-R1 instruction, 2026-11-27 (option A approved; options B and C
rejected; ERRATA E-09 acknowledged). Decision D-98. Amendment record: `configs/protocols/amendment_v1.0.1.yaml`.
Freeze record: PROTOCOL_FREEZE_v1.0.1.

## 1. What was added or changed (implementation only)

| File | Change |
|---|---|
| `experiments/campaign_runner.py` (new) | Generic campaign engine. **Job spec:** campaign ID, execution number, plan job, candidate ID, exact configuration. **Live identity:** freeze record, plan, matrix, source and environment fingerprints, dataset, graph and partition hashes. **Ledger context per campaign.** **v2 authorisation create and close.** **Fold-parametrised job body:** any development fold and feature set; the training itself is the frozen `model.fit`. **Child job function** and **sequential parent executor:** one process per job, 7,200 s limit, never-attempted jobs only, exit code cross-checked against the ledger. **Status** |
| `experiments/hpo_campaign.py` (new) | FAZ 7A spec builder: the 132 plan jobs in frozen plan order, with frozen candidate IDs and configurations. Executable readiness of all 132 jobs without execution. Aggregation from the ledger with re-verified checkpoint and prediction hashes. Writer for the immutable selection manifest (frozen rule unchanged). Reuse audit of the 7 seed-42 F3 checkpoints. Campaign audit |
| `training/campaign_authorization.py` | Schema `campaign-authorization/v2`. Mandatory: campaign ID, matrix hash, source fingerprint, environment fingerprint, approval reference, and per-job model, fold, feature set and seed maps. The guard refuses legacy v1 records (LEGACY_SCHEMA), checks MATRIX_HASH, SOURCE_FINGERPRINT, ENVIRONMENT and JOB_BINDING, and refuses a context that lacks a binding. v1 records remain readable for audit |
| `infrastructure/ledger.py` | `record_context`: an append-only campaign-context event per attempt; SQLite triggers forbid edits |
| `config/freeze.py` | v1.0.1 record: scientific version 1.0.0, amendment record, hashes of the implementation files, supersedes r2 and v1.0.0; `compare_freeze_records` |
| `cli/main.py` | `research campaign-plan-validate`, `campaign-authorize`, `campaign-dry-run`, `campaign-execute`, `campaign-run`, `campaign-status`, `campaign-audit`, `hpo-select`, `reuse-audit`, `campaign-close`, `freeze-compare` |
| `training/freeze_sentinels.py` | v2 fixtures; new sentinels F14 (legacy refused), F15 (mandatory bindings fail closed), F16 (per-job binding) |
| `scripts/validate_docs.py`, `.gitignore` | Validator checks against the v1.0.1 record; `artifacts/campaigns/` is git-ignored |

**Unchanged:**
- `src/elliptic_gnn/models` (architecture fingerprint identical), including the adapter;
- the historical pilot runner and every pilot artifact;
- all scientific protocol files (SCIENTIFIC_EQUIVALENCE_AUDIT).

## 2. Design notes

- **Grant-gated loading.** The runner loads development artifacts through the existing grant-gated adapter purpose,
  historically named `pilot`. It means "development load only inside an active grant for exactly this fold, feature
  set, dataset and graph root"; a campaign grant has the same contract. The adapter was not modified.
- **Fold checks per job:**
  - training and validation steps equal the frozen policy folds;
  - all steps are below 35;
  - training and validation populations are disjoint;
  - the feature and proxy scalers are fitted on exactly the fold's training snapshots;
  - the approved TX columns are used, with no transaction-ID or time column.

  Any failure is an integrity error, which is systemic and stops the campaign.
- **Device policy.** The actual device is recorded. A CUDA job that ran elsewhere, or an XGBoost job that left the CPU,
  raises an integrity error; there is no fallback.
- **Execution control.** Before every job, the runner checks provenance (clean source and configuration; approved
  runtime paths only). Failures are classified as before: job-level (exit 10) or systemic (exit 20). There is no
  retry. Resume starts never-attempted jobs only.
