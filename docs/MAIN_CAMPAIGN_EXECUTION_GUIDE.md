# Main Campaign Execution Guide (amendment v1.0.3)

All commands are `elliptic-gnn research …`, run from the repository root. Real-data execution needs a user-approved
phase instruction, a verified freeze record and a verified compatibility chain. Implementation:
`experiments/campaign_kinds.py`, `experiments/main_campaign.py`, `training/main_authorization.py`.

## 1. Before a campaign

```text
research freeze-verify                         # must pass (protocol v1.0.3)
research compatibility-chain                   # every transition verified (v1.0.1 -> v1.0.2 -> v1.0.3)
research main-plan-validate --campaign FAZ7B-MAIN
```

`main-plan-validate` resolves the whole main plan without loading data or running a model: 98 training specs (E1-TX
28, E7-FS 70) with their selected configurations, 7 reuse slots and their historical sources, dependencies, devices,
folds, seeds, unique destinations and run keys, and whether every operation fits the authorisation schema.

## 2. Configuration and dependencies

- Configurations come only from the immutable HPO selection manifest (`artifacts/manifests/hpo/
  hpo_selection_FAZ7A-HPO.json`). For LOCAL and FULL only `in_dim` (93, 165), the feature-set identity of directional
  models and the seed differ from the selected configuration; any other difference is refused.
- `selection:<model>` is satisfied only by an authentic manifest (self-hash), a SELECTED and eligible candidate whose
  configuration reproduces its hash, and frozen feature (and, for RA-DirSAGE, proxy) scalers for every authorised
  feature set. `hpo_checkpoint:<model>:F3:s42:selected` is satisfied only by a verified reuse source.

## 3. Authorise (once; never overwritten)

```text
research main-authorize --campaign FAZ7B-MAIN --statement "<user approval>" --reference "<decision>"
```

The `main-campaign-authorization/v1` record binds the freeze record, the chain head, plan, matrix, selection manifest
(self-hash and file hash), selected configuration hashes, source and environment fingerprints, dataset, graph,
scaler and proxy-scaler manifests, every job (configuration hash, device, model, fold, feature set, seed, artifact
destination), the reuse slots (source job, attempt, checkpoint and prediction hashes, original freeze record and
authorisation), the clean validation operations, limits (training runs, reuse registrations) and expiry. Commit the
record before execution (clean-source requirement).

## 4. Execute

```text
research main-dry-run --campaign FAZ7B-MAIN     # guard decisions only
research main-execute --campaign FAZ7B-MAIN     # reuses first, then training jobs, one process each
research main-status --campaign FAZ7B-MAIN
```

- Reuse registration writes a write-once record per slot after re-verifying every reuse condition; it creates no
  training attempt and copies no artifact.
- Training jobs run in allowlist (frozen plan) order through the shared engine: provenance, preflight, ledger,
  campaign context, the fold-parametrised job body, v1.0.2 numerical validation, no retry, no CPU fallback. A systemic
  failure stops the campaign; a second numerical failure stops it for review. A rerun only starts never-attempted jobs.

## 5. After execution

```text
research main-aggregate --campaign FAZ7B-MAIN   # immutable manifests (once)
research main-audit --campaign FAZ7B-MAIN
research main-close --campaign FAZ7B-MAIN
```

`main-aggregate` writes `artifacts/manifests/main/main_checkpoint_manifest_<campaign>.json`,
`validation_threshold_manifest_<campaign>.json` and `main_development_summary_<campaign>.json`. Every logical slot
has exactly one status (COMPLETED, REUSED, FAILED, ABORTED, NEVER_ATTEMPTED, NOT_REGISTERED, INTEGRITY_FAILED);
summaries use seed-level metrics first and mark incomplete groups; threshold entries are bound to the checkpoint and
the canonical validation predictions. The manifests are DEVELOPMENT / VALIDATION results and grant nothing.
