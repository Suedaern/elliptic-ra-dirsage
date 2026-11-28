# Amendment Implementation v1.0.3 (main-development campaign execution)

Status: **IMPLEMENTED** (implementation only). Request: AMENDMENT_REQUEST_v1.0.3.md, approved in the FAZ 7B-R1
instruction (D-105). Amendment record: `configs/protocols/amendment_v1.0.3.yaml`. Freeze: PROTOCOL_FREEZE_v1.0.3.md.

**Scientific methodology changed: NO. Numerical validation policy changed: NO (v1.0.2 policy unchanged).**

## 1. Blockers resolved (ERRATA E-12)

| # | Blocker | Resolution |
|---|---|---|
| B1 | No FAZ 7B campaign kind | `experiments/campaign_kinds.py`: a registry of `CampaignKind` records (phase, stage, scope, authorisation schema, spec builder, configuration source, operations, experiments, dependency kinds, selection campaign, reuse, active). `campaign_runner.SPEC_BUILDERS` is derived from it. FAZ_7A and FAZ_7B are registered; no future phase is active |
| B2 | No `selected:<model>` resolution | `main_campaign.adapt_selected_config`: the manifest configuration must reproduce its recorded hash; only `in_dim` (TX 21, LOCAL 93, FULL 165), the directional `feature_set` and the seed may change (`verify_adaptation` refuses everything else) |
| B3 | `selection:<model>` never satisfied | `main_campaign.satisfied_dependencies`: authentic manifest, SELECTED and eligible candidate, reproducible configuration hash, frozen feature/proxy scalers for every authorised feature set; reuse dependencies only from verified sources. The guard also binds the manifest self-hash and file hash, the scaler manifests and the selected configuration hashes |
| B4 | No authorisation binding | `training/main_authorization.py`: separate sealed `main-campaign-authorization/v1` schema and `MainCampaignGuard`; v1/v2/continuation records untouched |
| B5 | No reuse registration | `main_campaign.register_reuse`: write-once `main-reuse-record/v1` after every reuse condition is re-verified; no training attempt, no artifact copy |
| B6 | Single-step cross-version acceptance | `cross_version.compatibility_chain`: every compatibility record is verified on its own (self-hash, both freeze records, supersession, amendment bound by the newer record, scientific equivalence, byte-identical scientific semantics between the two freeze commits); missing links, corrupted records, cycles and branching chains fail. Generic record builder (not tied to version numbers). The reuse audit and the FAZ 7A campaign audit accept earlier records through the verified chain, so historical audits need no new authorisation |
| B7 | No aggregation | `main_campaign.aggregate_main` / `write_main_manifests`: immutable main checkpoint, validation threshold and development summary manifests; exactly one status per logical slot; seed-level metrics first (`statistics.effects.seed_summary`, `paired_effect`); RQ6 differences, rankings and Kendall's tau (SAP §8a, point estimate); time-step AP; profiling; gate diagnostics |

Also changed: `pilot_audit` and `cross_version.classify_ledger_attempts` classify DEV attempts by their main-campaign
authority (AUTHORIZED_MAIN); `freeze.py` writes v1.0.3 and binds the HPO selection manifest (`bound_artifacts`);
CLI commands `main-plan-validate`, `main-authorize`, `main-dry-run`, `main-register-reuse`, `main-execute`,
`main-run`, `main-status`, `main-audit`, `main-aggregate`, `main-close`, `compatibility-chain`; sentinels F21–F24.

Unchanged: models, training engine, adapter, graphs, data, seeds, metrics, thresholds, selection rule, candidates,
numerical validation, plan and every policy (SCIENTIFIC_EQUIVALENCE_AUDIT_v1.0.3.md).

## 2. Acceptance evidence

- Synthetic main campaign through the CLI and the production runner (SYNTHETIC_MAIN_CAMPAIGN_VALIDATION.md).
- Negative integration tests (same document) and unit tests (`test_main_campaign_unit.py`, chain refusals).
- Full real-plan dry run: 98 training specs, 7 eligible reuses, 105 logical slots, all dependencies satisfied, the
  whole plan representable in the authorisation schema (no model executed).
- Quality gates and coverage: PHASE_7B_R1_REPORT.md.
