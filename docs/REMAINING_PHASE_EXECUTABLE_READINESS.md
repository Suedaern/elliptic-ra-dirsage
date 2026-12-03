# Remaining-Phase Executable Readiness (FAZ 8–11)

Status: inspection only (FAZ 7B-R1 §15, 2026-11-28, source state of protocol v1.0.3); FAZ 8 section and FAZ 9/10 plan updated in FAZ 8 (protocol v1.0.4); FAZ 9 updated in FAZ 9A (protocol v1.0.5); FAZ 10 plan in FINAL_TEST_EXECUTABLE_READINESS.md §6. Nothing below was
implemented or executed; no locked-test feature, label or graph tensor was accessed. **Executable readiness** means
an end-to-end path from an authorisation through the production runner to registered artifacts exists and has been
exercised; a guard, a CLI stub or an isolated, unit-tested function is not readiness (lesson of E-09 and E-12).

Legend: **IMPLEMENTED** (executable end to end), **PARTIAL** (building blocks exist and are tested; the
campaign path is missing), **MISSING**. Effort: S ≈ ≤ 1 day, M ≈ 1–3 days, L ≈ > 3 days of implementation and
testing (estimates).

## FAZ 8: controlled ablations and development robustness — IMPLEMENTED AND EXECUTED (v1.0.4)

Update 2026-11-28 (FAZ 8): every FAZ 8 blocker above was resolved by amendment v1.0.4 (AMENDMENT_IMPLEMENTATION_v1.0.4,
items R1–R11) and exercised end to end (synthetic CLI campaign, full real-plan dry run, then real execution): E2-TOPO
graphs 1/1, controlled training 25/25, robustness and cost inference (PHASE_8_REPORT.md). The pre-FAZ 8 inventory
table is superseded; it remains in the git history of this file (commit `ae0bfbf`).

## FAZ 9: final test — INFRASTRUCTURE IMPLEMENTED (v1.0.5), NOT EXECUTED

Update 2026-11-29 (FAZ 9A): T1–T7 and T10 are implemented and validated end to end on synthetic data
(FINAL_TEST_EXECUTABLE_READINESS.md, SYNTHETIC_FINAL_TEST_CAMPAIGN.md); the real executable dry run resolves 670/670
evaluations with 130/130 eligible checkpoints and 130/130 thresholds. E-16 is resolved (historical audits). No real
test access, no real test graph, no active real authorisation; the real lock is LOCKED 0/1. FAZ 9B (the single real
campaign) requires separate explicit user approval; commands and parameters: FINAL_TEST_EXECUTION_GUIDE.md and
FINAL_TEST_AUTHORIZATION_POLICY.md (recommended validity 48 h; central runtime ≈ 9.7 h). The pre-FAZ 9A inventory table
and the T1–T10 plan remain in the git history of this file (commit `c8c81b7`).

## FAZ 10: analysis

Status after FAZ 10: implemented in amendment v1.0.6 and executed (PHASE_10_REPORT.md). The table below is the
pre-FAZ 10 inventory, kept for the record.

| Component | Status | Existing module | Missing | Future amendment | Effort |
|---|---|---|---|---|---|
| Method D (estimation-focused) | PARTIAL | `statistics/bootstrap.py` (paired time-step bootstrap), calibration campaign (Phase 6A) | orchestration over final test prediction artifacts | yes | M |
| PF1–PF8 contrasts, paired seed effects | PARTIAL | `statistics/effects.py` (`paired_effect`, `seed_summary`, Holm) | contrast table builder | yes | S–M |
| Temporal bootstrap, block-length sensitivity | PARTIAL | `bootstrap.py`, `randomization.fast_block_bootstrap` (L parameter) | orchestration | with the above | S |
| Exploratory randomization, Holm bookkeeping | PARTIAL | `randomization.randomization_test`, `effects.holm_family` | orchestration | with the above | S |
| Undefined-metric handling | IMPLEMENTED (functions) | `effects.NOT_ESTIMABLE`, excluded snapshots in `evaluate` | – | no | – |
| RDA comparisons | PARTIAL | `rda_bootstrap.paired_rda_bootstrap`, `randomization_test_rda` | orchestration | with the above | S |
| Final aggregate tables and figures | MISSING | – (`visualization` package is empty; phase figures are produced by scratch scripts) | a reproducible analysis entry point | yes | M |

## FAZ 11: reproducibility and paper

Status after FAZ 11: done without a code amendment (PHASE_11_REPORT.md). Release manifest and packaging check:
PUBLIC_RELEASE_CHECKLIST.md and FINAL_REPRODUCIBILITY_GUIDE.md; aggregate exports: `artifacts/analysis/FAZ10/` and
`paper/tables`, `paper/figures` with hash manifests; paper-to-artifact mapping: FINAL_MANUSCRIPT_CLAIM_AUDIT.md. The
table below is the pre-FAZ 8 inventory, kept for the record.

| Component | Status | Existing | Missing | Future amendment | Effort |
|---|---|---|---|---|---|
| Reproducibility manifests | PARTIAL | freeze records, compatibility chain, ledger export, environment fingerprint, REPRODUCIBILITY.md | one consolidated release manifest | yes | S |
| Environment records | IMPLEMENTED | ENVIRONMENT_REPORT.md, environment fingerprint, pinned dependencies | – | no | – |
| Aggregate result exports | PARTIAL | phase metric JSONs (HPO, main manifests) | final export set | yes | S |
| Licence-compliant packaging (CC BY-NC-ND; no data redistribution) | PARTIAL | licence record, git-ignore rules for restricted artifacts | packaging script and check | yes | S |
| IEEE paper result dependencies | MISSING | – | mapping from paper tables to result artifacts | yes | S |

## Summary

- No remaining phase is executable end to end today. FAZ 8 needs at least: rewired training graphs (E2-TOPO),
  `inherits:` configuration resolution and the SP path for ablation training, and an inference campaign kind for
  E5-ROB/S-COST. FAZ 9 needs an authorised test-data loader and a test inference campaign. FAZ 10 needs an analysis
  orchestration entry point. FAZ 11 needs packaging.
- The v1.0.3 infrastructure (campaign kinds, main-campaign authorisation, compatibility chain, threshold and checkpoint
  manifests) is designed to host these kinds, but none of them is registered or tested.
- Recommendation: a single scoped amendment request for FAZ 8 (graphs, inheritance, inference kind) before FAZ 8
  is authorised, with a synthetic end-to-end campaign and a full real-plan dry run as acceptance gates, as done for
  v1.0.3.
