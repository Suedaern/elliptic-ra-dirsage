# Phase 8 Report: Controlled Ablation and Structural Robustness (development)

Status: **COMPLETE** (2026-11-28/29, protocol v1.0.4). All results are **DEVELOPMENT / VALIDATION** (F3 validation
steps 29–34); no locked-test feature, label or graph tensor was accessed, no test graph was generated, the final test
lock is LOCKED 0/1, FAZ 9 was not started.

## 1. Sequence

| Step | Result | Evidence |
|---|---|---|
| Initial verification (v1.0.3) | passed; baseline regression 635/635; inventory 1,505 files, 242 attempts | — |
| §3 consistency audit of FAZ 7B | all values reproduce; one inaccurate prose range corrected by record | RESULT_CONSISTENCY_AUDIT_7B.md, ERRATA E-14 |
| Amendment v1.0.4 (implementation only) | items R1–R11 | AMENDMENT_IMPLEMENTATION_v1.0.4.md, ERRATA E-15, D-107 |
| Scientific equivalence | no scientific change; 14/14 semantic categories identical | SCIENTIFIC_EQUIVALENCE_AUDIT_v1.0.4.md |
| Synthetic end-to-end and negative tests | production CLI, infeasible rewiring, refusals | `tests/integration/test_phase8_synthetic.py` |
| Full dry run | 1 / 25 / 540 / 9 operations, 575 unique destinations, 130 slots, no model executed | `phase8-plan-validate` |
| Pre-freeze regression | 679 tests (6 expected adaptations fixed and documented) | ERRATA E-15 |
| Freeze v1.0.4 | `ff0bf224…`; chain 1.0.1 → 1.0.4 verified | PROTOCOL_FREEZE_v1.0.4.md |
| Frozen-state regression | 679/679 passed; ruff, format, mypy, pip check clean | — |
| Execution order recorded | before the first operation (`execution_order.json`, `59f154b8…`) | commit `c416ddf` |
| FAZ8-GRAPH | 1/1 completed; pooled achieved ratio 0.9941 | TOPOLOGY_EXPERIMENT_RESULTS.md |
| FAZ8-CTRL | 25/25 completed, 0 failed | CONTROLLED_ABLATION_RESULTS.md |
| FAZ8-ROB | 540/540 robustness + 9/9 S-COST completed, 0 failed | STRUCTURAL_ROBUSTNESS_RESULTS.md, COMPUTATIONAL_PROFILING_8.md |
| Aggregation, audits, closure | every campaign audited PASSED and closed | `artifacts/manifests/phase8/` |
| Final audit | historical artifacts unchanged, no open attempts, no active authorisation | `artifacts/metrics/phase8/final_audit.json` |

## 2. Authorisations (separate per operation type; all closed and revoked)

| Campaign | Operations | Authorisation (issued sha256) | Completed | Closed |
|---|---|---|---|---|
| FAZ8-GRAPH | 1 graph construction | `fc64df89…` | 1 | 2026-11-28 17:37 UTC |
| FAZ8-CTRL | 25 training | `06a48fdb…` | 25 | 18:04 UTC |
| FAZ8-ROB | 549 inference | `0ed48509…` | 549 | 23:04 UTC |

Historical authorisations keep their original serialized hashes. Unauthorised jobs 0; retries 0.

## 3. Key development findings

- **Topology (E2-TOPO).** Degree-preserving rewiring of the training and validation graphs lowered AP in all seeds
  (GraphSAGE −0.113, Dir-SAGE −0.279); Dir-SAGE's clean advantage over GraphSAGE (5/5 seeds) reverses on rewired
  graphs (0/5).
- **Clean controls.** RA-DirSAGE ≈ Dir-SAGE-G (+0.001), ≈ RI-DirSAGE-G (−0.001), ≈ SP-DirSAGE (+0.009), all with mixed
  signs; learned vs uniform fusion +0.014 (3/5).
- **Robustness.** All 18 perturbation conditions ACHIEVED; all nominal RDA estimable. RA-DirSAGE is not more robust
  than Dir-SAGE or Dir-SAGE-G (higher P1 RDA; lower mean perturbed AP than Dir-SAGE in P1, 5/5). It has lower RDA
  than RI-DirSAGE-G in all seeds under P1 and P2 with a higher mean perturbed AP on average (mixed seed signs), and
  differs little from SP-DirSAGE. Fixed clean thresholds lose their operating point under P2 (FPR at the low-FPR
  threshold 0.020–0.023 at ρ = 0.50 vs target 0.01).
- **Gates.** Changes under P1 are dominated by mechanical masking; under P2 the gates barely move. RA-DirSAGE and
  SP-DirSAGE gate summaries are nearly identical.
- These preserved negative development results do not change the research question, models or protocol.

## 4. Integrity and accounting

- Training attempts: pilot 10 + HPO 132 + main 98 + FAZ 8 25 = **265 / 265**; remaining planned training 0.
- Final checkpoint slots: **130 / 130** valid (FINAL_CHECKPOINT_READINESS.md).
- Numerical validation: 25/25 round trips passed (max 6.4 × 10⁻⁷); no numerical failure.
- Ledger: 817 attempts (816 COMPLETED, 1 historical FAILED HPO attempt); classification PILOT 12, AUTHORIZED_HPO 132,
  AUTHORIZED_MAIN 98, AUTHORIZED_OPERATIONS 575, UNAUTHORIZED 0, UNKNOWN 0.
- Historical artifacts: 1,508 files compared, 0 modified, 0 removed; 2,365 new FAZ 8 files.
- Known limitation: `main-audit` strict authorisation check after the version change (ERRATA E-16; equivalent
  cross-version verification passed).

## 5. Next phase

FAZ 9 (single locked-test campaign) needs the test infrastructure amendment planned in
REMAINING_PHASE_EXECUTABLE_READINESS.md (T1–T10) and explicit user approval. Not started.
