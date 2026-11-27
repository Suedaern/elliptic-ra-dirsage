# Amendment Request: protocol v1.0.2 (round-trip policy and stale pilot-audit check)

Status: **CONDITIONALLY APPROVED and IMPLEMENTED** (FAZ 7A-R2, D-100; AMENDMENT_IMPLEMENTATION_v1.0.2). The original
request text below is kept unchanged. Original status: **REQUESTED, awaiting user approval.** Raised during FAZ 7A-R1 on 2026-11-27. The frozen v1.0.1 source is
unchanged. All campaign results are preserved, nothing was retried, and the campaign authorisation `FAZ7A-HPO`
(`9b5e04e0…`) is still active and unrevoked. Revoking it would block a resume: the ledger already holds this
campaign's attempts, and a new campaign ID cannot account for them without a code change.

## 1. Findings

**F1: the round-trip tolerance stopped the HPO campaign (systemic stop at J125).**
- Job J125 (`HPO-G:ra_dirsage:TX:F2:s42:hpo-ra_dirsage-4`, candidate GNN-C5) trained normally.
- After reloading, its checkpoint parameters were **bitwise identical**. Re-running inference on CUDA nevertheless
  differed from the first inference by up to **1.70e-6**.
- The round-trip tolerance pre-specified in FAZ 6B (D-87, `ROUNDTRIP_ATOL = 1e-6`) was fixed from synthetic
  observations of about 2–5e-8. The v1.0.1 runner treats a breach as an integrity error, which is systemic, so the
  campaign stopped as designed.
- The difference comes from the non-deterministic CUDA scatter summation that D-91 accepted. It is not artifact
  corruption: the checkpoint and prediction files were written and hash-recorded before the check.
- Largest difference among the other 124 completed jobs: 5.9e-7 (Dir-SAGE-G).

| Model | Jobs | Round-trip difference > 1e-7 | > 5e-7 |
|---|---|---|---|
| RF, XGB, MLP | 18 / 24 / 18 | 0 | 0 |
| GraphSAGE | 18 | 5 | 0 |
| Dir-SAGE | 18 | 5 | 0 |
| Dir-SAGE-G | 18 | 9 | 1 |
| RA-DirSAGE | 10 | 4 | 0 |

**F2: the pilot audit's `no_unauthorized_stages` check is stale.**
- It counts every HPO ledger attempt as unauthorised. That rule was written for Phase 6B, before campaign
  authorisations existed.
- With the authorised FAZ 7A attempts in the ledger, `research pilot-audit` reports FAILED. Every check of the pilot
  artifacts themselves still passes.
- The existing test `test_phase6c_cli.py::test_provenance_and_pilot_commands` now fails for this reason. Its
  assertion was **not** weakened.

## 2. Proposed change (implementation only)

1. **Round trip for CUDA neural models.**
   - The integrity requirement stays bitwise-identical reloaded parameters.
   - Inference re-run differences are allowed up to **1e-5** absolute on probabilities and always recorded. This is
     the tolerance TRAINING_ENGINE §7 already uses for numerical equivalence.
   - Above 1e-5, or with non-identical parameters, the job fails.
   - A breach with identical parameters becomes a job-level failure (exit 10), not a systemic one.
   - CPU models (RF, XGBoost) and the MLP keep the exact or 1e-6 behaviour.
2. **Pilot audit.** `no_unauthorized_stages` counts only stages not covered by a sealed v2 campaign authorisation
   whose job allowlist contains the attempt.
3. **Freeze record.** A new freeze record v1.0.2 is written after the commit. The scientific content stays identical,
   and the record is compared with `research freeze-compare`.

## 3. Handling of the campaign (your decision)

- **Resume.** Run the 7 never-attempted RA-DirSAGE jobs (J126 = F2/GNN-C6; J127–J132 = F3/GNN-C1–C6) under the same
  authorisation, after v1.0.2 is frozen and verified.
- **J125**, choose one:
  - **(i)** J125 stays FAILED, as the "no retry" policy requires. Under the frozen rule GNN-C5 (the anchor) is then
    ineligible for RA-DirSAGE, which would select among 5 candidates while the other GNNs had 6. The budget is
    unchanged.
  - **(ii)** One explicitly approved new attempt of J125 under v1.0.2. RA-DirSAGE keeps all 6 candidates. The ledger
    records it as attempt 2 (`retry_of`), giving 133 HPO attempts and 266 training fits against the 265-run plan.
  - **Recommendation: (ii).** It treats the four GNNs equally and is fully disclosed. Choose (i) if the run budget must
    stay at exactly 265 fits.
- **After completion:** selection manifest, reuse audit and closure, exactly as instructed for FAZ 7A.
