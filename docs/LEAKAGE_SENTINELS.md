# Leakage Sentinels S1–S12

Status: **ALL PASSED on the real development artifacts (Phase 3, 2026-11-26).** Code: `src/elliptic_gnn/graphs/sentinels.py`.
Results: `artifacts/manifests/graphs/leakage_sentinels.json`. Command: `elliptic-gnn graph leakage-check`.
Each sentinel is also exercised by synthetic mutation tests (`tests/unit/test_graphs_phase3.py`), including tests that
make it fail.

| ID | Property | How it is checked (real data) | Result |
|---|---|---|---|
| S1 | Temporal isolation | All snapshots and artifact keys are ≤ 34. Development IDs are intersected with the 67,504-ID locked test list (integrity-only access, audited) | PASS (overlap 0) |
| S2 | Fold isolation | Every scaler's training steps equal the fold's training range; fit-population hash and count equal the training snapshots | PASS |
| S3 | Feature isolation | Stored TX proxies are reproduced from TX columns alone, and they differ from LOCAL-based proxies | PASS |
| S4 | Label isolation | With labels shuffled, the topology, scaler and proxy hashes are unchanged (the label hash changes) | PASS |
| S5 | Validation influence | Validation features shifted by +100 leave the scaler statistics and the training tensors unchanged | PASS |
| S6 | Perturbation isolation | Regenerating after relabelling gives identical P1/P2 edge sets; the generator signature excludes labels, models and results | PASS |
| S7 | Graph integrity | Stored topology hashes equal the construction-time hashes and are unchanged after perturbation generation | PASS |
| S8 | Test access | Graph construction for step 35 and `load_development_data(max_step=35)` are both refused (and audited) | PASS (2/2) |
| S9 | Identifier exclusion | Feature widths are 21/93/165; no column is constant within every snapshot (time-step-like); no column is rank-identical to txId | PASS |
| S10 | Cross-fold cache isolation | Loading an F1 feature artifact under an F3 key raises `StaleCacheError` | PASS |
| S11 | Unknown-label exclusion | No −1 inside labelled masks; labelled = positive ∪ negative | PASS |
| S12 | Proxy-scaler isolation | The stored proxy scaler equals a clean training-only fit and differs from fits that add validation or perturbed values | PASS |

**Limits.**
- The sentinels test the pipeline's own behaviour. They cannot detect leakage that is built into the released features
  (L09 M2/M3), which is handled by the TX policy and the claim scope.
- The application-level controls do not stop a user who reads the raw files directly (TEST_ACCESS_POLICY §1).
