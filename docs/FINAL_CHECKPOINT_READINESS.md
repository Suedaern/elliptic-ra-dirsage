# Final Checkpoint Readiness (after FAZ 8)

Status: 2026-11-28, protocol v1.0.4. **All 130 final checkpoint slots of the frozen design are filled with valid,
hash-bound development checkpoints and frozen validation thresholds.** No test data was accessed; nothing here is a
test result. FAZ 9 is not authorised.

## 1. Slot count against the frozen design

The frozen final-checkpoint policy (`final_checkpoint_policy`: selected configuration per model, F3, train 1–28,
validation 29–34, validation-only checkpoint and threshold selection, no retraining on 1–34, no test-driven
adaptation, no pilot reuse) and the experiment matrix (EXPERIMENT_MATRIX.md: "Final eligible checkpoints … → 130";
locked-test inference 130 clean + 540 perturbed = 670) define:

| Group | Design | Valid | Source manifest |
|---|---|---|---|
| TX main (7 models × 5 seeds; 7 seed-42 reuses) | 35 | 35 | `main_checkpoint_manifest_FAZ7B-MAIN.json` (`af0e1ad5…`) |
| LOCAL main (7 × 5) | 35 | 35 | same |
| FULL main (7 × 5) | 35 | 35 | same |
| E2-TOPO (GraphSAGE, Dir-SAGE × 5; rewired topology) | 10 | 10 | `controlled_checkpoint_manifest_FAZ8-CTRL.json` (`d69ae4ec…`) |
| E4-REL RI-DirSAGE-G × 5 | 5 | 5 | same |
| E4-SP SP-DirSAGE × 5 | 5 | 5 | same |
| E-UNI uniform Dir-SAGE × 5 | 5 | 5 | same |
| **Total** | **130** | **130** | |

Thresholds: FAZ 7B slots in `validation_threshold_manifest_FAZ7B-MAIN.json` (`e5aff358…`, 105/105 bound to their
checkpoints); FAZ 8 controls in `controlled_threshold_manifest_FAZ8-CTRL.json` (`cffb799f…`, 25/25, low-FPR status OK
for all). E2-TOPO thresholds were selected on the rewired validation graph (E2 validation policy).

## 2. Budget

| Phase | Training attempts |
|---|---|
| Pilot | 10 |
| HPO | 132 |
| Main development | 98 (+ 7 reuses, not training) |
| FAZ 8 controlled training | 25 (25 completed, 0 failed, 0 aborted, 0 never attempted) |
| **Total** | **265 / 265**; remaining planned training **0** |

Inference (549 development evaluations) and the E2-TOPO graph construction do not count as training.

## 3. Readiness for FAZ 9 (inputs only)

- Checkpoint dependencies of the 670 locked-test evaluations: 130 clean (one per slot) and 540 perturbed (the six
  robustness models × 5 seeds × P1/P2 × 3 levels × 3 seeds, on TX slots) are all resolvable to verified checkpoints.
- The E2-TOPO models are defined on rewired graphs; their test evaluation needs the E2 test graph policy (test-period
  rewiring under the test authorisation; REMAINING_PHASE_EXECUTABLE_READINESS.md).
- Executable gaps for FAZ 9 (test data adapter, test graphs, test inference campaign) are listed and planned in
  REMAINING_PHASE_EXECUTABLE_READINESS.md; they are not implemented under the FAZ 8 authorisation.
