# Final Test Gate Diagnostics (locked test)

**LOCKED TEST — descriptive.** Fusion weights are not causal explanations; reliability proxies are not verified measures
of neighbour reliability. 405 gated records (Dir-SAGE-G, RA-DirSAGE, RI-DirSAGE-G, SP-DirSAGE; clean, E5-ROB and the
LOCAL / FULL slots), two layers each; per record: channel means, medians, SDs, availability-conditioned means,
normalised entropy, saturation, masking and isolated-node checks, identifiable by model seed, feature set, graph
condition, perturbation seed and level (run records; layer-1 summaries in `final_test_tables.json`).

## 1. Integrity

405/405 records valid: masked channels exactly 0, weights in [0, 1], weight sums 1 within numerical precision, finite,
isolated nodes self only, masks equal to the active graph's availability.

## 2. Layer-1 means (TX; clean test graph and ρ = 0.50)

| Model | Clean entropy / self | P1 0.50 entropy / self | P2 0.50 entropy / self |
|---|---|---|---|
| Dir-SAGE-G | 0.502 / 0.728 | 0.513 / 0.836 | 0.495 / 0.738 |
| RA-DirSAGE | 0.676 / 0.506 | 0.693 / 0.695 | 0.673 / 0.510 |
| RI-DirSAGE-G | 0.612 / 0.531 | 0.634 / 0.720 | 0.611 / 0.540 |
| SP-DirSAGE | 0.678 / 0.533 | 0.692 / 0.706 | 0.675 / 0.536 |

## 3. Description

As on validation: P1 raises the self-channel weight through mechanical masking (lost incoming / outgoing channels); P2
leaves availability unchanged and the gates almost unchanged; RA-DirSAGE and SP-DirSAGE have nearly identical gate
summaries. Compared with validation, the test-period gates are slightly lower in entropy (Dir-SAGE-G 0.61 → 0.50,
RA-DirSAGE 0.75 → 0.68) and put more weight on the self channel (Dir-SAGE-G 0.65 → 0.73).
