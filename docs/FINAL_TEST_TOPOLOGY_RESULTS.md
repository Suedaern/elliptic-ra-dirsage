# Final Test Topology Results (E2-TOPO, locked test)

**LOCKED TEST — descriptive.** E2-TOPO checkpoints (trained and validated on the rewired development graphs) were
evaluated on the test graphs rewired with the same frozen rule (RQ1(b), SRP §13, D-93): `perturbation_rng(404, 'P2',
1.0, t)`, target 1.0, 100 × |E_t| attempts, one shared realisation. Figure `test_e2_topology.png`.

## 1. E2 test graphs

15/15 snapshots generated; every invariant holds (in- and out-degree per node, node identity, feature alignment, edge
count, no self loops or duplicates, snapshot boundaries); pooled edge-weighted replaced fraction **0.9909** (per
snapshot 0.982–0.996). No snapshot reached exactly 1.0, so all 15 are `BELOW_TARGET` (frozen policy: reported, not a
failure); manifest `e2_test_manifest.json` (`0dd4cee2…`). No 100 % rewiring is claimed.

## 2. Results (TX, pooled AP)

| Model | Real test graph mean (SD) | E2 rewired test graph mean (SD) | Real − rewired (per seed) | Positive seeds |
|---|---|---|---|---|
| GraphSAGE | 0.2872 (0.0633) | 0.3333 (0.0252) | −0.046 | 1/5 |
| Dir-SAGE | 0.3811 (0.0370) | 0.2567 (0.0356) | +0.124 | 5/5 |

Seed-level differences (real − rewired) are in `final_test_tables.json` (`e2_topology`).

## 3. Description

- Dir-SAGE performs better on the real topology than its rewired counterpart in all five seeds (+0.124 on average),
  as on validation (FAZ 8: −0.28 for rewired).
- GraphSAGE does **not**: its rewired counterpart is higher on average (−0.046 real − rewired; 1/5 seeds favour the
  real graph). On validation the real graph was better for GraphSAGE in every seed (FAZ 8: −0.11 for rewired). This is
  the PF2 contrast; its confirmatory evaluation (paired time-step bootstrap, Holm) is FAZ 10.
- The E2 models also behave very differently at the fixed 0.5 threshold (Dir-SAGE rewired FPR 0.39), see
  FINAL_TEST_THRESHOLD_RESULTS.md.
