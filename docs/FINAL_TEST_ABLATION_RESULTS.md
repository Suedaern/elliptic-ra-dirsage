# Final Test Ablation Results (locked test, TX, clean graph)

**LOCKED TEST — descriptive; no significance claims.** Per-seed paired differences (A − B; seed s of A vs seed s of B).
Figure `test_ablation.png`.

| Contrast (PF where applicable) | Mean | SD | Positive seeds | Per seed 42 / 123 / 2026 / 3407 / 5678 |
|---|---|---|---|---|
| Dir-SAGE − GraphSAGE (PF3) | +0.0939 | 0.0603 | 5/5 | +0.106 / +0.178 / +0.051 / +0.022 / +0.112 |
| Dir-SAGE-G − Dir-SAGE (PF4) | +0.0825 | 0.0882 | 3/5 | +0.191 / −0.013 / +0.132 / +0.106 / −0.003 |
| Dir-SAGE-G − uniform fusion | +0.1568 | 0.0857 | 5/5 | +0.169 / +0.074 / +0.221 / +0.255 / +0.065 |
| RA-DirSAGE − Dir-SAGE-G (PF5) | −0.0564 | 0.1257 | 2/5 | −0.202 / +0.073 / −0.067 / −0.154 / +0.068 |
| RA-DirSAGE − RI-DirSAGE-G (PF6) | +0.0194 | 0.1316 | 3/5 | −0.108 / +0.122 / +0.022 / −0.115 / +0.176 |
| RA-DirSAGE − SP-DirSAGE (PF8) | −0.0685 | 0.0584 | 1/5 | −0.124 / +0.016 / −0.061 / −0.124 / −0.050 |

Absolute values: RA-DirSAGE 0.4072, Dir-SAGE-G 0.4636, RI-DirSAGE-G 0.3878, SP-DirSAGE 0.4756, uniform 0.3068 (SDs in
FINAL_TEST_RESULTS.md).

## Description

- Directionality (Dir-SAGE over GraphSAGE) is positive in every seed, as on validation.
- Learned gating over masked uniform fusion is positive in every seed on the test (+0.157), larger than on validation
  (+0.014, 3/5).
- Reliability-aware gating does not improve on its controls: RA-DirSAGE is below Dir-SAGE-G on average (−0.056, 2/5),
  close to the reliability-input control on average with large seed spread (+0.019, 3/5), and **below the
  shuffled-proxy control in four of five seeds (−0.069)**. In this design, aligned reliability proxies in the gate did
  not help on the test period; the negative result is preserved, and the methodology is unchanged.
- PF3–PF6 and PF8 are evaluated confirmatorily only in FAZ 10.
