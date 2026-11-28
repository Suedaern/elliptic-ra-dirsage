# Controlled Ablation Results (FAZ 8, clean validation)

**DEVELOPMENT / VALIDATION only** (F3 validation steps 29–34; not test evidence; no significance claims). Sources:
`phase8_summary_FAZ8-CTRL.json` and `controlled_checkpoint_manifest_FAZ8-CTRL.json` (RI-DirSAGE-G, SP-DirSAGE,
uniform Dir-SAGE), `main_development_summary_FAZ7B-MAIN.json` (GraphSAGE, Dir-SAGE, Dir-SAGE-G, RA-DirSAGE; TX);
figure `clean_ablation.png`. Robustness comparisons are in STRUCTURAL_ROBUSTNESS_RESULTS.md; topology in
TOPOLOGY_EXPERIMENT_RESULTS.md.

## 1. Execution

25/25 controlled training jobs completed (0 failed, 0 aborted, 0 retries): E2-TOPO 10, E4-REL 5, E4-SP 5, E-UNI 5;
TX, F3, seeds 42/123/2026/3407/5678, CUDA. Configurations: RI-DirSAGE-G and SP-DirSAGE inherit the selected RA-DirSAGE
configuration (GNN-C6: hidden 128, lr 0.003, dropout 0.2, weight decay 0), uniform Dir-SAGE inherits Dir-SAGE-G
(GNN-C6); only the fields fixed by the model ID differ (proxy mode, fusion). Training policy unchanged (≤ 300 epochs,
patience 25, Adam, weighted BCE, AP-based checkpoint selection). Every checkpoint round trip passed the v1.0.2 policy
(maximum absolute score difference 6.4 × 10⁻⁷ ≤ 10⁻⁵). SP-DirSAGE: every permutation equal to the SP manifest.
Thresholds of the new controls were selected on their own clean validation predictions (frozen policy); E2-TOPO
thresholds on the rewired validation graph.

## 2. Clean validation pooled AP

| Model | Mean | SD | Median | Min | Max | Seeds 42 / 123 / 2026 / 3407 / 5678 |
|---|---|---|---|---|---|---|
| GraphSAGE | 0.7483 | 0.0480 | 0.7362 | 0.7033 | 0.8143 | 0.7074 / 0.7033 / 0.7362 / 0.8143 / 0.7804 |
| Dir-SAGE | 0.7978 | 0.0184 | 0.8035 | 0.7702 | 0.8195 | 0.7702 / 0.8035 / 0.7911 / 0.8195 / 0.8047 |
| Dir-SAGE-G | 0.7800 | 0.0090 | 0.7798 | 0.7687 | 0.7923 | 0.7687 / 0.7746 / 0.7798 / 0.7843 / 0.7923 |
| Uniform Dir-SAGE | 0.7659 | 0.0417 | 0.7764 | 0.6950 | 0.8060 | 0.8060 / 0.7748 / 0.7764 / 0.6950 / 0.7773 |
| RA-DirSAGE | 0.7811 | 0.0196 | 0.7822 | 0.7626 | 0.8121 | 0.7658 / 0.7822 / 0.7830 / 0.8121 / 0.7626 |
| RI-DirSAGE-G | 0.7818 | 0.0227 | 0.7860 | 0.7528 | 0.8086 | 0.7653 / 0.8086 / 0.7528 / 0.7963 / 0.7860 |
| SP-DirSAGE | 0.7725 | 0.0127 | 0.7742 | 0.7536 | 0.7872 | 0.7797 / 0.7872 / 0.7678 / 0.7742 / 0.7536 |

## 3. Seed-paired differences

| Contrast | Mean | SD | Min | Max | Positive seeds | Per seed (42 / 123 / 2026 / 3407 / 5678) |
|---|---|---|---|---|---|---|
| Dir-SAGE − GraphSAGE | +0.0494 | 0.0367 | +0.0051 | +0.1001 | 5/5 | +0.063 / +0.100 / +0.055 / +0.005 / +0.024 |
| Dir-SAGE-G − uniform | +0.0140 | 0.0464 | −0.0373 | +0.0893 | 3/5 | −0.037 / −0.000 / +0.003 / +0.089 / +0.015 |
| RA-DirSAGE − Dir-SAGE-G | +0.0012 | 0.0208 | −0.0298 | +0.0278 | 3/5 | −0.003 / +0.008 / +0.003 / +0.028 / −0.030 |
| RA-DirSAGE − RI-DirSAGE-G | −0.0007 | 0.0245 | −0.0264 | +0.0302 | 3/5 | +0.001 / −0.026 / +0.030 / +0.016 / −0.023 |
| RA-DirSAGE − SP-DirSAGE | +0.0086 | 0.0200 | −0.0139 | +0.0379 | 3/5 | −0.014 / −0.005 / +0.015 / +0.038 / +0.009 |

## 4. Description

- Directionality (Dir-SAGE vs GraphSAGE) is the only clean contrast with a consistent sign (5/5 seeds).
- Learned gating vs masked uniform fusion: mean +0.014 but 3/5 seeds and an SD three times the mean; the uniform
  control's spread is driven by seed 3407, which stopped at epoch 28 (AP 0.695), and seed 42, which ran to the
  300-epoch limit (AP 0.806). No reliable difference in this development design.
- Reliability-aware gating (RA-DirSAGE) is indistinguishable on clean validation from Dir-SAGE-G (+0.001), from the
  reliability-input control RI-DirSAGE-G (−0.001) and from the shuffled-proxy control SP-DirSAGE (+0.009); every
  contrast has mixed signs (3/5). On clean graphs there is no development evidence that aligned reliability proxies
  in the gate add predictive value over the same proxies as inputs or over permuted proxies.
- Together with FAZ 7B (RA-DirSAGE below Dir-SAGE on TX in all five seeds), this is a preserved negative development
  result; the primary research question and the models are unchanged in response.
