# Main Development Results (FAZ 7B)

**DEVELOPMENT / VALIDATION.** F3 (training steps 1–28, validation steps 29–34); the test period (35–49) stayed locked.
These are validation results from a single fold: not test evidence, not independent generalisation estimates, and
no statistical significance or equivalence is claimed. Seeds are not independent node-level observations; snapshots
are not independent either. Source: immutable manifest
`artifacts/manifests/main/main_development_summary_FAZ7B-MAIN.json` (`cd302dd4…`); per-seed table
`artifacts/metrics/phase7b/main_seed_table.json`; figures in `artifacts/metrics/phase7b/figures/`.

## 1. Campaign

- 105 logical slots, all eligible: 98 newly trained (E1-TX 28, E7-FS 70) and 7 reused seed-42 TX/F3 HPO checkpoints
  (6 trained under v1.0.1, 1 under v1.0.2, accepted through the verified compatibility chain). Exactly one result per
  slot; 0 failed, 0 aborted, 0 never attempted, 0 retries, 0 numerical failures.
- Configurations from the selection manifest (`8d3a07e4…`): RF-C3, XGB-C2, MLP-C6, GNN-C6 for the four GNNs. LOCAL
  (93) and FULL (165) differ only in the input dimension (and the directional feature-set identity); no secondary HPO.
- Validation population per slot: 19,736 nodes, 4,687 labelled (unknown nodes excluded from metrics: 15,049); no
  validation snapshot excluded.
- Primary aggregation: metrics per seed, then mean, sample SD, median, min, max. No ensemble metric is reported.

## 2. Results by feature set (pooled validation AP per seed; summaries over the five seeds)

### TX (primary)

| Model | s42 | s123 | s2026 | s3407 | s5678 | Mean | SD | Median | Min | Max | Macro AP | ROC-AUC | F1* | Precision* | Recall* | MCC* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RF | 0.6063 | 0.6064 | 0.6205 | 0.6138 | 0.6174 | **0.6129** | 0.0064 | 0.6138 | 0.6063 | 0.6205 | 0.592 | 0.792 | 0.605 | 0.726 | 0.520 | 0.539 |
| XGBoost | 0.6920 | 0.6347 | 0.7309 | 0.5812 | 0.5465 | **0.6371** | 0.0761 | 0.6347 | 0.5465 | 0.7309 | 0.609 | 0.845 | 0.636 | 0.579 | 0.718 | 0.543 |
| MLP | 0.6640 | 0.5281 | 0.5307 | 0.4978 | 0.6773 | **0.5796** | 0.0842 | 0.5307 | 0.4978 | 0.6773 | 0.555 | 0.831 | 0.629 | 0.645 | 0.625 | 0.546 |
| GraphSAGE | 0.7074 | 0.7033 | 0.7362 | 0.8143 | 0.7804 | **0.7483** | 0.0480 | 0.7362 | 0.7033 | 0.8143 | 0.645 | 0.895 | 0.717 | 0.728 | 0.711 | 0.649 |
| Dir-SAGE | 0.7702 | 0.8035 | 0.7911 | 0.8195 | 0.8047 | **0.7978** | 0.0184 | 0.8035 | 0.7702 | 0.8195 | 0.667 | 0.905 | 0.748 | 0.838 | 0.676 | 0.700 |
| Dir-SAGE-G | 0.7687 | 0.7746 | 0.7798 | 0.7843 | 0.7923 | **0.7800** | 0.0090 | 0.7798 | 0.7687 | 0.7923 | 0.687 | 0.921 | 0.726 | 0.790 | 0.672 | 0.669 |
| RA-DirSAGE | 0.7658 | 0.7822 | 0.7830 | 0.8121 | 0.7626 | **0.7811** | 0.0196 | 0.7822 | 0.7626 | 0.8121 | 0.664 | 0.915 | 0.729 | 0.804 | 0.670 | 0.675 |

### LOCAL (secondary)

| Model | s42 | s123 | s2026 | s3407 | s5678 | Mean | SD | Median | Min | Max | Macro AP | ROC-AUC | F1* | Precision* | Recall* | MCC* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RF | 0.9872 | 0.9869 | 0.9867 | 0.9866 | 0.9867 | **0.9868** | 0.0002 | 0.9867 | 0.9866 | 0.9872 | 0.965 | 0.995 | 0.952 | 0.972 | 0.934 | 0.941 |
| XGBoost | 0.9744 | 0.9784 | 0.9744 | 0.9788 | 0.9739 | **0.9760** | 0.0024 | 0.9744 | 0.9739 | 0.9788 | 0.950 | 0.994 | 0.925 | 0.966 | 0.888 | 0.909 |
| MLP | 0.9629 | 0.5922 | 0.9680 | 0.9664 | 0.9698 | **0.8919** | 0.1675 | 0.9664 | 0.5922 | 0.9698 | 0.845 | 0.935 | 0.864 | 0.889 | 0.846 | 0.836 |
| GraphSAGE | 0.9698 | 0.9719 | 0.9745 | 0.9751 | 0.9690 | **0.9721** | 0.0027 | 0.9719 | 0.9690 | 0.9751 | 0.870 | 0.990 | 0.924 | 0.926 | 0.922 | 0.905 |
| Dir-SAGE | 0.9730 | 0.9702 | 0.9693 | 0.9764 | 0.9766 | **0.9731** | 0.0034 | 0.9730 | 0.9693 | 0.9766 | 0.914 | 0.989 | 0.920 | 0.941 | 0.900 | 0.901 |
| Dir-SAGE-G | 0.9619 | 0.9670 | 0.9686 | 0.9699 | 0.9586 | **0.9652** | 0.0048 | 0.9670 | 0.9586 | 0.9699 | 0.888 | 0.987 | 0.912 | 0.923 | 0.902 | 0.891 |
| RA-DirSAGE | 0.9723 | 0.9622 | 0.9735 | 0.9733 | 0.9693 | **0.9701** | 0.0047 | 0.9723 | 0.9622 | 0.9735 | 0.905 | 0.988 | 0.920 | 0.935 | 0.905 | 0.901 |

### FULL (secondary)

| Model | s42 | s123 | s2026 | s3407 | s5678 | Mean | SD | Median | Min | Max | Macro AP | ROC-AUC | F1* | Precision* | Recall* | MCC* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RF | 0.9857 | 0.9865 | 0.9862 | 0.9873 | 0.9868 | **0.9865** | 0.0006 | 0.9865 | 0.9857 | 0.9873 | 0.971 | 0.995 | 0.961 | 0.987 | 0.936 | 0.952 |
| XGBoost | 0.9812 | 0.9816 | 0.9821 | 0.9813 | 0.9816 | **0.9816** | 0.0004 | 0.9816 | 0.9812 | 0.9821 | 0.971 | 0.996 | 0.953 | 0.972 | 0.934 | 0.942 |
| MLP | 0.9323 | 0.9188 | 0.8830 | 0.9314 | 0.9219 | **0.9175** | 0.0202 | 0.9219 | 0.8830 | 0.9323 | 0.826 | 0.978 | 0.870 | 0.899 | 0.843 | 0.840 |
| GraphSAGE | 0.9590 | 0.9623 | 0.9614 | 0.9629 | 0.9706 | **0.9632** | 0.0044 | 0.9623 | 0.9590 | 0.9706 | 0.885 | 0.988 | 0.923 | 0.921 | 0.926 | 0.904 |
| Dir-SAGE | 0.9606 | 0.9625 | 0.9682 | 0.9662 | 0.9698 | **0.9654** | 0.0038 | 0.9662 | 0.9606 | 0.9698 | 0.876 | 0.988 | 0.916 | 0.915 | 0.917 | 0.895 |
| Dir-SAGE-G | 0.9374 | 0.9408 | 0.9092 | 0.9460 | 0.9247 | **0.9316** | 0.0148 | 0.9374 | 0.9092 | 0.9460 | 0.839 | 0.982 | 0.887 | 0.875 | 0.900 | 0.859 |
| RA-DirSAGE | 0.9455 | 0.9432 | 0.9574 | 0.9322 | 0.9523 | **0.9461** | 0.0096 | 0.9455 | 0.9322 | 0.9574 | 0.858 | 0.986 | 0.908 | 0.904 | 0.912 | 0.885 |

\* at the validation-selected F1 threshold (same validation data; optimistic).

### RA-DirSAGE seed-paired AP differences (RA-DirSAGE minus comparator; mean, SD over 5 seeds, share of seeds with the majority sign)

| Feature set | GraphSAGE | Dir-SAGE | Dir-SAGE-G | RF | XGBoost | MLP |
|---|---|---|---|---|---|---|
| TX | +0.0328 (SD 0.0411; 60%) | -0.0167 (SD 0.0157; 100%) | +0.0012 (SD 0.0208; 60%) | +0.1682 (SD 0.0200; 100%) | +0.1441 (SD 0.0808; 100%) | +0.2016 (SD 0.1019; 100%) |
| LOCAL | -0.0019 (SD 0.0046; 60%) | -0.0030 (SD 0.0050; 80%) | +0.0049 (SD 0.0063; 80%) | -0.0167 (SD 0.0048; 100%) | -0.0059 (SD 0.0061; 100%) | +0.0783 (SD 0.1631; 80%) |
| FULL | -0.0171 (SD 0.0097; 100%) | -0.0193 (SD 0.0088; 100%) | +0.0145 (SD 0.0240; 80%) | -0.0404 (SD 0.0099; 100%) | -0.0355 (SD 0.0093; 100%) | +0.0286 (SD 0.0280; 100%) |

### Feature-set differences per model (mean of seed-paired AP differences; SD)

| Model | TX − LOCAL | TX − FULL | LOCAL − FULL |
|---|---|---|---|
| RF | -0.3739 (0.0066) | -0.3736 (0.0062) | +0.0003 (0.0008) |
| XGBoost | -0.3389 (0.0768) | -0.3445 (0.0759) | -0.0056 (0.0025) |
| MLP | -0.3123 (0.1598) | -0.3379 (0.0801) | -0.0256 (0.1696) |
| GraphSAGE | -0.2237 (0.0472) | -0.2149 (0.0459) | +0.0088 (0.0060) |
| Dir-SAGE | -0.1753 (0.0172) | -0.1677 (0.0168) | +0.0077 (0.0043) |
| Dir-SAGE-G | -0.1852 (0.0110) | -0.1516 (0.0192) | +0.0336 (0.0150) |
| RA-DirSAGE | -0.1890 (0.0192) | -0.1650 (0.0271) | +0.0240 (0.0105) |

Rankings by mean AP: TX: Dir-SAGE > RA-DirSAGE > Dir-SAGE-G > GraphSAGE > XGBoost > RF > MLP; LOCAL: RF > XGBoost > Dir-SAGE > GraphSAGE > RA-DirSAGE > Dir-SAGE-G > MLP; FULL: RF > XGBoost > Dir-SAGE > GraphSAGE > RA-DirSAGE > Dir-SAGE-G > MLP

Kendall's τ between rankings (7 models; descriptive point estimates): LOCAL-FULL +1.000, TX-FULL -0.048, TX-LOCAL -0.048

### Validation time-step AP (mean over seeds)

| Model / feature set | 29 | 30 | 31 | 32 | 33 | 34 |
|---|---|---|---|---|---|---|
| RF / TX | 0.653 | 0.774 | 0.382 | 0.787 | 0.290 | 0.667 |
| XGBoost / TX | 0.708 | 0.726 | 0.406 | 0.756 | 0.437 | 0.620 |
| MLP / TX | 0.646 | 0.634 | 0.338 | 0.773 | 0.394 | 0.546 |
| GraphSAGE / TX | 0.836 | 0.842 | 0.412 | 0.802 | 0.373 | 0.608 |
| Dir-SAGE / TX | 0.929 | 0.901 | 0.449 | 0.824 | 0.304 | 0.597 |
| Dir-SAGE-G / TX | 0.859 | 0.863 | 0.443 | 0.833 | 0.555 | 0.570 |
| RA-DirSAGE / TX | 0.870 | 0.845 | 0.425 | 0.828 | 0.450 | 0.567 |
| RF / LOCAL | 0.990 | 0.975 | 0.981 | 0.999 | 0.884 | 0.963 |
| XGBoost / LOCAL | 0.985 | 0.944 | 0.904 | 0.995 | 0.917 | 0.956 |
| MLP / LOCAL | 0.892 | 0.877 | 0.844 | 0.933 | 0.774 | 0.747 |
| GraphSAGE / LOCAL | 0.992 | 0.925 | 0.932 | 0.993 | 0.578 | 0.800 |
| Dir-SAGE / LOCAL | 0.989 | 0.948 | 0.951 | 0.988 | 0.781 | 0.826 |
| Dir-SAGE-G / LOCAL | 0.984 | 0.943 | 0.935 | 0.987 | 0.758 | 0.718 |
| RA-DirSAGE / LOCAL | 0.986 | 0.938 | 0.937 | 0.990 | 0.782 | 0.796 |
| RF / FULL | 0.988 | 0.977 | 0.970 | 0.999 | 0.911 | 0.983 |
| XGBoost / FULL | 0.989 | 0.980 | 0.928 | 0.998 | 0.943 | 0.990 |
| MLP / FULL | 0.986 | 0.929 | 0.771 | 0.930 | 0.719 | 0.624 |
| GraphSAGE / FULL | 0.991 | 0.934 | 0.913 | 0.978 | 0.744 | 0.750 |
| Dir-SAGE / FULL | 0.993 | 0.956 | 0.912 | 0.975 | 0.740 | 0.679 |
| Dir-SAGE-G / FULL | 0.980 | 0.937 | 0.805 | 0.960 | 0.750 | 0.605 |
| RA-DirSAGE / FULL | 0.982 | 0.949 | 0.914 | 0.968 | 0.764 | 0.570 |

## 3. Reading (descriptive only)

- **TX (primary).** The GNNs are above the tabular baselines on mean AP. Dir-SAGE has the highest mean (0.798);
  RA-DirSAGE (0.781) is below Dir-SAGE in all five seed pairs (mean −0.017) and about equal to Dir-SAGE-G (0.780;
  mean +0.001, three of five seeds higher). These are preserved as negative results; RA-DirSAGE was not modified.
- **LOCAL and FULL (secondary).** All models reach much higher AP; RF and XGBoost rank first and the GNN differences
  are small. The feature sets differ in information content, dimensionality and potential leakage exposure (address
  aggregates); the differences are not a measurement of leakage (FEATURE_SET_SENSITIVITY.md).
- **Seed variability** is large for XGBoost and the MLP on TX (SD 0.076 and 0.084) and for the MLP on LOCAL (one seed
  at 0.592); it is small for RF and the directional models.
- Validation step 31 and 33 are hard for every model on TX; the per-step profile is descriptive (steps are not
  independent).

## 4. What these results are not

- Not test results; FAZ 9 is the only test evaluation and has not started.
- Threshold-dependent metrics use thresholds selected on the same validation data (optimistic).
- No hypothesis test was run; the frozen Method D analysis belongs to FAZ 10.
