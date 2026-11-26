# Evaluation Metrics (Phase 4 implementation of STATISTICAL_ANALYSIS_PLAN §1–§3)

Code: `src/elliptic_gnn/evaluation/metrics.py`. Positive class = illicit (1).

## 1. Input validation

Labels and scores must:

- have equal shape and be non-empty;
- have labels in {−1, 0, 1};
- have finite scores;
- have probabilities in [0, 1] when probabilities are required.

Unknown labels (−1) are filtered out **explicitly** before every metric.

## 2. Metrics

| Metric | Definition |
|---|---|
| AP (primary) | `sklearn.metrics.average_precision_score` (step-wise precision–recall sum; **not** trapezoidal PR-AUC) on scores |
| ROC-AUC | `sklearn.metrics.roc_auc_score` on scores |
| Confusion matrix | TN, FP, FN, TP at "predict illicit iff probability ≥ τ" |
| Precision, recall, illicit F1, FPR, MCC, balanced accuracy | standard definitions from the confusion matrix |
| FP per 1,000 licit | 1000 · FP / (FP + TN) |

AP, ROC-AUC, F1, MCC, precision, recall and balanced accuracy are tested for equality with scikit-learn on random
inputs that include unknown rows.

## 3. Undefined values

An undefined value is **NaN, never 0**:

- AP and ROC-AUC with an empty or single-class labelled set;
- precision without positive predictions;
- recall without positives;
- MCC with a zero denominator;
- balanced accuracy when one class is missing.

## 4. Aggregation (`evaluate`)

`EvaluationReport` reports separately:

- pooled AP and ROC-AUC over all labelled nodes;
- **macro AP**: the mean of per-snapshot AP over snapshots where AP is defined;
- the per-snapshot AP values;
- excluded snapshots with their reason ("single class", "no labelled nodes");
- the labelled and unknown counts;
- threshold metrics for each supplied threshold (default, F1-optimal, low-FPR).

Pooled and macro AP are never mixed. The primary analysis uses pooled AP (STATISTICAL_ANALYSIS_PLAN §2).

## 5. Self-check

`elliptic-gnn metrics validate` runs 8 known-value checks:

- equality with scikit-learn for AP, ROC-AUC, F1 and MCC;
- confusion-matrix sum;
- single-class AP = NaN;
- AP([1, 0, 1, 0] ranked) = 0.8333;
- a feasible low-FPR threshold with validation FPR ≤ 0.01.
