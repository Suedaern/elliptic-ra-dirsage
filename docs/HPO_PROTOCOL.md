# HPO Protocol (FROZEN, protocol v1.0.0)

Decisions D-04, D-18, D-56, D-89 and D-90. Machine-readable versions: `configs/protocols/protocol_policies_v1.0.0.yaml`
(sections `training_limits` and `hpo_selection`) and `configs/experiments/hpo_candidates_final.yaml`. Implementation:
`elliptic_gnn.experiments.hpo_selection.select_configuration` and `experiments.hpo_candidates.config_for_ref`. HPO
starts only in FAZ 7A under a campaign authorisation (RESEARCH_EXECUTION_POLICY §9).

## 1. Rolling-origin folds (TX, seed 42)

| Fold | Training snapshots | Validation snapshots |
|---|---|---|
| F1 | 1–16 | 17–22 |
| F2 | 1–22 | 23–28 |
| F3 | 1–28 | 29–34 |

Each candidate is trained once per fold, 132 fits in total (HPO_CANDIDATE_MATRIX). Steps 35–49 are never read.

## 2. Training limits (D-56)

| Family | Limits |
|---|---|
| Neural | max_epochs 300, patience 25, min_delta 0 |
| XGBoost | at most 2,000 boosting rounds, patience 50, exact scikit-learn AP early stopping (D-63); prediction uses trees 0–best |
| RF | 500 trees, no early stopping |

**Neural details.**
- Checkpoint selection uses the pooled validation AP of the fold.
- Improvement means AP > best + min_delta; ties keep the earlier epoch.
- The best state is restored at the end of training.
- Epochs and patience are fixed for all candidates; they are not search dimensions.

**Common to all families.** Class weights come from training labels only. The coupled-L2 Adam convention, the
architectures and the training objective are unchanged.

**Learning rate and epochs.** Lower learning rates may need longer optimisation. No exact inverse relation between
learning rate and epoch count is established or assumed. The 300-epoch cap is a feasibility limit, not a tuned
value. The pilot used up to 124 epochs at lr 1e-3; none of its runs reached 200.

## 3. Scoring and selection (D-90)

1. **Fold score.** Pooled AP over the labelled validation nodes of that fold (scikit-learn AP; unknown labels
   excluded).
2. **Candidate score.** The **equal-weight mean of the three fold-level pooled APs**. Predictions are never pooled
   across folds. The protocol (EXPERIMENT_MATRIX §2) already defined "mean over F1–F3 of each fold's pooled validation
   AP"; this freezes that reading.
3. **Eligibility.** A candidate is eligible only if all three fold runs are COMPLETED with a finite AP.
   - A FAILED, ABORTED or missing fold run, or an undefined AP, makes the candidate **INELIGIBLE**.
   - It is never averaged over its successful folds and never imputed.
   - Failed runs stay in the ledger and count against the budget.
4. **Selection.** The highest candidate score, chosen per model and independently. Each of the four GNNs chooses from
   the same six candidates.
5. **Ties.** Candidates within 0.002 of the best score are tied. Ties are broken in this order:
   1. fewer trainable parameters (tree models: skipped);
   2. lower learning rate (RF: skipped);
   3. lower candidate number.
6. **No eligible candidate.** The status is `SELECTION_FAILED`. It is reported, and no additional training happens
   without a new user approval.
7. **Inherited configurations.**
   - RI-DirSAGE-G and SP-DirSAGE inherit RA-DirSAGE's selection.
   - The uniform-fusion control inherits Dir-SAGE-G's.
   - LOCAL/FULL runs use the TX-selected configuration; there is no secondary HPO.
8. **No test information.** No locked-test information enters any step.

## 4. Checkpoint reuse (seven planned)

The F3 seed-42 HPO run of each tuned model's selected configuration is reused as its seed-42 final checkpoint. This
applies to RF, XGBoost, MLP, GraphSAGE, Dir-SAGE, Dir-SAGE-G and RA-DirSAGE.

Reuse requires an exact provenance match (`experiments.plan.reuse_allowed`): model, feature set, fold, seed,
configuration hash, graph variant, dataset manifest hash and graph artifact root. If the match fails, the extra
training run needed and its budget implication are reported **before** any training. Nothing is retrained silently.

## 5. Final checkpoints

The selected configuration is trained on F3 (training 1–28, validation 29–34) for the final seeds 42, 123, 2026, 3407
and 5678:
- checkpoint selection and thresholds use validation data only;
- there is no retraining on snapshots 1–34 and no test-driven adaptation;
- pilot checkpoints are never reused.
