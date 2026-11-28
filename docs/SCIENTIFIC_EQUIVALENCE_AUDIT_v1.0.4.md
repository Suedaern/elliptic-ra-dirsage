# Scientific Equivalence Audit v1.0.4

Status: FAZ 8 amendment gate, 2026-11-28. Question: does amendment v1.0.4 change anything scientific? Answer: **no.**
Evidence: `git diff` against the v1.0.3 state (`ae0bfbf`) and the freeze record comparison
(`research freeze-verify`, compatibility record v1.0.3 → v1.0.4, semantic scope).

## 1. Unchanged by construction (no byte changed)

| Area | Location | Diff vs v1.0.3 |
|---|---|---|
| Model architectures, training loop, optimiser, loss, early stopping, checkpoint selection | `src/elliptic_gnn/models/` | none (models source fingerprint identical) |
| Graph construction, perturbation generators, SP permutations | `src/elliptic_gnn/graphs/` | none |
| Data access, temporal partitions, feature mapping | `src/elliptic_gnn/data/`, `data/manifests/` | none |
| Metrics, threshold selection | `src/elliptic_gnn/evaluation/` | none |
| Statistical estimands (RDA, seed summaries, paired effects, bootstrap) | `src/elliptic_gnn/statistics/` | none |
| Protocol policies (thresholds, robustness, E2-TOPO, inheritance, seeds, determinism) | `configs/protocols/protocol_policies_v1.0.0.yaml` | none (all policy section hashes identical) |
| Experiment matrix, HPO candidates, project config | `configs/experiments/`, `configs/project.yaml` | none (plan hash identical; 265 logical training runs) |
| HPO selections | `hpo_selection_FAZ7A-HPO.json` (`8d3a07e4…`) | none (bound since v1.0.3) |
| FAZ 7B checkpoints and thresholds | main manifests (`af0e1ad5…`, `e5aff358…`, `cd302dd4…`) | none (now bound by hash) |
| Numerical validation policy | `numerical_validation.py` | none (1e-5 CUDA message passing, 1e-6 otherwise) |

## 2. Changed code paths and why they are not scientific changes

| Change | Scientific content | Equivalence argument |
|---|---|---|
| E2-TOPO graph producer | executes the frozen `e2_topo_protocol` (D-93) | calls the unchanged `rewire_edges` with the frozen seed rule, target and attempt budget; one shared realisation; development steps only |
| Rewired-graph training path | the frozen graph treatment ("every development snapshot … replaced") | features, labels, node sets, scalers and the training code are untouched; only the edge index is the verified rewired one |
| SP path | frozen SP semantics (joint permutation per snapshot, `derive_seed(model_seed, "sp", t)`) | the permutation is computed by the unchanged model code; the new code only verifies it against the existing SP manifest |
| `inherits:` resolution | frozen `hpo_selection.inheritance` | inherited configuration equals the parent's selected configuration except the fields fixed by the child's model ID; any other difference is refused |
| Robustness inference | frozen `robustness_protocol` (clean training, inference only, fixed clean-validation thresholds, float64 proxy path with the training-fitted proxy scaler, shared perturbed graphs) | uses the existing adapter perturbation path (the same path as the FAZ 6B pilot evaluations); thresholds read, never retuned |
| Aggregation | frozen RDA definition and aggregation order (realisation mean → per-seed curve → seed summary) | calls the unchanged `statistics.robustness` functions |
| Authorisation, ledger identity, classification, audits | none | governance only; refuses more, permits nothing outside the frozen plan |
| Clean-job behaviour (historical kinds) | none | for `graph_variant == "clean"` and non-SP models the job body is unchanged (the new branches are inactive; the prediction metadata value stays `clean`) |

## 3. Allocation and budget

FAZ 8 allocation unchanged: 25 training jobs (E2-TOPO 10, E4-REL 5, E4-SP 5, E-UNI 5), 540 E5-ROB and 9 S-COST
inference jobs, one E2-TOPO graph construction; budget 265 (240 before FAZ 8). Inference and graph construction do not
count as training fits.

## 4. Verdict

Implementation-only amendment. Scientific methodology changed: NO. Model architectures changed: NO. HPO selections
changed: NO. Numerical acceptance criterion changed: NO.
