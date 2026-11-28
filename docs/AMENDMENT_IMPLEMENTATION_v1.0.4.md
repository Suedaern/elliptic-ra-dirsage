# Amendment Implementation v1.0.4 (FAZ 8 execution)

Status: implementation only (D-107, ERRATA E-15). Bound by `protocol_freeze_v1.0.4.json` together with
`configs/protocols/amendment_v1.0.4.yaml`. Scientific methodology, model architectures (`src/elliptic_gnn/models`
unchanged), graph construction (`src/elliptic_gnn/graphs` unchanged), training objective, optimiser, feature and
proxy definitions, statistical estimands, temporal splits, experiment allocation, HPO selections and the numerical
validation policy (v1.0.2) are unchanged.

## 1. Resolved FAZ 8 blockers

| Item | Blocker (REMAINING_PHASE_EXECUTABLE_READINESS) | Resolution |
|---|---|---|
| R1 | no producer of the E2-TOPO rewired graphs | `experiments/e2_topo.build_e2_graphs`: `graphs.perturb.rewire_edges` with `perturbation_rng(404, "P2", 1.0, t)`, target 1.0, 100 × \|E_t\| attempts, steps 1–34 only; every snapshot validated (edge count, node range, in/out degrees, no self loops, no duplicates); per-snapshot original and rewired edge hashes, file hash, achieved ratio, attempts, accepted swaps, status (ACHIEVED / BELOW_TARGET / FAILED); pooled edge-weighted ratio; write-once files under `artifacts/graphs/<root>/e2_topo/` (git-ignored); the frozen graph store index and the clean graphs are never modified; generator error or invalid graph → FAILED, no fallback |
| R2 | adapter applies perturbations to validation only | `campaign_runner.train_job_body`: `graph_variant == "p2_max_rewired"` replaces every training and validation snapshot by its verified E2-TOPO graph (`apply_e2_topology`, which re-verifies file hash, original hash and invariants and refuses proxy-carrying snapshots: SAGE and Dir-SAGE use no proxies); thresholds are selected on the rewired validation graph (E2 validation policy) |
| R3 | no campaign kind for controlled training | `campaign_kinds.CAMPAIGN_KINDS["FAZ_8"]` and `phase8_campaign.phase8_specs` (frozen plan order; same shared engine: `execute_authorized_job`, `launch_job_process`, preflight, ledger, numerical validation) |
| R4 | only `selected:` resolved | `phase8_campaign.inherited_config`: the parent's selected configuration (TX, model seed) under the child's model ID, refused unless `hpo_selection.inheritance` names the parent; only `model_id`, `proxy_mode` and `fusion` (fixed by the model ID) may differ |
| R5 | job body refused SP jobs | `AdapterRequest(sp_model_seed=seed)` verifies each stored permutation; after training `sp_manifest_check` compares every step's permutation hash with the SP manifest |
| R6 | no inference authorisation | `training/operations_authorization.py`: `operations-campaign-authorization/v1`; typed `graph_build`, `train`, `inference` operations bound to experiment, model, feature set (TX), fold (F3), seed, device, configuration hash, graph variant, perturbation, checkpoint reference and hash, threshold reference and destination; one limit per type equal to the number of operations; binds freeze record, chain head, plan, matrix, selection manifest, main checkpoint and threshold manifests, perturbation and SP manifests, source, environment, dataset, graph and scalers |
| R7 | no S-COST jobs | inference operations on the seed-42 TX checkpoints with `benchmark_inference` |
| R8 | threshold reuse not consumed | inference reads the frozen clean-validation thresholds of the main threshold manifest (or of the controlled training run), verifies they are bound to the checkpoint hash, never retunes |
| R9 | no RDA aggregation | `summarize_phase8` with `statistics.robustness`: realisation mean per level, per-seed AP curve, RDA with weights (0.10, 0.25, 0.40, 0.25), absolute and relative degradation, mean and worst perturbed AP, seed summaries, paired RA-DirSAGE effects; condition status ACHIEVED / PARTIAL / FAILED_REWIRING from the perturbation manifest (FAILED_REWIRING → nominal RDA not estimable) |
| R10 | gate diagnostics not integrated | `gate_diagnostics` recorded for every gated model on every perturbed graph |
| R11 | no FAZ 8 manifests | write-once controlled checkpoint, controlled threshold, robustness prediction and FAZ 8 summary manifests under `artifacts/manifests/phase8/` |

## 2. Execution path

1. `research phase8-plan-validate`: resolves all 575 operations (1 graph, 25 training, 540 robustness, 9 cost),
   checkpoint sources, perturbation conditions, SP permutations, unique destinations and ledger keys; no model runs.
2. Separate authorisations per operation type (`phase8-authorize --operation graph_build|train|inference`), each
   created only when its dependencies already exist: graph → training (needs `selection:` and the verified graphs) →
   inference (needs verified main or controlled checkpoints, whose hashes are bound).
3. `phase8-dry-run`, `phase8-execute` (one process per operation, `phase8-run`), `phase8-status`.
4. `phase8-aggregate`, `phase8-audit`, `phase8-close`; `e2-verify` re-verifies the graphs.

Ledger identities: training as in the plan; inference with a perturbation-specific graph variant (`P1-100-s101`,
`clean-timing`); the graph operation as `E2-TOPO / e2_topo_graphs / seed 404`. Every attempt carries an append-only
campaign context naming its sealed authority; `classify_ledger_attempts` counts them as `AUTHORIZED_OPERATIONS`.

## 3. Changed files

Added: `experiments/e2_topo.py`, `experiments/phase8_campaign.py`, `training/operations_authorization.py`.
Changed: `campaign_runner.py` (optional ledger identity; E2 and SP paths), `campaign_kinds.py` (FAZ_8,
`checkpoint_campaign`), `main_campaign.py` (main context and audit consider their own experiments only),
`cross_version.py` (operations authorities, `AUTHORIZED_OPERATIONS`), `pilot_audit.py` and `hpo_campaign.py`
(DEV = main + operations attempts), `freeze.py` (v1.0.4, bound FAZ 7B manifests), `cli/main.py` (phase8-*,
e2-verify), `freeze_sentinels.py` (F25–F28).

## 4. Acceptance gates

Unit tests (operations authorisation 100 %, E2-TOPO ≥ 97 % coverage, phase8 aggregation), synthetic end-to-end FAZ 8
campaign through the production CLI including infeasible rewiring and negative paths
(`tests/integration/test_phase8_synthetic.py`), full real-plan dry run, scientific equivalence
(SCIENTIFIC_EQUIVALENCE_AUDIT_v1.0.4), freeze v1.0.4 and compatibility record (PROTOCOL_FREEZE_v1.0.4), full
regression before and after the freeze.
