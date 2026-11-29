# Scientific Equivalence Audit v1.0.5

Status: FAZ 9A amendment gate. Question: does v1.0.5 change anything scientific relative to v1.0.4? Answer: **no.**
Evidence: `git diff` against `c8c81b7` (v1.0.4 state), the compatibility record v1.0.4 → v1.0.5 (semantic scope) and
`research freeze-compare` (PROTOCOL_FREEZE_v1.0.5.md).

## 1. Unchanged (no byte changed)

Every file of the 14 semantic scope categories: models (`src/elliptic_gnn/models`), training engine and runner,
checkpoint format, data adapter, feature / proxy / graph construction (`src/elliptic_gnn/graphs`), dataset and splits
(`src/elliptic_gnn/data`, dataset, partition and feature-mapping manifests), seed policy, metrics and prediction
format, threshold policy, HPO selection rule and candidates, experiment plan and matrix, configuration schema and
hashing, research protocol and protocol policies. Also unchanged: `src/elliptic_gnn/statistics` (RDA, effects,
bootstrap, randomization, Method D components), the HPO selection manifest, the FAZ 7B and FAZ 8 manifests and every
historical artifact (inventory comparison).

| Preserved item | Where |
|---|---|
| RQ1–RQ6, PF1–PF8, claim boundaries, Method D | research protocol, SAP, policies (unchanged) |
| Architectures, selected configurations, inheritance | models, selection manifest, policies |
| Training semantics, budget 265 (265/265 used) | engine / runner unchanged; no training operation exists in v1.0.5 |
| Feature mappings (TX 21, LOCAL 93, FULL 165), proxy definitions, temporal partitions (test 35–49) | data, graphs, manifests |
| Seeds, thresholds (0.5 / F1-optimal / low-FPR 0.01, +∞ fallback), numerical acceptance (v1.0.2) | unchanged modules and policies |
| E2 protocol, P1/P2 protocol, RDA definition | policies, `graphs.perturb`, `statistics.robustness` |
| Experiment matrix (130 final checkpoints, 670 locked-test evaluations) | matrix unchanged |

## 2. Changed code and equivalence argument

| Change | Scientific content | Argument |
|---|---|---|
| Historical-audit semantics (E-16) | none | governance; active guards unchanged |
| Lock lifecycle (open / continue / close) | none | enforces the frozen single-campaign rule across processes; stricter |
| `fit` requires a training grant | none | stricter refusal |
| Final test plan and checkpoint manifest | executes the frozen matrix (`phase9_test_evals`) and final-checkpoint policy | resolves identities; adds or removes no evaluation |
| Test data path, test graphs, scalers, proxies | executes the frozen preprocessing on steps 35–49 | calls the unchanged graph construction, F3 training-only scalers and proxy code; nothing is fitted on test data |
| E2 test graphs, P1/P2 test perturbations | executes the frozen E2 and robustness protocols on the test period | unchanged generators and seed rules (SRP §12–§13: test graphs only in Phase 9 under authorisation) |
| Test inference and manifests | executes the frozen evaluation (metrics, frozen thresholds) | unchanged `evaluate` and predictions; no threshold optimisation, calibration or adaptation |
| Evaluation split name | none | test snapshots pass through the model's evaluation entry point (`val`); disclosed; no model change |

## 3. Verdict

Implementation-only amendment. Scientific methodology changed: NO. Model architectures changed: NO. HPO selections
changed: NO. Numerical acceptance changed: NO. Methodology was not modified in response to the negative RA-DirSAGE
development results.
