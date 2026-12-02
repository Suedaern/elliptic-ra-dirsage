# Scientific Equivalence Audit v1.0.6

Status: FAZ 10 amendment gate. Question: does v1.0.6 change anything scientific relative to v1.0.5? Answer: **no.**
Evidence: `git diff 1e31f0b 28002a8`, the compatibility record v1.0.5 → v1.0.6
(`compatibility_v1.0.5_v1.0.6.json`, `record_sha256` `76ce961b…`, `scientifically_equivalent: true`) and the freeze
record (PROTOCOL_FREEZE_v1.0.6.md).

## 1. Unchanged (no byte changed)

All 14 semantic scope categories are identical: AP and metrics, candidate configurations, checkpoint format and
selection, configuration schema and hashing, data adapter, dataset and splits, experiment plan and matrix, feature /
proxy / graph construction, HPO selection rule, model implementation, protocol and policies, seed policy, threshold
policy, training objective / optimiser / loop. Also identical: environment, matrix status, graph artifacts, HPO
candidates, architecture fingerprint, parameter counts, research-protocol status; every bound document and every
policy section. `src/elliptic_gnn/statistics` is byte-identical: the analysis calls its functions and does not
re-implement an estimator.

| Preserved item | Where |
|---|---|
| RQ1–RQ6, PF1–PF8, claim boundaries, robustness interpretation rule | research protocol, SAP, policies (unchanged) |
| Method D: B = 10,000, seed 42, L = 1 primary, L = 2 / 3 sensitivity, 0.95, ≤ 10 × B attempts, exhaustive step-level swap test, Holm as bookkeeping, `validated_coverage_claim: false` | `statistical_analysis` policy (read, not copied); `statistics/` |
| RDA weights [0.10, 0.25, 0.40, 0.25], no truncation | `statistics.robustness`, policy |
| Thresholds (0.5 / F1-optimal / low-FPR 0.01, +∞ fallback) | frozen threshold records; only applied |
| Experiment matrix (265 training runs, 130 final checkpoints, 670 locked-test evaluations) | matrix unchanged; no operation added |

## 2. Changed code and equivalence argument

| Change | Scientific content | Argument |
|---|---|---|
| `analysis/` package | executes the frozen Method D and PF1–PF8 on stored artifacts | calls the frozen statistics functions with the frozen policy values; `check_settings` refuses any other setting for a real run |
| PF1 resolution | applies the frozen validation rule | validation AP from the HPO selection / main development artifacts; test-derived sources refused |
| Secondary contrasts | pre-specified exploratory items of SAP §8–§12 | labelled secondary, unadjusted, outside the Holm family |
| Analysis plan, authorisation, boundary | none | governance; stricter (no execution path reachable) |
| CLI, freeze | none | orchestration and binding |
| E-18 formatting | none | AST-identical |
| Era test adaptations (E-19) | none | tests extended to the 1.0.6 era; no assertion weakened |

## 3. Verdict

Implementation-only amendment. Scientific methodology changed: NO. Statistical methodology changed: NO. Model
architectures changed: NO. HPO selections changed: NO. Thresholds changed: NO. Numerical acceptance changed: NO. The
amendment was written and frozen before any real Method D output existed; no test result was used to design it.
