# Phase 10 Report: Final Scientific Analysis, Method D and Publication-Ready Results

Status: **COMPLETE** (2026-12-02; protocol v1.0.6, freeze `a0d2bd8c…`). The frozen Method D and PF1–PF8 ran once on
the immutable FAZ9-FINAL artifacts under the analysis-only authorisation `FAZ10-ANALYSIS`. No training, HPO, model
inference, graph or perturbation generation; the test loader and lock were not reopened. FAZ 11 has not started.

## 1. Sequence

| Step | Result |
|---|---|
| Start state | HEAD `1e31f0b`, v1.0.5 (`279debc7…`), lock CLOSED 1/1, no active authorisation; historical inventory recorded |
| Chronology audit | PASSED; lock OPEN 48 h 03 min after a 5 h 14 min execution, of which 42 h 43 min idle and ≈ 5 min after expiry: procedural observation, no violation (FINAL_CAMPAIGN_CHRONOLOGY_AUDIT.md) |
| Adapter audit | PASSED; `val` is an internal split name for the locked test snapshots; no fit, early stopping, checkpoint or threshold selection, HPO or preprocessing fit (FINAL_EVALUATION_ADAPTER_AUDIT.md) |
| E-18 | resolved: four files formatted, AST-identical (E18_FORMAT_NORMALIZATION.md) |
| Amendment v1.0.6 | `analysis/` package, CLI, freeze bindings (AMENDMENT_IMPLEMENTATION_v1.0.6.md); 73 new tests, 97 % branch coverage; era adaptations E-19 |
| Synthetic validation | end-to-end through the production entry point on a synthetic repository (generated scores; no real prediction read) |
| Freeze | plan `12f91323…`; freeze v1.0.6 `a0d2bd8c…`; compatibility v1.0.5 → v1.0.6 scientifically equivalent; commit `28002a8`; `freeze-verify` PASSED after the commit |
| Frozen-state gates | regression **783/783 passed**; ruff, ruff format, mypy strict, pip check, `validate_docs`; all historical audits, `freeze-validate`, `readiness-validate`, `e2-verify`, plan validators, 5-link chain PASSED; inventory unchanged |
| Authorisation | `FAZ10-ANALYSIS` (commit `01530a2`; no execution rights); dry run 13/13 WOULD_EXECUTE |
| Execution | 14:13–18:30 UTC; 670/670 inputs valid, metric recomputation difference 0.0; 30,000 valid draws, 0 invalid; 8 × 16,384 randomization patterns; 84 output files; output manifest `72bbba4a…` |
| Verification | PASSED (84 file hashes, results canonical hash, 17 tables vs results, 16 figures vs tables, plan hash, full deterministic repeat 18:33–22:52 UTC identical) |
| Closure | closed 2026-12-02 22:53:13 UTC, revoked; authorisation sha256 after closure `72c82226…` |
| Documents | 17 FAZ 10 documents; DECISION_LOG D-111–D-113; ERRATA E-18 resolution, E-19–E-24; PHASE_PLAN; readiness inventories |

## 2. Primary results (exploratory; PF1_PF8_RESULTS.md)

| PF | Contrast | Δ | Nominal 95 % interval (L = 1) | Seeds + | p (rand.) | Holm |
|---|---|---|---|---|---|---|
| PF1 | Dir-SAGE − XGBoost | +0.039 | [−0.126, +0.156] | 3/5 | 0.677 | 1.000 |
| PF2 | GraphSAGE real − rewired | −0.046 | [−0.255, +0.153] | 1/5 | 0.735 | 1.000 |
| PF3 | Dir-SAGE − GraphSAGE | +0.094 | [+0.012, +0.142] | 5/5 | 0.023 | 0.141 |
| PF4 | Dir-SAGE-G − Dir-SAGE | +0.083 | [+0.042, +0.128] | 3/5 | 0.035 | 0.174 |
| PF5 | RA-DirSAGE − Dir-SAGE-G | −0.056 | [−0.089, −0.027] | 2/5 | 0.0002 | 0.002 |
| PF6 | RA-DirSAGE − RI-DirSAGE-G | +0.019 | [−0.011, +0.046] | 3/5 | 0.255 | 1.000 |
| PF7 | −ΔRDA_P2 RA vs Dir-SAGE-G | −0.003 | [−0.011, +0.006] | 1/5 | 0.708 | 1.000 |
| PF8 | RA-DirSAGE − SP-DirSAGE | −0.068 | [−0.085, −0.035] | 1/5 | 0.005 | 0.032 |

Block lengths 2 and 3 leave every interval on the same side of zero. PF7 joint criterion NOT MET.

## 3. Research questions (RESEARCH_QUESTION_ANSWERS.md)

RQ1: no consistent GNN advantage over the validation-selected tabular model; RF has the highest TX AP; no
real-topology benefit for GraphSAGE. RQ2: directional aggregation (5/5) and gating (3/5) associated with higher TX AP.
RQ3: not supported. RQ4: not supported. RQ5: strong degradation after step 43 for all models. RQ6: performance and
rankings depend strongly on the feature set (τ 0.14–0.24).

## 4. Publication material

17 table groups (JSON + IEEE LaTeX) and 16 figure groups (SVG + PNG + source JSON); layout defects in six figures
recorded for re-rendering in FAZ 11 (E-23). Scientific claim audit PASSED (SCIENTIFIC_CLAIM_AUDIT.md). FAZ 11 handoff
and IEEE outline: FAZ11_PUBLICATION_HANDOFF.md.

## 5. Errata and open items

E-18 resolved; E-19 test adaptations; E-20 worst-condition definition; E-21 two FAZ 9B prose roundings; E-22 plan
destination labels; E-23 figure layout; E-24 FAZ 9B "every seed" overstatement. Open: D-113 hierarchical seed
bootstrap (user decision); FAZ 11 approval.

## 6. Final state

Training attempts 265 (additional 0); model inference, graph and perturbation generation additional 0; historical
artifacts modified 0; final test inference inventory 670/670; final test lock CLOSED, campaigns 1/1; no active
model-execution, test-access or analysis authorisation; no remote, push or global environment change.
