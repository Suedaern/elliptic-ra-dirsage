# Scientific Claim Audit (FAZ 10)

Status: **PASSED.** Every claim in the FAZ 10 documents, tables and figures was checked against the frozen claim
boundaries (RESEARCH_PROTOCOL.md, SAP §17, THREATS_TO_VALIDITY.md) and against the evidence. This audit binds the
FAZ 11 manuscript.

## 1. Prohibited claims

| Prohibited claim | Status in FAZ 10 outputs | Reason |
|---|---|---|
| State of the art (SOTA) | absent | one dataset, no comparison with published systems under a shared protocol; RF is the strongest model here |
| Confirmatory statistical significance | absent; no "significant", no stars | Method D is exploratory; coverage not validated; Holm is bookkeeping |
| Proven superiority | absent | point estimates and nominal intervals only |
| Formal equivalence | absent | no equivalence margin or test |
| Formal non-inferiority | absent | PF7 joint criterion is a descriptive point-estimate rule |
| Verified neighbour reliability | absent | proxies are label-free structural statistics, not measured reliability |
| Causal interpretation of gates | absent | gate weights are descriptive |
| Causal effects of historical events (e.g. step-43 drop) | absent | no causal attribution (L01) |
| Proven leakage-free evaluation | absent | TX not proven leakage-free; LOCAL / FULL contain post-period aggregates |
| Entity-disjoint evaluation | absent | no entity identifiers; overlap not auditable |
| Real-time / production readiness | absent | latencies are offline profiling of research code |
| Universal generalisation | absent | one dataset, one split, five seeds |

## 2. Permitted claims and their wording

| Claim | Permitted wording | Evidence |
|---|---|---|
| Directional aggregation | "associated with higher pooled test AP on TX (+0.094, positive in 5/5 seeds; nominal interval excludes zero)" | PF3 |
| Gating | "higher on average (+0.083), not in every seed (3/5)" | PF4 |
| RA-DirSAGE vs controls | "did not improve on the gated or shuffled-proxy control; point estimates negative" | PF5, PF8 |
| Robustness | "not more robust than Dir-SAGE-G under P2 (joint descriptive criterion not met)" | PF7 |
| Tabular baseline | "RF has the highest seed-mean AP on all three feature sets" | T04, T05 |
| Temporal | "all models degrade after step 43" (no cause) | T14 |
| Feature sets | "rankings change across feature sets"; TX–LOCAL difference not a leakage estimate | T05, Kendall τ |
| Intervals | "nominal 95 % bootstrap uncertainty interval"; never "confidence interval with 95 % coverage" | SAP §17 |
| p-values | "exploratory randomization p-value (sharp null of within-step exchangeability)" | Method A |

## 3. Checks performed

| Check | Result |
|---|---|
| Interval labelling in results, tables (T07–T09, T12, T13) and figures (F05, F06, F14, F15) | "nominal", under-coverage disclosed |
| Significance language and stars in tables, figures, documents | none |
| RA highlighted because it is proposed | no bolding or colour emphasis by model status; figures use the same marks for every model |
| PF1 by validation rule; XGBoost not replaced by RF | yes (`resolve_pf1`; PF1_PF8_RESULTS.md §4) |
| Negative contrasts kept in the primary family | PF5, PF7, PF8 reported in the main tables |
| New primary contrasts introduced | none (42 secondary contrasts, all pre-specified and labelled secondary) |
| Holm p = 1 placeholder distinguished | not needed (no non-estimable contrast); rule stated in `results.json` |
| Undefined values replaced with zero | none (no undefined per-step metric; NaN rule kept) |
| Negative RDA truncated | no (4 negative records kept) |
| Block length chosen by result | no (L = 1 primary; all three reported) |
| Bootstrap p-values | not reported |
| Axes | AP axes start at 0 in F01, F07, F08, F10; difference plots centred on 0 with a reference line |
| "val" split label in prediction artifacts | reported as "locked test (steps 35–49)" (FINAL_EVALUATION_ADAPTER_AUDIT.md) |

## 4. Findings

- FAZ 9B prose rounding PF8 −0.069 → −0.068 and temporal degradation 0.33 → 0.32 (ERRATA E-21); FAZ 10 documents
  use the corrected values.
- FAZ 9B "lower on FULL than on LOCAL in every seed" is an overstatement for GraphSAGE (ERRATA E-24).
- FAZ 9B "worst condition" was a within-type minimum; FAZ 10 adds the SAP six-condition value (ERRATA E-20).
- No prohibited claim was found in any FAZ 10 output.
