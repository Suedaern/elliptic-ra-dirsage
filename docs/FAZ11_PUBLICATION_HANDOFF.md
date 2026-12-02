# FAZ 11 Publication Handoff

Status: prepared in FAZ 10. **FAZ 11 has not started** and requires explicit user approval. This package lists what
the manuscript may use, how it must be worded, and an IEEE section outline. It is not the manuscript.

## 1. Authoritative sources

| Need | Source |
|---|---|
| All numbers | `artifacts/analysis/FAZ10/results.json` (full precision; output manifest `72bbba4a…`) |
| Tables | `artifacts/analysis/FAZ10/tables/T01–T17` (`.tex` for `\input`, `.json` for checks) |
| Figures | `artifacts/analysis/FAZ10/figures/F01–F16` (SVG; source JSON for re-rendering) |
| Primary results and wording | PF1_PF8_RESULTS.md, RESEARCH_QUESTION_ANSWERS.md |
| Negative results | NEGATIVE_RESULTS_AND_INTERPRETATION.md |
| Claim boundaries | SCIENTIFIC_CLAIM_AUDIT.md (binding) |
| Methods | RESEARCH_PROTOCOL.md, STATISTICAL_ANALYSIS_PLAN.md, MODEL_DESIGN.md, RELIABILITY_PROXY_SPECIFICATION.md, STRUCTURAL_ROBUSTNESS_PROTOCOL.md, HPO_PROTOCOL.md, TEMPORAL_PARTITION_REPORT.md |
| Calibration of intervals | STATISTICAL_CALIBRATION_REPORT.md |
| Threats | THREATS_TO_VALIDITY.md, T17 |
| Literature | LITERATURE_REVIEW.md (identifiers L01–L44 only) |

## 2. Rules for FAZ 11

- Report all eight PF contrasts in the main text with Δ, nominal interval, seed sign count and exploratory p; PF5,
  PF7 and PF8 stay in the main results.
- Label intervals "nominal 95 % bootstrap uncertainty interval"; state the under-coverage of the calibration study.
- No "significant", stars, "outperforms", "superior", "state of the art", "robust" (as a claim), "leakage-free",
  "real-time", "generalises".
- Do not bold RA-DirSAGE or any value because of model status; bold nothing, or only the column maximum with a stated
  rule.
- Use −0.068 for PF8 (E-21) and the SAP six-condition worst-condition AP (E-20).
- Describe the prediction artifacts' `val` split label as the locked test (FINAL_EVALUATION_ADAPTER_AUDIT.md).
- Re-render F04, F05, F07, F08, F12, F13 for layout only (E-23); never change plotted values.
- **Citations:** only works listed in LITERATURE_REVIEW.md with verifiable bibliographic data; no citation is
  invented, and claims not supported by a listed source are omitted or marked for the author.
- **Data:** do not redistribute predictions, graphs, checkpoints, transaction identifiers or other restricted
  dataset-derived artifacts; publish aggregate results only, subject to the dataset licence.
- The hierarchical seed bootstrap is reported as not executed (pending decision), not as done.

## 3. IEEE section outline (headings and content pointers only)

1. **Introduction** — illicit-transaction detection on temporal transaction graphs; question of when message passing,
   direction, gating and reliability conditioning help under a leakage-aware feature protocol; contributions stated
   as an evaluation (including negative results), not as a new state of the art.
2. **Related Work** — GNNs for the Elliptic dataset; directional message passing; gated / attention fusion;
   reliability or trust-aware aggregation; structural robustness; temporal evaluation (L-identifiers only).
3. **Problem Setting and Data** — dataset, labels, unknown nodes, temporal split (T01), feature sets TX / LOCAL / FULL
   and the M2 limitation, step-43 boundary.
4. **Methods** — GraphSAGE, Dir-SAGE, Dir-SAGE-G, RA-DirSAGE and the proxy definitions; controls RI, SP, uniform;
   tabular baselines (T02, T03).
5. **Experimental Protocol** — rolling-origin HPO, five seeds, frozen thresholds, single locked test campaign,
   E2-TOPO, P1 / P2 and RDA, protocol freezing and amendments (implementation only).
6. **Statistical Analysis** — Method D: seed-mean paired contrasts, time-step bootstrap (L = 1; L = 2 / 3
   sensitivity), exhaustive randomization (sharp null), Holm bookkeeping; calibration result; what is not claimed.
7. **Results** — 7.1 clean TX (T04, F01); 7.2 PF1–PF8 (T12, F14); 7.3 topology (T07, F05); 7.4 ablations (T08,
   T09, F06); 7.5 robustness (T10, T11, F07–F09); 7.6 temporal (T14, F10, F11); 7.7 feature sets (T05, F02, F03);
   7.8 validation-to-test (T06, F04); 7.9 thresholds and costs (T15, T16, F12, F16); 7.10 gate diagnostics (F13).
8. **Discussion** — negative results for RA-DirSAGE and possible, untested contributors; strength of tree ensembles;
   validation-to-test shift; post-43 degradation.
9. **Threats to Validity** — T17 and THREATS_TO_VALIDITY.md.
10. **Conclusion** — exploratory findings within the stated boundaries.
11. **Reproducibility and Data Availability** — protocol freezes, code, aggregate artifacts; restricted artifacts not
    redistributed.

## 4. Open items for the user

- Decision on the hierarchical (seed-resampling) bootstrap sensitivity analysis (not executed).
- Approval of FAZ 11.
