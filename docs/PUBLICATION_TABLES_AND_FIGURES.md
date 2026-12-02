# Publication Tables and Figures (FAZ 10)

Status: generated once by `analysis-run` (operations A11, A12) from `results.json`; hashed in the output manifest
(`72bbba4a…`). Location: `artifacts/analysis/FAZ10/tables/` and `figures/`. Aggregate values only: no node-level
value, transaction identifier or prediction. Values in tables are rounded for presentation only; calculations use the
full-precision `results.json`.

## 1. Tables (17 groups; JSON + IEEE LaTeX, `booktabs`, `\scriptsize`)

| ID | Title | Rows |
|---|---|---|
| T01 | Dataset and temporal split characteristics | 8 |
| T02 | Model architectures and trainable parameters | 15 |
| T03 | Selected hyperparameters (F1–F3 rolling-origin HPO; inherited controls) | 7 |
| T04 | TX (primary) locked-test results, mean (SD) over five seeds | 10 |
| T05 | LOCAL and FULL (secondary) results | 7 |
| T06 | F3 validation versus locked test (TX) | 7 |
| T07 | E2-TOPO: real versus degree-preserving rewired graph | 2 |
| T08 | Directional and adaptive fusion ablation | 3 |
| T09 | Reliability-proxy ablation | 3 |
| T10 | Structural robustness: AP per corruption level | 12 |
| T11 | RDA and absolute perturbed AP | 12 |
| T12 | PF1–PF8 (Method D; exploratory) | 8 |
| T13 | Bootstrap block-length sensitivity | 8 |
| T14 | Temporal performance: pre / post step 43 | 7 |
| T15 | Operational thresholds | 21 |
| T16 | Computational cost (existing profiling artifacts) | 10 |
| T17 | Scientific limitations and eligibility | 11 |

Every LaTeX table carries a footnote with its interpretation limit (seed SD is not temporal uncertainty; nominal
intervals; RQ6 rule; no significance claim).

## 2. Figures (16 groups; SVG vector + PNG 300 dpi + source JSON)

| ID | Title | Encoding |
|---|---|---|
| F01 | Primary TX model comparison | seed-mean diamonds + five seed points; AP axis from 0 |
| F02 | Feature-set performance | grouped bars per model; colour and texture per feature set; axis from 0 |
| F03 | Feature-set ranking sensitivity | slope chart of ranks; Kendall τ in the axis labels |
| F04 | Validation-to-test change | slope chart validation → test; axis from 0 |
| F05 | E2-TOPO comparison | Δ with nominal interval; reference line at 0 |
| F06 | Ablation paired effects | Δ with nominal interval; reference line at 0 |
| F07 | P1 edge-deletion curves | AP vs nominal ρ; marker and line style per model |
| F08 | P2 rewiring curves | idem |
| F09 | RDA vs absolute perturbed AP | scatter (RDA never shown without AP) |
| F10 | Temporal AP and prevalence | per-step AP + prevalence panel; step-43 boundary |
| F11 | Before / after step 43 | paired bars per model; axis from 0 |
| F12 | Threshold trade-offs | recall vs test FPR (log axis), marker per threshold rule; 0.01 target line |
| F13 | Gate summaries | stacked mean layer-1 gate weights (self / in / out), clean and ρ = 0.5 |
| F14 | PF1–PF8 nominal intervals | Δ, interval, seed points; reference line at 0 |
| F15 | Block-length sensitivity | L = 1 / 2 / 3 |
| F16 | Computational cost | end-to-end latency (FAZ 8 benchmark) on a labelled log axis |

Every figure subtitle reads "LOCKED TEST (steps 35–49); descriptive / exploratory; no significance claims".
Accessibility: Okabe–Ito colours (#0072B2, #D55E00, #009E73) for at most three highlighted series, grey for context;
identity is always also carried by marker shape, line style or a text label, so figures stay readable in grayscale
and for colour-vision deficiencies. No significance labels; RA-DirSAGE is not emphasised for being the proposed model.
Each source JSON records the plotted values, checked against the tables (`check_figure_sources`).

## 3. Known presentation issues (ERRATA E-23)

All 16 figures were inspected after rendering. The plotted values are correct (source JSON checked against the
tables); the following layout defects remain in the write-once files and are corrected in FAZ 11 by re-rendering
from the source JSON, without changing any value:

| Figure | Defect |
|---|---|
| F07 | end-of-line labels SP-DirSAGE / Dir-SAGE-G coincide at ρ = 0.5 (unreadable); no legend |
| F08 | end-of-line labels SP-DirSAGE / Dir-SAGE-G and RA-DirSAGE / RI-DirSAGE-G overlap; no legend |
| F04 | end labels MLP / RA-DirSAGE overlap (test AP 0.4061 vs 0.4072) |
| F05 | x-axis label clipped at the right margin |
| F12 | points identify the threshold rule but not the model; model identity only via T15 |
| F13 | legend drawn over the last bar |
| F09 | labels SP-DirSAGE / Dir-SAGE-G close but readable |

T02 lists the five HPO-trained neural families; RF / XGBoost have no trainable-parameter count, and the parameter
counts of the inherited controls (RI-DirSAGE-G and SP-DirSAGE inherit RA-DirSAGE; uniform Dir-SAGE inherits
Dir-SAGE-G) are not in the table. FAZ 11 may add them from the existing FAZ 8 training records.

## 4. Use in FAZ 11

Tables can be included with `\input{}` (requires `booktabs`). Figures should be included from the SVG (converted to
PDF at build time; `*.pdf` is git-ignored in this repository). Captions must keep the interval and exploratory labels.
Restricted dataset-derived artifacts (predictions, graphs, checkpoints) are not redistributed; only these aggregates
are publication material, subject to the dataset licence (T01).
