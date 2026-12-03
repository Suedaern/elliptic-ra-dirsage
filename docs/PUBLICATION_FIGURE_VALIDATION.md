# Publication Figure Validation (FAZ 11; E-23 resolution)

Status: **PASSED.** The 16 archived FAZ 10 figure groups were re-rendered as versioned publication derivatives
(`paper/figures/<Fxx>_v2.{pdf,svg,png}`), together with a main-text combination of F07 and F08 and a new
architecture schematic. The archived figures in `artifacts/analysis/FAZ10/figures/` were not modified (their hashes
are verified by `research analysis-verify`).

## 1. Method

- **Renderer:** `paper/tools/render_figures.py`, a stand-alone script outside the frozen package (no change to
  `src/`). It reads only the immutable sources: the archived figure source JSON (`plotted` values), the archived table
  JSON (labels, per-seed points of F01, estimates of F15) and `results.json` (per-seed paired differences of the
  effect plots, test support labels of F10). The SHA-256 of every input is recorded in
  `paper/figures/figure_manifest.json`.
- **No recomputation:** every plotted array is read from the sources. After drawing, the renderer compares the arrays
  it plotted with the archived figure source JSON for exact equality (`numerically_equal_to_source`). Estimands,
  intervals, rankings and observations are unchanged; nothing is removed.
- **Formats:** vector PDF (TrueType fonts embedded, Type 42), SVG and 600-dpi PNG. Widths: IEEE single column 3.5 in
  or double column 7.16 in; fonts 6.5–8 pt (Times New Roman with STIX mathematics).
- **Accessibility:** one fixed colour per model across all figures (Okabe–Ito based) plus a unique marker and line style
  per model, so colour is never the only encoding; neutral grays and hatching for bar groups; no emphasis of any model
  by status; no significance labels; AP axes start at 0; difference plots are centred on a dashed zero line.
- **Layout checks (automated, per figure):** pairwise overlap of all drawn text boxes; every text and legend box inside
  the canvas (clipping); no text under a legend; no legend over plotted data. Tick labels outside the axis range are
  excluded because they are not drawn.
- **Colour-vision check:** `paper/tools/check_palette.py` (OKLab distance ×100 after simulated protanopia,
  deuteranopia and tritanopia): minimum ΔE 13.1 (normal), 9.0 (protan), 7.9 (deutan; GraphSAGE vs RA-DirSAGE only, which
  differ by marker ▽/✕ and line style), 8.4 (tritan). A first palette failed (Dir-SAGE-G vs SP-DirSAGE ΔE 1.1 under
  deuteranopia) and was corrected before final rendering. Grayscale previews were inspected visually.
- **Visual inspection:** every rendered PNG was opened and inspected; issues the automated check cannot detect (text
  overflowing a box in the schematic, coincident hollow markers in F12) were fixed and re-inspected.

## 2. Results

| Figure | Change | Size (in) | Equal to source | Layout check |
|---|---|---|---|---|
| fig_architecture | new schematic of one RA-DirSAGE layer (from `models/gnn/directional.py`) | 7.16 × 2.75 | n/a (no data) | pass |
| F01 primary TX | restyled | 3.5 × 2.7 | yes | pass |
| F02 feature sets | restyled (horizontal bars) | 3.5 × 2.9 | yes | pass |
| F03 ranking sensitivity | restyled | 3.5 × 2.6 | yes | pass |
| **F04** validation→test | **E-23:** colliding direct labels replaced by a dumbbell plot | 3.5 × 2.4 | yes | pass |
| **F05** E2 topology | **E-23:** clipped x-axis label fixed | 3.5 × 1.85 | yes | pass |
| F06 ablation effects | restyled, double column | 7.16 × 2.1 | yes | pass |
| **F07** P1 curves | **E-23:** colliding labels replaced by a legend (colour + marker + line style) | 3.5 × 2.6 | yes | pass |
| **F08** P2 curves | **E-23:** as F07 | 3.5 × 2.6 | yes | pass |
| F07F08 | main-text two-panel combination | 7.16 × 2.45 | yes (both sources) | pass |
| F09 RDA vs perturbed AP | **E-23 (minor):** close annotations replaced by per-model markers and a legend; one panel per type | 7.16 × 2.35 | yes | pass |
| F10 temporal | restyled; all seven tuned models identified; illicit counts per step | 7.16 × 3.6 | yes | pass |
| F11 pre/post 43 | restyled (horizontal bars) | 3.5 × 2.5 | yes | pass |
| **F12** thresholds | **E-23:** models identified; one panel per threshold policy; hollow markers so coincident points stay visible | 7.16 × 2.3 | yes | pass |
| **F13** gate summaries | **E-23:** legend moved above the axes | 3.5 × 2.2 | yes | pass |
| F14 PF1–PF8 | restyled, double column | 7.16 × 2.5 | yes | pass |
| F15 block length | restyled | 3.5 × 2.8 | yes | pass |
| F16 costs | restyled | 3.5 × 2.3 | yes | pass |

`figure_manifest.json` records `all_passed: true`, the per-figure checks, input hashes and output hashes.

## 3. Use

The manuscript uses fig_architecture, F14, F07F08 and F10; the supplement uses all sixteen v2 figures (S1–S16).
Single-column figures are legible at 3.5 in; double-column figures at 7.16 in. Because no LaTeX toolchain is available
in this environment (PHASE_11_REPORT §7), placement in the compiled PDF could not be inspected; the figures themselves
were inspected as rendered files.

## 4. Freeze impact

The renderer and the derivatives are publication material outside the frozen source and outside the authoritative
analysis outputs. No source fingerprint, freeze record or compatibility record changes; the scientific freeze v1.0.6
(`a0d2bd8c…`) remains authoritative.
