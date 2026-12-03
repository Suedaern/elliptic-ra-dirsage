# Phase 11 Report: Final IEEE Manuscript, Publication Artifacts and Reproducibility Package

Status: **COMPLETE except the PDF build** (2026-12-03; protocol v1.0.6, freeze `a0d2bd8c…`). No training, HPO,
inference, graph or perturbation generation, test access or real statistical analysis took place. FAZ 11 is the final
planned phase.

## 1. Initial verification

HEAD `d1c97ef`, clean tree; `freeze-verify` PASSED (v1.0.6); `compatibility-chain` five links PASSED;
`freeze-validate` 33/33; `readiness-validate` PASSED; `analysis-verify` PASSED (84 files, 17 tables, 16 figures, plan
hash); input manifest 670 records; PF 8/8; secondary 42/42; nominal RDA records 60/60; RQ answers 6/6;
`historical-inventory` unchanged against the FAZ 10 start inventory; `e2-verify` PASSED; `final-status` 670/670, lock
LOCKED_CAMPAIGN_LIMIT_REACHED, revoked; all authorisations closed and revoked. The FAZ 10 final regression (783/783 on
`d1c97ef`) was taken as the baseline; the four-hour analysis was not repeated.

## 2. D-113

Closed as NOT_EXECUTED_BY_DESIGN (DECISION_LOG). The manuscript states that seed and temporal variability are reported
separately and that a hierarchical bootstrap was not executed.

## 3. Randomization enumeration

Resolved: 16,384 evaluated patterns represent all 32,768 configurations exactly (complement symmetry); p = k / 16,384 =
2k / 32,768. Stored counts, Holm values and an isolated synthetic check agree. No implementation discrepancy
(RANDOMIZATION_ENUMERATION_AUDIT.md).

## 4. Errata

E-01–E-24 reviewed; E-19 verified (no assertion weakened); E-20 matches SAP §6.1; E-21 and E-24 applied; E-23 resolved;
new E-25 (two FAZ 10 prose roundings: 0.073 → 0.072, −0.216 → −0.215) and E-26 (literature-register bibliographic
details) recorded (FINAL_ERRATA_RESOLUTION.md).

## 5. Figures (E-23)

18 publication figures (16 v2 derivatives, the F07/F08 combination, an architecture schematic) in PDF, SVG and PNG;
values identical to the immutable sources; automated layout checks and visual inspection pass; palette checked for
colour-vision deficiency (PUBLICATION_FIGURE_VALIDATION.md).

## 6. Manuscript

`paper/main.tex` (IEEEtran conference): Abstract (written last), Index Terms, I Introduction, II Related Work,
III Data Set and Problem Formulation, IV Proposed Method (Eqs. 1–6, Fig. 1), V Experimental Methodology (Eq. 7),
VI Results (Tables I–VI, Figs. 2–4), VII Discussion, VIII Threats to Validity, IX Conclusion, Data and Code
Availability, references (42). Author, affiliation, venue and acknowledgment are placeholders. About 6,750 words of
section text; the page count cannot be measured without compilation. Supplementary material: `paper/supplementary.tex`.

## 7. LaTeX compilation

**Blocked by the environment.** No TeX distribution is installed (`pdflatex`, `latexmk`, `xelatex`, `lualatex`,
`tectonic` absent). Downloading a portable Tectonic binary into the session scratch directory was refused by the
permission policy; a global installation requires user approval and was not attempted. Static checks pass (no
unbalanced braces or environments, no duplicate labels, no undefined references or citations, all inputs and figure
files present). No PDF of the manuscript was produced, and its pages could not be inspected; this is not claimed.

## 8. Claims, statistics and negative results

148/148 registered claims verified; prohibited claims absent (FINAL_MANUSCRIPT_CLAIM_AUDIT.md). Intervals are
"nominal 95 % bootstrap uncertainty intervals"; p-values are sharp-null randomization p-values; Holm is bookkeeping; no
significance, superiority, equivalence or non-inferiority claim. PF5, PF7 and PF8 (negative for RA-DirSAGE) are in the
main results, the abstract and the conclusion.

## 9. Final quality gates

Run on commit `67744fa` (final FAZ 11 content; this section is the only later change):

| Gate | Result |
|---|---|
| Full regression (`pytest`) | 783 passed, 0 failed (2 h 20 min); no test changed or weakened in FAZ 11 |
| `mypy` | no issues in 125 source files |
| `pip check` | no broken requirements |
| `ruff check` (`src tests scripts paper/tools`) | all checks passed |
| `ruff format --check` | 194 files already formatted |
| `scripts/validate_docs.py` | all checks passed |
| `research freeze-verify` | PASSED (v1.0.6, `a0d2bd8c…`, no mismatches) |
| `research compatibility-chain` | PASSED, 1.0.1 → 1.0.6, no problems |
| `research analysis-verify` | PASSED (manifest self-hash, 84 file hashes, results canonical, 17 tables, 16 figures, plan hash) |
| `research historical-inventory --compare` (FAZ 10 start inventory) | unchanged; modified or removed 0; ledger attempts unchanged; 4 added files are the FAZ 10 analysis manifest, analysis plan and v1.0.6 freeze and compatibility records (created in FAZ 10, before this phase) |
| `research final-status` | 670/670 inference, 3/3 graph builds, lock LOCKED_CAMPAIGN_LIMIT_REACHED, authorisation revoked |
| Working tree | clean |

A separate FAZ 11 start snapshot of the inventory was not persisted, so the comparison uses the FAZ 10 start inventory;
the result is the stricter check (it covers FAZ 10 and FAZ 11 together).

## 10. Reproducibility and licence

FINAL_REPRODUCIBILITY_GUIDE.md (fresh-workspace reproduction; the closed campaign is never reopened);
PUBLIC_RELEASE_CHECKLIST.md (CC BY-NC-ND 4.0 data, MIT code; no restricted artifact tracked; nothing published).

## 11. Status

All scientific and documentation gates pass; remaining scientific blockers 0; one environment blocker (PDF build)
(FINAL_PROJECT_ACCEPTANCE.md). No remote, push, pull request or merge; no global environment change.
