# Final Project Acceptance (FAZ 11)

Status: **all scientific, integrity and documentation gates pass; one environment blocker remains for the publication
build** (no LaTeX toolchain; §3). FAZ 11 is the final planned phase; no FAZ 12 is created.

## 1. Acceptance gates

| Gate | Evidence | Result |
|---|---|---|
| Scientific policies unchanged | no change under `src/`, `configs/protocols/`, `configs/experiments/`, frozen documents; `research freeze-verify` PASSED (v1.0.6, `a0d2bd8c…`) | PASS |
| Historical freezes valid | `research compatibility-chain` 1.0.1 → 1.0.6 PASSED; `research freeze-validate` 33/33 PASS | PASS |
| Historical artifacts unchanged | `research historical-inventory --compare` (FAZ 10 start inventory): unchanged, modified 0, ledger attempts unchanged | PASS |
| Final analysis outputs unchanged | `research analysis-verify`: manifest self-hash, 84 file hashes, results canonical hash, 17 tables vs results, 16 figures vs tables, plan hash | PASS |
| Randomization enumeration explained | RANDOMIZATION_ENUMERATION_AUDIT.md (mathematical equivalence, stored counts, synthetic check) | PASS |
| D-113 closed without execution | DECISION_LOG D-113 closure: NOT_EXECUTED_BY_DESIGN | PASS |
| E-23 resolved | PUBLICATION_FIGURE_VALIDATION.md; `figure_manifest.json` `all_passed: true` | PASS |
| Material errata addressed | FINAL_ERRATA_RESOLUTION.md (E-01–E-26; no methodological change) | PASS |
| Manuscript claims verified | FINAL_MANUSCRIPT_CLAIM_AUDIT.md; 148/148 registry claims | PASS |
| Tables match authoritative results | generated from the outputs; archived copies byte-identical | PASS |
| Figures match authoritative results | exact equality for 17/17 data figures | PASS |
| Citations verified | 42/42 entries verified against Crossref / arXiv / Semantic Scholar / OpenAlex; all cited; no undefined citation | PASS |
| LaTeX compilation | not possible in this environment; static checks (braces, environments, labels, references, citations, inputs, figure files) pass | **BLOCKER (environment)** |
| Supplementary material complete | `paper/supplementary.tex`: 17 archived tables, 42 secondary contrasts, 16 figures, enumeration note | PASS (uncompiled) |
| Reproducibility package complete | FINAL_REPRODUCIBILITY_GUIDE.md | PASS |
| Licence compliance | PUBLIC_RELEASE_CHECKLIST.md; no restricted file tracked | PASS |
| Final test CLOSED, campaign 1/1 | `research final-status`: 670/670 inference, 3/3 graph builds, lock LOCKED_CAMPAIGN_LIMIT_REACHED, authorisation revoked | PASS |
| No active authorisation | all nine authorisation files closed and revoked (pilot, FAZ7A-HPO, FAZ7A-HPO-R2, FAZ7B-MAIN, FAZ8-GRAPH, FAZ8-CTRL, FAZ8-ROB, FAZ9-FINAL-A1, FAZ10-ANALYSIS) | PASS |
| Regression and quality checks | full regression on the final state, ruff, ruff format, mypy, pip check, `validate_docs` (PHASE_11_REPORT §9) | see PHASE_11_REPORT |

## 2. Final counts

| Item | Value |
|---|---|
| Protocol | v1.0.6 (no FAZ 11 amendment) |
| Training attempts | 265 (pilot 10, HPO 132, main 98, controls 25); additional 0 |
| Final checkpoint slots | 130 |
| Final test inference | 670/670 |
| Primary contrasts | PF1–PF8, 8/8 |
| Secondary contrasts | 42/42 |
| Nominal RDA records | 60/60 |
| Research questions answered | RQ1–RQ6, 6/6 |
| Result groups | 17 table groups, 16 figure groups |
| Additional model inference, graph generation, perturbation generation, real statistical analysis in FAZ 11 | 0 |

## 3. Remaining blocker

| Blocker | Type | Why | Resolution |
|---|---|---|---|
| PDF compilation and visual inspection of the rendered pages | environment, not scientific | no TeX distribution is installed; downloading a portable toolchain was refused by the session's permission policy, and global installation needs user approval | on a machine with TeX Live or MiKTeX: `pdflatex main && bibtex main && pdflatex main && pdflatex main` and the same for `supplementary` in `paper/`; then inspect the pages for overfull boxes and float placement |

Remaining scientific blockers: **0**.

## 4. Project status

Scientific work, analysis, manuscript sources, supplementary material, reproducibility and release documentation are
complete and verified. The project is **complete except for the PDF build**, which requires a LaTeX toolchain that
is not available in this environment; it is therefore not declared "PROJECT COMPLETED" without qualification.
