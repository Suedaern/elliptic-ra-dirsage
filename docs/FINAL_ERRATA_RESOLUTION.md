# Final Errata Resolution (FAZ 11)

Status: **COMPLETE.** The whole errata register (ERRATA.md, E-01 to E-24) was reviewed for publication impact. No
erratum describes a change of scientific methodology; all are presentation, provenance, tooling or test-adaptation
items. Two new presentation errata were found while preparing the manuscript (E-25, E-26). Historical reports are not
edited; corrections live in the register and in the manuscript.

## 1. Register review (E-01 to E-17)

| Erratum | Type | Publication implication | Status |
|---|---|---|---|
| E-01 (Phase 0) matrix depth factor | design draft, fixed before commit | none | closed |
| E-02 (0-R1) literature counts | reporting | none (manuscript cites verified records only, FINAL_MANUSCRIPT_CLAIM_AUDIT §4) | closed |
| E-03 (0-R1) gate overhead | draft value | manuscript states the exact count (1,167 per layer at d = 128; +24 for RA) from T02 / code | closed |
| E-04, E-05 (Phase 1) L09 reading, validator self-test | documentation | M1–M4 described from the full-text assessment | closed |
| E-06 (Phase 2) raw files parsed before the audited path existed; no test value computed or printed | provenance | disclosed in FINAL_REPRODUCIBILITY_GUIDE §9; no test statistic was used before FAZ 9B | closed (disclosed) |
| E-07 (Phase 2) dataset manifest `git_dirty` | provenance | none (file hashes unaffected) | closed |
| E-08 (6C) freeze source fingerprint | tooling | none | closed |
| E-09, E-12, E-15 missing executors; E-16 cross-version audit | tooling; resolved by implementation-only amendments v1.0.1–v1.0.5 | manuscript states that amendments were implementation-only and checked for scientific equivalence | closed |
| E-10, E-11 HPO round-trip tolerance halt and recovery | tooling; J125 recovered without retraining | 265 training attempts include all attempts; no hidden retries | closed |
| E-13, E-17 test adaptations | tests | none | closed |
| E-14 (FAZ 8) prose range in a development document | prose rounding | development results are not quoted in the manuscript | closed |

## 2. FAZ 9–10 errata with publication relevance

| Erratum | Finding | Verification in FAZ 11 | Publication rule | Status |
|---|---|---|---|---|
| E-18 | four bound files not in `ruff format` layout | AST-identical; resolved in v1.0.6 | none | **RESOLVED** (FAZ 10) |
| E-19 | v1.0.6 test adaptations | `git diff 1e31f0b 28002a8 -- tests`: only three assertions changed, each updated to the new era or link count (accepted freezes 5 → 6 and 4 → 5; era name 1.0.5 → 1.0.6); no assertion removed or relaxed, no skip or xfail added; 73 new tests; integrity, statistical and boundary assertions untouched | none | **VERIFIED, closed** |
| E-20 | FAZ 9B "worst condition" was a within-type minimum | frozen SAP §6.1: "min of AP(ρ) over the 6 conditions (2 types × 3 levels)"; `results.json` `worst_condition_definition` states the same and keeps the within-type value separately; protocol `robustness_reported` lists `worst_condition_ap` | manuscript Table IV "Worst AP" and text use the SAP six-condition value (SP 0.384, Dir-SAGE-G 0.376, RA 0.314) | **RESOLVED** (presentation; definition unchanged) |
| E-21 | FAZ 9B prose: PF8 −0.069, degradation 0.33–0.59 | full precision −0.068465 and 0.3248 | manuscript uses −0.068 and 0.32–0.59 (checked by `verify_manuscript.py`) | **RESOLVED** |
| E-22 | analysis-plan destination labels are logical | every operation's output exists and is hashed in the output manifest | none (no file names in the manuscript) | closed (documented) |
| E-23 | figure layout defects (F04, F05, F07, F08, F12, F13; F09 minor) | corrected publication derivatives `paper/figures/*_v2.*`; values read unchanged from the immutable sources; automated equality and layout checks pass (PUBLICATION_FIGURE_VALIDATION.md) | manuscript and supplement use only the v2 derivatives | **RESOLVED** (FAZ 11) |
| E-24 | FAZ 9B "lower on FULL than LOCAL in every seed" | seed-level differences: GraphSAGE 3/5 | manuscript says "lower on FULL than on LOCAL" for the GNN seed means only | **RESOLVED** |

## 3. New errata found in FAZ 11

| Erratum | Finding | Correct value | Where corrected |
|---|---|---|---|
| E-25 | Two more double-rounding slips in FAZ 10 prose: RF post-43 mean per-step AP quoted as 0.073 (FINAL_SCIENTIFIC_ANALYSIS §4, NEGATIVE_RESULTS_AND_INTERPRETATION §1, RESEARCH_QUESTION_ANSWERS RQ5) and Dir-SAGE − RF on LOCAL quoted as −0.216 (FINAL_SCIENTIFIC_ANALYSIS §4) | 0.072456 → 0.072; −0.215483 → −0.215 (tables were correct) | manuscript; found by the claim registry of `paper/tools/verify_manuscript.py` |
| E-26 | Literature register (LITERATURE_REVIEW.md) bibliographic details superseded by index records: L11 author names (Crossref: Sy-Duy Dang, Duy Chien Nguyen, Kapil Dev, Jeff Nijsse; register "Duy, Chien, Dev & Nijsse"); L28 pages (Crossref 2999–3007; register 2980–2988); L12, L20, L24 and L42 authors now identified via arXiv (not cited) | as listed | `paper/references.bib` uses the index records; the register is not edited |

## 4. Archived wording superseded by later decisions

The archived table T17 (FAZ 10) lists the hierarchical seed bootstrap as "pending decision". D-113 is now closed as
NOT_EXECUTED_BY_DESIGN; the supplement includes T17 verbatim with an explicit note, and the manuscript states that the
analysis was not executed by design. Archived FAZ 10 figures keep their layout defects; they are superseded for
publication by the v2 derivatives and remain unchanged as immutable records.

## 5. Conclusion

All material errata are addressed. None requires a change of methodology, results, intervals or rankings. Publication
values are the full-precision verified values of `artifacts/analysis/FAZ10/results.json`.
