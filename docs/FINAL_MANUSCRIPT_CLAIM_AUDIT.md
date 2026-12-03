# Final Manuscript Claim Audit (FAZ 11)

Status: **PASSED.** Every quantitative statement of the manuscript (`paper/main.tex`, `paper/sections/*.tex`) was
checked against the authoritative FAZ 10 outputs (`artifacts/analysis/FAZ10/results.json`, tables and figure sources;
output manifest `72bbba4a…`, verified unchanged by `research analysis-verify`). Tables are generated from those
outputs by `paper/tools/build_tables.py`; figures by `paper/tools/render_figures.py`. No value was invented,
estimated or reconstructed from memory.

## 1. Verification method

| Layer | Tool | Result |
|---|---|---|
| Claim registry | `paper/tools/verify_manuscript.py`: 148 registered claims; each printed string must occur verbatim in its section and the full-precision source value must round to the printed digits | **148/148 pass** (report: `paper/verification_report.json`) |
| Backstop | every decimal number in the sections compared with all values of the authoritative outputs at the printed precision | 1 unmatched: "97.5" (quantile level of the interval definition, not a result) |
| Tables | generated from table JSON / `results.json`; no hand-typed number | 7 generated tables, 17 archived tables copied byte-identically (hashes in `paper/tables/table_manifest.json`) |
| Figures | exact equality of every plotted array with the archived figure sources | 17/17 data figures equal (PUBLICATION_FIGURE_VALIDATION.md) |
| Integers and counts | checked manually against the listed sources (§3) | all consistent |
| Wording | prohibited-claim scan outside explicit negations (§5) | 3 hits, all technical uses, accepted after review |
| Bibliography | §4 | 42/42 entries verified, all cited, no uncited entry |

The registry found one error that had been carried over from FAZ 10 prose: Dir-SAGE − RF on LOCAL is −0.215483,
i.e. −0.215, not −0.216 (ERRATA E-25). The manuscript uses −0.215.

## 2. Principal claims

Precision: AP and contrasts at three decimals, RDA at four, p-values at three decimals or two significant digits.
"Limitation" names the binding caveat that the manuscript states with the claim.

| Section | Claim (as worded) | Supporting result / artifact | Limitation stated | Status |
|---|---|---|---|---|
| Abstract, VI-A | RF had the highest seed-mean AP (0.508, SD 0.004) | T04 `rf.ap_mean` 0.507779, `ap_sd` 0.00399 | RF not the validation-selected tabular model; observation, not PF1 | verified |
| VI-A | PF1 +0.039, [−0.126, 0.156], 3/5, p 0.677 | `primary.PF1` | nominal interval; sharp-null p | verified |
| VI-A | two seeds each of Dir-SAGE-G (up to 0.536), SP-DirSAGE, MLP exceed RF's lowest seed (0.503) | T04 `ap_per_seed` (counts 2/2/2) | ordering not uniform across seeds | verified |
| Abstract, VI-B | PF3 +0.094 [0.012, 0.142], 5/5, p 0.023, Holm 0.141 | `primary.PF3`, `holm.adjusted` | association; capacity not matched (101,505 vs 68,737 params) | verified |
| Abstract, VI-B | PF4 +0.083 [0.042, 0.128], 3/5, p 0.035, Holm 0.174 | `primary.PF4` | negative in two seeds | verified |
| VI-B | gating vs uniform +0.157 [0.089, 0.208], 5/5 | `secondary.S-UNIFORM` | secondary contrast | verified |
| VI-B | PF2 −0.046 [−0.255, 0.153], 1/5; Dir-SAGE real − rewired +0.124 [−0.047, 0.240], 5/5 | `primary.PF2`, `secondary.S-E2-DIRSAGE` | one realisation; 0.9909 of test edges rewired | verified |
| Abstract, VI-B | PF5 −0.056 [−0.089, −0.027], 2/5, p 0.00024, Holm 0.002 | `primary.PF5` | mixed seed signs; exploratory | verified |
| Abstract, VI-B | PF8 −0.068 [−0.085, −0.035], 1/5, p 0.0046, Holm 0.032 | `primary.PF8` (−0.068465; E-21) | SP may act as noise | verified |
| VI-B | PF6 +0.019 [−0.011, 0.046], 3/5, p 0.255 | `primary.PF6` | RI confounds | verified |
| VI-B | no PF interval changes side at L = 2, 3 | T13 | pre-specified sensitivity, not selected | verified (manual, T13) |
| VI-C | P2: RDA 0.0515 vs 0.0484; perturbed AP 0.350 vs 0.410; PF7 −0.003 [−0.011, 0.006], 1/5, p 0.708; joint criterion not met | T11, `primary.PF7.joint_descriptive_criterion.met = false` | point-estimate rule, not non-inferiority | verified |
| VI-C | P1: RDA 0.0205 vs 0.0071; S-PF7-P1 −0.013 [−0.020, −0.004], 1/5 | T11, `secondary.S-PF7-P1` | secondary | verified |
| VI-C | worst-condition AP SP 0.384, Dir-SAGE-G 0.376, RA 0.314 (six-condition SAP definition) | T11 `worst6` | E-20 definition | verified |
| VI-C | four of 60 per-seed RDA values negative (P1), kept | `robustness.negative_rda_records = 4`, `nominal_rda_records = 60` | not truncated | verified |
| VI-C | self channel largest gate weight; 0.51–0.73 clean TX; uniform 0.42; P1 ρ = 0.5 raises layer-1 self weight 0.728 → 0.836 (Dir-SAGE-G), 0.506 → 0.695 (RA) | `gates.summary`, F13 source | descriptive, not causal | verified |
| VI-D | RF 0.508/0.776/0.784; XGBoost 0.342/0.734/0.774; Dir-SAGE 0.381/0.561/0.349; τ 0.238/0.143/0.143 | T05, `kendall_tau` | not a leakage estimate (M2) | verified |
| VI-D | LOCAL / FULL PF1 analogue −0.215 [−0.361, −0.097] and −0.435 [−0.552, −0.305], 0/5 | `secondary.S-PF1-LOCAL`, `S-PF1-FULL` | secondary; E-25 | verified |
| VI-D | validation→test change −0.105 (RF) to −0.461 (GraphSAGE); Dir-SAGE rank 1 → 5, RF 6 → 1 | T06 | shift, not explained | verified |
| VI-D | RF 0.658 → 0.072; Dir-SAGE-G 0.533 → 0.061; RA 0.495 → 0.051; drops 0.32–0.59; negative Theil–Sen slopes | T14 (E-21, E-25) | prevalence dependence; no causal attribution | verified |
| VI-D | post-43 steps 2–56 illicit, pre-43 33–239 | `dataset.test_support_per_step` | low support | verified |
| VI-E | default-threshold FPR of GNNs 0.085–0.185, XGBoost 0.219, RF 0.011 at recall 0.559; low-FPR realised FPR 0.003–0.027, recall 0.058–0.300; RA 0.300 at 10.7 FP/1k, Dir-SAGE-G 0.291 at 6.9, RF 0.184 at 5.9 | T15 | frozen validation thresholds, no re-selection | verified |
| VI-E | latencies 12 ms (gated), 7.4, 5.8, 1.0 ms; RF 670.4 ms; proxy preparation ≈ 5 s vs 0.2 s; training medians 13.1 … 0.5 s | `costs.inference_benchmark_faz8_validation`, `costs.training_faz7b` | historical profiling, one workstation, not deployment | verified |
| VII | neural seed SD 0.037–0.139 vs RF 0.004 | T04 | — | verified |

## 3. Counts and constants (manual check)

| Statement | Value | Source |
|---|---|---|
| nodes, edges, labels | 203,769; 234,355; 42,019 / 4,545 / 157,205 | DATASET_SPECIFICATION §3 (verified in Phase 2, DATASET_VALIDATION_REPORT) |
| test period | 16,670 labelled, 1,083 illicit, 15,587 licit, 50,834 unknown | `dataset.test_period` |
| partitions | Table I values | `dataset.partitions` (generated table) |
| HPO | 44 candidates (6 GNN shared × 4 models, 6 MLP, 6 RF, 8 XGBoost) × 3 folds = 132 fits | `configs/experiments/hpo_candidates_final.yaml`, HPO_PROTOCOL |
| selected configuration | GNN-C6: 128, 2, 0.2, 0.003, 0; MLP-C6: 64, 2, 0.5, 0.003, 1e-4 | T03 |
| training budget | 10 + 132 + 98 + 25 = 265 | PHASE_8_REPORT, PHASE_9B_REPORT |
| checkpoint slots | 130 (TX 60, LOCAL 35, FULL 35; clean 120, rewired 10) | FINAL_TEST_EXECUTABLE_READINESS §2 |
| inference | 670 = 130 + 540 (6 models × 5 seeds × 18 conditions) | `research final-status` (670/670 completed) |
| E2 achieved rewiring | 0.9941 development, 0.9909 test | T07 note; `research e2-verify` (pooled 0.99410) |
| perturbation realised ratios | 0.1000–0.5001, 18/18 ACHIEVED | `robustness.conditions` |
| bootstrap | B = 10,000, seed 42, L = 1/2/3, 0 invalid draws | `settings`, `draws`, T17 |
| randomization | 32,768 configurations, 16,384 evaluated, min p 6.1e-5 | RANDOMIZATION_ENUMERATION_AUDIT.md |
| calibration coverage | best 0.918; 0.81–0.89 in most null scenarios; lower under strong dependence | STATISTICAL_CALIBRATION_REPORT §8 |
| parameters | Dir-SAGE 101,505; Dir-SAGE-G 103,815; RA 103,839; GraphSAGE 68,737; MLP 9,793; gate 3(3d + 4) + 3 = 1,167 at d = 128 | T02; `models/gnn/directional.py` |

## 4. Bibliography verification

Each entry was verified on 2026-12-03 against an index record: Crossref (DOI), the arXiv API (authors, title, date),
Semantic Scholar (venue) or OpenAlex. Preprints are labelled as such in `references.bib`.

| Key (L-id) | Verified fields and source |
|---|---|
| weber2019 (L01) | arXiv:1908.02591 authors/title (arXiv API); workshop from the paper's PDF (V-FULL) |
| pareja2020 (L02), alarab2020 (L03), vassallo2021 (L04), elmougy2023 (L05), safar2026 (L09), dang2026 (L11), schlichtkrull2018 (L15), kapoor2023 (L26), zhao2021graphsmote (L29), saito2015 (L30), kunsch1989 (L31), jin2021simp (L34), dou2020 (L35), liu2021pcgnn (L36), liu2021tail (L38), bo2021 (L39), jin2020prognn (L40) | authors, title, container, volume/issue/pages, year from Crossref by DOI (L11 authors per Crossref, see E-26) |
| maganti2026 (L10), gupta2025 (L18) | arXiv API; preprints |
| hamilton2017 (L13), zhang2021magnet (L19, with volume/pages), luan2022 (L21), tang2023gadbench (L32), zhang2020gnnguard (L33), altman2023 (L07), zhu2021srgnn (L41) | arXiv API + Semantic Scholar venue (NeurIPS) |
| kipf2017 (L14) | arXiv API + Semantic Scholar venue (ICLR) |
| egressy2024 (L08) | arXiv API + Semantic Scholar (AAAI, pp. 11838–11846) |
| rossi2023 (L17) | arXiv API + Semantic Scholar (Learning on Graphs Conference) |
| zhang2018gaan (L23) | arXiv API + Semantic Scholar (UAI) |
| jaume2019 (L16), shchur2018 (L25) | arXiv API; workshop papers cited as arXiv |
| zhu2020h2gcn (L22), gui2022 (L27), zeng2024 (L37) | arXiv API for authors/title; venue from LITERATURE_REVIEW (V-META, Phase 0) because Semantic Scholar returned only the arXiv record or rate-limited the request |
| breiman2001, chen2016, sen1968, kendall1938, davis2006 | Crossref by DOI (subtitles of chen2016 and liu2021tail from Crossref `subtitle`) |
| holm1979 | OpenAlex (Scand. J. Statist. 6, 65–70, 1979; no DOI exists in Crossref) |

**Additions to the literature register.** Six methodological references not in LITERATURE_REVIEW.md were added because
the manuscript uses their methods: Random Forest, XGBoost, Holm's procedure, Kendall's τ, the Theil–Sen estimator
(Sen 1968) and the AP/interpolation caveat (Davis and Goadrich 2006). Each was verified as above (D-114). Sources with
unverified content (L12, L20, L24, L42–L44) and L28 (not needed) are not cited.

## 5. Claim boundaries

| Prohibited claim | Manuscript status |
|---|---|
| State of the art | absent; the abstract and introduction state that the study is not a new state of the art |
| Confirmatory significance | absent; no "significant", no stars, Holm described as bookkeeping |
| Proven superiority | absent; "higher", "below", "associated with" only |
| Formal equivalence / non-inferiority | absent; PF7 rule described as a point-estimate rule, "not a non-inferiority test" |
| Verified neighbour reliability | absent; proxies described as descriptors, "not validated measures of neighbour reliability" |
| Causal gate interpretation | absent; gate summaries "describe the fitted gates and do not identify why" |
| Causal historical-event effects | absent; "We do not attribute the decline to any external event" |
| Proven leakage-free evaluation | absent; "we do not claim that TX is free of leakage" |
| Entity-disjoint evaluation | absent; "the evaluation is not entity-disjoint" |
| Real-time / deployment readiness | absent; retrospective snapshot setting; latencies "not deployment measurements" |
| Universal generalisation | absent; "specific to this data set and protocol" |

Automated scan hits accepted after review: "Training is equivalent to full-batch optimisation" (an exact property of
the loss reduction, TRAINING_ENGINE §2); "checked for scientific equivalence" (the amendment compatibility records);
"a synthetic check … confirmed identical … p-values" (supplement, the enumeration check). None concerns a model
comparison.

## 6. Research questions (frozen wording, RESEARCH_PROTOCOL §2)

| RQ | Evidence in the manuscript | Supported conclusion | Not supported / not claimed |
|---|---|---|---|
| RQ1 | PF1 (tabular vs GNN), PF2 and S-E2 (topology), RF observation | no consistent GNN advantage over the selected tabular model; no evidence that real topology helps GraphSAGE; Dir-SAGE higher on the real graph in 5/5 seeds | that message passing helps in general, or that topology never helps |
| RQ2 | PF3, PF4, S-UNIFORM, LOCAL/FULL analogues | directional aggregation and gating associated with higher TX AP | capacity-isolated or causal effect; feature-set independence |
| RQ3 | PF5, PF6, PF8 | not supported | that reliability conditioning cannot help |
| RQ4 | PF7, joint criterion, P1 secondary, worst-condition AP | not supported (criterion not met) | lower RDA as superiority; RA vs Dir-SAGE as an answer to RQ4 |
| RQ5 | T14, Fig. 4, support counts | sharp degradation after step 43 for all models | causal attribution |
| RQ6 | T05, Kendall τ, LOCAL/FULL analogues | performance and rankings depend on the feature set | leakage-inflation estimate |

The answers agree with RESEARCH_QUESTION_ANSWERS.md (FAZ 10) and SCIENTIFIC_CLAIM_AUDIT.md, apart from the corrected
roundings of E-25.
