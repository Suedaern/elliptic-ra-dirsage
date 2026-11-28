# Result Consistency Audit (FAZ 7B results, before FAZ 8)

Status: FAZ 8 §3, 2026-11-28, protocol v1.0.3 (HEAD `ae0bfbf`). **DEVELOPMENT / VALIDATION only.** No new
inference was run: every value below was recomputed from the registered prediction artifacts and immutable
manifests of FAZ7A-HPO and FAZ7B-MAIN. The original reports are preserved unchanged; this record and ERRATA E-14
are the correction.

## 1. Scope and method

| Check | Source | Result |
|---|---|---|
| Pooled AP of all 105 main slots | `predictions_val.npz` of each slot (hash-verified) vs. `main_development_summary_FAZ7B-MAIN.json` | 105/105 identical (max abs. difference 0) |
| Rankings per feature set | recomputed seed means | identical to MAIN_DEVELOPMENT_RESULTS.md §2; no ties (minimum adjacent gap 0.0011) |
| Kendall τ between feature-set rankings | recomputed | TX–LOCAL −0.047619, TX–FULL −0.047619, LOCAL–FULL 1.0 (as reported) |
| Paired RA-DirSAGE comparisons | recomputed per seed | identical to the reported means, SDs and sign agreement |
| Threshold provenance | threshold manifest vs. checkpoint and prediction hashes | 105/105 bound to their checkpoint and canonical validation predictions |
| Feature-set difference ranges quoted in prose | recomputed seed-paired differences | **one inaccurate range** (§2) |

## 2. Inconsistency found

`docs/FEATURE_SET_SENSITIVITY.md` §1, last sentence: "TX is lower than LOCAL and FULL for every model and every seed
(−0.18 to −0.37 on average)."

- "for every model and every seed": **correct** (all 70 seed-paired differences are negative).
- "−0.18 to −0.37 on average": **inaccurate.** The per-model means of the seed-paired differences (table in
  MAIN_DEVELOPMENT_RESULTS.md §2, which is itself correct) span:

| Contrast | Range of model means | Range of seed-level differences |
|---|---|---|
| TX − LOCAL | −0.374 (RF) to −0.175 (Dir-SAGE) | −0.469 to −0.064 |
| TX − FULL | −0.374 (RF) to −0.152 (Dir-SAGE-G) | −0.435 to −0.120 |

Corrected sentence: "TX is lower than LOCAL and FULL for every model and every seed (model means of the seed-paired
differences from −0.15 to −0.37; seed-level differences from −0.06 to −0.47)."

## 3. Impact

None on any number in a table, manifest, ranking, comparison or decision: the error was a rounded prose summary of a
correct table. No conclusion changes. The original document is not edited (ERRATA E-14).
