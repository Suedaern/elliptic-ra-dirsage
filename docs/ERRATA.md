# Errata and Protocol Deviations

Every deviation from an approved protocol, every error found after the fact, and every non-trivial rerun is recorded
here: date, phase, description, impact, action, affected runs.

| # | Date | Phase | Description | Impact | Action | Runs |
|---|---|---|---|---|---|---|
| E-01 | 2026-11-25 | 0 | Phase 0 consistency check: in `experiment_matrix_draft.yaml`, E9c lacked its depth factor (30 vs 60 fits). Found by the check before the Phase 0 commit. | None (fixed before commit) | Added `depths: [1, 3]` | none |
| E-02 | 2026-11-25 | 0-R1 | The Phase 0 report stated literature counts of 25 V-FULL/META, 3 V-SECONDARY and 3 PARTIAL (of 31). A recount from the entry tags gives 27 / 2 / 2. | Reporting error only; no source was misrepresented | Counts corrected in LITERATURE_REVIEW; the validator now derives counts from the tags | none |
| E-03 | 2026-11-25 | 0-R1 | An intermediate Phase 0-R1 draft of MODEL_DESIGN understated the gate overhead as 1.4–1.5%. Correct value: about 4.7% of a directional layer at d_h = 64 (579 / 12,352). The Phase 0 version gave only the formula, which was correct. | Affected the justification for making the PM control optional | Corrected before commit | none |

## Phase 0-R1 notes (design revisions, not deviations; no protocol had been approved)
- The research direction, RQs, model set, budget and statistics plan were revised at the user's request (DECISION_LOG D-01R … D-27) **before any data access or experiment**.
- The Phase 0 RQ1–RQ7 are mapped to the new RQ1–RQ5 plus supporting analyses (D-25).
