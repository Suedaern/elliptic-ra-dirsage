# Threats to Validity

Status: **DRAFT** (revised in Phase 0-R1 and Phase 1). Severity and likelihood: H / M / L. T01–T20 are from Phase 0 (updated where noted); T21–T27 were added in Phase 0-R1; T28–T31 were added in Phase 1 after reading L09 in full (LEAKAGE_PAPER_ASSESSMENT); T32 and updates to T02, T03, T21, T28–T31 in Phase 1-R1 (TX-primary protocol).

| ID | Threat | Description | Sev. | Lik. | Mitigation | Residual | Verification |
|---|---|---|---|---|---|---|---|
| T01 | Temporal leakage | Future snapshots influence training | H | L | Per-snapshot graphs; fold-local scalers and weights; fail-closed test lock | L | Phase 3 sentinels |
| T02 | Feature leakage | FULL features and out-direction proxies use forward neighbours; LOCAL and FULL contain the reported future address aggregates (L09 M2) | H | H | "Retrospective" label; TX primary for all confirmatory analyses (D-37); LOCAL/FULL secondary only | M | Literature; Phase 2 schema check |
| T03 | Aggregated-feature confounding | FULL encodes the original neighbourhood | H | H | TX for E2-TOPO and E5-ROB; FULL only in the secondary benchmark | L | Design review |
| T04 | Snapshot vs real-time | Whole-snapshot context; unknown within-step order | M | H | Claim scope (RESEARCH_PROTOCOL §1) | L | Paper review |
| T05 | Label selection bias | Labels are not a random sample (L01) | H | H | Caveat; metrics conditional on labelled nodes; O-UNK | M | n/a |
| T06 | Unknown-node bias | Unknown nodes shape message passing and the proxies | M | M | Kept by default; O-UNK optional | M | n/a |
| T07 | Class imbalance | About 10% illicit, varying over time | M | H | AP primary; weighted BCE; low-FPR operating point; O-LOSS optional | L | n/a |
| T08 | Capacity confounding | Dir-SAGE has 1.5× GraphSAGE's transform parameters; the gate adds about 5%; RI adds about 4·d_h | M | H | Parameter counts reported; C7; O-PM optional | M | Parameter table |
| T09 | HPO budget | **Small budget (6–8 configurations)**; FULL inherits LOCAL hyperparameters; C7 inherits RA's | H | H | Shared GNN configuration list; strong defaults; documented; O-HPO+ optional | M–H | HPO logs |
| T10 | Temporal dependence | Nodes are dependent within and across steps | H | H | Step-level bootstrap; seeds and realisations collapsed | M | SAP §4–6 |
| T11 | Limited power | n = 15 steps; few illicit nodes after step 43; 7 Holm-corrected tests | H | H | Small pre-registered family; CIs; power stated | H | Report |
| T12 | Single dataset | One blockchain and one era | M | H | Limitation stated; second dataset out of scope | H | n/a |
| T13 | Gate interpretation | Gates are not explanations; masks fix α mechanically | M | H | Descriptive language; masked nodes analysed separately | L | Paper review |
| T14 | Hardware | 4 GB VRAM; currently CPU-only torch | M | M | Phase 1 venv plan; pilot profiling | L | Phase 1/6 |
| T15 | Nondeterminism | CUDA scatter operations | M | M | Determinism check in the pilot; seed ensemble | L–M | Pilot |
| T16 | Reproducibility | Dependencies, overwrites, hidden reruns | H | M | Lock file, ledger, hashes, immutable run directories | L | Phase 1 tests |
| T17 | Post-hoc changes | Changing RQs or metrics after results | H | M | This pre-registration; ERRATA; Phase 0-R1 changes logged **before** any data access | L | Git diff |
| T18 | Test contamination | Test data influence decisions | H | L | Token; single campaign | L | Sentinels |
| T19 | Benchmark mismatch | Training on 1–28 (not 1–34) differs from L01/L10 | L | H | Stated | L | n/a |
| T20 | Feature-count ambiguity | 166 vs 165 columns | M | M | Phase 2 schema verification | L | Phase 2 |
| T21 | **Entity overlap across splits** (updated in Phase 1) | L09 §4.3 reports that addresses recur across the training, validation and test splits, and that address-level features and entity-derived labels are shared by every transaction of an address. The size of the overlap is not reported and cannot be measured from the anonymised CSVs. | H | **H (reported mechanism; size unknown)** | No entity-disjoint claim; claim scope R1 (D-37); TX primary removes only the M2 feature channel (D-37); bootstrap and chronological splitting do not address M3 | M–H | Phase 2 schema check; D-37 |
| T22 | **Selection-on-validation optimism (new)** | F3 validation is used for early stopping, selection and thresholds | M | H | Development metrics labelled optimistic; the test set is the only unbiased estimate | L | n/a |
| T23 | **Perturbation realism (new)** | P1 and P2 are synthetic, not real-world noise models or attacks; P2 may not reach its target in hub-dominated snapshots | M | H | Labelled synthetic; realised ratios reported; snapshots that miss the target flagged | M | Manifest checks |
| T24 | **Proxy interpretation (new)** | "Reliability" proxies (degree, similarity) are not validated reliability measures; input-space cosine similarity may reflect irrelevant feature dimensions | M | H | Terminology rule; C7 control; descriptive analysis only | M | Paper review |
| T25 | **Proxy distribution shift (new)** | Degree and similarity distributions drift over time and under perturbation; the scaler extrapolates | M | M | Ranges reported, not clipped; the proxy shift is part of the E6 analysis | M | E6 |
| T26 | **Control indirectness (new)** | In C7 the gate can see the proxies indirectly via z_self, which weakens the contrast | M | M | Stated; readout-only variant noted as optional | M | Design review |
| T27 | **Licence constraints (new)** | Under CC BY-NC-ND 4.0, data-derived artifacts are not redistributed, which limits external reproduction | M | H | Release code, configs, hashes and instructions to rebuild from the official source | L | Phase 11 |
| T28 | **Look-ahead address features** | Features 23–94 (72 of the 93 LOCAL features) are address aggregates computed at block 575,059, after the test period (L09 §3.2, §4.2) | H | H (reported) | **Excluded from the primary TX set (D-37)**; present only in the secondary LOCAL/FULL benchmark, where results carry the caveat | L for primary analyses; H for LOCAL/FULL | Phase 2 index check |
| T29 | **Truncated neighbourhoods (Phase 1)** | Per-step time windows drop predecessors (L09 §4.4). In-degree, and thus the proxy d_in and the direction analysis, partly measure snapshot truncation rather than transaction flow. | M | H (reported) | Proxies described as properties of the released graph; no flow-level interpretation | M | Paper review |
| T30 | **Dataset-wide normalisation (Phase 1)** | The released values are z-scored with whole-dataset statistics (L09 §4.1). | M | H (reported) | Fold-train re-standardisation removes the dependence exactly for affine z-scores; tree models are invariant (LEAKAGE_PAPER_ASSESSMENT §4) | L | Unit test of the identity in Phase 3 |
| T31 | **Differential leakage benefit (Phase 1)** | Models that exploit the address-level aggregates (M2/M3) may gain more from leakage, which biases relative rankings (e.g. tree models vs GNNs). | H | M | Rankings reported with this caveat; RQ6 compares rankings on TX (no address aggregates) vs LOCAL/FULL; TX is primary for confirmatory claims (D-37) | M | D-37 |
| T32 | **Feature-set confounds and configuration transfer (Phase 1-R1)** | TX vs LOCAL/FULL differ in dimensionality (21/93/165) and information content as well as leakage; LOCAL/FULL reuse TX-selected configurations | M | H | RQ6 descriptive; TX–LOCAL gap never reported as a leakage-inflation estimate; no feature-set-specific optimality claim; optional O-SEC-HPO | M | Paper review |
