# Threats to Validity

Status: **DRAFT** (revised in Phase 0-R1). Severity and likelihood: H / M / L. T01–T20 are from Phase 0 (updated where noted); T21–T27 are new.

| ID | Threat | Description | Sev. | Lik. | Mitigation | Residual | Verification |
|---|---|---|---|---|---|---|---|
| T01 | Temporal leakage | Future snapshots influence training | H | L | Per-snapshot graphs; fold-local scalers and weights; fail-closed test lock | L | Phase 3 sentinels |
| T02 | Feature leakage | FULL features and out-direction proxies use forward neighbours; L09 reports non-isolated splits | H | H | "Retrospective" label; LOCAL primary for topology and robustness; L09 caveat | M | Literature; schema check |
| T03 | Aggregated-feature confounding | FULL encodes the original neighbourhood | H | H | LOCAL for E2-TOPO and E5-ROB; FULL robustness optional | L | Design review |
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
| T21 | **Entity overlap across splits (new)** | Addresses or entities may recur across training and test (reported in general terms by L09). This cannot be audited without identifiers. | H | M (unverified) | Claims limited to chronological generalisation; no entity-disjoint claim; read L09 in full if possible | M–H | Phase 2 schema check (identifiers absent?) |
| T22 | **Selection-on-validation optimism (new)** | F3 validation is used for early stopping, selection and thresholds | M | H | Development metrics labelled optimistic; the test set is the only unbiased estimate | L | n/a |
| T23 | **Perturbation realism (new)** | P1 and P2 are synthetic, not real-world noise models or attacks; P2 may not reach its target in hub-dominated snapshots | M | H | Labelled synthetic; realised ratios reported; snapshots that miss the target flagged | M | Manifest checks |
| T24 | **Proxy interpretation (new)** | "Reliability" proxies (degree, similarity) are not validated reliability measures; input-space cosine similarity may reflect irrelevant feature dimensions | M | H | Terminology rule; C7 control; descriptive analysis only | M | Paper review |
| T25 | **Proxy distribution shift (new)** | Degree and similarity distributions drift over time and under perturbation; the scaler extrapolates | M | M | Ranges reported, not clipped; the proxy shift is part of the E6 analysis | M | E6 |
| T26 | **Control indirectness (new)** | In C7 the gate can see the proxies indirectly via z_self, which weakens the contrast | M | M | Stated; readout-only variant noted as optional | M | Design review |
| T27 | **Licence constraints (new)** | Under CC BY-NC-ND 4.0, data-derived artifacts are not redistributed, which limits external reproduction | M | H | Release code, configs, hashes and instructions to rebuild from the official source | L | Phase 11 |
