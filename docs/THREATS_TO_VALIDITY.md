# Threats to Validity (Phase 0.6)

Status: **DRAFT**. Severity and likelihood: H / M / L.

| ID | Threat | Description | Sev. | Lik. | Mitigation | Residual risk | Verification |
|---|---|---|---|---|---|---|---|
| T01 | Temporal leakage | Future snapshots influence training (message passing, scaling, weights, selection) | H | L | Per-snapshot graphs; fold-local scalers and weights; fail-closed test lock | L | Phase 3 sentinel tests: a cross-step edge assertion; test loader without token raises |
| T02 | Feature leakage | FULL features aggregate one-hop *forward* neighbours (L01); L09 reports that the common split is not isolated (address reuse) | H | H (known) | Label FULL results "retrospective"; LOCAL primary for topology; read L09 and quantify where possible | M (we cannot rebuild the features) | Literature check before Phase 2; documented caveat |
| T03 | Aggregated-feature confounding | FULL already encodes the neighbourhood, so GNN-vs-tabular gains on FULL do not isolate message passing | H | H | E2 uses LOCAL as the primary; interaction contrast LOCAL vs FULL | L | E2 design review |
| T04 | Snapshot vs real-time | Whole-snapshot context (about 3 h) and forward features are not available in real time; within-step ordering is unknown | M | H | Claims limited to snapshot-level retrospective classification | L | Paper wording review (Phase 11) |
| T05 | Label selection bias | Labels exist only for about 23% of nodes and come from heuristics or entity knowledge (L01); labelled nodes are not a random sample | H | H | Caveat stated; metrics conditional on labelled nodes; E9a unknown-removed sensitivity | M | E9a |
| T06 | Unknown-node bias | Unknown nodes shape message passing, and their own (unseen) class mix may differ | M | M | Kept by default (documented); E9a removes them | M | E9a |
| T07 | Class imbalance | About 10% illicit overall; it varies by step | M | H | AP primary; WBCE default; E5; low-FPR operating point | L | E5 |
| T08 | Model capacity confounding | Dir-SAGE has about 1.5× the transform parameters of SAGE; the gate adds more | H | H | Parameter counts reported; dirsage_pm; uniform-fusion control | L–M | E4; parameter table |
| T09 | HPO budget imbalance | Some families get more effective tuning; controls inherit their parent's hyperparameters | M | M | Equal trial budgets; failed trials logged; inheritance documented; optional extended HPO for the controls | M | HPO logs |
| T10 | Temporal dependence | Nodes within and across steps are dependent | H | H | Step-level and block bootstrap; no node-level naive bootstrap | M | SAP §5 |
| T11 | Limited statistical power | n = 15 test steps; few illicit nodes after step 43 | H | H | Pre-registered small primary family; CIs; pre/post-43 stratification; power stated explicitly | H (inherent) | Report |
| T12 | Single dataset | One dataset, one blockchain, 2016–2017-era behaviour (era to be verified) | M | H | Stated as a limitation; AMLworld (L07) noted as future work | H | n/a |
| T13 | Gate interpretation | Gate weights are not explanations; masking mechanically sets α | M | H | Descriptive language; masked nodes analysed separately | L | Paper review |
| T14 | Hardware constraints | 4 GB VRAM; CPU-only torch installed now | M | M | Measured in the pilot; CPU fallback documented as a deviation | L | Phase 6 profiling |
| T15 | Nondeterministic ops | CUDA scatter/atomic adds; XGBoost GPU | M | M | Seeds; the deterministic flag where available; determinism check in the pilot; seed variance reported | L–M | Pilot determinism runs |
| T16 | Reproducibility failure | Unpinned dependencies, overwritten artifacts, hidden reruns | H | M | Lock file; ledger; immutable run directories; config hashes; git commit and dirty flag | L | Phase 1 tests; Phase 11 rebuild |
| T17 | Post-hoc hypothesis modification | Changing RQs or metrics after seeing results | H | M | This pre-registration; ERRATA for every deviation; git history | L | Diff of the docs before and after unlock |
| T18 | Test contamination | Test data influence any decision | H | L | Fail-closed token; single campaign; approval file with the manifest hash | L | Sentinel tests; audit of access logs |
| T19 | Benchmark-protocol mismatch | Different splits (1–28 vs 1–34 training) make comparison with L01 and L10 inexact | L | H | State it; optional Option B run as a sensitivity analysis | L | n/a |
| T20 | Feature-count ambiguity | 166 (L01) vs 165 (L10) features; position of the time column | M | M | Verified from the raw files in Phase 2 before any feature set is frozen | L | Phase 2 schema check |
