# Historical Audit Correction (ERRATA E-16 resolution, amendment v1.0.5)

## Problem

After the v1.0.4 freeze, `research main-audit --campaign FAZ7B-MAIN` failed one strict check: it required the
completed, revoked FAZ 7B authorisation to be bound to the *current* freeze record. The same would have happened to
the FAZ 8 audits after any later freeze. Requiring historical authorisations to reference the newest freeze confuses
two different questions.

## Two semantics

| | Active execution (unchanged) | Historical audit (new) |
|---|---|---|
| Question | May this record run a job now? | Was this record valid evidence when the campaign ran, and are its artifacts usable now? |
| Freeze | the current freeze record | the record it was issued under, which must be in the verified chain |
| State | sealed, not revoked, not closed, unexpired | sealed; revoked and closed after completion (valid evidence) |
| Bindings | every live binding (source, environment, plan, data, …) | source and environment of the original freeze record; chain head a verified link |
| Compatibility | – | every transition from the original freeze to the current one is a verified, compatible link and leaves the use-critical categories identical (models, training loop, checkpoint format, data adapter, features / proxies / graphs, dataset and splits, metrics, thresholds) |
| Job level | guard (allowlist, binding, dependencies, no retry) | each attempt started inside the window and before revocation, with the original freeze, source and environment (`job_provenance`); identity, configuration and artifact hashes (campaign aggregation) |

Implementation: `experiments/historical_audit.py` (`historical_binding`, `compatible_for_use`), used by `audit_main`
and `audit_phase8` (and by `audit_final`) only when the audited authorisation is revoked and bound to an earlier
freeze record. Active guards are not modified; no historical authorisation record is rewritten; no new execution
authorisation is created to make an audit pass.

## Results (real repository, read-only)

| Authorisation | Original freeze | Historical audit |
|---|---|---|
| FAZ7B-MAIN | v1.0.3 (`3622e9e4…`) | PASSED (all checks) |
| FAZ8-GRAPH, FAZ8-CTRL, FAZ8-ROB | v1.0.4 (`ff0bf224…`) | PASSED |

`research main-audit --campaign FAZ7B-MAIN` and `phase8-audit` pass again under v1.0.5 (PROTOCOL_FREEZE_v1.0.5.md).

## Tests

`tests/unit/test_historical_audit.py`: valid historical FAZ 7B and FAZ 8 authorisations; missing original freeze;
source, environment and chain-head mismatch; not revoked (active record is not historical evidence); edited record;
corrupted compatibility link; changed training semantics (`compatible_for_use`); revoked historical authorisations
presented for new execution (refused with REVOKED / PROTOCOL_HASH before any job body). Sentinel F32. Wrong checkpoint
provenance: a final checkpoint slot whose original freeze is not in the verified chain is ineligible
(`finaltest.plan.build_final_checkpoint_manifest`). Synthetic historical audits after closure of a final campaign:
`tests/integration/test_final_test_synthetic.py`.
