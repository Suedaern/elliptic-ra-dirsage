# E-18 Formatting Normalisation (amendment v1.0.6)

Status: **RESOLVED** (FAZ 10). ERRATA E-18 is kept; its resolution is appended there.

## 1. Scope

Exactly the four files recorded in E-18 were reformatted with `ruff format`, before any other v1.0.6 source change:

| File | Change |
|---|---|
| `src/elliptic_gnn/experiments/hpo_continuation.py` | one wrapped `auth.model_dump(...) \| {...}` expression joined onto one line |
| `src/elliptic_gnn/experiments/main_campaign.py` | `seal_main(...)` call joined onto one line |
| `src/elliptic_gnn/experiments/phase8_campaign.py` | one wrapped expression joined onto one line |
| `src/elliptic_gnn/finaltest/campaign.py` | `seal_final(...)` call joined onto one line |

Diff: 4 files, 4 insertions, 12 deletions; every changed line is a line break or indentation change.

## 2. Equivalence evidence

- **AST:** SHA-256 of `ast.dump(ast.parse(source))` (without positions) is identical before and after for all four
  files.
- **Diff inspection:** the only tokens that moved are the operands of the closure expression
  `auth.model_dump(mode="python") | {"revoked": True, "closed_at": datetime.now(tz=UTC)}`.
- **Gates:** after the change `ruff format --check` reports every file formatted; `ruff check` and `mypy --strict`
  pass.
- **Regression and audits:** the full regression in the v1.0.6 frozen state and the historical audits
  (`pilot-audit`, `campaign-audit`, `main-audit`, `phase8-audit` ×3, `final-audit`) pass (PHASE_10_REPORT.md).
- **Scientific policy:** none of the four files is in the compatibility record's scientific-semantics scope; all
  14 semantic categories stay byte-identical (SCIENTIFIC_EQUIVALENCE_AUDIT_v1.0.6.md).

## 3. What was not changed

Historical source snapshots, freeze records, compatibility records and authorisations are untouched. The v1.0.5
record keeps the pre-normalisation source fingerprint; the v1.0.6 record binds the normalised files.
