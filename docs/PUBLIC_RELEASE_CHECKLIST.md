# Public Release Checklist

Status: prepared in FAZ 11. **Nothing has been published, pushed or uploaded.** A public release is a separate,
explicit user decision. This checklist states what may and may not be released and the checks to run immediately
before a release.

## 1. Licence position

| Item | Licence / rule |
|---|---|
| Elliptic data set | CC BY-NC-ND 4.0 (official Kaggle API metadata recorded in `data/manifests/license_record.json`, evidence `docs/evidence/kaggle_api_dataset_view_2026-11-26.json`, SHA-256 `d48cb8d1…`, status CONFIRMED_OFFICIAL_API). Non-commercial; **no derivatives may be redistributed**; attribution to Elliptic and Weber et al. (2019) required |
| Repository source code | MIT (`LICENSE`), own code only |
| Rule | The MIT licence does **not** cover the data set, data-derived artifacts, third-party publications or fonts. The code licence never overrides the data licence |
| Conservative interpretation (DATASET_SPECIFICATION §2.2, D-21) | raw files, processed or modified data, graph tensors, perturbed graphs, split ID lists with data values, transaction identifiers, node-level predictions and model checkpoints are treated as derivatives and are not redistributed |

## 2. Permitted content

- Source code (`src/`, `tests/` with synthetic fixtures only, `scripts/`, `paper/tools/`).
- Configuration and frozen protocol records (`configs/` without secrets; `artifacts/manifests/protocol_freeze/`).
- Documentation (`docs/`), including reports and errata.
- Aggregate result files: `artifacts/analysis/FAZ10/` (results, tables, figures; aggregate statistics only),
  `artifacts/metrics/*` aggregate summaries, manifests that contain hashes and counts only.
- Manuscript sources and publication derivatives (`paper/`), subject to venue rules.

## 3. Excluded content (must not be in a public package)

| Excluded | Where it lives | Protection |
|---|---|---|
| raw data files | `data/raw/` | git-ignored |
| processed transaction-level data | `data/processed/` | git-ignored |
| split ID lists / transaction identifiers | `data/manifests/splits/` | git-ignored; only hashes committed |
| graph artifacts, perturbed graphs, SP permutations | `artifacts/graphs/`, `artifacts/perturbations/` | git-ignored |
| checkpoints, predictions, campaign and final-test run artifacts | `artifacts/checkpoints/`, `artifacts/predictions/`, `artifacts/campaigns/`, final-test run directories | git-ignored; `*.pt`, `*.npz`, `*.parquet`, … ignored under `artifacts/` |
| private signing keys, authorisation secrets, credentials | kept outside the repository | `*.key`, `*.pem`, `.env*`, `kaggle.json`, `credentials*.json`, `secrets*.yaml` ignored |
| local ledger / audit logs with machine paths | local state | git-ignored |

## 4. Pre-release checks (run on the exact commit to be released)

- [ ] `git status` clean; release from a tagged local commit.
- [ ] `git ls-files` contains no file under the excluded paths of §3 and no `*.pt, *.pth, *.ckpt, *.npy, *.npz,
      *.parquet, *.pkl, *.joblib, *.key, *.pem` file (FAZ 11 check: none).
- [ ] No transaction identifier values in tracked files: tracked files mention `txId` only as column or schema names
      (FAZ 11 scan of non-code files: schema mentions only).
- [ ] No node-level predictions: aggregate outputs contain no array longer than the number of models × seeds × steps
      (FAZ 10 check: no array > 200 entries in `results.json`).
- [ ] No secrets: scan for key material and tokens (FAZ 11 scan: none found).
- [ ] Personal data: author names, e-mail addresses and machine-specific paths appear only where the authors
      intend; the manuscript has placeholders for author, affiliation, venue and acknowledgment.
- [ ] Fonts: PDF figures embed a Times New Roman subset (TrueType); confirm that the target venue accepts embedded
      system fonts, or re-render with a free font (STIX) by changing `font.serif` in `paper/tools/render_figures.py`.
- [ ] Data licence notice in the README and the manuscript's Data and Code Availability section.
- [ ] `python paper/tools/verify_manuscript.py`, `research analysis-verify`, full regression pass.
- [ ] Remote creation and push only after explicit user approval (none given in FAZ 11).

## 5. Status at the end of FAZ 11

| Check | Result |
|---|---|
| Restricted file types tracked | none |
| Excluded paths tracked | none |
| Transaction identifiers tracked | none (schema names only) |
| Secrets tracked | none |
| Licence evidence | present and recorded |
| Remote / push / publication | **not performed** |
