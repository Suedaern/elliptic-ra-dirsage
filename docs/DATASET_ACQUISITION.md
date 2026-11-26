# Dataset Acquisition

Status: **DONE (Phase 2, 2026-11-26).** Code: `src/elliptic_gnn/data/license_gate.py`, `acquisition.py`, `pipeline.py`.

## 1. Licence gate (D-44)

The licence was re-verified **before** the download from the official Kaggle API:

| Item | Value |
|---|---|
| API source | `https://www.kaggle.com/api/v1/datasets/view/ellipticco/elliptic-data-set` (unauthenticated GET) |
| Retrieved at | 2026-11-26T07:54:14Z |
| Dataset identifier (`ref`) | `ellipticco/elliptic-data-set` |
| Owner (`ownerRef` / `ownerName`) | `ellipticco` / Elliptic; creator Claudio Bellei |
| Version | `currentVersionNumber` = 1 ("Initial release"); `lastUpdated` 2019-07-31T11:26:42.37Z |
| Licence (`licenseName`) | Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0) |
| Second, independent field | the description's "License" section: "Creative Commons Attribution-NonCommercial-NoDerivatives License 4.0 International" |
| Raw evidence | `docs/evidence/kaggle_api_dataset_view_2026-11-26.json` (byte-identical response, 10,835 bytes) |
| Evidence SHA-256 | `d48cb8d17afb8c7cfbd26714ac2beb789ccf527995d561b438eb3d00c92212b0` |
| Credentials | none used; the response was screened for token, secret and signature fields (none found) |

**Record.** `data/manifests/license_record.json` has the status `CONFIRMED_OFFICIAL_API`. It is not
`CONFIRMED_OFFICIAL_PAGE`, because no screenshot is on file. Reviewer approval comes from the project owner's Phase 2
instruction, which accepted verifiable official API metadata.

**Re-verification.** `verify_license_record` is called before every data command. It:
- re-validates the schema;
- re-hashes the evidence file;
- re-reads `ref`, `ownerRef`, `licenseName`/`licenseNameNullable` and `currentVersionNumber` from the raw JSON.

It fails closed on any mismatch. A Creative Commons link alone, or a third-party host, is rejected by the schema.

## 2. Download

- **Endpoint (official only):** `https://www.kaggle.com/api/v1/datasets/download/ellipticco/elliptic-data-set`.
  - It answered with HTTP 302 to Kaggle's own storage bucket (`storage.googleapis.com/kaggle-data-sets/284040/...`).
  - The redirect guard refuses any other host.
  - The signed redirect URL contains a temporary access signature and was **not logged or stored**.
- **Authentication:** none was required. If the endpoint returns 401 or 403, the command stops and points to the manual
  procedure (§4). Credentials are never requested, stored or logged, and no global Kaggle configuration was created.
- **Download result:** `data/raw/elliptic/archive/elliptic-data-set_v1.zip`, 153,218,318 bytes, in 6.5 s.
  - The file was streamed through a `.part` file and is never overwritten.
  - Archive SHA-256: `70ed052c52002392720615a03261039b62d1ad594f6081ad021cb174a8ad5717`.
- **Consistency:** the sum of the extracted sizes (697,459,499 bytes) equals the API's `totalBytes`.

## 3. Extraction (safety checks)

Before anything is written, every member is checked against the exact expected list. Absolute paths, traversal,
symbolic links, oversize members (> 2 GiB) and unexpected members are rejected, and `testzip` verifies each CRC
(corrupt data raises an `AcquisitionError`). Files are written next to `data/raw/elliptic/`, without overwrite.

| Archive member | Size (bytes) | SHA-256 |
|---|---|---|
| `elliptic_bitcoin_dataset/elliptic_txs_features.csv` | 689,683,771 | `fd7f83573443c9e302e371d3f110e3b6224160f5d1ed8a287757936127800ff0` |
| `elliptic_bitcoin_dataset/elliptic_txs_classes.csv` | 3,305,144 | `93e2e7b2405c735ba752bf6ba06b947561deddd1f5a8fc91e46f6a4c0e439493` |
| `elliptic_bitcoin_dataset/elliptic_txs_edgelist.csv` | 4,470,584 | `a35053ba68a98e4382cae2ba65b9d9e36b23b6439e02dff084971b1b72a5156e` |

`data/raw/` is git-ignored. The raw files are treated as immutable.

## 4. Manual procedure (fallback, not needed this time)

1. Sign in to Kaggle and open https://www.kaggle.com/datasets/ellipticco/elliptic-data-set.
2. Download the archive. Do not use mirrors.
3. Copy it into place without overwriting (`elliptic_gnn.data.acquisition.copy_manual_archive`) as
   `data/raw/elliptic/archive/elliptic-data-set_v1.zip`.
4. Run `elliptic-gnn data validate` and `elliptic-gnn data manifest`. Hash differences from §2–3 must be investigated
   before use.

## 5. Commands

```powershell
elliptic-gnn data status            # licence gate, raw files, manifest state
elliptic-gnn data download          # licence gate -> official download -> safe extraction (refuses to overwrite)
elliptic-gnn data validate          # integrity validation (integrity-only access, audited)
elliptic-gnn data manifest [--verify | --rebuild]
elliptic-gnn data feature-mapping
elliptic-gnn data split-validate
elliptic-gnn data eda               # development period only
```
