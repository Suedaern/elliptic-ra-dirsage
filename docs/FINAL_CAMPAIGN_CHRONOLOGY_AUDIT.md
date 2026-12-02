# Final Campaign Chronology Audit (FAZ9-FINAL)

Status: **PASSED** (FAZ 10, 2026-12-02). No authorisation violation was found; the analysis proceeded.

Sources (read-only): `configs/authorizations/FAZ9-FINAL-A1.json` (sealed final-test authorisation),
`artifacts/test_access/authorization.json` (signed test-access authorisation; git-ignored; only its validity fields
were read), `artifacts/manifests/ledger.sqlite` (attempts and events), `artifacts/manifests/test_access_audit.jsonl`
(every test-access request), `artifacts/manifests/test_campaigns.json` (lock registry) and the file times of the
write-once final manifests. Validity was not inferred from the closure timestamp.

## 1. Timeline (UTC)

| Time | Event | Source |
|---|---|---|
| 2026-11-29 18:02:37 | Signed test-access authorisation valid from (valid until 2026-12-01 18:02:37) | test-access authorisation |
| 2026-11-29 18:03:30 | `FAZ9-FINAL-A1` issued (expires 2026-12-01 18:03:30); 3 graph + 670 inference operations, 0 training | final-test authorisation |
| 2026-11-29 18:05:01 | Lock opened atomically (`mode: open`, first access request granted) | access audit, lock registry |
| 2026-11-29 18:05:28.6 | First operation started (test graph construction) | ledger |
| 2026-11-29 18:05:32 | The only raw test-data read (`final_test_data_access`, purpose: test graph construction, steps 35-49) | access audit |
| 2026-11-29 23:19:59.5 | Last operation started | ledger |
| 2026-11-29 23:20:00.2 | Last operation completed | ledger |
| 2026-11-29 23:21:32-23:24:07 | Write-once final prediction and metric manifests, FAZ 10 input manifest, aggregate tables, artifact verification (stored artifacts only) | file times |
| 2026-12-01 18:02:37 | Test-access authorisation expired | test-access authorisation |
| 2026-12-01 18:03:30 | `FAZ9-FINAL-A1` expired | final-test authorisation |
| 2026-12-01 18:08:19.95 | `FAZ9-FINAL-A1` revoked (administrative closure after expiry) | final-test authorisation |
| 2026-12-01 18:08:20 | Lock closed: `LOCKED_CAMPAIGN_LIMIT_REACHED`, campaigns 1/1 | access audit, lock registry |

## 2. Durations

| Quantity | Value | Meaning |
|---|---|---|
| Authorisation validity | 48 h 00 min (both authorisations) | window in which an operation could be authorised |
| Actual operation execution | 18:05:28.6 → 23:20:00.2 = **5 h 14 min 32 s** | first start to last end over 673 operations (the reported "5 h 16 min" is lock opening to last end) |
| Sum of in-process job bodies | 0.125 h (449 s) | ledger `runtime_s`; the rest of the wall time is process start-up and model loading of one process per operation |
| Gaps between consecutive operations | maximum 38.1 s; none above 120 s; no overlap | no interruption, no continuation |
| Elapsed campaign-open time (lock OPEN) | 18:05:01 (11-29) → 18:08:20 (12-01) = **48 h 03 min 19 s** | the lock stayed OPEN while the authorisations were idle |
| Idle period with valid authorisations | 23:20:00 (11-29) → 18:02:37 (12-01) ≈ 42 h 43 min | no access request, no ledger attempt, no event |
| Post-execution verification | 23:21-23:24 (11-29) and the 12-01 documentation work | stored artifacts only (no access request in the audit log) |
| Lock OPEN with no valid authorisation | 18:03:30 → 18:08:20 (12-01) ≈ 4 min 50 s | expired authorisations cannot authorise anything; no request or attempt occurred |
| Closure | 18:08:19.95 revocation, 18:08:20 lock closure | administrative; nothing executed |

## 3. Per-operation verification

- 673 ledger attempts with stage `test`, all `COMPLETED`; every planned, start and end time lies inside
  [18:03:30 on 11-29, 18:03:30 on 12-01] (final-test authorisation) and inside the test-access validity window.
- 2,692 ledger events of these attempts, from 18:05:28.600 to 23:20:00.165 (11-29); no event afterwards.
- 674 test-access requests, all `GRANTED`, from 18:05:01 to 23:19:53 (11-29): one `open` (campaign opening) and 673
  `continue` (one per operation process). Granted test access after 23:19:53: **none**.
- One raw test-data read (graph construction); the other 672 operations used the stored test graphs.
- Ledger attempts of any stage starting after the last test operation: **none**.
- Classification: AUTHORIZED_TEST 673, UNAUTHORIZED 0, UNKNOWN 0 (`campaign-audit`).

## 4. Finding

Every operation ran within both authorisations, before their expiry. The campaign was closed about two days after
the last operation, so the lock was formally OPEN for 48 h 03 min, of which 42 h 43 min was idle with valid
authorisations and about 5 min after both had expired. No test data access or model execution occurred outside the
5 h 15 min execution period. The late closure is a procedural observation, not a violation: it is recorded here and
in the FAZ 10 report, and the recommendation for any future campaign is to close the lock immediately after
verification.
