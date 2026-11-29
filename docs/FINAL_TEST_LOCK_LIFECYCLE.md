# Final Test Lock Lifecycle (amendment v1.0.5)

The locked test (steps 35–49) may be evaluated by exactly **one** campaign (`campaigns_allowed: 1`). The lock is an
application-level discipline control (`infrastructure/test_access.py`, `TestAccessGuard`), not a security boundary;
every request is audited (`artifacts/manifests/test_access_audit.jsonl`), the HMAC key lives outside the repository and
the signed test-access authorisation file is git-ignored.

## States

```
LOCKED (0/1) --open--> OPEN(campaign C, manifest M) --close--> LOCKED_CAMPAIGN_LIMIT_REACHED (C: CLOSED)
                          |  ^
                          +--+ continue (same C, same M, valid signature): process grant, registry unchanged
```

| Transition | Requirements | Effect |
|---|---|---|
| open | phase `phase9_final_test`; signed authorisation verifies (HMAC, statement, validity window); manifest hash = final test plan; configuration set = plan; no campaign recorded | registry record `{campaign_id, manifest_sha256, state: OPEN, opened_at}` written atomically; process grant |
| continue | everything above, and the registry holds campaign C in state OPEN with the same manifest | process grant only (one per operation process); registry unchanged |
| close | campaign C is OPEN | state CLOSED, `closed_at`, reason; audit event; permanent |

Refusals: a second campaign (`CAMPAIGN_LIMIT_REACHED`), reopening (`CAMPAIGN_ALREADY_EXECUTED`), continuing an unknown
(`CAMPAIGN_NOT_OPEN`), closed or legacy-consumed (`CAMPAIGN_CLOSED`) campaign, another manifest (`MANIFEST_MISMATCH`),
an expired or forged authorisation (`AUTHORIZATION_EXPIRED`, `INVALID_SIGNATURE`), an unknown mode (`WRONG_MODE`).

## Campaign identity, interruption and continuation

- The campaign identity (`test_campaign_id`) is fixed by the first `open` and cannot change.
- An interruption (operator stop, timeout, systemic failure) leaves the campaign OPEN. Completed artifacts are
  write-once; failed operations are never retried.
- Continuation runs only never-attempted operations of the same campaign and frozen plan. Under an unexpired
  authorisation it is the same `final-execute` command. If the final-test authorisation or the signed test-access
  authorisation expired, a continuation needs new records with the same campaign identity (`continuation_of` names the
  predecessor; its operations must be a subset of the predecessor's allowlist) and explicit user approval; this never
  creates a new campaign.
- Closure (`research final-close` for the authorisation, `research final-lock-close` for the lock) permanently
  prevents a second campaign.

## Verification

`tests/unit/test_test_lock.py` (synthetic keys and registries), sentinels F29 and F31,
`tests/integration/test_final_test_synthetic.py` (interruption after 8 operations, continuation, closure, refusal of a
second campaign). The real lock remained **LOCKED 0/1** throughout FAZ 9A.
