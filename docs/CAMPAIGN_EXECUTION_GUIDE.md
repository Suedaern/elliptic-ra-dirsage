# Campaign Execution Guide (amendments v1.0.1 and v1.0.2)

All commands are `elliptic-gnn research …`, run from the repository root. Real-data execution needs a user-approved
campaign authorisation. A frozen protocol is not an authorisation.

## 1. Before a campaign

```
research freeze-verify                      # authoritative record verifies (environment included)
research provenance                         # source and configuration must be clean
research campaign-plan-validate             # executable readiness of all HPO jobs; nothing runs
```

## 2. Authorise (once per campaign; never overwritten)

```
research campaign-authorize --campaign FAZ7A-HPO --phase FAZ_7A \
    --statement "<explicit user approval>" --reference "<decision reference>" [--valid-hours 72]
git commit configs/authorizations/FAZ7A-HPO.json        # configuration must be clean before execution
research campaign-dry-run --campaign FAZ7A-HPO           # guard decision per job; nothing runs
```

**Refusal conditions.** Authorisation is refused unless:
- the freeze record verifies;
- source and configuration are clean;
- every job resolves.

`--max-candidates N` restricts the authorisation to candidates with an index below N (used for synthetic
validation).

## 3. Execute

```
research campaign-execute --campaign FAZ7A-HPO [--timeout 7200]
research campaign-status  --campaign FAZ7A-HPO
```

**Order.** Jobs run strictly sequentially in the authorisation's allowlist order (the frozen plan order). Each job
runs in its own process via `research campaign-run --campaign … --job …`, the same function that the integration
tests call.

**Per-job lifecycle.**
1. Guard: freeze record, plan, matrix, source, environment, dataset, graph, job binding, configuration hash, device,
   counts and attempts.
2. Provenance check.
3. Preflight.
4. Ledger PLANNED, with an append-only context event.
5. RUNNING.
6. COMPLETED or FAILED.

**Failure handling.** Interrupted campaigns resume with never-attempted jobs only; failed or aborted jobs are never
retried.

**Artifacts.** Written to `artifacts/campaigns/<campaign>/<J###_model_fold_candidate>/<attempt>/` (git-ignored):
- the job header;
- the checkpoint and its metadata;
- the validation predictions;
- the run record or failure record.

## 4. After execution

```
research hpo-select   --campaign FAZ7A-HPO   # frozen rule -> artifacts/manifests/hpo/hpo_selection_FAZ7A-HPO.json (once)
research reuse-audit  --campaign FAZ7A-HPO   # 7 planned seed-42 F3 reuses: ELIGIBLE / INELIGIBLE with reasons
research campaign-audit --campaign FAZ7A-HPO
research campaign-close --campaign FAZ7A-HPO --reason "<reason>"   # closes and revokes
```

The selection manifest records results only. It does not change the protocol and grants no FAZ 7B execution.

## 5. Continuation of a partially executed campaign (amendment v1.0.2)

Use this only with explicit user approval, after the parent authorisation has been revoked and a new freeze record
and the cross-version compatibility record verify (CROSS_VERSION_PROVENANCE_AUDIT.md).

```text
research compatibility-build                    # once; refuses if scientific or training semantics changed
research compatibility-verify
research continuation-authorize --continuation <ID> --parent <campaign> --recovery-job <FAILED job ID> \
    --statement "<user approval>" --reference "<decision>"
research continuation-dry-run --continuation <ID>
research campaign-recover --continuation <ID>   # the single recovery assessment (no training)
research continuation-execute --continuation <ID>
research continuation-status --continuation <ID>
research continuation-close --continuation <ID>
```

Rules enforced by the guard (`campaign-continuation/v1`):

- Only never-attempted jobs of the parent can train. Completed jobs (DUPLICATE), failed jobs and jobs outside the
  allowlist (JOB) are refused.
- The recovery assessment runs at most once (DUPLICATE_RECOVERY) and only on the bound FAILED attempt.
- The replacement runs at most once (REPLACEMENT_LIMIT) and only after `RECOVERY_FAILED` (RECOVERY_PENDING,
  RECOVERY_SUCCEEDED, RECOVERY_SYSTEMIC otherwise).
- Every binding of the record must match the live repository (freeze, compatibility record, plan, matrix,
  candidates, execution order, source, environment, dataset and graph hashes, per-job configuration and device),
  and the parent must stay revoked with its bound hash.

`research historical-inventory --out <file>` before and `--compare <file>` after a continuation checks that no
historical artifact or ledger attempt changed.
