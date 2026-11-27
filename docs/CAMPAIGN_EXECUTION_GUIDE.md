# Campaign Execution Guide (amendment v1.0.1)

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
