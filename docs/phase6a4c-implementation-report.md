# Phase 6A.4c implementation report

**Status:** Local recovery, dependency/cache eligibility and source lifecycle foundations are implemented behind the existing research scheduler and SQLite repository. Production research dispatch remains disabled. No live provider calls or model execution were used.

## Implemented boundaries

- **Checkpoint integrity:** Dispatch start rechecks persisted authorization expiry after taking the SQLite write lock. The scheduler checks expiry again after commit immediately before transport initiation and refunds only a definitively unattempted reservation. Cancellation/revocation flags are durable, including task cancellation while waiting for scheduler/quota access and before permit consumption. Completion derives the reconciled operation charge from the persisted balance and exact attempt reservation in the same transaction; it returns the committed balance. Reloaded successful responses are checked against the attempt, prepared request and successful outcome.
- **Restart recovery:** Schema v8 adds a repository-wide single-executor lease. A live process owner prevents another scheduler from claiming work. On stale-owner takeover, in-flight attempts without outcomes become `outcome_unknown`, keep their reservation and are never redispatched. Operations, stage state, authorization, attempt history and committed responses are reconstructed. Recovery is idempotent; completed stages return their saved response. Pending work requires an explicit later dispatch call and passes current authorization, source, budget and quota checks.
- **Quota continuity:** Provider request-window events and cooldowns are persisted repository-wide, independently of workspace operation budgets. Recovery maps UTC event/cooldown times onto the current monotonic clock. Future-dated events caused by clock rollback remain conservatively active. Workspace deletion leaves these provider records intact.
- **Dependencies and caches:** Result dependencies must resolve to exact existing, same-workspace results with matching result, manifest and evidence identities; incomplete or circular dependencies are rejected. Cache identity can include workflow, prompt/schema, source snapshot/fingerprint, manifest, index and index-configuration bindings. Eligibility revalidates source snapshots, manifests and ready indexes; invalid or stale entries are invalidated.
- **Source lifecycle/deletion:** Operations record source status. Recovery detects missing or invalidated stage evidence and blocks additional dispatch/cache use while retaining historical responses and attempt records. Workspace deletion requires release of the local executor, removes workspace research results, manifests, payloads and source assets in a guarded transaction, and queues file cleanup for restart-safe draining. Provider quota records are not workspace-owned and survive deletion.

## Persistence and state behavior

The additive migration advances schema v7 to v8. It adds the single-executor lease, global provider quota events, provider cooldowns, per-operation source status and a durable file-deletion queue. Existing workspaces, canonical evidence, snapshots and retrieval data are retained by migration.

Successful, rejected, rate-limited, unusable and unknown transport outcomes remain distinct from application validation and semantic verification. Complete consistent usage can adjust a successful charge up or down. Failed/unknown attempts retain at least the estimate and charge reliable excess usage. Missing or invalid usage does not release reservations. No automatic retry or model fallback was added.

## Verification

Focused offline storage, scheduler, typed inference, source/retrieval and migration suites passed: **162 tests**. Coverage includes idempotent recovery, preserved response reload, unknown interrupted attempts, durable stop state, post-lock expiry, completion and pre-dispatch rollback, restored provider-window waits, missing visual assets, dependency/cache invalidation, and workspace deletion with quota preservation. `git diff --check` passed.

The full backend regression and comprehensive crash-boundary failure injection remain deferred to 6A.4d as requested.

## Limitations

- The lease is a desktop single-process ownership boundary based on process liveness; PID reuse may conservatively delay takeover. It is not distributed execution coordination.
- Recovery does not automatically continue pending work. The caller must explicitly request a later stage dispatch, which is revalidated.
- There are no actual analysis, Q&A or synthesis workflows, frontend consent flow, semantic verification or production dispatch enablement.
- Provider quota windows use the configured local policy. Clock rollback is handled conservatively, but this is not a synchronized provider quota oracle.
- Cache reuse is available only when callers supply the full relevant identity tuple; workflow-specific cache policy is deferred.
- Source loss is recorded and blocks eligibility, while historical contracts remain for audit. Full source deletion/recovery crash testing is part of 6A.4d.
