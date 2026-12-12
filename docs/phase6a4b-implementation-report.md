# Phase 6A.4b implementation report

**Status:** Durable authorization and inference checkpoints are implemented behind the existing research scheduler. Production research dispatch remains disabled by default and all verification used synthetic transports.

## Contracts and boundaries

The scheduler now converts backend-confirmed consent into versioned durable authorization, operation and stage contracts before registering the operation in memory. Receipt identity is hashed before persistence; the unique receipt index prevents reuse across scheduler instances. UTC expiry is stored durably, while the in-process scheduler maps its monotonic timeline onto a UTC origin for durable event timestamps.

The operation contract has no operation-wide manifest requirement. Each stage's immutable prepared-request row binds its own manifest, request, payload and accounting identities. This allows separately authorized stages to use distinct manifests and model, capability and accounting configurations within one operation.

## Transaction boundaries and state transitions

- **Authorization transaction:** authorization, operation, initial authorized state and the complete pending stage set commit together after consent confirmation. A failed commit does not register the operation in memory.
- **Dispatch-start transaction:** the scheduler revalidates canonical sources and request/accounting bindings, then persists or reuses the immutable manifest and payload, binds the prepared request, inserts a unique attempt, reserves operation tokens, inserts a provider-window event and transitions operation/stage to `in_flight`. Guarded state versions and SQLite transaction rollback prevent transport if any step fails. The transaction ends before provider I/O.
- **Completion transaction:** attempt outcome, validated usage, sanitized transport metadata and successful typed response are saved with reconciled operation charge and guarded stage/operation state updates. The response is exposed only after commit. A failed completion leaves the attempt unresolved and blocks further dispatch in that scheduler process.
- **Cancellation and revocation:** stop flags and lifecycle state are committed with state-version checks. Completion retains these flags independently of the remote attempt outcome.

Attempt outcomes remain separate from application validation and semantic verification. A completed stage returns its saved response without another transport call. A rate-limited stage may be explicitly scheduled again under the existing attempt and quota limits; unknown outcomes and completed stages cannot be replayed.

## Schema and guarantees

The additive migration advances SQLite schema v6 to v7. It adds durable operation cancellation/revocation flags, provider-window events linked to unique attempts, and a binary-safe response checkpoint table with content digest. Existing documents, snapshots, canonical evidence, assets and vector indexes are preserved. Provider-window accounting is shared across workspace operations by provider identity; operation token budgets remain operation-scoped.

## Verification

Focused offline storage, scheduler, inference and directly affected migration suites passed: **153 tests**. Tests cover durable receipt replay rejection, distinct stage manifests/configurations, exact attempt reservation and source bindings, real SQLite rollback before transport, atomic completion/response reload, completion rollback and blocked redispatch, completed-stage reuse, persistent cancellation/revocation, result manifest and transport provenance, and schema migration preservation. Two checkpoint fault-boundary tests were rerun after the final assertions and passed. `git diff --check` passed.

The complete backend regression suite was not run; it remains scheduled for 6A.4d.

## Limitations and 6A.4c boundary

This increment does not reload operations or resume/recover unresolved attempts after process restart. The in-memory scheduler remains the active execution object; durable records are checkpoints, not a recovery engine. Cache eligibility, dependency resolution, source-deletion lifecycle, crash-boundary recovery and workflow-specific builders remain deferred. Production dispatch remains disabled by default, and no live provider dispatch was performed.
