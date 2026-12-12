# Phase 6A.4a implementation report

**Status:** Persistence foundation implemented through schema v6. Durable scheduler transitions, restart recovery, live dispatch integration and research workflows are deferred to later 6A.4 work. Research dispatch remains disabled.

## Scope and module boundary

This increment extends the existing SQLite database and `LocalRepository` ownership boundary. Schema v5 added the research tables from v4 without rewriting workspace, document, snapshot, canonical evidence, asset or retrieval-vector data. The integrity correction adds v6 relational constraints to v5. Fresh databases pass through the existing migration chain. V5 result records marked `not_dispatched` gain explicit local provenance; v5 remote outcomes without exact attempt provenance make migration fail transactionally rather than guessing an attempt.

`storage/research.py` provides versioned immutable contracts and persistence operations for authorization receipts, operation and stage contracts, inference attempts and outcomes, prepared manifests and requests, payload bytes, results and dependencies, and configuration/input-keyed cache entries. Mutable operation and stage state is stored in separate tables. Result contracts keep transport outcome, application validation and semantic verification as independent states. The persistence module does not run scheduler transitions or provider requests.

Prepared manifests retain their deterministic manifest identity and can be reused by multiple operations only after validating the stored content digest, manifest identity, snapshot assets and relational bindings. Candidate source ownership is also recorded in `research_manifest_bindings`, with foreign keys to canonical `evidence` rows and cascade deletion from the manifest. Loading verifies the relational bindings against the immutable manifest payload. Image bytes remain in existing verified snapshot assets; typed request bodies reference those assets, and serialized provider payload bytes are stored once per workspace and payload identity. Credentials and authorization headers are not represented in persisted payload contracts.

## Contracts and guarantees

- Contracts are versioned, strictly validated and immutable. Operation, authorization, stage, result, provenance, attempt, manifest, payload and cache identities are checked at their applicable boundaries.
- Immutable historical records reject SQL updates through triggers; mutable lifecycle state has separate rows. Duplicate or conflicting identity insertion fails transactionally.
- Consent receipt identities are globally unique, and each authorization can belong to only one operation. Initial operation and stage state must be `authorized` and `pending` respectively.
- Stages are accepted only when their exact provider/model/profile/policy permission is in the operation authorization. Prepared request selections are checked against authorized evidence, representations, caption links and the operation manifest.
- A database trigger binds every attempt to the exact prepared request, payload and accounting identities. Result insertion requires explicit provenance: an exact same-operation/stage inference attempt, or an explicitly local `not_dispatched` result.
- Workspace-owned records cascade with workspace deletion. Manifest bindings prevent deletion of canonical evidence still referenced by a persisted manifest; deleting the manifest releases those bindings.
- UTC wall-clock timestamps are stored as normalized ISO-8601 values. Monotonic deadlines are not persisted.
- Binary-safe deterministic JSON v2 uses typed wrappers for objects, bytes and UTC timestamps, so ordinary application JSON cannot collide with binary/date markers. Typed deserialization restores tuples, UTC datetimes and binary fields under the declared model contract. The v1 reader remains for existing v5 records.
- Persisted JSON rejects duplicate keys, nonfinite numbers and malformed binary encodings. Reload revalidates manifests, requests, accounting identities and payload identities against relational metadata.

## Migration and design trade-offs

The v4-to-v5 migration runs in an explicit transaction, validates foreign keys before and after, and only creates new research tables. The v5-to-v6 migration adds indexes, attempt request bindings and result provenance transactionally, plus explicit version metadata for attempts and outcomes. It preserves matching legacy attempts by binding their existing exact prepared request. It refuses ambiguous legacy remote results instead of assigning guessed provenance. Keeping immutable records separate from mutable execution state simplifies auditability while allowing a future scheduler to checkpoint lifecycle state without rewriting request, manifest, attempt or result history. Relational manifest bindings duplicate only identity references, not canonical evidence content, and provide enforceable ownership and deletion semantics.

The schema stores serialized versioned contracts alongside selected relational identity/state columns. This avoids reconstructing rich typed objects from a wide collection of columns while keeping uniqueness, scope and ownership constraints in SQLite. Cache expiry and authorization expiry use durable UTC timestamps; restart-safe scheduler decisions are not yet implemented.

## Verification

Focused offline verification passed: **81 tests** across the persistence tests and directly affected storage/retrieval migration suites. Coverage includes fresh v6 creation, v5-to-v6 migration with preserved operation/attempt/local-result and canonical evidence records, genuine PNG/JPEG manifest/request/accounting round trips, deterministic binary and UTC/tuple deserialization, reserved-marker application JSON, malformed persisted content, duplicate receipt and authorization identities, transactional rollback, reusable manifests, stage permission checks, exact attempt bindings, explicit local and inference result provenance, and deletion integrity. Existing storage, local retrieval and v3 migration tests also passed. `git diff --check` passed.

The full backend regression suite was not run for these corrections; it remains deferred to 6A.4d.

## Limitations and 6A.4 boundary

This is a persistence foundation, not durable dispatch authorization. The existing in-memory scheduler is not wired to these records; there are no restart recovery transitions, attempt reservation checkpoints, unknown-outcome recovery orchestration, cancellation reconciliation or automatic cache policy. Storage records do not grant dispatch permission. Workflow-specific builders, result validation workflows, frontend consent and production dispatch remain disabled/deferred. Workspace deletion is governed by existing repository ownership APIs; no new workspace deletion API was introduced. Legacy v5 inference results with no exact recorded attempt stop migration and require a future explicit resolution path. The v1 serializer reader remains necessary for existing records, so pre-correction dictionaries that exactly mimicked the old reserved binary marker cannot be unambiguously distinguished from encoded bytes. A later integration milestone must atomically checkpoint scheduler-owned state and prove no redispatch after restart, including unknown remote outcomes.
