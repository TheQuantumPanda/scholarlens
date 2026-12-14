# Phase 6B.1b implementation report

**Status:** Structured analysis planning, authorization, execution, persistence, cache reuse, and recovery are implemented on the existing schema v8 scheduler and research persistence contracts. No live inference or production dispatch was performed.

## Implementation

- Added `backend/src/scholarlens/core/analysis_workflow.py` with immutable, identity-checked plans for one to five papers and the three established extraction groups. Preparation uses the existing field retrieval results and authoritative group manifests. Retrieval and index identities are group-specific and sourced from persisted ready index records.
- Plans report `insufficient_evidence`, `capacity_limited`, and `preparation_failed` separately. Only valid retrieved evidence can become scientific insufficiency. Capacity exclusions continue to block a whole group conservatively; this prevents silent evidence loss but may defer otherwise supportable analysis.
- Added a trusted batch-consent boundary. It confirms the immutable plan, exact new single-paper authorizations, their evidence disclosure and reservation, plus the bindings and reserved budgets of already authorized operations. It then binds a unique receipt to each new paper operation. The scheduler verifies it consumes the exact receipt bound for that authorization. Duplicate structured-analysis authorization is serialized and rejected. Existing paper-scope equality remains intact. Fully cached analyses do not request consent.
- Uncached stages dispatch sequentially through the existing durable scheduler. Each valid or invalid application response is persisted immediately with the exact attempt, manifest, evidence dependencies, and provenance. Valid findings remain semantically `unverified`; invalid responses retain diagnostics and never become reusable findings.
- Cache entries point to persisted result IDs. Planning and execution both recheck all cache identities, including source snapshots, manifests, index bindings, inference configuration, workflow, prompt and schema. Execution rebuilds payload/accounting from the trusted client registration and verifies the cached result against the exact persisted request and attempt. Cached fields and citations are reconstructed as a response and passed through the existing response validator, which enforces exact field membership, field statuses, group aggregation, nonempty unique aliases, alias/evidence length equality and canonical evidence correspondence. A stale or malformed cache reference is rejected; it never silently becomes a fresh dispatch.
- Durable completed responses can be recovered and validated after restart without another provider request. Recovery binds the exact response to the persisted attempt and request, revalidates the authoritative manifest, and reuses a completed result record when present. This prevents duplicate result persistence if cache writing failed after the result checkpoint. Historical response recovery remains distinct from cache eligibility: an exact response from an operation whose accounting/profile identity changed may be recovered, but it is not cached under the new configuration. Any attempted stage without a recoverable response, including an unknown remote outcome, is blocked from redispatch.
- Partial results preserve and revalidate eligible cached groups after consent denial or earlier failure. Outcomes distinguish cached, recovered, previously authorized, newly authorized, not attempted, attempted failure, cancellation, rate limitation, unknown outcome, and preparation failure. Representation exclusions remain attached to outcomes.
- Extended `ResearchInferenceScheduler` with trusted registration/consent accessors, exact stage-operation matching including configuration, capability and accounting identities, historical exact-request matching for response recovery, and receipt matching at authorization. Added a persistence query used to make result persistence idempotent during recovery. Schema v8 is unchanged; no migration was needed.

## Changed files

- `backend/src/scholarlens/core/analysis_workflow.py` (new)
- `backend/src/scholarlens/core/research_scheduler.py`
- `backend/src/scholarlens/storage/research.py`
- `backend/tests/test_analysis_workflow.py` (new)
- `docs/phase6b1b-implementation-report.md` (this report)

## Verification

- Focused offline suites: **228 passed, 109 subtests passed** across structured analysis, workflow execution/recovery, analysis contracts, retrieval, evidence sources, typed inference, scheduler, and persistence.
- Synthetic provider responses used local `httpx.MockTransport`; no external inference was sent.

## Limitations and next integration

- The consent protocol is an injected trusted boundary; a production confirmation UI and receipt authority must implement the exact new-authorization and existing-operation disclosures and bindings. Synthetic tests exercise those receipt checks offline.
- There is no separate durable batch record. Recovery is based on the independently durable per-paper scheduler operations and per-stage response/result records. This preserves paper isolation but does not provide a single batch-level progress object.
- Recovered historical output under a changed capability/accounting profile is returned as `recovered` and is not made cache-eligible for the new configuration. A later explicit plan under that configuration remains eligible for a separately consented inference if no matching response exists.
- Full integration regression and phase closeout are deferred to 6B.1c. Semantic verification, frontend work, and downstream comparison or synthesis features remain out of scope.
