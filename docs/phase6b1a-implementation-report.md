# Phase 6B.1a implementation report

**Status:** Local structured-analysis contracts and request preparation implemented. No live inference, scheduler execution, durable workflow, automatic cache use, or semantic verification was added. SQLite schema v8 is unchanged.

## Changes

- Added `backend/src/scholarlens/core/structured_analysis.py` with strict versioned group response contracts, multiple finding support, finding-level aliases/conditions/limitations, local canonical evidence resolution, one-paper scope enforcement, typed multimodal request construction, explicit preparation and group outcome statuses, and deterministic group identities.
- Added per-group manifest preparation from the existing eleven field-specific retrieval results. It selects only the target paper's candidates for the group's established fields, preserves query candidate priority, deduplicates canonical evidence by evidence identity, then uses existing authoritative resolution, multimodal assembly, and manifest preparation. Accepted caption links remain assembled with their target visual evidence.
- Added `backend/tests/test_structured_analysis.py` for all eleven fields and three groups, text/table/figure serialization, multiple findings, citations, numeric/condition/limitation preservation, malformed and unexpected fields, duplicate and unknown aliases, partial/insufficient evidence, capacity limits, single-paper scope, per-group manifest deduplication/caption preservation, and identity stability/invalidation.
- Kept `core/analysis.py` and its legacy workflows unchanged. The existing `structured_analysis` retrieval task already issues the eleven field-specific queries from those definitions; Phase 6 preparation accepts the authoritative per-paper manifest produced by the existing retrieval/evidence boundary.

## Decisions and boundaries

- A response field has status `extracted`, `partial_evidence`, or `insufficient_evidence`. Extracted and partial fields contain one or more findings; insufficient fields contain none. Group status is `extracted` only when every field is extracted, `insufficient_evidence` only when every field is insufficient, and `partial_evidence` for every other valid mixture. Each finding cites aliases resolved only through the supplied manifest. Conditions and limitations remain attached to the finding. All validated findings remain `unverified` semantically.
- The grouped prompt now says that genuine insufficiency is assessed only over retrieved evidence; retrieval, source-resolution, representation, and capacity preparation failures are application outcomes and must not be encoded as `insufficient_evidence`. Missing retrieval results raise `AnalysisPreparationError`; evidence that cannot be represented yields `preparation_failed`.
- Capacity handling remains deliberately conservative: any manifest capacity exclusion blocks request preparation with `capacity_limited`, even if the retained subset might have supported some fields. This prevents silent loss and avoids implying scientific insufficiency, at the cost of delaying analysis until evidence limits are adjusted or preparation is improved.
- Group identity verifies the request is bound to the exact manifest alias set and ID, the exact group's prompt and schema, and carries the request's inference settings. Source and retrieval identities, prompt/schema versions, group fields, manifest, request, and settings enter the digest. Mismatched manifest, prompt, schema, or group requests are rejected before an identity is returned.
- Batch scheduler authorization cannot currently authorize paper-specific manifests under one multi-paper operation: `ResearchInferenceScheduler` requires exact equality between authorization paper IDs and manifest paper IDs in `_validate_manifest_scope_for_authorization` and `_validate_authorized_scope`. Preserve that invariant. The proposed 6B.1b direction is one informed batch confirmation covering exact paper-specific plans and aggregate budget, followed by separate scheduler operations with independently bound authorization receipts per paper. This mechanism is not implemented here.

## Verification and limitations

- Focused offline suites: **187 passed, 109 subtests passed** (`test_structured_analysis.py`, legacy analysis contracts, retrieval orchestration, evidence sources, typed inference, scheduler). The structured-analysis suite contributed **12 passing tests**.
- `git diff --check`: passed. No Git metadata or scheduler behavior was changed.
- Tests establish structural and canonical provenance validation only; they do not establish correctness of findings. No provider or scheduler was invoked. Group retries, persistence, recovery, authorization orchestration, and cache policy remain 6B.1b work.
