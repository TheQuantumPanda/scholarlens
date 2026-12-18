# Phase 6C.3c implementation report — Verified structured multimodal analysis

## 1. Summary

Phase 6C.3c implements verified structured multimodal analysis on top of the existing Phase 6B.1 structured analysis engine, Phase 6C.1 claim verification, and the Phase 6C.3a schema-v9 durable workflow ledger and deterministic finalizer. No database schema migration, separate scheduler, job framework, or automatic cross-paper relationship verification was added. Production dispatch remains disabled by default.

## 2. Implemented interfaces and changed files

- [`backend/src/scholarlens/core/verified_analysis.py`](file:///home/mash/Projects/scholarlens-v2/backend/src/scholarlens/core/verified_analysis.py) (new):
  - `VerifiedAnalysisPreparation` (`StrictRecord`): binds durable `workflow` contract, prepared `analysis_plan`, `configuration_identity`, and `limits`.
  - `VerifiedAnalysisExecution` (`StrictRecord`): returns `workflow_id`, sorted `parent_result_ids`, optional `analysis` and `claims` child results, `group_coverage`, `field_coverage`, `verification_scope="complete_parent_inventory"`, `requested_operation_coverage`, optional `finalized_result_id`, and optional `finalization`.
  - `VerifiedAnalysisWorkflow`:
    - `prepare_new(...)` — builds `StructuredAnalysisWorkflow.plan(...)`, records exact expected paper/group inventory (`paper_ids`, `group_names`, `plan_identity`, `expected_groups`) in `original_input` (`kind="new_structured_analysis"`), and persists the `verified_analysis` workflow contract.
    - `start_existing(...)` — reopens and compatibility-checks unique `(paper_id, group_name)` parents via `open_saved_analysis_group`, creates the workflow (`kind="existing_structured_analysis"`), and records zero-cost historical reuse associations.
    - `execute_new(...)` — enforces single-generation ownership, binds per-paper `grounded_generation` reservations through invocation-local `authorization_transform`, associates persisted group parents (or planned cache hits), preserves recoverable ledger state when zero valid parents exist, and optionally runs claim verification and deterministic finalization (`finalize=False` default).
    - `verify_existing(...)` — re-validates durable workflow/parent compatibility, recovers completed unassociated generation/claim child results without redispatch, reconstructs claims only from groups containing extracted findings, enforces remaining cumulative token/request budgets, runs claim verification on unblocked/unverified candidates, records exact execution outcomes, and optionally persists finalization.
    - `build_finalization(...)`, `persist_finalization(...)`, `open_finalized(...)`, and `async recover_child(...)`.
- [`backend/src/scholarlens/core/analysis_workflow.py`](file:///home/mash/Projects/scholarlens-v2/backend/src/scholarlens/core/analysis_workflow.py):
  - Added optional invocation-local `authorization_transform=None` keyword parameter to `StructuredAnalysisWorkflow.execute(...)` and `_execute_locked(...)`, transforming ordered single-paper `OperationAuthorization` records immediately before `obtain_batch_confirmation` without mutating shared coordinator state.
- [`backend/src/scholarlens/core/verified_workflow.py`](file:///home/mash/Projects/scholarlens-v2/backend/src/scholarlens/core/verified_workflow.py):
  - Added `ANALYSIS_FINALIZATION_CONTRACT_VERSION = "verified-finalization-analysis-v1"`, `AnalysisGroupStatus`, `AnalysisFieldStatus`, `AnalysisGroupExecutionEvidence`, `AnalysisGroupFinalizationCoverage`, and `AnalysisFieldFinalizationCoverage`.
  - Extended `VerifiedFinalizationSnapshot` and `_snapshot_semantic_identity` for `"verified-finalization-analysis-v1"` while preserving existing `"verified-finalization-v1"`, `"verified-finalization-v2"`, and `"verified-finalization-v3"` semantic digests and 6C.3a legacy `verified_analysis` tests (when `original_input.get("kind")` is absent).
  - Extended `_authoritative_inventory_with_meta`, `build_verified_finalization`, and `open_finalized_workflow_result` with `_validate_analysis_parents_compatible`, `_resolve_analysis_group_execution`, `_validate_revision_group_execution_evidence`, and `_build_analysis_finalization_coverage`.
- [`backend/src/scholarlens/core/verified_qa.py`](file:///home/mash/Projects/scholarlens-v2/backend/src/scholarlens/core/verified_qa.py) (narrow sibling R1/R3/R4 corrections):
  - Replaced falsy-value `or` fallbacks on `reservation_limit`, claim `authorization_expires_at`, and relationship `authorization_expires_at` with explicit `is not None` handling (preserving explicit `0` expiry/budget values).
  - Updated `_release_unattached` to release only unattached `reserved` reservations (`operation_id is None`), raise persistence failures during normal post-denial cleanup, and log/`add_note` during primary-exception unwinding.
  - Updated `_can_record_dispatched_outcome` to verify exact `workflow_id`, `reservation_id`, `operation_id`, and `stage_id` ownership across workflow/attempt records.
- [`backend/tests/test_verified_analysis.py`](file:///home/mash/Projects/scholarlens-v2/backend/tests/test_verified_analysis.py) (new):
  - 19 offline synthetic integration tests (15 initial acceptance tests + 4 R1–R4 closeout tests) exercising real `StructuredAnalysisWorkflow`, `ClaimVerificationWorkflow`, `VerifiedAnalysisWorkflow`, `ResearchInferenceScheduler`, and SQLite schema-v9 persistence with mocked HTTP transport.
- [`backend/tests/test_verified_qa.py`](file:///home/mash/Projects/scholarlens-v2/backend/tests/test_verified_qa.py):
  - Added focused sibling R1/R3/R4 regression coverage (`test_verified_qa_expiry_zero_release_observability_and_exact_unknown_attempt_ownership`; 17 total tests in file).
- [`docs/phase6-architecture.md`](file:///home/mash/Projects/scholarlens-v2/docs/phase6-architecture.md):
  - Updated repository status and added the Phase 6C.3c implementation status summary.

## 3. Reused components and structured analysis preservation

- Retains all eleven fields across the three approved extraction groups (`research_framing`, `technical_approach`, `evaluation_outcomes`), original field wording, scientific conditions, limitations, canonical citations, group persistence, and `open_saved_analysis_group` historical reopening.
- Keeps `StructuredAnalysisWorkflow` and `build_comparison_matrix` in `scholarlens.core.comparison` independently usable without adding relationship inference to individual-paper structured analyses.
- Reuses `ClaimVerificationWorkflow`, `plan_verification_batches`, `open_supported_verification_premise`, `ResearchInferenceScheduler` (single-paper analysis authorizations per `authorize_operations_atomically` and claim batch authorizations), and SQLite schema v9 tables (`research_workflows`, `research_workflow_reservations`, `research_workflow_results`, `research_workflow_candidate_outcomes`, `research_workflow_finalizations`).

## 4. Ownership, compatibility, and finalization contracts

- **Parent ownership**:
  - `new_structured_analysis` binds the exact `plan_identity`, ordered `paper_ids` (1–5 unique papers), `group_names`, and planned `expected_groups`, enforcing `new_execution` operation and `grounded_generation` reservation ownership (or exact planned `cache_result_id` reuse) for each group.
  - `existing_structured_analysis` enforces unique `(paper_id, group_name)` slots matching `workflow.original_input["result_ids"]` with `historical_reuse` associations.
  - `_validate_analysis_parents_compatible` enforces matching configuration identity (`stage.configuration_identity`, `stage.capability_profile_identity`, `stage.accounting_policy_identity`, `req.settings`) and common per-paper source snapshot identities (`paper_snapshots`) across groups, rejecting substituted, duplicate, or mixed-configuration/snapshot groups.
- **Coverage & eligibility (`verified-finalization-analysis-v1`)**:
  - Expected paper/group/field inventory derives from the authoritative workflow plan/request, not only from succeeded persisted groups.
  - Group coverage captures `completed`, `insufficient_evidence`, `capacity_limited`, `preparation_failed`, `authorization_denied_or_unavailable`, `cancelled`, `operational_failure`, `pending_persistence`, `unknown_remote_outcome`, `not_attempted`, and `missing`, plus revision-specific `AnalysisGroupExecutionEvidence`.
  - Field coverage separates unextracted missing-group fields (`field_status="not_extracted"`, `extraction_status=None`) from fields where extraction returned no findings (`field_status="insufficient_evidence"`), partially verified fields (`"partial_supported"`), unsupported/unverified findings (`"unsupported"`, `"unverified"`), and wholly supported fields (`"complete_supported"`).
  - Only findings reopened through `open_supported_verification_premise` enter `VerifiedFinalizationSnapshot.findings`; relationship conclusions, relationship coverage, and proposition coverage are forbidden (`()`) in `"verified-finalization-analysis-v1"`.
  - Valid empty analyses produce deterministic abstentions (`status="abstained"`, `semantic_status="insufficient"`); workflows with zero persisted group parents retain recoverable ledger state instead of fabricating a finalized result.

## 5. Authorization, cumulative budgets, recovery, and historical reopening

- Authorizes analysis batches (`structured_analysis_batch`) and claim verification (`claim_verification`) progressively with invocation-local reservation binders.
- Accounts cumulative reserved/consumed tokens and dispatched request attempts against workflow `token_ceiling` and `request_ceiling` across both stages; when budget or per-invocation limits exclude candidates before dispatch, records `capacity_limited` outcomes without transport.
- `recover_child` recovers completed unassociated generation results (`_recover_analysis_operation` checks completed operation results and re-validates any persisted unbundled succeeded attempt via `validate_analysis_response` before association) and claim results (`ClaimVerificationWorkflow.recover_operation`) with zero new transport; `unknown_remote_outcome` (`outcome_unknown`) stages are never automatically redispatched.
- `persist_verified_finalization` validates the authoritative inventory, group/field coverage, and dependencies inside the SQLite `BEGIN IMMEDIATE` transaction; identical inputs are idempotent, continuation produces new immutable revisions, and `open_finalized_workflow_result` reopens prior revisions with zero inference and without active consent, registered clients, or retrieval indexes.

## 5b. Independent audit and closeout corrections (R1–R4)

An independent read-only audit of Phase 6C.3c returned **APPROVED WITH NON-BLOCKING LIMITATIONS**, confirming four narrow defects resolved before final regression:

1. **R1 — Explicit expiry and budget constraints (`verified_analysis.py`, sibling in `verified_qa.py`)**: Replaced falsy `or` fallbacks on `authorization_expires_at` and `aggregate_analysis_budget` (and Q&A `reservation_limit` / claim & relationship expiry deadlines) with explicit `is not None` checks so explicit `0` expiry deadlines or `0` budgets are never replaced by non-zero defaults and expired authorization cannot trigger dispatch.
2. **R2 — Invalid structured analysis diagnostic recovery (`verified_analysis.py`)**: Updated `_recover_analysis_operation()` to enforce `response.request_identity == req.request_identity` and persist an authoritative `"invalid"` diagnostic bundle (`contract_version=ANALYSIS_CONTRACT_VERSION`, `diagnostic="invalid_structured_analysis_response"`, `transport_outcome="succeeded"`, `application_validation="invalid"`, `semantic_verification="unverified"`, exact `manifest` + `evidence` dependencies, `inference_attempt` provenance) idempotently when an unbundled `succeeded` response fails `validate_analysis_response()`, without registering it as an `analysis_group` parent or mutating earlier finalized revisions.
3. **R3 — Observable reservation cleanup failures (`verified_analysis.py`, sibling in `verified_qa.py`)**: Updated `_release_unattached()` to act only on unattached `state == "reserved"` (`operation_id is None`) reservations, propagate persistence errors during normal cleanup (`primary_exception is None`), and preserve the primary exception while surfacing cleanup failures via warning logs and `add_note()` during exception unwinding.
4. **R4 — Exact unknown-attempt ownership (`verified_analysis.py`, sibling in `verified_qa.py`)**: Bound `_can_record_dispatched_outcome()` to exact `(workspace_id, workflow_id, reservation_id, operation_id, stage_id)` ownership rather than matching `workspace_id`/`stage_id` without workflow/reservation/operation identity.

## 6. Offline verification results

All tests ran offline with `--locked --offline` and mocked HTTP transport; zero live inference ran and production dispatch remains disabled:

### Post-R1–R4 final checks (after all Python and test edits)

1. Focused R1–R4 acceptance tests (`verified_analysis`):
   - Command: `cd /home/mash/Projects/scholarlens-v2/backend && uv run --locked --offline pytest -v tests/test_verified_analysis.py -k "explicit_zero_expiry or unbundled_invalid_response or reservation_cleanup or can_record_dispatched"`
   - Result: **4 passed, 15 deselected, 0 failed, 0 skipped** in **12.14s**, exit code **0**.
2. Focused R1/R3/R4 sibling acceptance test (`verified_qa`):
   - Command: `cd /home/mash/Projects/scholarlens-v2/backend && uv run --locked --offline pytest -v tests/test_verified_qa.py -k "test_verified_qa_expiry_zero_release_observability_and_exact_unknown_attempt_ownership"`
   - Result: **1 passed, 16 deselected, 0 failed, 0 skipped** in **4.98s**, exit code **0**.
3. Complete verified analysis and verified Q&A suites:
   - Command: `cd /home/mash/Projects/scholarlens-v2/backend && uv run --locked --offline pytest -q tests/test_verified_analysis.py tests/test_verified_qa.py`
   - Result: **36 passed, 0 failed, 0 skipped** in **648.91s (0:10:48)**, exit code **0**.
4. Complete offline backend regression:
   - Command: `cd /home/mash/Projects/scholarlens-v2/backend && uv run --locked --offline pytest -q --tb=short`
   - Result: **1,081 passed, 0 failed, 0 skipped, 175 subtests passed**, **1 warning** (pre-existing `StarletteDeprecationWarning` in `fastapi/testclient.py:1`), in **2790.67s (0:46:30)**, exit code **0**.

### Pre-R1–R4 Phase 6C.3c baseline runs (prior to R1–R4 edits; all files also executed in final full regression above)

1. Initial verified analysis acceptance suite: `uv run --locked --offline pytest -v tests/test_verified_analysis.py` -> **15 passed** in **199.77s (0:03:19)**, exit code **0**.
2. Targeted analysis, comparison, claim reopening, and 6C.3a foundation suites: `uv run --locked --offline pytest -q tests/test_analysis_workflow.py tests/test_structured_analysis.py tests/test_comparison.py tests/test_verified_workflow.py tests/test_claim_verification.py::test_grounded_qa_reuses_open_saved_answer_for_candidate_reconstruction` -> **102 passed, 2 subtests passed** in **456.45s (0:07:36)**, exit code **0**.
3. Verified Q&A finalization regression: `uv run --locked --offline pytest -q tests/test_verified_qa_finalization.py` -> **10 passed** in **605.74s (0:10:05)**, exit code **0**.

## 7. Remaining limitations and unverified assumptions

- **Empirical scientific semantic accuracy**: Synthetic integration tests use mocked HTTP responses and validate orchestration, authorization, budget enforcement, provenance binding, deterministic eligibility gating, and persistence recovery — not real-paper scientific accuracy, OCR/vision extraction quality, or verification fidelity, which remain empirically unmeasured.
- **Inherited 6C.3b documented non-blocking pre-dispatch outcome behavior**: `research_workflow_candidate_outcomes` retains write-once pre-dispatch skip reasons across sequential continuation passes prior to candidate registration/reservation (intentionally left untouched per scope restrictions).
- **Deferred minor audit test coverage gaps**: Mixed `cached`+`ready` group execution within a single `execute_new` call and direct `test_verified_analysis.py` cases for historical reopening after subsequent cancellation, in-flight attempt completion, or `reserved` authorization (the historical reopening checks themselves remain implemented in `_validate_revision_group_execution_evidence`) are deferred as non-blocking.
