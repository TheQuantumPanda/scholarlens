# Phase 6C.1b implementation report

**Status:** Phase 6C.1b citation-only claim verification execution, persistence, recovery, and authoritative verdict reopening are implemented and synthetically verified offline on SQLite schema v8. Controlled one-pass supplementary retrieval (`origin="supplementary"`) remains planned before claiming the complete Phase 6C claim-verification feature finished. Production research dispatch remains disabled by default, and passing software tests do not establish semantic accuracy.

## Plan integrity and execution eligibility hardening

- Hardened `PreparedVerificationBatch.valid_batch_contract` and `VerificationBatchPlan.valid_plan` in `backend/src/scholarlens/core/claim_verification.py` to enforce:
  - Unique `candidate_id` and `(parent_result_id, finding_location)` across batches and the plan (rejecting duplicate candidate plans even when `plan_identity` is recomputed).
  - Unique, consistent `parent_results` and `empty_parent_results` matching `candidates` and workspace/paper scope.
  - Exact one-to-one bijection between `"batched"` `PlannedCandidateOutcome` entries and `(batch_index, claim_alias)` slots across `batches`, rejecting duplicate assignments, missing assignments, and out-of-range batch indices.
- Before consent and again before durable authorization/dispatch, `ClaimVerificationWorkflow._revalidate_plan` reopens persisted parent results via `_reopen_parent` / `_reopen_parents_once`, checks historical `verification_candidate` eligibility via `ResearchPersistence.validate_prerequisite_results`, reconstructs multimodal evidence assembly, prompt, schema, and `PreparedInferenceRequest`, and verifies `payload`, `accounting`, and configuration identities against `scheduler.registered_client(...)`.

## Implemented workflow, consent, and continuation interfaces

All execution and recovery contracts live in `backend/src/scholarlens/core/verification_workflow.py`:

- **Consent boundary (`VerificationConsentGrant`, `VerificationConsentBoundary`):**
  - Requires shared scheduler ownership (`scheduler.uses_consent_provider(consent)`).
  - Binds one operation-level `OperationAuthorization` over all batched stages (`verification_batch_0..B-1`), exact `manifest_permissions` unions (`permitted_evidence_ids`, `permitted_representations`, `permitted_caption_relationships`), `max_request_attempts = len(plan.batches)`, `max_reserved_tokens = plan.total_reserved_tokens`, and `authorization_expires_at`.
  - Rejects consent grants whose `plan_identity`, `authorization_identity`, `reserved_tokens`, or `total_requests` differ from the prepared plan; skips consent and dispatch completely for `no_candidates` and all-failed (`preparation_failed`) plans; rejects non-future or elapsed expiries.
- **Compact continuation contract (`VerificationContinuationDescriptor`, `VerificationContinuationBatchRef`, `VerificationContinuationCandidateRef`, `VerificationContinuationOutcomeRef`):**
  - Serialized as `claim_verification:v1:<base64url>` inside `authorization.purpose` with candidate, parent, batch, request, payload, accounting, and planning outcome identities—never duplicating base64 image payloads or canonical evidence bodies.
  - Full `PreparedEvidenceManifest`, `PreparedInferenceRequest`, `PreparedOutboundPayload` (`$manifest_asset` references), and `RequestAccounting` are persisted per stage via `ResearchPersistence.save_prepared_request` right after `scheduler.authorize_operation`.
  - **Interruption window:** Between `scheduler.authorize_operation` and completion of the `save_prepared_request` checkpoints for all batched stages, a crash leaves the operation authorized with missing `research_prepared_requests` rows; recovery (`_load_verification_continuation`) fails closed without guessing or dispatching when any stage's prepared request checkpoint is missing.
- **Sequential workflow (`ClaimVerificationWorkflow`):**
  - `execute(plan, *, authorization_expires_at)`: revalidates pre- and post-consent, authorizes once, checkpoints all batch requests, validates per-stage `verification_candidate` prerequisites, dispatches at most one attempt per stage sequentially via `ResearchInferenceScheduler.dispatch`, validates responses via `validate_verification_response(response.content, batch)`, and persists claim verdicts atomically before advancing.
  - Stops sequential progression immediately on dispatch failure, `invalid_response`, persistence failure, `outcome_unknown`, or terminal authorization (`cancelled`, `revoked`, `expired`), leaving subsequent stages `not_attempted`.

## Persisted verdict, dependency, and reopening model

- **Atomic schema-v8 batch persistence (`ResearchPersistence.save_result_bundles` in `backend/src/scholarlens/storage/research.py`):**
  - Zero schema migration needed: schema v8 `research_results`, `research_result_provenance`, and `research_result_dependencies` already support multiple independently addressable `ResearchResultContract` rows sharing one `(operation_id, stage_id)` and `attempt_id`.
  - `_persist_batch_decisions` commits every claim verdict of a batch in one SQLite transaction (`save_result_bundles`), mapping provider verdicts to schema-v8 `semantic_verification` values: `"supported" -> "supported"`, `"unsupported" -> "unsupported"`, `"insufficient_evidence" -> "insufficient"`.
  - Each claim verdict carries its own `ResearchResultContract` (`application_validation="valid"`), `inference_attempt` provenance (`attempt_id`), `manifest` dependency, `candidate_input` dependency on its parent `result_id`, and claim-specific `evidence` snapshot/asset dependencies from `claim_permissions[i].permitted_evidence_ids`.
  - Downstream `required_premise` dependencies and `validate_prerequisite_results(..., eligibility="verified_finalization")` accept `"supported"` claims and fail closed on `"unsupported"`, `"insufficient"`, and `invalid_response` diagnostics; original parent results stay `"unverified"`.
  - Invalid provider responses persist one stage diagnostic (`application_validation="invalid"`, `semantic_verification="unverified"`, `diagnostic_result_id`) without promoting any claim verdicts.
- **Authoritative saved-verdict reopening and supported-premise boundary (`open_saved_verification_claim`, `open_saved_verification_batch`, `open_supported_verification_premise`, `ClaimVerificationWorkflow.open_supported_premise`):**
  - `_load_operation_descriptor` separates operation-level descriptor/authorization binding checks from `_reconstruct_single_stage`, so `open_saved_verification_claim` and `open_saved_verification_batch` reconstruct and revalidate only the target stage's parent findings, manifest, representations, request, successful attempt, `research_attempt_responses`, exact payload digest, `ValidatedVerificationDecision` (`strict=False`), and claim dependency rows—succeeding even if source assets belonging exclusively to another batch become unavailable, without weakening the target claim's own dependencies.
  - Preserves selected-finding scope for candidate-based selection from multi-paper Q&A parents (`candidate.paper_id in scope.paper_ids` and `candidate.paper_id in parent_papers`, without requiring unrelated parent papers to enter the verification operation's authorization or outbound request), while keeping whole-parent scope enforcement intact in `plan_verification_batches_from_parents`.
  - `_persist_batch_decisions` reuses `_verify_saved_claim_against_batch` when recovering already-saved result IDs, enforcing identical payload, provenance, and `research_result_dependencies` checks so tampered or dependency-incomplete existing rows cannot be reported as `"completed"`.
  - `open_supported_verification_premise` (and `ClaimVerificationWorkflow.open_supported_premise`) is the mandatory consumption boundary for Phase 6C.2 relationship preparation and subsequent finalization: it authoritatively reopens the verdict against `research_attempt_responses`, verifies `"supported"` verdict/semantic status, and enforces `validate_prerequisite_results(..., eligibility="verified_finalization")`. Generic `ResearchPersistence` semantic status checks alone do not prove the provider returned `"supported"`.
  - Historical snapshot eligibility remains valid even when newer snapshots supersede a paper or `retrieval_indexes` fails.

## Partial execution and recovery behavior (`recover_operation`)

- `recover_operation(workspace_id, operation_id, *, continue_pending=False)` separates descriptor validation from per-stage reconstruction without needing the original in-memory `VerificationBatchPlan`:
  - Recovers each independently valid completed batch locally and idempotently persists any rolled-back or unpersisted batch (`awaiting_persistence -> completed`), even when the authorization has become `expired`, `cancelled`, or `revoked` or when an unrelated batch fails reconstruction.
  - Preserves explicit failures (`execution_failed`) for batches whose own sources or dependencies became unavailable, while maintaining stable original candidate ordering and non-fabricated candidate identity fields (`candidate_id`, `parent_result_id`, `finding_location`).
  - Preserves distinct batch and candidate statuses across `completed`, `awaiting_persistence`, `invalid_response`, `not_attempted`, `cancelled` (`terminal_reason` in `cancelled | revoked | expired`), `rate_limited`, `execution_failed`, `outcome_unknown`, and non-batched preparation statuses (`capacity_limited`, `budget_limited`, `representation_limited`, `incompatible_table_policies`, `preparation_failed`).
  - Never replays attempted stages (`outcome_unknown`, `rate_limited`, `execution_failed`, `invalid_response`); blocks pending dispatch when `remote_outcome_unknown` is true, prior stages halted, or operation-level eligibility/authorization union checks across all stages cannot be established.
  - With `continue_pending=True`, dispatches only unattempted stages after confirming `state == "authorized"`, operation-level eligibility across all stages, sufficient remaining request/token authority, valid parent prerequisites, and exact registered client match (`scheduler.registered_client(...)`), rejecting stale configurations without calling transport.

## Verification performed

All checks ran offline (`--locked --offline`) with local SQLite repositories and `httpx.MockTransport` via `groq_research_registration` (zero live provider inference):

- `cd backend && uv run --locked --offline pytest -q tests/test_claim_verification.py tests/test_verification_workflow.py` — **28 passed** in 83.67s (`test_claim_verification.py`: 18 tests; `test_verification_workflow.py`: 10 workflow, persistence, SQLite trigger rollback, stage-scoped recovery, cross-paper candidate scope, supported-premise boundary, and tampering tests).
- `cd backend && uv run --locked --offline pytest -q tests/test_claim_verification.py tests/test_verification_workflow.py tests/test_research_persistence.py tests/test_research_scheduler.py tests/test_analysis_workflow.py tests/test_grounded_qa.py` — **137 passed** in 116.19s.
- Prior initial 6C.1b full-suite baseline before the four targeted correctness closeout fixes: `cd backend && uv run --locked --offline pytest -q` — **940 passed, 175 subtests passed** in 118.74s (not re-run after the closeout edits per milestone scope; scheduled at full Phase 6C.1 closeout).

## Limitations and remaining work

- **Supplementary retrieval disabled (`origin="supplementary"`):** Caller-injected supplementary citations are rejected (`origin == "original"` enforced). Integrating bounded one-pass supplementary retrieval for unverified/insufficient claims remains planned before claiming full Phase 6C.1 completion.
- **No semantic accuracy guarantee:** Passing schema, identity, transport, and SQLite recovery checks does not validate scientific truth or verifier accuracy; empirical human-annotated evaluation remains required under Phase 6.
- **Mandatory supported-premise handoff (6C.2–6C.4):** Downstream cross-paper relationship verification (6C.2), verified Q&A/analysis integration (6C.3), and final synthesis (6C.4) must consume `"supported"` claim `result_id`s via `open_supported_verification_premise` / `ClaimVerificationWorkflow.open_supported_premise` alongside `dependency_role="required_premise"` and `eligibility="verified_finalization"`, while rejecting `unsupported`, `insufficient`, and invalid records.

## Changed files (Phase 6C.1b delta)

- `backend/src/scholarlens/core/claim_verification.py` (hardened `VerificationBatchPlan` and `PreparedVerificationBatch` uniqueness/bijection checks)
- `backend/src/scholarlens/storage/research.py` (refactored bundle preparation + added transactional `save_result_bundles`)
- `backend/src/scholarlens/core/verification_workflow.py` (new: workflow execution, consent binding, continuation recovery, stage-scoped reopening, supported-premise boundary, and existing-result dependency verification)
- `backend/tests/test_claim_verification.py` (added plan duplicate/mismatch regression test)
- `backend/tests/test_verification_workflow.py` (new: 10 SQLite + `MockTransport` execution, trigger-rollback, partial recovery, cross-paper selected-finding scope, supported-premise boundary, and tampering tests)
- `docs/phase6-architecture.md`
- `docs/phase6c1b-implementation-report.md` (new)
