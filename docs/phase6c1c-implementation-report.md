# Phase 6C.1c implementation report and Phase 6C.1 closeout

**Status:** Phase 6C.1 is complete at its synthetic implementation boundary under the project owner's approved persistence policy. This implementation defines the first supported persistent multimodal claim-verification format. Pre-checkpoint intermediate 6C.1 verification records are unsupported development artifacts and are rejected with an explicit compatibility diagnostic; they are not deleted, overwritten, migrated, or eligible as supported premises. Re-verification requires a new operation with explicit user authorization. Existing Phase 6B analysis, comparison, grounded Q&A, canonical evidence, retrieval indexes, and schema-v8 data remain supported. Citation-only verification remains the default. Production dispatch remains disabled, no live inference was run, and empirical scientific accuracy remains unmeasured.

## Final correctness patch (2026-12-14)

- Added a weak, process-local preparation receipt for applied supplementary plans. It is recorded only by `plan_verification_batches` / `plan_verification_batches_from_parents` after the retrieval call, binds the exact finalized plan identity and object, and is checked before consent and again before durable authorization. Caller supplied provenance hashes and reconstructed plans do not satisfy this check. The receipt is not serialized; historical recovery remains based on the durable continuation and does not require the receipt or retrieval runtime.
- Added integration regressions that rebuild all nested contract models and construct a fully consistent supplementary-expanded plan around valid same-snapshot evidence absent from the actual retrieval response. Both are rejected before consent and transport, with no additional retrieval pass.
- **Approved persistence policy:** the finalized implementation is the first supported persistent multimodal claim-verification format. Intermediate, unreleased 6C.1 records are unsupported development artifacts. Existing Phase 6B records, canonical evidence, retrieval indexes, and schema-v8 data remain supported. Incompatible verification records fail closed with `unsupported verification persistence format` during saved-claim reopening and persisted `verified_finalization` / `required_premise` checks; no verdict is deleted, overwritten, or silently migrated, and such records cannot qualify as supported premises. Re-verification requires a new operation and explicit user authorization.
- The supported persistence marker is `claim-verification-persistence-v1`. Current result payload contracts are `claim-verification-verdict-v1` (citation-only) and `claim-verification-verdict-v2` (supplementary). The storage envelope is `research-result-v1`, provenance is `research-result-provenance-v1`, and SQLite schema remains v8. Current continuation descriptor contracts are `claim-verification-continuation-v1` (citation-only) and `claim-verification-continuation-v2` (supplementary); each must carry the persistence marker. Current internal contracts are listed in `backend/tests/fixtures/verification_persistence_format_v1.json`. `ClaimEvidencePermission` has no independent version or identity; its exact contents are bound by the enclosing assembly identity.
- Internal claim-verification identities use SHA-256 over normalized model data serialized as sorted compact UTF-8 JSON with NaN rejected, omitting the identity field being calculated; bytes normalize to base64. The persisted `ResearchResultContract` identity uses SHA-256 over sorted compact UTF-8 JSON from its JSON-mode model dump, omitting `result_id`. Continuation content is embedded in the authorization purpose and therefore bound by the authorization identity rather than a separate descriptor digest. Future format changes require explicit version-aware handling and regression fixtures.

## Final patch verification (2026-12-15)

- Current compatibility-focused run: `cd backend && UV_CACHE_DIR=/tmp/scholarlens-v2-uv-cache uv run --locked --offline pytest -q tests/test_verification_workflow.py::test_current_verification_persistence_format_fixture_and_fail_closed_diagnostic tests/test_verification_workflow.py::test_single_batch_mixed_verdicts_premise_eligibility_and_authoritative_reopening tests/test_verification_workflow.py::test_supplementary_groq_execution_consent_reopening_and_premise_without_retrieval_index` — **3 passed**.
- Final required pre-commit run: `cd backend && UV_CACHE_DIR=/tmp/scholarlens-v2-uv-cache uv run --locked --offline pytest -q` — **951 passed, 1 pre-existing StarletteDeprecationWarning, 175 subtests passed** in 165.67s.
- `git diff --check` passed. Trailing-whitespace scan passed for all 8 untracked files outside the preserved `graphify-out/` directory.
- The current-format regression fixture is `backend/tests/fixtures/verification_persistence_format_v1.json`. The focused workflow integration persists and authoritatively reopens a current citation-only result and checks the marker in both result payload and durable continuation. Regressions assert that absent/unsupported markers produce the compatibility diagnostic, including rejection at the generic persisted-premise eligibility boundary. On 2026-12-15, these focused checks plus supplementary recovery passed: **3 passed**.

## Final implemented Phase 6C.1 interfaces

### Preparation, evidence assembly, planning, and validation (`backend/src/scholarlens/core/claim_verification.py`)

- **Historical reopening and candidate reconstruction:** `VerificationCandidate`, `ClaimEvidence`, `VerificationParentRef`, `candidates_from_persisted_result`, `verify_persisted_candidate` (reusing `open_saved_analysis_group` and `open_saved_answer`).
- **Controlled supplementary retrieval contracts:**
  - `VerificationSupplementaryPlan`: explicitly targets one persisted finding (`workspace_id`, `paper_id`, `target_candidate_id`, `parent_result_id`, `workflow`, `finding_location`, nonblank `justification` up to 240 chars, `index_binding`, `ranking_policy`, `max_candidates` bounded `1..5`).
  - `derive_supplementary_query(candidate)`: deterministically constructs a retrieval query from persisted `original_text` and nonblank `scientific_conditions` without LLM query generation.
  - `SupplementaryRetrievalStatus`: `"prepared"`, `"no_additional_evidence"`, `"duplicate_only"`, `"capacity_limited"`, `"representation_limited"`, `"incompatible_table_policies"`, `"unavailable_retrieval"`.
  - `VerificationSupplementaryOutcome`: versioned (`"multimodal-verification-supplementary-v1"`) immutable provenance contract binding `provenance_identity` over target finding, `parent_manifest_id`, derived `query_text`, justification, historical `index_binding`, `retrieval_config_identity`, hit/duplicate IDs, canonical `supplementary_bindings`, `applied`, `citation_only_fallback`, and `applied_batch_index`.
- **Cross-parent multimodal evidence assembly and packing:**
  - `ClaimEvidencePermission`, `VerificationEvidenceAssembly` (`"multimodal-verification-evidence-assembly-v1"` / `"v2"`), `TablePolicyCompatibility`, `evaluate_table_policy_compatibility`, `assemble_verification_evidence`, `assemble_verification_evidence_from_parents`.
  - `PreparedVerificationBatch`, `PlannedCandidateOutcome`, `VerificationBatchPlan` (`"multimodal-verification-plan-v1"` / `"v2"`), `prepare_verification_batch`, `plan_verification_batches`, `plan_verification_batches_from_parents`.
  - Supports `allow_citation_only_fallback: bool = True`: when supplementary retrieval or supplementary assembly hits `"unavailable_retrieval"`, `"no_additional_evidence"`, `"duplicate_only"`, `"capacity_limited"`, `"representation_limited"`, or `"incompatible_table_policies"`, fallback behavior is explicit (`citation_only_fallback=True`, citation-only batch prepared visibly before consent) or strict (`allow_citation_only_fallback=False` records the non-batched status for the target candidate while independent candidates continue).
- **Prompt, schema, and self-validating decisions:**
  - `VERIFICATION_PROMPT` (`VERIFICATION_PROMPT_VERSION = "multimodal-verification-prompt-v1"`) preserved identically for citation-only batches; `VERIFICATION_SUPPLEMENTARY_PROMPT` (`VERIFICATION_SUPPLEMENTARY_PROMPT_VERSION = "multimodal-verification-supplementary-prompt-v1"`) distinguishes `original_evidence_aliases`, `supplementary_evidence_aliases`, `accepted_caption_aliases`, and `permitted_evidence_aliases` without transmitting internal IDs.
  - `verification_response_schema` (Groq-compatible, without `uniqueItems`), `validate_verification_response`, `DecisionEvidenceReference`, and `ValidatedVerificationDecision` (`"multimodal-verification-decision-v1"` / `"v2"`).

### Execution, atomic persistence, recovery, and reopening (`backend/src/scholarlens/core/verification_workflow.py`)

- `VerificationConsentGrant`, `VerificationConsentBoundary`, `VerificationContinuationBatchRef`, `VerificationContinuationCandidateRef`, `VerificationContinuationOutcomeRef`, `VerificationContinuationDescriptor` (`"claim-verification-continuation-v1"` / `"v2"`), `VerificationCandidateResult`, `VerificationBatchExecutionResult`, `VerificationWorkflowResult`, `SavedVerificationClaim`, `SavedVerificationBatch`.
- `ClaimVerificationWorkflow`:
  - `execute(plan, *, authorization_expires_at)`
  - `recover_operation(workspace_id, operation_id, *, continue_pending=False)`
  - `open_saved_claim(workspace_id, result_id)` and `open_saved_batch(workspace_id, operation_id, stage_id)`
  - `open_supported_premise(workspace_id, result_id)`
- Top-level helpers: `verification_stage_id`, `open_saved_verification_claim`, `open_supported_verification_premise`, `open_saved_verification_batch`.

## Controlled supplementary retrieval policy, limits, and provenance

1. **Bounded single-pass local retrieval before consent:**
   - Citation-only remains default (`search` is never invoked when `supplementary_plan=None`).
   - At most one `VerificationSupplementaryPlan` pass executes per verification operation, locally during preparation/planning, prior to final cloud consent/authorization.
   - Enforces exact workspace ownership, same-paper retrieval (`task_kind="single_paper"`), and exact historical snapshot binding `(paper_id, document_id, snapshot_id, pdf_sha256, extraction_revision, pipeline_version, schema_version)` via Phase 6A.2 `_preflight_indexes`, `_validate_prepared_vector`, and `_execute_query`. Newer snapshots never silently substitute for an unavailable historical snapshot, and no automatic retrieval follows `"unsupported"` or `"insufficient_evidence"` provider responses.
2. **Immutable candidate and per-claim origin separation:**
   - `VerificationCandidate`, its `candidate_id`, `cited_evidence`, scientific conditions, and limitations are never modified. Supplementary hits are attached via `ClaimEvidencePermission` (`supplementary_evidence_ids`, `supplementary_aliases`, per-claim `evidence_origins`) so other candidates in the same batch cannot borrow the supplementary aliases and can hold `"original"` ownership of the same canonical evidence ID without conflict.
   - Original visual representations and table policy compatibility are never silently dropped or downgraded to force supplementary hits into a batch.
3. **Evidence basis and original-citation sufficiency tracking:**
   - Claims verified under supplementary expansion emit `ValidatedVerificationDecision` with `evidence_basis="expanded_with_supplementary"` and `original_citation_sufficiency="not_separately_assessed"` (even when the model only cites an original alias in its decision), preventing false promotion of original citations.
   - Claims verified without supplementary context emit `evidence_basis="citation_only"` and `original_citation_sufficiency="assessed_via_citation_only"`.
   - Persisted `ResearchResultContract.result` binds `evidence_basis` and `original_citation_sufficiency` alongside `"claim-verification-verdict-v2"` (or `"v1"` for citation-only) and includes canonical evidence dependencies across original citations, supplementary hits, and accepted captions.
4. **Durable reopening without re-running retrieval:**
   - `VerificationContinuationDescriptor` (`"claim-verification-continuation-v2"`) stores compact `supplementary_outcome` metadata without image payloads.
   - `_reconstruct_single_stage`, `open_saved_verification_claim`, `open_supported_verification_premise`, and `recover_operation` validate `supplementary_outcome` against historical parent manifests and canonical snapshots on disk via `_validate_supplementary_historical_binding`—requiring zero retrieval calls, zero embedding runtime instances, and no active `retrieval_indexes` row.
5. **Localized closeout fix (`_validate_and_persist_batch`):**
   - Wrapped `load_attempt`, `load_attempt_outcome`, `load_prepared_request`, and `load_attempt_response` inside `_validate_and_persist_batch` in fail-closed stage error handling so a stage-local attempt/response loading failure becomes `execution_failed` (`unverified`) for that batch without crashing recovery of independent completed batches. Unknown-outcome stages remain non-replayable and pending dispatches stay blocked on operation-level integrity failures.

## Verification performed

All checks ran offline (`--locked --offline`) using local SQLite persistence, local search test doubles, and `httpx.MockTransport` via `groq_research_registration` with production research dispatch disabled by default (zero live provider calls):

- `cd backend && uv run --locked --offline pytest -q tests/test_claim_verification.py tests/test_verification_workflow.py tests/test_research_retrieval.py tests/test_research_evidence_sources.py tests/test_research_persistence.py tests/test_research_scheduler.py tests/test_analysis_workflow.py tests/test_grounded_qa.py` — **179 passed** in 137.11s (`34` claim verification unit and workflow tests: `22` in `test_claim_verification.py`, `12` in `test_verification_workflow.py`, plus `145` foundation and workflow tests).
- Historical Phase 6C.1 baseline before the final persistence-marker patch: **950 passed, 1 warning, 175 subtests passed** in 159.51s (the sole warning is the pre-existing `StarletteDeprecationWarning` emitted by `fastapi/testclient.py:1`).
- Static/hygiene checks: `cd backend && uv run --locked --offline python -m py_compile src/scholarlens/core/claim_verification.py src/scholarlens/core/verification_workflow.py src/scholarlens/core/analysis_workflow.py src/scholarlens/core/grounded_qa.py src/scholarlens/storage/research.py tests/test_claim_verification.py tests/test_verification_workflow.py` passed; `git diff --check` exited `0`; trailing-whitespace check passed across all 7 untracked source/test/doc files (`graphify-out/` left untouched).

## Known operational and scientific limitations

- **No empirical accuracy measurement:** Passing unit, persistence, Groq-serialization, and `MockTransport` workflow tests verifies contracts, provenance, and fail-closed recovery; it does not measure real-world model accuracy, calibration, or latency/cost trade-offs.
- **Single bounded supplementary pass:** Each verification operation allows at most one same-paper historical supplementary query for one finding before consent; multi-hop supplementary chains, multi-claim retrieval, LLM query rewriting, and post-verdict retrieval loops are intentionally disallowed.
- **Authorization-to-checkpoint interruption window:** As in prior checkpoints, a process crash between `scheduler.authorize_operation` and completion of `save_prepared_request` leaves the operation authorized with missing `research_prepared_requests` rows, failing closed during recovery without guessing or dispatching.
- **Scheduler-level DB corruption boundary:** `_validate_and_persist_batch` and stage reconstruction isolate per-stage loading/integrity failures during workflow recovery once scheduler state loads; whole-workspace SQLite corruption in `ResearchPersistence.latest_successful_response` invoked inside `ResearchInferenceScheduler.recover_operations` intentionally remains fail-closed at the scheduler boundary.
- **Historical snapshot file dependency:** Recovery and reopening require persisted canonical snapshot and asset files on disk even when retrieval indexes and embedding runtimes are unavailable.

## Mandatory Phase 6C.2 handoff (supported-premise consumption)

Phase 6C.2 (relationship and scientific-context verification), Phase 6C.3 (verified Q&A/analysis integration), and Phase 6C.4 (synthesis) MUST consume verified claim premises strictly through `open_supported_verification_premise` or `ClaimVerificationWorkflow.open_supported_premise`, paired with `dependency_role="required_premise"` and `eligibility="verified_finalization"` on schema v8. Downstream callers must preserve `decision.evidence_basis` and `decision.original_citation_sufficiency` so supplementary-supported claims never imply unverified original-citation sufficiency, and must never treat generic `ResearchPersistence` semantic status rows alone as proof of a verified `"supported"` verdict.

## Complete Phase 6C.1 changed-file inventory

Modified tracked files:
- `backend/src/scholarlens/core/analysis_workflow.py` (historical `open_saved_analysis_group` reopening helper for 6C.1a.1)
- `backend/src/scholarlens/core/grounded_qa.py` (`open_saved_answer` compatibility adjustments for historical reopening)
- `backend/src/scholarlens/storage/research.py` (`verification_candidate` eligibility and atomic multi-result `save_result_bundles`)
- `docs/phase6-architecture.md` (updated Phase 6C.1 status, summary, and footer)

Added untracked implementation, test, and documentation files:
- `backend/src/scholarlens/core/claim_verification.py`
- `backend/src/scholarlens/core/verification_workflow.py`
- `backend/tests/test_claim_verification.py`
- `backend/tests/test_verification_workflow.py`
- `backend/tests/fixtures/verification_persistence_format_v1.json` (current persistence contract and identity regression fixture)
- `docs/phase6c1a-implementation-report.md`
- `docs/phase6c1b-implementation-report.md`
- `docs/phase6c1c-implementation-report.md`

Pre-existing untracked directory left untouched:
- `graphify-out/`
