# Phase 6C.1a implementation report

**Status:** Phase 6C.1a preparation closeout complete (`6C.1a.1`–`6C.1a.3` implemented and synthetically verified offline). Phase 6C.1b (authorization, execution, verification-result persistence, recovery, and controlled supplementary retrieval) remains planned. Production research dispatch remains disabled, and passing tests do not establish semantic accuracy.

## Milestone sequence

- **6C.1a.1 (implemented):** authoritative historical reopening and candidate reconstruction.
- **6C.1a.2 (implemented):** authoritative cross-parent multimodal evidence assembly.
- **6C.1a.3 (implemented):** immutable batch contracts, capacity-aware packing, Groq schema compatibility and strict response validation.
- **6C.1b (planned):** authorization, execution, verification-result persistence and recovery.

## Implementation and interfaces

### Authoritative reopening and candidate reconstruction (`6C.1a.1`)

- `SavedAnalysisGroup`, `open_saved_analysis_group(...)`, and `StructuredAnalysisWorkflow.open_saved_group(...)` in `backend/src/scholarlens/core/analysis_workflow.py`: narrow historical structured-analysis reopening interface that validates persisted result, provenance, manifest, prepared request, attempt, attempt outcome, and provider response against the exact original manifest and group contract without requiring an in-memory `AnalysisBatchPlan`, keeping historical validity distinct from current generation-cache eligibility or active retrieval index state.
- `open_saved_answer(persistence, workspace_id, result_id)` and `GroundedQAWorkflow.open_saved_answer(...)` in `backend/src/scholarlens/core/grounded_qa.py`: reused directly from SQLite persistence.
- `VerificationCandidate`, `ClaimEvidence`, `candidates_from_persisted_result(...)`, and `verify_persisted_candidate(...)` in `backend/src/scholarlens/core/claim_verification.py`: reconstruct and verify candidates exclusively through the authoritative reopening interfaces (caller-supplied `validated_result` was removed; fabricated candidates are rejected even when `candidate_id` SHA-256 hashes are recomputed).

### Cross-parent evidence assembly and strengthened permission validation (`6C.1a.2` + `6C.1a.3` hardening)

- `VerificationParentRef`, `ClaimEvidencePermission`, `TablePolicyCompatibility`, `VerificationEvidenceAssembly`, `evaluate_table_policy_compatibility(...)`, `assemble_verification_evidence(...)`, and `assemble_verification_evidence_from_parents(...)` in `backend/src/scholarlens/core/claim_verification.py`:
  - Reopen each distinct `(parent_result_id, workflow)` once per preparation call via `open_saved_analysis_group` or `open_saved_answer` (no persistent validation cache).
  - Resolve each candidate's cited evidence strictly from its authoritative parent manifest (`candidate_bindings`, `sources`, `caption_links`, `representations`) without pulling unrelated parent sources or substituting newer snapshots for historical `snapshot_id`s.
  - Deduplicate shared canonical `EvidenceCandidate` bindings only when full provenance and caption links agree; reject conflicts, duplicate candidate/parent references, scope mismatches, and caller-injected `origin="supplementary"` citations.
  - Assemble a fresh verification `PreparedEvidenceManifest` via `resolve_candidates`, `assemble_representations`, `prepare_manifest`, and `validate_authoritative_manifest`.
  - `VerificationEvidenceAssembly` enforces exact consistency across candidates, ordered `source_bindings`, `manifest`, `assembly_requirements`, `limitations`, `evidence_origins`, `caption_relationships`, `accepted_caption_ids`, `permitted_evidence_ids`, `evidence_aliases`, `caption_aliases`, `permitted_aliases`, and `required_representations` (rejecting forged permission expansions even with recomputed `assembly_identity`).

### Immutable batches, Groq compatibility, planning and response validation (`6C.1a.3`)

- `PreparedVerificationBatch` and `prepare_verification_batch(persistence, scope, candidates, *, registration, limits, accounting_limit, batch_index=0, requirements=None)`:
  - Replaces the single-request prototype (`prepare_verification_request` removed; no unsafe alternate path bypassing authoritative reopening and assembly remains).
  - Binds ordered candidates, `claim_aliases` (`C1..Ck`, `k <= 15`), `VerificationEvidenceAssembly`, `PreparedEvidenceManifest`, `ClaimEvidencePermission`s, `PreparedInferenceRequest`, `PreparedOutboundPayload`, `RequestAccounting`, `workflow_identity`, `prompt_identity`, `schema_identity`, `configuration_identity`, `client_configuration_identity`, `capability_profile_identity`, `accounting_policy_identity`, `provider_id`, `model_id`, and `batch_identity`.
  - Uses temporary claim/evidence aliases and accepted caption aliases in the verification prompt without exposing internal `evidence_id`, `candidate_id`, `parent_result_id`, `parent_manifest_id`, `snapshot_id`, `document_id`, or `workspace_id` metadata.
  - Uses `registration.prepare_payload(request)`, `account_payload(...)`, and `registration.verify_request_accounting(...)`; verified offline with `groq_research_registration` (`qwen/qwen3.8-27b`).
  - Removed `"uniqueItems": True` from `verification_response_schema(...)` so `adapters/groq.py` accepts the strict closed schema without weakening shared Groq schema adaptation rules, while `VerificationDecisionResponse` retains local duplicate-alias rejection.
- `CandidatePlanningStatus`, `PlannedCandidateOutcome`, `VerificationBatchPlan`, `plan_verification_batches(...)`, and `plan_verification_batches_from_parents(...)`:
  - Stable-order greedy planning bounded by at most 15 candidates per batch, `TablePolicyCompatibility`, `CapacityLimits`, `ModelCapabilityProfile`, actual serialized payload accounting, `aggregate_token_budget`, and optional `max_requests`.
  - Reopens distinct parents once and validates provenance once per planning call.
  - Finalizes the current eligible batch when adding a candidate would exceed a batch limit or introduce incompatible table policies, then considers the candidate independently; individual failures preserve explicit operational outcomes (`batched`, `capacity_limited`, `budget_limited`, `representation_limited`, `incompatible_table_policies`, `preparation_failed`) without dropping unrelated candidates or splitting individual claims.
  - Valid zero-finding parents (`insufficient_evidence` / `abstained`) remain explicit `no_candidates` / `empty_parent_results` outcomes; invalid parents fail closed.
  - Enforces `total_reserved_tokens <= aggregate_token_budget` and `total_requests <= max_requests`.
- `DecisionEvidenceReference`, `ValidatedVerificationDecision`, and `validate_verification_response(raw, batch)`:
  - Replaced `(raw, candidates, permissions)` with exact revalidated `PreparedVerificationBatch` binding.
  - Rejects duplicate JSON keys, non-finite JSON constants, malformed responses, missing/duplicate/unexpected claim aliases, unknown verdicts, blank justifications, duplicate/unsent/unpermitted evidence aliases, and evidence-free `supported`/`unsupported` verdicts.
  - Resolves both direct citations (`association="direct_citation"`) and permitted accepted captions (`association="accepted_caption"` with `caption_for_evidence_ids`), normalizes output to original candidate order, and enforces deterministic `decision_id` integrity over `batch_identity`, candidate/parent identity, original finding text/conditions/limitations, verdict, justification, and canonical evidence references.

## Verification performed

All checks ran offline (`--locked --offline`) after the final implementation edits, with synthetic SQLite fixtures and zero live inference:

- `cd backend && uv run --locked --offline pytest -q tests/test_claim_verification.py` — **17 passed** (33.10s, 0 warnings).
- `cd backend && uv run --locked --offline pytest -q tests/test_claim_verification.py tests/test_research_evidence_sources.py tests/test_analysis_workflow.py tests/test_grounded_qa.py tests/test_structured_comparison.py tests/test_research_persistence.py tests/test_typed_research_inference.py tests/test_research_scheduler.py` — **198 passed** (81.47s).
- `cd backend && uv run --locked --offline pytest -q` — **933 passed, 175 subtests passed** (89.15s; 1 pre-existing `StarletteDeprecationWarning` from `fastapi/testclient.py`).
- `python3 -m py_compile backend/src/scholarlens/core/claim_verification.py backend/src/scholarlens/core/analysis_workflow.py backend/src/scholarlens/core/grounded_qa.py` — passed.
- `git diff --check` and trailing-whitespace inspection of untracked source/test/report files — passed.

## Limitations and design vs implementation distinction

- **Implemented:** local historical reopening, candidate reconstruction, cross-parent multimodal assembly, table-policy compatibility checking, Groq-compatible schema and payload accounting, capacity-aware multi-batch greedy planning, batch-bound response validation, and self-validating decision contracts.
- **Not implemented (planned only):**
  - **6C.1b:** verification operation authorization, consent integration, scheduler dispatch, durable `ResearchResultContract` / `ResearchResultDependency` (`candidate_input`) / `ResearchResultProvenance` persistence, restart recovery, and controlled one-pass supplementary retrieval execution.
  - **6C.2–6C.4 (C4/C5):** relationship/scientific-context verification and deterministic verified finalization.
- **Scientific status:** passing structural, provenance, and identity tests do not measure or establish empirical semantic accuracy of model verification verdicts; `Supported` remains an unvalidated model assessment until evaluated.
- **Manifest table policy boundary:** Phase 6A's `PreparedEvidenceManifest` retains one global `AssemblyRequirements.table_mode`; incompatible table policies are cleanly partitioned into separate verification batches rather than relaxing Phase 6A manifest invariants.

## Exact 6C.1b integration requirements

- Wrap `plan_verification_batches` / `plan_verification_batches_from_parents` in an authorization-and-consent boundary consuming `VerificationBatchPlan` (`batches`, `total_reserved_tokens`, `total_requests`, exact `manifest_permissions`).
- Dispatch each `PreparedVerificationBatch` sequentially through `ResearchInferenceScheduler` with single-attempt stage execution and conservative `outcome_unknown` recovery; never automatically retry or self-correct invalid verification responses.
- Persist each validated `ValidatedVerificationDecision` batch durably via `ResearchPersistence` with `candidate_input` dependencies on its parent `result_id`s, manifest dependency, and evidence snapshot/asset dependencies, preserving `unverified` / `insufficient_evidence` / capacity-limited outcomes distinctly.
- Integrate bounded one-pass supplementary retrieval (`origin="supplementary"`, preserving original vs supplementary distinction) without introducing a retrieval-verification loop.

## Changed files

- `backend/src/scholarlens/core/analysis_workflow.py`
- `backend/src/scholarlens/core/grounded_qa.py`
- `backend/src/scholarlens/core/claim_verification.py` (new)
- `backend/tests/test_claim_verification.py` (new)
- `docs/phase6-architecture.md`
- `docs/phase6c1a-implementation-report.md` (new)
