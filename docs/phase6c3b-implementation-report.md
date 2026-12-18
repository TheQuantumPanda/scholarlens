# Phase 6C.3b implementation report

## 6C.3b.1 grounded Q&A v2 contract

This checkpoint adds an opt-in `grounded-qa-v2` response and answer contract in `scholarlens.core.grounded_qa`. Callers select it with `GroundedQAWorkflow.prepare(..., response_version="grounded-qa-v2")`; existing callers continue to use v1 by default. The v2 schema requires unique request-local finding and relationship references, cited paper-attributed findings, and explicit relationship premise references. Relationships reuse Phase 6C.2 kinds (`agreement`, `disagreement`, `contradiction`, `superiority`, `contextual_difference`) and context dimensions (`task`, `dataset`, `metric`, `baseline`, `method`, `experimental_conditions`, `scope`). Contextual differences require target dimensions.

The v2 prompt is versioned separately. It instructs generation to keep individual findings separate from derived relationships, restrict each proposition to premises in the same response from distinct papers, and avoid all-pairs discovery. Structural acceptance establishes reference and provenance integrity only; it does not establish scientific atomicity, completeness, or correctness.

Provider references are retained as `provider_ref` for inspection. Finding identities are SHA-256 digests over the Q&A contract version, workspace, durable operation namespace, request-local finding reference, paper attribution, exact finding text, conditions, limitations, and canonical cited evidence IDs. Relationship identities bind the workspace and operation namespace, request-local relationship reference, exact proposition text/kind/scope/dimensions, and resolved durable premise finding IDs. Relationship premise references resolve to those exact finding identities before persistence. Canonical citations are resolved from the selected manifest and checked against the cited finding's paper and the exact dispatched aliases.

Persistence extends the existing result payload with `grounded-qa-v2`; it adds no database schema. Historical reopening reads the stored version, reconstructs the exact prepared continuation and successful attempt, reruns the matching version-specific response validator, and compares the reconstructed answer and payload to persisted records. V1 validation, answer serialization, historical reopening, and candidate finding locations (`findings[n]`) remain unchanged. V2 candidate reconstruction reopens the persisted answer and uses `findings_by_id.<durable-finding-id>` locations; propositions stay in the parent answer and are not converted to claim candidates.

## Interfaces for 6C.3b.2

- `GroundedQAWorkflow.prepare(..., response_version="grounded-qa-v2")` prepares the exact v2 prompt and response schema in the existing authorized grounded-generation request.
- `validate_grounded_answer_v2(...)` validates a provider response and builds application-owned finding and proposition identities.
- `open_saved_answer(...)` / `GroundedQAWorkflow.open_saved_answer(...)` authoritatively reopens either supported answer version.
- `candidates_from_persisted_result(..., workflow="grounded_qa")` reconstructs individual v1 or v2 claim candidates from the saved answer.

## 6C.3b.2 orchestration and integration corrections

Phase 6C.3b.2 implements `VerifiedQAWorkflow` in `scholarlens.core.verified_qa` over the shared 6C.3a ledger (`scholarlens.core.verified_workflow`), scheduler, and existing `GroundedQAWorkflow`, `ClaimVerificationWorkflow`, and `RelationshipVerificationWorkflow` boundaries.

Confirmed defects corrected in the 6C.3b.2 integration pass:

1. **Exact grounded-parent ownership and durable validation**:
   - Removed the in-memory `_contracts` cache on `VerifiedQAWorkflow`; workflows and contracts are loaded from and validated against durable `research_workflows` records, including `original_input` (`question`, `task_kind`, `kind`, `result_id`) and `contract_versions` (`grounded_qa`, `claim_verification`, `relationship_verification`).
   - `execute_new()` rejects workflows that already have an associated `grounded_parent` or a non-released `grounded_generation` reservation, preventing multiple parents or duplicate generation operations.
   - `verify_existing()` rejects parent substitution on both `existing_grounded_qa` and `new_grounded_qa_v2` workflows, prevents `new_grounded_qa_v2` workflows from adopting arbitrary same-scope historical results when no parent has been generated, validates caller-supplied `grounded_result` against the reopened persisted result, and validates `grounded_parent` reservation/operation ownership.
   - `recover_child()` validates the durable workflow contract and enforces single-parent ownership and answer compatibility before associating recovered `grounded_generation` results.
2. **Preserving completed verification, recovery, and continuation**:
   - Before planning claim or relationship verification, `verify_existing()` reconstructs existing associated `claim_verification` / `relationship_verification` results via `open_saved_verification_claim` / `open_saved_relationship_assessment` and checks non-released child reservations, calling `recover_operation(..., continue_pending=False)` to recover and associate completed unassociated child results without new transport.
   - Completed valid results are reused with zero new inference or budget consumption; `outcome_unknown` stages, prior dispatched attempt failures, `awaiting_persistence`, and existing pending authorized operations (`authorized` / `in_flight` / unattached `reserved`) are never silently repeated, redispatched, or replaced with new operations.
   - Checkpoint advancement in `_advance_checkpoint` is strictly monotonic so continuation runs do not fail when an earlier pass already reached a later checkpoint.
   - Fixed `RelationshipCandidate.model_validate_json(json.dumps(raw))` decoding in `VerifiedQAWorkflow` (`_reconstruct_relationships`, `_verify_propositions`, `proposition_inventory`) where `StrictRecord` rejected JSON-decoded Python lists.
3. **Candidate execution evidence and shared-foundation fixes**:
   - Claim and relationship outcomes bind `operation_id` and `stage_id` only when `result.operation_id` is present and the candidate was batched in that stage; excluded candidates and pre-dispatch consent denials record `operation_id=None, stage_id=None`.
   - Avoided invalid `research_workflow_candidate_outcomes` writes for states that `ResearchPersistence` resolves directly from durable stage/attempt records (`invalid_response`, `awaiting_persistence`, `rate_limited`, checkpoint failures) and preserved immutable prior pre-dispatch rows across continuation.
   - **Shared-foundation fixes in `scholarlens.core.verified_workflow`**:
     - `_authoritative_inventory()` now includes registered `research_workflow_relationship_candidates` alongside parent claim candidates when validating `research_workflow_candidate_outcomes` (matching `record_candidate_execution_outcome`, which already permitted relationship candidate outcomes). Without this fix, recording any relationship execution outcome caused subsequent outcome writes or finalization calls to fail.
     - `_resolve_candidate_execution()` now treats earlier `'released'` reservations as superseded when a later reservation exists for the same candidate (and selects the latest `'released'` reservation if all are `'released'`), while still rejecting multiple non-released reservations, and clears `explicit_reason` from superseded pre-dispatch outcomes when resolving a dispatched reservation.
4. **Invocation-local authorization context**:
   - `_make_authorization_binder` creates a per-invocation callback and reservation sequence (avoiding reservation-ID collisions after prior `'released'` reservations) passed via the invocation-local `authorization_transform` parameter on child `execute()` methods. `VerifiedQAWorkflow` holds zero mutable workflow or reservation state.
5. **Duplicate proposition deduplication and coverage**:
   - Eligible propositions are deduplicated solely by exact `RelationshipCandidateInput` digest (exact ordered `premise_result_ids` and complete `RelationshipProposition` fields). Distinct propositions remain separate.
   - `RelationshipPropositionCoverage` and `PropositionInputMapping` retain every original `relationship_id` in parent order, preserve `canonical_candidate_id` and `shared_with_relationship_ids`, and explicitly indicate shared verification rather than independent corroboration. No schema migration was added.
6. **Accurate coverage and execution states**:
   - Distinguished `authorization_denied` (pre-dispatch consent denial or expired auth) vs `cancelled` (post-authorization `cancelled` / `revoked`), `pending_persistence` (`awaiting_persistence`), `unknown_remote_outcome` (`outcome_unknown`), `configuration_unavailable`, `capacity_limited`, `operational_failure`, and scientific premise outcomes (`unsupported_premise`, `insufficient_premise`, `unverified_premise`).
   - Added `premise_statuses` on `RelationshipPropositionCoverage` to preserve every individual premise outcome when multiple premises block a proposition.
   - Authoritatively reopened every supported claim premise via `open_supported_verification_premise` before relationship preparation; unsupported, insufficient, or unverified premises never enter `plan_relationship_batches`.
   - Added `verification_scope="available_candidates_only"` and `requested_operation_coverage` (`"complete"`, `"partial"`, `"abstained"`, `"unverified"`) on `VerifiedQAExecution`, accounting for partial grounded answers (`grounded.status == "partial"`) and exclusions so complete coverage is never claimed merely because available candidates ran.
   - Removed silent `except Exception: continue` swallows in `proposition_inventory()` so corrupted verification records fail closed.

## 6C.3b.3 deterministic finalization, recovery, and integration closeout

Phase 6C.3b.3 integrates deterministic verified Q&A finalization into the shared `scholarlens.core.verified_workflow` finalizer and `VerifiedQAWorkflow` on existing SQLite schema v9 without introducing a schema migration or a separate finalization framework.

1. **Finalization contract and historical compatibility (`verified-finalization-v3`)**:
   - Defined `QA_FINALIZATION_CONTRACT_VERSION = "verified-finalization-v3"` for `verified_qa` snapshots while keeping `verified-finalization-v2` as the snapshot version for `verified_analysis` (`requested_operation_coverage="not_assessed"`) and preserving historical reopening for both `verified-finalization-v1` and `verified-finalization-v2` records.
   - Added `PropositionFinalizationCoverage` and `proposition_coverage`, `verification_scope`, `requested_operation_coverage`, `answer_completeness`, `covered_paper_ids`, `missing_paper_ids`, `representation_exclusions`, `capacity_exclusions`, and `exclusion_reasons` to `VerifiedFinalizationSnapshot`, plus `proposition_ids` on `FinalizedRelationship`.
   - Extended `_snapshot_semantic_identity` specifically for `verified-finalization-v3` so semantic digests for `v1` and `v2` remain unchanged.
2. **Authoritative grounded-parent and candidate reconstruction**:
   - Added `_authoritative_inventory_with_meta` (preserving the 3-tuple `_authoritative_inventory` helper signature) to enforce `len(parent_rows) == 1` for `verified_qa`, refusing missing-parent workflows without fabricating answers.
   - Enforces `workflow.original_input.kind` (`existing_grounded_qa` requires `historical_reuse` and exact `result_id`; `new_grounded_qa_v2` requires `new_execution` and `grounded-qa-v2`), validates `grounded_generation` operation authorization/reservation bindings on `new_execution` via `load_operation_contract` and `load_authorization`, extracts grounded `capacity_exclusions` from the persisted payload, and handles valid zero-finding answers as deterministic abstentions (`status="abstained"`, `semantic_status="insufficient"`).
3. **Complete relationship proposition inventory and adversarial rejection**:
   - `_build_qa_proposition_coverage` reconstructs every explicit proposition directly from persisted `GroundedAnswerV2.relationships`, preserving durable proposition identity (`proposition_id`), `provider_ref`, kind, wording, scope, material/target dimensions, premise finding/candidate/result identities, premise scientific outcomes and execution states, canonical request/candidate identity, shared duplicate IDs (`shared_with_proposition_ids`), assessment identity, `status_reason_category`, execution evidence, and exclusion/withholding reasons.
   - Registered `research_workflow_relationship_candidates` on v1 workflows, absent from `parent_answer.relationships`, or carrying duplicated canonical inputs fail closed; eligible exact duplicates map one-to-many to the canonical assessment while preserving every original `proposition_id` independently in `proposition_coverage` and `FinalizedRelationship.proposition_ids`.
   - Unprepared/blocked propositions accurately distinguish `unsupported_premise`, `insufficient_premise`, `unverified_premise`, `authorization_denied`, `capacity_limited`, `configuration_unavailable`, `cancelled`, `operational_failure`, `pending_persistence`, and `unknown_remote_outcome`.
4. **Deterministic conclusions and V8 legacy policy**:
   - `build_verified_finalization`, `persist_verified_finalization`, and `open_finalized_workflow_result` gate conclusions exclusively through `open_supported_verification_premise` and `open_supported_relationship_assessment` with zero external inference or conclusion rewriting.
   - Single-paper v1 findings may qualify through claim verification; cross-paper v1 findings remain visible in `finding_coverage` with their saved verification outcomes (`v1_cross_paper_unverified_relationships`) and are excluded from `findings`.
5. **Coordinator integration and immutable historical reopening / recovery**:
   - Added `VerifiedQAWorkflow.build_finalization`, `persist_finalization`, `open_finalized`, and optional `finalize: bool = False` on `execute_new` and `verify_existing` (with `finalized_result_id` and `finalization` on `VerifiedQAExecution`). When `grounded.result_id is None`, `finalize=True` preserves recoverable state instead of finalizing.
   - Added revision-captured `diagnostic_result_id` on `CandidateExecutionEvidence` (validated against `research_results` with `application_validation="invalid"` and `"succeeded"` `inference_attempt` provenance in `_resolve_candidate_execution` and `_validate_revision_execution_evidence`; excluded from `_evidence_for_digest` only when `None` to keep prior `v1`/`v2` digests unchanged). `_execution_reason_category` and `_blocked_premise_reason_category` depend solely on the immutable revision's `CandidateExecutionEvidence`, never querying later live `research_results` diagnostic rows during historical reopening.
   - `_validate_revision_execution_evidence` also preserves historical reopening of previously unattached `reserved` reservations (`operation_id=None`) after a later `authorize_operation` attaches an `operation_id`, while still validating that the later attached authorization binds `(workflow_id, role, reservation_id, purpose, stage_id)`.
   - Historical reopening (`open_finalized` / `open_finalized_workflow_result`) requires zero active scheduler registrations, retrieval indexes, consent, or inference calls, even if a previously `in_flight` attempt later completes (`outcome_unknown` or durable outcome), an authorized pending operation is later cancelled, an unattached reserved operation is later authorized, or a missing `invalid_response` diagnostic is later persisted without redispatch.
6. **Authoritative unregistered proposition exclusion coverage**:
   - When relationship preparation is skipped (`configuration_unavailable`, exhausted workflow budget, or `max_relationship_requests == 0`) or planning excludes a candidate before `RelationshipCandidate` construction (`outcome.candidate is None`), `_verify_propositions` records a pre-dispatch `research_workflow_candidate_outcomes` entry keyed by the exact `canonical_request_identity` (`RelationshipCandidateInput` digest) via existing schema v9 persistence.
   - `_authoritative_qa_proposition_request_ids` restricts permitted unregistered outcome IDs in `_authoritative_inventory_with_meta` and `record_candidate_execution_outcome` strictly to canonical proposition requests derived from `GroundedAnswerV2.relationships` and authoritatively supported workflow claim results (`operation_id=None, stage_id=None` pre-dispatch states only).
   - `_build_qa_proposition_coverage` binds unregistered `status_reason_category`, `execution_state`, `execution_evidence`, and `exclusion_or_withholding_reason` from those durable records, and `open_finalized_workflow_result` validates unregistered proposition reasons against immutable durable outcome/budget evidence without trusting caller-provided or unbacked snapshot summaries.

## Verification and independent review closeout

All checks ran offline with locked dependencies and synthetic mocked HTTP transport; production dispatch remains disabled and no live inference was executed.

### Independent review approval and full offline backend regression

- **Independent review verdict**: **APPROVED** for Phase 6C.3b.1–6C.3b.3 and R1/R2 against V1–V10 and the Phase 6 finalization safeguards, with zero material authorization, provenance, scientific-eligibility, persistence-integrity, or recovery blockers.
- **Full offline backend regression gate** (`cd backend && uv run --locked --offline pytest -q --tb=short`): exit **0**, **1,061 passed, 0 failed, 0 skipped, 175 subtests passed**, **1 warning** (`StarletteDeprecationWarning` in `fastapi/testclient.py` regarding `httpx` deprecation), in **2544.62s (0:42:24)**.

### Phase 6C.3b.3 closeout correction verification (post-R1/R2 edits)

- `cd backend && uv run --locked --offline pytest -v tests/test_verified_qa_finalization.py` — exit 0, **10 passed in 601.51s (0:10:01)**.
  Covers:
  - `test_v2_single_paper_existing_and_multi_paper_without_relationships_finalization`
  - `test_supported_explicit_relationship_and_withheld_or_unsupported_assessments`
  - `test_mixed_findings_blocked_propositions_unregistered_and_duplicate_propositions`
  - `test_zero_finding_abstention_missing_parent_and_partial_grounded_answer`
  - `test_legacy_v1_single_and_cross_paper_finalization_policy`
  - `test_adversarial_parent_injected_relationship_tampered_snapshot_and_dependencies`
  - `test_recovery_before_and_after_persistence_invalid_response_and_stage_isolation`
  - `test_historical_reopening_across_continuation_in_flight_completion_and_later_cancellation`
  - `test_historical_diagnostic_immutability_and_unattached_reservation_later_authorized`
  - `test_authoritative_unregistered_proposition_exclusions_and_historical_reopening`
- `cd backend && uv run --locked --offline pytest -q tests/test_verified_workflow.py tests/test_verified_qa.py` — exit 0, **67 passed in 835.57s (0:13:55)** (`test_verified_workflow.py` shared finalizer/ledger tests + `test_verified_qa.py` coordinator tests).

### Earlier Phase 6C.3b baseline runs (pre-R1/R2 edits)

- `cd backend && uv run --locked --offline pytest -q tests/test_verified_qa.py tests/test_grounded_qa.py tests/test_verified_workflow.py tests/test_claim_verification.py::test_grounded_qa_reuses_open_saved_answer_for_candidate_reconstruction tests/test_verification_workflow.py::test_verification_workflow_consent_denial_empty_and_prep_failed_plans tests/test_relationship_verification.py::test_relationship_consent_denial_expiry_mismatch_and_disabled_dispatch` — exit 0, **98 passed in 857.33s (0:14:17)**.

## Accepted limitations, unverified assumptions, and deferred items

- **Write-once pre-dispatch exclusion retention across sequential pre-registration passes (accepted, unresolved, non-blocking)**: Because `research_workflow_candidate_outcomes` enforces write-once immutability per `(workspace_id, workflow_id, candidate_id)` on schema v9, if either a **claim candidate** or an unregistered **relationship proposition** initially encounters an unavailable configuration (`claim_configuration_identity=None` / `relationship_configuration_identity=None`) and a subsequent continuation encounters a capacity limit before candidate registration or reservation (e.g., `max_claim_requests=0` / `max_relationship_requests=0`, or the reverse order), `_record_outcome_if_absent` leaves the earlier durable row intact. Current `VerifiedQAExecution` coordinator execution coverage can report the latest pass's `"capacity_limited"` state while `build_verified_finalization` / `persist_verified_finalization` retains the earlier persisted `"configuration_unavailable"` exclusion reason (creating a mismatch between coordinator coverage and persisted finalization coverage until a candidate/reservation supersedes it). Deferred intentionally without a schema migration or further implementation changes.
- **Reviewer-noted minor test coverage gaps (accepted and deferred)**:
  1. `test_authoritative_unregistered_proposition_exclusions_and_historical_reopening` part 4 verifies `persist_finalization` rejection after deleting durable outcome rows rather than invoking `open_finalized` directly on a tampered persisted snapshot without durable backing.
  2. Sequential pre-registration continuation transitions (`configuration_unavailable` followed by `max_relationship_requests=0` before candidate registration) are not covered by a dedicated regression test.
- **Semantic accuracy**: Synthetic mocked-transport tests verify orchestration, authorization, ledger accounting, recovery, provenance, and deterministic finalization contracts only; scientific semantic accuracy remains empirically unmeasured pending controlled human-annotated evaluation.
- **Duplicate proposition durable identities**: Identical canonical relationship requests share one `RelationshipCandidate.candidate_id` in `research_workflow_relationship_candidates`; one-to-many proposition mappings (`proposition_coverage`, `FinalizedRelationship.proposition_ids`) are reconstructed deterministically from `GroundedAnswerV2.relationships` and persisted candidates/results without a schema migration.
- **Deferred Phase 6C work**: Verified structured analysis (`6C.3c`), research synthesis (`6C.4`), API/frontend integration, and desktop job management remain out of scope and unimplemented.
