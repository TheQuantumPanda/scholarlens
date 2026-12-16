# Phase 6C.2b — Relationship execution, persistence, recovery and closeout

**Status:** Phase 6C.2 is complete at its synthetic implementation boundary on SQLite schema v8. Phase 6C.2a preparation/validation and Phase 6C.2b execution, durable assessment persistence, historical reopening (including `open_supported_relationship_assessment`), post-inference premise validation, and recovery pass the post-closeout focused offline verification suites, following an earlier 968-test / 175-subtest full offline backend baseline. Production research dispatch remains disabled, no live inference or credentials were accessed, and semantic accuracy remains unmeasured.

## Implemented boundaries

### 1. Preparation integrity and caption provenance (`backend/src/scholarlens/core/relationship_verification.py`)

- **Accurate caption provenance:** `RelationshipPremise`, `RelationshipEvidencePermission`, and `RelationshipEvidenceReference` preserve `caption_relationships` and `caption_for_evidence_ids`, separate `origin` (`"original"` vs `"supplementary"`) from `association` (`"original_citation"`, `"supplementary_context"`, `"accepted_caption"`), classify accepted captions on supplementary-only targets as `origin="supplementary"` rather than defaulting all captions to `"original"`, and retain overlapping roles when a caption is also directly cited or retrieved as supplementary evidence.
- **Whole-plan scope and configuration integrity:** `PlannedRelationshipOutcome` and `RelationshipPlan` (`"multimodal-relationship-plan-v2"`) retain the exact ordered original `RelationshipCandidateInput` requests (including unprepared inputs), explicit or derived operation-wide selected-paper scope (`paper_ids`, `explicit_paper_scope`), `CapacityLimits`, uniform provider/model/profile/policy configuration identities, `aggregate_token_budget`, `max_requests`, `planned_reservation`, and `status`.
- **Independent 2-to-5 paper limit:** `plan_relationship_batches` and `RelationshipPlan` enforce the 2-to-5 paper operation limit independently of per-batch limits, and bind operation-wide `paper_ids` onto each `PreparedRelationshipBatch` and manifest scope while mapping `paper_attributions` to the papers transmitted in each batch.
- **Whole-plan revalidation:** `revalidate_relationship_plan` reopens all supported premises, checks registered client identities, replays deterministic preparation and batch packing from `plan.requests`, and rejects fully rehashed inconsistent plans, reordered or substituted candidates, fabricated preparation outcomes, mixed configurations, and incorrect batch assignments. Existing deterministic scientific eligibility checks (`_withholding`) remain preserved.

### 2. Dedicated relationship execution (`backend/src/scholarlens/core/relationship_workflow.py`)

- **`RelationshipVerificationWorkflow.execute`:** Validates authorization expiry, runs whole-plan revalidation (`revalidate_relationship_plan`) before consent and again after consent before durable authorization, requires exact operation-level `RelationshipConsentGrant` (`plan_identity`, `authorization_identity`, `receipt_id`, `reserved_tokens`, `total_requests`) via `RelationshipConsentBoundary`, authorizes once through `ResearchInferenceScheduler.authorize_operation`, and checkpoints `save_prepared_request` per batch.
- **Per-stage pre-dispatch and post-inference premise revalidation and scheduler-only dispatch:** Before each stage dispatch, checks registered configuration (`_validate_batch_registration`), scheduler prerequisites (`validate_stage_prerequisites(..., eligibility="verified_finalization")`), and `revalidate_relationship_batch` (reopening all participating supported premises), then dispatches exclusively via `scheduler.dispatch` without automatic retries, supplementary retrieval, or relationship discovery. Before newly persisting assessments after inference (`_validate_and_persist_batch`), `_verify_batch_premises_before_persist` re-validates all participating supported premises so no eligible supported assessment can be returned or persisted if a premise is invalidated during transport.
- **Diagnostics:** Invalid provider responses persist an explicit diagnostic `ResearchResultContract` (`"relationship-verification-diagnostic-v1"`, `application_validation="invalid"`, `semantic_verification="unverified"`).

### 3. Durable assessment persistence (`backend/src/scholarlens/core/relationship_workflow.py`, `backend/src/scholarlens/storage/research.py`)

- **Atomic batch persistence on schema v8:** `_persist_batch_assessments` persists one versioned `ResearchResultContract` (`"relationship-verification-assessment-v1"`, `persistence_format_version="relationship-verification-persistence-v1"`) per candidate atomically via `ResearchPersistence.save_result_bundles`, bound to exact operation, stage, attempt, response, manifest, candidate, configuration, and canonical evidence references, with `required_premise` dependencies for every participating supported premise and `evidence` dependencies for all permitted canonical sources.
- **Withholding and finalization separation:** `semantic_verification` maps eligible `supported` assessments to `"supported"`, `unsupported` to `"unsupported"`, `insufficient_evidence` to `"insufficient"`, and provider-supported-but-withheld assessments to `"unverified"` while preserving raw `verdict="supported"`, `withheld=True`, `withholding_reason`, `eligible_supported=False`, and all seven context assessments. `storage/research.py` enforces `_require_supported_relationship_verification_format` so only `eligible_supported` assessments can enter `verified_finalization` or `required_premise` dependencies. However, generic storage eligibility (`ResearchPersistence.validate_prerequisite_results(..., eligibility="verified_finalization")`) checks stored envelope/version/dependency metadata and does **not** replay provider response validation, so a fully rehashed forged `ResearchResultContract` sharing valid attempt provenance and `required_premise` dependencies can pass generic storage eligibility alone (proven in `test_tampered_assessment_dependency_manifest_and_canonical_evidence_rejected`). Generic storage eligibility MUST NOT be treated as authoritative semantic verification. Preparation failures, capacity exclusions, and execution failures remain distinct from `"insufficient_evidence"`.
- **Compact continuation descriptor:** `RelationshipContinuationDescriptor` (`"relationship-verification-continuation-v1"`) is stored in `authorization.purpose` (`"relationship_verification:v1:..."`) without duplicating full outbound payloads or image bytes.

### 4. Historical reopening and recovery (`backend/src/scholarlens/core/relationship_workflow.py`)

- **`open_saved_relationship_assessment`, `open_supported_relationship_assessment`, and `open_saved_relationship_batch`:** Reconstruct stage contracts from durable records and historical manifests without requiring current provider registration, active vector indexes, or retrieval; recompute structural validation, evidence permissions, scientific withholding, and assessment identities from persisted attempt responses; check exact dependency rows; and revalidate all required-premise dependencies via `open_supported_verification_premise_context` / `open_supported_verification_premise`. `open_supported_relationship_assessment` (and `RelationshipVerificationWorkflow.open_supported_assessment`) provides the authoritative finalization boundary analogous to `open_supported_verification_premise`: it reopens the exact saved provider response and canonical dependencies and fails closed unless the reopened assessment is an eligible `supported`, non-withheld assessment (`eligible_supported=True`, `semantic_verification="supported"`, `verdict="supported"`, `withheld=False`).
- **Mandatory consumer requirement for Phase 6C.3 and Phase 6C.4:** Future Phase 6C.3 (verified Q&A/analysis) and Phase 6C.4 (synthesis and verified finalization) consumers MUST NOT rely solely on generic `ResearchPersistence.validate_prerequisite_results` storage eligibility. Before verified finalization or downstream consumption, consumers MUST reopen every participating claim premise via `open_supported_verification_premise` / `ClaimVerificationWorkflow.open_supported_premise` and every participating relationship assessment via `open_supported_relationship_assessment` / `RelationshipVerificationWorkflow.open_supported_assessment`.
- **`RelationshipVerificationWorkflow.recover_operation`:** Recovers completed durable responses without redispatching inference, isolates stage reconstruction failures so independently completed batches remain recoverable, preserves existing completed assessments without regeneration, never replays `outcome_unknown` or attempted stages without completed responses, and requires valid unexpired authorization plus matching registered configuration when `continue_pending=True`. Preserves Phase 6C.1 compatibility policy and existing Phase 6B results.

## Remaining limitations

- **Semantic accuracy unmeasured:** Structural, provenance, and deterministic withholding checks validate consistency contracts on synthetic fixtures; real-paper semantic accuracy, context classification calibration, and latency/cost behavior remain unmeasured.
- **Production dispatch disabled:** `dispatch_enabled` remains `False` by default; no live Groq inference or credentials access was exercised.
- **Downstream phases excluded:** Verified Q&A/analysis integration (6C.3), synthesis and finalization (6C.4), and API/UI integration (Phase 7) remain out of scope.
- **Workspace 5-PDF storage limit:** `LocalRepository.register_pdf` enforces at most five distinct PDFs per workspace; the 2-to-5 paper relationship operation limit is enforced both against explicit/implicit paper sets and adversarial plans.

## Offline verification

All verification ran offline with `--locked --offline` using SQLite persistence and `httpx.MockTransport` (`production research dispatch` disabled by default):

- Post-closeout focused relationship, verification-workflow, claim-verification, persistence, and scheduler suites (covering `open_supported_relationship_assessment`, generic-eligibility vs authoritative-reopening tampered-payload verification, and mid-transport premise invalidation):
  `cd backend && UV_CACHE_DIR=/tmp/scholarlens-v2-uv-cache uv run --locked --offline pytest -q tests/test_relationship_verification.py tests/test_verification_workflow.py tests/test_claim_verification.py tests/test_research_persistence.py tests/test_research_scheduler.py` — **116 passed** in 1028.50s (0:17:08) (`18` tests in `tests/test_relationship_verification.py`).
- Post-closeout Python compilation:
  `cd backend && UV_CACHE_DIR=/tmp/scholarlens-v2-uv-cache uv run --locked --offline python -m py_compile src/scholarlens/core/relationship_verification.py src/scholarlens/core/relationship_workflow.py src/scholarlens/core/verification_workflow.py src/scholarlens/storage/research.py tests/test_relationship_verification.py` — **exit 0**.
- Feature-branch full locked offline backend baseline (executed prior to the narrow final closeout code/test additions `open_supported_relationship_assessment` and `_verify_batch_premises_before_persist`; not re-run for documentation-only edits):
  `cd backend && UV_CACHE_DIR=/tmp/scholarlens-v2-uv-cache uv run --locked --offline pytest -q` — **968 passed, 1 warning (`StarletteDeprecationWarning`), 175 subtests passed** in 970.85s (0:16:10).
- `git diff --check` and trailing-whitespace check across untracked files verified clean after final documentation edits.

## Changed files

Modified tracked files:
- `backend/src/scholarlens/core/verification_workflow.py` (`SavedSupportedPremiseContext`, `open_supported_verification_premise_context`)
- `backend/src/scholarlens/storage/research.py` (`RELATIONSHIP_VERIFICATION_PERSISTENCE_FORMAT_VERSION` finalization guard)
- `backend/tests/test_verification_workflow.py` (`with_table_cells` option on `_run_simple_analysis`)
- `docs/phase6-architecture.md` (updated Phase 6C.2 status, C4 summary, and verification baseline)

Added untracked files:
- `backend/src/scholarlens/core/relationship_verification.py`
- `backend/src/scholarlens/core/relationship_workflow.py`
- `backend/tests/test_relationship_verification.py`
- `docs/phase6c2a-implementation-report.md`
- `docs/phase6c2b-implementation-report.md`

Pre-existing untracked directory `graphify-out/`, `.env`, and Git metadata were left untouched. All changes remain uncommitted.
