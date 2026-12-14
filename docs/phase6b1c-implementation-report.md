# Phase 6B.1c implementation report

**Status:** Structured analysis closeout corrections are implemented on SQLite schema v8. Offline integration tests use synthetic provider responses; no live inference or production dispatch was performed. Semantic accuracy has not been evaluated.

## Implemented workflow and corrections

- Structured analysis prepares three independent extraction groups per paper for one to five papers, using existing field-specific retrieval and authoritative evidence manifests. Requests remain paper-scoped and responses are validated against exact manifests and durable attempts.
- One trusted batch confirmation binds the immutable plan, exact new paper authorizations, evidence disclosure and aggregate reservation. Each scheduler consent receipt must match its corresponding paper receipt. New paper operations are written in one SQLite transaction after every receipt has been obtained and checked; a process interruption before or during that commit cannot expose a partially written active batch. Per-paper authorization and exact paper-scope equality remain unchanged. No batch progress table or schema migration was required.
- Historical operation lookup now remains available after cancellation, revocation or expiry. A completed response can be validated and persisted locally without renewed disclosure authorization. Historical recovery does not authorize dispatch: an attempted stage without a completed response remains blocked, including unknown outcomes. `AnalysisGroupResult.current_configuration_eligible` reports current configuration eligibility independently from `execution_source`; changed configuration permits historical recovery but not cache reuse.
- Durable result records retain exact attempt, manifest and canonical evidence provenance. Cache references remain configuration-aware and point to persisted validated results. Generated findings remain semantically `unverified`.
- Restored the legacy offline fake fixtures imported by older analysis workflow suites, preserving their regression coverage.

## Public interfaces and eligibility rules for Phase 6B.2

- Use `StructuredAnalysisWorkflow.plan(...)` and `execute(...)`, `AnalysisBatchPlan`, and `AnalysisWorkflowResult` from `scholarlens.core.analysis_workflow`.
- Consume only group results with application validation and canonical provenance. `cached` and `recovered` are execution sources; `current_configuration_eligible` is a separate signal. A recovered historical result with a changed profile or accounting identity is output eligible only as historical output and is not reusable under current configuration.
- Treat `insufficient_evidence`, `capacity_limited`, `preparation_failed`, `invalid_response`, `execution_failed`, `rate_limited`, `cancelled`, `outcome_unknown`, and `not_attempted` as distinct states. Never treat unavailable or capacity-excluded evidence as scientific insufficiency.
- Keep semantic status unverified until a later verification milestone establishes its own evidence and context checks. Comparison should not infer superiority from numerical differences alone.

## Verification

- Focused workflow, scheduler and persistence regression: **91 passed**.
- Focused terminal recovery, changed-configuration recovery, and interrupted-authorization regressions: **5 passed**; broader focused workflow, scheduler and persistence regression: **91 passed**.
- Full locked offline backend regression (`uv run --offline pytest -q --tb=short`, from `backend/`): **893 passed, 175 subtests passed**, with one existing Starlette/httpx deprecation warning.
- `git diff --check`: passed. Separately inspected the new workflow source and test file; no trailing whitespace and both end with a newline.

## Changed files

- `backend/src/scholarlens/core/research_scheduler.py`
- `backend/src/scholarlens/storage/research.py`
- `backend/src/scholarlens/core/analysis_workflow.py`
- `backend/tests/test_analysis_workflow.py`
- `docs/phase6-architecture.md`
- `docs/phase6b1c-implementation-report.md`

## Limitations and deferred work

- The batch consent boundary remains an injected trusted interface; this milestone verifies its exact plan and paper receipt bindings with synthetic tests, not a production consent UI.
- Batch-level progress is represented by independently durable paper operations and group checkpoints. There is no batch progress record, by design; schema v8 was sufficient for atomic initial activation and recovery.
- Conservative capacity-limited behavior may defer otherwise supportable groups. Semantic verification, comparison implementation, Q&A, frontend integration and empirical field-quality/cost evaluation remain deferred.
