# Phase 6B.3 implementation report

## Implemented

Added provider-independent grounded Q&A in `scholarlens.core.grounded_qa`. The workflow accepts one to five explicitly selected papers and uses the existing `general_qa`, `single_paper`, or explicit `cross_paper` retrieval modes. It prepares an authoritative multimodal manifest and a single typed request with a strict response schema. Original visual evidence, accepted caption links, representation exclusions, and capacity exclusions flow through the existing evidence and inference interfaces.

Each answer finding carries a paper reference, one or more evidence aliases, scientific conditions, and relevant limitations. Local validation resolves those aliases to canonical evidence and rejects unknown aliases, foreign-paper citations, incomplete scope attribution, and inconsistent answer completeness. Cross-paper findings remain separate by paper; relationship status and semantic status stay `unverified`. Empty retrieval, preparation failure, capacity limitation, abstention, partial coverage, invalid output, failed execution, cancellation, rate limitation, and unknown outcome have distinct statuses.

Execution requires a trusted consent boundary that confirms the exact plan and reservation and also supplies the scheduler’s bound receipt. The workflow dispatches through the existing durable scheduler with one allowed request attempt. Completed responses are validated and persisted with their manifest, request, attempt, result, configuration identities, and evidence dependencies. Saved answers can be reopened explicitly. Continuation recovers durable completed responses without another dispatch and blocks attempted or unknown-outcome requests from replay. Previous answers are not part of the evidence retrieval path.

Also corrected three bounded carryovers: comparison plans/results are revalidated and unexpected result groups rejected; each persisted extraction group is revalidated once per matrix; and analysis fallback keeps recovered historical groups when an earlier stage fails.

## Public interfaces

- `GroundedQAWorkflow.prepare(search, retrieval_request, ...)` produces an immutable `GroundedQuestionPlan` and explicit preparation status.
- `GroundedQAWorkflow.execute(plan, continuation_operation_id=None)` requests exact authorization for new execution or continues a named operation; it never automatically replays an attempted stage.
- `GroundedQAWorkflow.open_saved_answer(workspace_id, result_id)` revalidates and returns persisted answer history.
- `GroundedAnswerResponse`, `GroundedAnswer`, and `GroundedQAResult` define provider response, validated output, and workflow outcome contracts.
- `validate_grounded_answer(...)` is the local structural and provenance validation boundary.

## Changed files

- `backend/src/scholarlens/core/grounded_qa.py` — Q&A contracts, preparation, validation, consent, scheduler execution, persistence, and recovery.
- `backend/src/scholarlens/core/structured_comparison.py` — one-time group revalidation and complete plan/result membership checks.
- `backend/src/scholarlens/core/analysis_workflow.py` — retain recovered historical groups in failure fallback.
- `backend/tests/test_grounded_qa.py` — offline scoped, multimodal, authorization, validation, persistence, and recovery coverage.
- `backend/tests/test_structured_comparison.py` — revalidation count, plan identity, and unexpected membership regressions.
- `backend/tests/test_analysis_workflow.py` — historical recovery fallback regression.
- `docs/phase6-architecture.md` — current Phase 6B status and report link.
- `docs/phase6b3-implementation-report.md` — this report.

## Verification

Ran from `backend/`:

```text
uv run --offline pytest -q --tb=short \
  tests/test_grounded_qa.py tests/test_structured_comparison.py \
  tests/test_analysis_workflow.py tests/test_research_retrieval.py \
  tests/test_typed_research_inference.py tests/test_research_scheduler.py \
  tests/test_research_persistence.py
150 passed in 44.68s
```

`git diff --check` passed. Explicit trailing-whitespace checks passed for all eight changed source, test, and documentation files.

## Limitations

- Verification used synthetic offline HTTP handlers only; no live inference or production dispatch occurred.
- Structurally valid answers remain semantically unverified. No claims about scientific correctness, completeness, superiority, contradiction, consensus, or comparability are made.
- Saved Q&A history is explicitly reopenable; there is no automatic Q&A cache or conversational memory.
- A question whose prepared manifest has no dispatchable aliases is returned as capacity limited. No schema migration was needed; schema v8 stores the operation, response checkpoint, and result provenance.
- Cancellation or process loss after a request attempt remains governed by scheduler recovery. An unknown outcome is exposed and never automatically resent.
