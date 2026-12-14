# Phase 6B.2 implementation report

**Status:** Deterministic structured-analysis comparison is implemented. Matrix construction is local and provider-independent; no inference, retrieval, embedding, or implicit analysis execution occurs.

## Implementation

- Added `scholarlens.core.structured_comparison.build_structured_comparison_matrix(workflow, plan, results)`, with strict `StructuredComparisonMatrix` and `StructuredComparisonCell` records. It preserves selected paper order and the established eleven-field order.
- Each field cell preserves every validated finding, its canonical evidence citations, scientific conditions, limitations, exact numerical text, and unverified semantic status. The matrix records extracted, partial findings, insufficient evidence, missing analysis, capacity limitation, preparation failure, execution failure, and ineligible historical output distinctly. It makes no scientific relationship or superiority judgment.
- The builder consumes persisted result IDs only. `StructuredAnalysisWorkflow.revalidate_result_for_comparison(...)` rechecks the plan identity inputs against trusted registered inference settings, authoritative manifest and source, ready index bindings, prompt/schema/workflow identities, exact prepared request and payload, successful attempt/response, persisted result dependencies, and canonical finding citations. Current configuration eligibility is derived from persisted stage configuration and the eligible cache reference; caller-supplied flags and embedded finding payloads are ignored. Valid historical output under a different configuration is labeled ineligible and is not substituted into the matrix.
- Fixed the 6B.1 carryover so revalidated cached results set `current_configuration_eligible=True` on normal completion, after earlier failure, and on no-dispatch return paths. Completed historical responses are validated and checkpointed locally before consent is requested for new inference; a denial therefore preserves completed work. Attempted unknown outcomes remain blocked from replay.
- Added five-paper execution coverage and recovery coverage for an earlier completed group when a later stage leaves the operation in an unknown-outcome state.
- Updated the architecture status to mark 6B.1 and 6B.2 implemented on schema v8.

## Public interfaces for Phase 6B.3+

- Build comparisons with `build_structured_comparison_matrix(workflow, plan, results)` from `scholarlens.core.structured_comparison`.
- Consume `matrix.paper_ids`, `matrix.fields`, and ordered `matrix.cells`; use `get_cell(paper_id, field_name)` for direct lookup.
- Cell statuses are descriptive workflow states, not scientific verdicts. Only validated current-eligible result references contribute findings. `ineligible_historical` cells carry no findings. Every included finding retains `semantic_status="unverified"`.
- Downstream verification must consume canonical citations and preserve the distinction between structural/provenance validity and semantic verification. Do not infer consensus, contradiction, comparability, or superiority from value differences.

## Changed files

- `backend/src/scholarlens/core/analysis_workflow.py`
- `backend/src/scholarlens/core/structured_comparison.py` (new)
- `backend/tests/test_analysis_workflow.py`
- `backend/tests/test_structured_comparison.py` (new)
- `docs/phase6-architecture.md`
- `docs/phase6b2-implementation-report.md` (this report)

## Verification

- Focused offline suites across 6B.1 workflow, the new structured matrix, legacy deterministic comparison, Groq and Jina compatibility: **58 passed, 2 subtests passed**.
- Structured comparison acceptance suite after the final capacity/preparation-state assertions: **4 passed**.
- `git diff --check`: passed. New comparison source, tests, and report have no trailing whitespace and end with a newline.

## Limitations

- Comparison is deterministic only over supplied analysis plan/result references; it does not discover analyses or run missing stages.
- No semantic verification or empirical field-quality evaluation is performed. Legacy comparison APIs remain unchanged for compatibility.
