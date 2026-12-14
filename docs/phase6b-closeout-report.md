# Phase 6B final integration and closeout

## Implemented workflows

Phase 6B is implemented on SQLite schema v8. It adds:

- Structured multimodal analysis with three extraction groups, finding-level citations, local provenance validation, durable group persistence, cache eligibility and partial recovery.
- Deterministic comparison matrices for two to five papers. Matrix construction revalidates persisted analysis references and dispatches no inference.
- Grounded multimodal Q&A for one to five explicitly scoped papers, using task-aware retrieval, authoritative evidence manifests, one typed scheduler request, exact consent, durable history and response recovery.

The main provider-independent interfaces are `AnalysisWorkflow`, structured analysis contracts and group validators in `core/analysis_workflow.py`; comparison plan/matrix construction in `core/structured_comparison.py`; and `GroundedQAWorkflow`, `GroundedQuestionPlan`, `GroundedQAResult`, `prepare`, `execute`, `recover_operation` and `open_saved_answer` in `core/grounded_qa.py`. Durable research records and manifest recovery are exposed through `storage/research.py`. These interfaces keep provenance application-owned and semantic verification status explicitly unverified.

## Final correctness corrections

- Q&A distinguishes general multi-paper questions from explicit cross-paper questions. General questions can be complete with relevant findings from a subset of selected papers. Explicit cross-paper completion requires findings grounded in every selected paper. Coverage is derived from evidence actually included in the dispatched request and validated finding citations, not retrieval candidate counts; this is structural coverage and does not establish semantic completeness.
- Before consent or pending dispatch, the workflow checks question, workspace, paper scope, retrieval task, authoritative manifests and index bindings (including zero-hit papers), reconstructs prompt and response schema, validates workflow/prompt/schema identities, and checks exact payload, inference settings, accounting and reservation against registered configuration.
- Preparation distinguishes empty retrieval, unavailable representations, actual representation capacity exclusions, aggregate budget limits and model abstention. Preparation failures do not fabricate capacity exclusions.
- Continuation state is reconstructed from the persisted authorization purpose descriptor, prepared request and manifest, and durable scheduler operation/attempt records. A fresh workflow can recover completed responses without the original in-memory plan. Historical local recovery is independent of whether authorization remains active; pending dispatch still requires active exact authorization. Attempted and unknown-outcome operations are never replayed automatically.
- Q&A prepared input and authoritative manifest are persisted before dispatch, supporting process-loss continuation with the existing schema. If result persistence fails after a response is checkpointed, operation and attempt identifiers remain available for local recovery. No schema migration was needed.
- The architecture document now has a single 6B.3 roadmap and acceptance entry, and describes verified Q&A and synthesis as Phase 6C work.

## Verification

- Focused structured analysis, comparison and Q&A suites: **51 passed**.
- Full offline backend regression, run from `backend/` with `uv run --offline pytest -q --tb=short`: **916 passed, 175 subtests passed** in 57.74 seconds; one upstream Starlette `httpx` deprecation warning.
- `git diff --check`: run for closeout; no whitespace errors.
- New/modified Phase 6B source and test files were separately checked for trailing whitespace.

These results establish software contract and synthetic integration behavior under the tested local fixtures. They do not measure semantic grounding accuracy, abstention quality, scientific correctness, provider behavior, production dispatch, or real-world multimodal cost and latency. No live inference or external dispatch occurred.

## Persistence, authorization and eligibility boundaries

Evidence manifests, exact prepared requests, scheduler operations, authorization records, attempts, response checkpoints and validated results are persisted locally. Authorization is bound to exact paper/request scope and reservation; current eligibility is revalidated against authoritative source, index, retrieval, prompt, schema, workflow and inference configuration identities. Cached/recovered result payloads are revalidated before use. Historical completed output can be opened locally while remaining separately labeled for current-configuration eligibility. Invalid responses and persistence failures remain explicit outcomes, not scientific insufficiency. Unknown remote outcomes are retained and not automatically retried.

Structured comparison consumes only revalidated eligible persisted analysis and never triggers analysis or inference. Q&A does not require prior structured analysis, and saved generated answers are history, never authoritative scientific evidence. Workspace ownership and source bindings remain enforced by the existing persistence and retrieval interfaces.

## Changed files

- `backend/src/scholarlens/core/grounded_qa.py`
- `backend/src/scholarlens/storage/research.py`
- `backend/tests/test_grounded_qa.py`
- `docs/phase6-architecture.md`
- `docs/phase6b-closeout-report.md`

Earlier Phase 6B implementation files and their focused tests are documented in the linked 6B.1, 6B.2 and 6B.3 reports; the full regression above includes those suites.

## Limitations and handoff

- Q&A completeness is only a structural statement about cited evidence and paper coverage. Relevance and semantic completeness require human-annotated evaluation and remain unmeasured.
- Production dispatch remains disabled. No provider credentials, model configuration or live inference were used or changed.
- Schema v8 supports the current continuation descriptor and checkpoint boundaries. A future requirement for durable multi-stage workflow orchestration, concurrent workers, richer cancellation/progress state, or recovery after loss of the persisted descriptor may warrant a reviewed migration; that belongs with the Phase 7 job manager.

Phase 6C should consume canonical citations, explicit conditions/limitations, per-finding ownership, and `unverified` semantic state. It must keep deterministic structural/provenance validation separate from semantic verdicts and must not infer relationships from numeric differences alone. Phase 7 should bind API and frontend operations to the existing workspace ownership, exact authorization, scheduler, persistence, eligibility and no-replay recovery boundaries. Neither phase should treat a structurally valid response as scientifically verified.
