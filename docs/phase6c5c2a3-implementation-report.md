# Phase 6C.5c.2 Task 2A.3 implementation report

## Status

Task 2A.3 implements case-scoped execution checks and the persisted TXT-01 smoke gate. Task 2A.4 remains the next phase; no full backend regression or broad integrated acceptance was started. Live Groq inference remains disabled.

## Implemented behavior

- Runner handles bind experiment, case, configuration, paper scope and exact C parent identity. Dispatch and reconciliation reject a handle used with a different experiment or configuration.
- Configuration A authorization now carries the TXT-01 case/configuration, benchmark version and fingerprint, and experiment configuration fingerprint. The scheduler checks these against a frozen-benchmark-derived case registry, the routed workspace and paper scope, and the authoritative experiment budget binding before consent.
- B/C/D use their existing durable workflow identities to bind the runner's experiment/case/configuration execution identity; the scheduler continues enforcing exact workspace/paper/evidence/representation scope, stage permissions, provider/model profiles, authorization expiry, permits, budget accounting and durable recovery. B remains text-only, C remains grounded multimodal, and D continues from the persisted C identity without regenerating C.
- TXT-01 is accepted in the ordered A, B, C, D sequence. An ordered prefix can be resumed after interruption; failure or unknown outcome stops the sequence, with no automatic retry. The gate is written only after all four configurations reach completed technical states and pass accounting and runtime persistence checks.
- The atomic `txt01-smoke-gate.json` record binds experiment, benchmark version/fingerprints, experiment configuration/model identities, and each result/operation identity. On reopening, the runner revalidates the gate against all four checkpoints and the runtime reopens the authoritative no-evidence sidecar result and grounded/verified application-store results, authorizations and attempts. Other case execution requires this check to pass. The gate grants eligibility; each subsequent request still uses normal authorization.
- Smoke validation does not score scientific answer correctness. Existing response validation and evidence/citation checks remain in force. TXT-01 does not force images into evidence and does not claim visual reasoning or image transmission validation.

## F1 correction — runtime and scheduler enforcement

F1 was caused by checking gate eligibility only in `ExperimentRunner.run`; callers could invoke a concrete runtime boundary or shared scheduler directly. `ExperimentRunner` now binds the existing `ExperimentStore` gate to `MultiWorkspaceRuntimeBoundary`. The boundary derives case routing from the frozen benchmark, validates the persisted gate through the existing result reopener, and before a pass permits only TXT-01 A–D in order with every predecessor durably completed. D must carry C's exact persisted result identity.

`ScholarLensRuntimeBoundary` checks eligibility before entering any A, B, C or D workflow. The shared scheduler receives the same check and uses a context-local scope established only around that runtime execution. Scheduler authorization checks run before consent; dispatch checks run before reservation; and transport permits recheck immediately before send. Direct scheduler calls without the bound runtime scope fail closed, including attempts using previously issued authorizations. After a valid persisted pass, ordinary case-scoped authorization remains required. Gate reopening only reads persisted checkpoints and operation/result stores; it does not call scheduler admission, so it cannot recurse. Schedulers without the evaluation pilot budget retain their existing non-evaluation behavior.

The independent review's four non-blocking observations remain deferred and were not changed.

## Existing components and persistence

Reused `ExperimentRunner` / `ExperimentStore`, `MultiWorkspaceRuntimeBoundary`, `ScholarLensRuntimeBoundary`, `ResearchInferenceScheduler`, `PilotBudgetEnforcer`, `EvaluationInferenceStore`, `ResearchPersistence`, and existing QA/verification result reopeners. The gate is atomically stored in the existing experiment run directory. No application schema migration, dependency change, provider change or budget-ledger addition was made; application schema remains v10.

## Verification

Verification used temporary SQLite databases, synthetic fixtures and mock transports only. No live provider request or local model execution was performed.

| Command | Result |
| --- | --- |
| `uv run --project backend --no-sync pytest -q backend/tests/test_phase6c5_runner.py` | 16 passed in 0.25s |
| `uv run --project backend --no-sync pytest -q backend/tests/test_phase6c5_runtime.py` | 19 passed in 290.37s |
| `uv run --project backend --no-sync pytest -q backend/tests/test_phase6c5_budget.py` | 16 passed in 128.99s |
| `uv run --project backend --no-sync pytest -q backend/tests/test_phase6c5_budget.py::test_cumulative_budget_spans_a_b_c_d_workspaces_and_supplementary_verification` | 1 passed in 121.63s after final A charge validation |
| `uv run --project backend --no-sync pytest -q backend/tests/test_research_scheduler.py backend/tests/test_evaluation_no_evidence.py` | 57 passed in 9.73s |
| `uv run --project backend --no-sync pytest -q backend/tests/test_phase6c5_composition.py` | 8 passed in 560.50s |
| `uv run --project backend --no-sync python -m compileall -q backend/src/scholarlens backend/tests` | Passed in 0.053s |
| `git diff --check` | Passed in 0.008s |
| `uv run --project backend --no-sync python evaluation/scripts/run_phase6c5.py validate` | Valid in 0.255s; approved frozen fingerprints and inventory unchanged |
| `uv run --project backend --no-sync pytest -q backend/tests/test_phase6c5_f1.py backend/tests/test_phase6c5_runner.py` | 22 passed in 0.69s |
| `uv run --project backend --no-sync pytest -q backend/tests/test_research_scheduler.py backend/tests/test_evaluation_no_evidence.py` | 57 passed in 9.46s |
| `uv run --project backend --no-sync pytest -q backend/tests/test_phase6c5_budget.py::test_cumulative_budget_spans_a_b_c_d_workspaces_and_supplementary_verification` | 1 passed in 120.84s; exercises composed A–D smoke, persisted gate path, broader authorized continuation and cumulative accounting |
| `uv run --project backend --no-sync python -m compileall -q backend/src/scholarlens backend/tests` | Passed in 0.1s after F1 changes |
| `git diff --check` | Passed after F1 changes (<0.01s) |
| `uv run --project backend --no-sync python evaluation/scripts/run_phase6c5.py validate` | Valid in 0.10s; all three frozen fingerprints and the 40-case inventory match |

Focused runner tests cover ordered smoke execution, exact C→D parent binding, persisted gate reopening, broader pilot blocking, incompatible gate rejection, and stop/no-retry behavior for unknown outcomes. Runtime tests cover cross-configuration handle rejection. The composed synthetic TXT-01 A–D path exercises the case registry, durable result reopening, response validation and accounting.

The F1 regression tests cover direct runtime attempts for A, B, C and D before smoke acceptance, direct scheduler authorization without runtime scope, ordered predecessor enforcement, and exact C-to-D parent binding. Ineligible requests were rejected before transport or provider-attempt accounting. The runner suite verifies ordered smoke persistence and broader-pilot gate behavior. The composed cumulative-budget test verifies the authorized A–D path and a separately authorized post-gate continuation.

The pre-existing budget tests that probe isolated non-smoke configurations use other approved pilot cases where needed; test-only gate isolation preserves their Task 2A.2 focus. The dedicated runner gate tests exercise the actual gate logic.

## Limitations and Task 2A.4 readiness

- The gate is local to the experiment run directory and assumes the existing local experiment-store durability and access boundary.
- Live provider behavior and scientific answer quality are not established by synthetic transport. TXT-01 does not validate image transmission or visual reasoning.
- Full backend regression and broader integrated acceptance remain Task 2A.4 requirements.

The F1 correction is limited to the runtime and scheduler gate boundary. Full backend regression and broader integrated acceptance remain Task 2A.4 requirements. No Task 2A.4 work was started.
