# Phase 6C.5c.2 Task 2A.4 Integrated Offline Acceptance

## Verdict

**ACCEPT WITH DEFERRED OBSERVATIONS.** Integrated offline acceptance and the full backend regression passed after a narrow test-only fixture correction. This does not authorize or establish live provider compatibility, image transmission, visual reasoning, retrieval quality, or scientific answer quality. Task 3 remains separate and is not started.

## Baseline and scope

- Branch: `feat/v2-phase6c-research-synthesis`
- HEAD: `f8e3a73875dd9984fb84948add7a1d4c23c96ab5`
- Application schema: 10
- Starting tracked tree: clean
- Intentionally untracked `evaluation/phase6c5/`: preserved and unchanged

Only `backend/tests/test_phase6c5_budget.py` was corrected. No production source, dependency, schema, credential, database, or frozen benchmark was changed. Tests used synthetic fixtures, temporary databases, and mock HTTP transports. The full suite could not dispatch live provider requests or run local embedding models; Qwen worker tests use controlled test scripts.

## Fixture correction

Task 2A.3 requires scheduler admission to check the persisted smoke gate. Three Task 2A.2 tests call the composed scheduler directly before `ExperimentRunner` binds its `ExperimentStore` gate to the runtime boundary. Their existing autouse fixture already isolates the tests by making the store's smoke-gate lookup return accepted. The missing setup was binding the test store before direct scheduler admission.

The correction uses the existing `MultiWorkspaceRuntimeBoundary.bind_smoke_gate()` path in the recovery test and constructs the `ExperimentRunner` before the direct ownership check in the F02 test and before the direct scheduler authorization in the F01 test. No scheduler callback was stubbed, and the existing recovery, ownership, accounting, completion-checkpoint failure, and shared-readiness assertions remain intact.

## Verification

| Command | Result |
| --- | --- |
| `uv run --project backend --no-sync pytest -q backend/tests/test_phase6c5_budget.py::test_recovery_completed_unknown_interrupted_and_restart_without_double_charge backend/tests/test_phase6c5_budget.py::test_f02_authoritative_experiment_ownership_rejects_foreign_and_unowned_attempts backend/tests/test_phase6c5_budget.py::test_f01_application_completion_checkpoint_failure_invalidates_shared_readiness` | 3 passed in 5.50s |
| `uv run --project backend --no-sync pytest -q backend/tests/test_phase6c5_f1.py` | 6 passed in 0.71s |
| `git diff --check` | Passed |
| `uv run --project backend --no-sync pytest -q backend/tests` | 1,348 passed, 0 failed, 0 skipped; 175 subtests passed in 6,629.89s (1:50:29) |
| `uv run --project backend --no-sync python evaluation/scripts/run_phase6c5.py validate` | Valid; approved fingerprints and inventory unchanged |
| `uv run --project backend --no-sync python evaluation/scripts/run_phase6c5.py plan --case TXT-01,UNA-03,TBL-03,FIG-04,ANA-01,XQA-01,SYN-03 --configurations A,B,C,D` | 7 selected cases, 28 outcomes, 21 initial case-level generation paths; live dispatch disabled |

The full regression collected and executed `test_verified_synthesis.py`, including the previously deferred synthesis coverage. The three test-only fixture corrections did not alter the production gate behavior: the F1 regression suite still confirms direct runtime and scheduler attempts are rejected before transport and accounting when smoke eligibility is absent.

## Acceptance requirement mapping

| Acceptance area | Passing integration evidence |
| --- | --- |
| Multi-workspace composition, case routing, shared scheduler, experiment/configuration binding | `test_phase6c5_composition.py` and the complete backend suite; selected pilot plan routes all 7 approved cases to their frozen paper scopes |
| A no-evidence, B text-grounded, C multimodal-grounded, D continuation from exact persisted C; supplementary verification semantics | `test_cumulative_budget_spans_a_b_c_d_workspaces_and_supplementary_verification`; `test_runtime_b_executes_with_text_only_index_and_image_free_payload`; `test_runtime_c_uses_grounded_qa_workflow_and_persists_parent`; `test_runtime_d_continues_from_exact_saved_c_qa_parent`; `test_runtime_d_executes_bounded_supplementary_retrieval_and_preserves_c_parent` |
| Case-scoped authorization, ordered TXT-01 A→B→C→D smoke, persisted gate reopening, pre-gate block, separate post-gate authorization, scheduler/runtime/transport checks | `test_txt01_smoke_runs_in_order_and_persists_gate_for_reopen`; `test_failed_or_unknown_smoke_stops_without_retry_or_gate`; all six `test_phase6c5_f1.py` tests, including direct runtime and direct scheduler rejection and exact D-parent checks; `test_missing_authorization_is_blocked_without_transport` |
| Shared cumulative request/token budgets across workspaces, durable attempt ownership/reservations, no retry, conservative failed/unknown accounting, paired-store recovery, completed result reuse | `test_cumulative_budget_spans_a_b_c_d_workspaces_and_supplementary_verification`; the corrected three Task 2A.2 tests; `test_f05_paired_store_continuity_missing_replaced_interrupted_and_stale_backups`; `test_unknown_outcome_is_not_redispatched_after_resume` |
| Evidence and citation integrity, insufficient/unsupported outcomes, scientific verdict separated from technical execution, persisted result/accounting consistency | `test_phase6c5_runtime.py`; `test_verified_synthesis.py`, including `test_unsupported_and_insufficient_verdicts_remain_scientific_results`, `test_unknown_claim_outcome_is_charged_and_never_replayed`, and finalization/reopening coverage; full backend regression passed |

## Frozen benchmark integrity

Validation reports `valid: true`, version `phase6c5-v1`, with these approved SHA-256 fingerprints:

| Artifact | SHA-256 |
| --- | --- |
| `benchmark_cases.json` | `c9677d5567ff5f10ecc663315a17f388e0bc0f07fe98ca61358ed0ac78103a43` |
| `corpus_manifest.json` | `bda4874cba39cc7dab96fa29795d62945d19e87f25a69ef78f4946419ce7cfeb` |
| `validation_report.md` | `c1626be228454c7edc1e933832de681ba7999f67028535aa98867724e96c3d2b` |

Inventory remains 40 cases, 8 papers, 4 groups, 187 physical pages, 138 atomic findings, 140 evidence anchors, 44 structured-analysis annotations, 10 relationship annotations, and 6 absence audits. The plan reports case-level paths; it does not estimate provider requests.

## Offline pilot readiness and limitations

The read-only preparation status command confirmed completed snapshots and 14 ready 2,048-dimensional indexes for P01–P04 and P06–P08 in the four group workspaces. P05 remains excluded. All seven selected pilot cases route to papers with those prepared indexes. This is local data/index readiness only.

The configured experiment identity is `qwen/qwen3.8-27b` for generation and verification, temperature 0.2, 4,096 maximum completion tokens, top-k 5, sequential operation, no automatic retries, and no fallback. The local quota-window assumptions are 9 requests/minute, 7,200 reserved tokens/minute, 90 requests/day, and 180,000 reserved tokens/day, with a 120-second per-dispatch wait cap. An explicit cumulative request and reserved-token budget is required at composition; no cumulative values are defaulted. These are configured ceilings, not independently verified provider limits or calibrated multimodal billing.

The technical TXT-01 contract remains A (no evidence), B (text-grounded), C (multimodal-grounded), D (verified from the exact persisted C result). It can resume an ordered prefix, stops on failure or unknown outcome without automatic retry, and persists a gate only after technical validation. The gate grants eligibility; each later case still requires normal authorization. No scientific answer score is required for technical smoke acceptance.

Known limitations remain:

- Symmetric rollback of both local SQLite stores to the same earlier consistent snapshot cannot be detected within the paired-store design.
- Synthetic/offline checks do not establish current Groq compatibility, image transmission, visual reasoning, retrieval quality, or scientific answer accuracy.
- Corpus redistribution rights and external-processing authorization remain unresolved; research content must not be sent to a provider until those boundaries are explicitly resolved.
- Configured quota assumptions are not verified provider quotas; image limits, structured-output behavior, token estimation, and actual multimodal billing remain unconfirmed.

## Controlled live execution path assessment

The existing `ExperimentRunner`, `ExperimentStore`, `MultiWorkspaceRuntimeBoundary`, `ScholarLensRuntimeBoundary`, `ResearchInferenceScheduler`, typed Groq transport, and A–D workflow APIs can be reused. They already support durable checkpoints, exact C-to-D parent binding, recovery, scheduler authorization, the persisted smoke gate, and cumulative accounting.

The missing connections are:

1. `EvaluationProviderConfiguration.__post_init__` rejects `allow_live_dispatch=True` unconditionally.
2. `build_evaluation_scheduler` and `compose_multi_workspace_runtime` reject dispatch unless the configuration is synthetic and the HTTP client uses a fake transport. Non-synthetic registration can accept an explicitly supplied API key, but composition cannot currently dispatch it.
3. The runner CLI rejects non-synthetic `run` and constructs only `SyntheticWorkflowBoundary` for CLI runs.
4. The repository defines a `ConsentProvider` protocol but has no concrete operator-backed consent adapter for this pilot execution path.
5. There is no production entry point that reopens the prepared v9 corpus database, reconstructs both policy-specific search boundaries and paper bindings, composes the runtime, and calls the existing runner with an explicitly bounded pilot budget.
6. The read-only preparation status currently reports schema 9. `LocalRepository.initialize()` invokes the additive v9-to-v10 migration required by Task 2A.2 paired-store accounting. The future entry point must call it intentionally before composition; the migration was not run under this verification task's no-user-database-modification restriction and must be included in separately authorized pilot preparation.

Minimum future wiring should be scoped to `backend/src/scholarlens/phase6c5_composition.py` (a narrowly explicit non-synthetic opt-in and real-transport composition, retaining all model/configuration validation and zero-retry/no-fallback constraints), a dedicated pilot entry point under `evaluation/scripts/` that reuses the prepared repository and indexes and invokes the existing runner, and a concrete consent adapter connected to the application's owner authorization boundary. The CLI may accept only a selected case/configuration scope, experiment/run paths, an explicit budget, and an explicit live opt-in; credentials should be injected without editing `.env` or recording them in run artifacts. The existing `phase6c5_runner.py` synthetic CLI should remain unable to dispatch live requests.

This is more than adding a CLI flag: production composition currently refuses all live dispatch, a real consent/authorization adapter is absent, and the prepared schema-v9 database must be explicitly initialized and migrated to v10 before paired-store pilot accounting can be initialized. The underlying provider transport, workflow execution, persisted smoke eligibility, and cumulative budget machinery already exist; no new workflow or accounting model appears necessary. Before a live entry point is enabled, it must retain the runner-bound persisted gate, per-case scheduler authorization, final transport permit checks, paired-store reconciliation, and explicit request/token budget. Owner authorization, permission for the additive database migration, and corpus external-processing rights are prerequisites. No live command was executed or proposed as runnable in the current configuration.

