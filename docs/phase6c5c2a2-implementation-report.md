# Phase 6C.5c.2 Task 2A.2 implementation report

## 1. Baseline

Read-only Git verification before and after Task 2A.2 changes observed:

- Branch: `feat/v2-phase6c-research-synthesis`
- HEAD: `f49c224cca02f18a8e6a89f3ce42ac2a5c1fca45`
- Working tree: preserves Task 2A.1 working-tree changes (`backend/src/scholarlens/phase6c5_runtime.py`, `backend/src/scholarlens/phase6c5_composition.py`, `backend/tests/test_phase6c5_composition.py`, `docs/phase6c5c2a1-implementation-report.md`) plus intentionally untracked `evaluation/phase6c5/`. No Git write operations were performed.
- Application SQLite schema version: `9` (unchanged in `backend/src/scholarlens/storage/database.py` and verified via `PRAGMA user_version == 9`).

Task 2A.2 implementation and focused offline acceptance verification are complete. Task 2A as a whole and Phase 6C.5c.2 remain incomplete pending Task 2A.3 (case-scoped authorization and persisted TXT-01 smoke gate) and Task 2A.4 (integrated offline acceptance and full backend regression). Live Groq dispatch remains disabled.

## 2. Existing accounting infrastructure reused

- `EvaluationInferenceStore` (`evaluation_operations`, `evaluation_attempts`, `evaluation_provider_cooldowns`) for Configuration A dispatch checkpoints, outcome recording, `recover_unknown()`, and external quota-event mirroring (`record_external_provider_event`).
- `ResearchPersistence` (`research_attempts`, `research_attempt_outcomes`, `research_operation_state`, `research_stage_state`, `research_provider_quota_events`, `research_provider_cooldowns`, `research_executor_lease`) for Configurations B/C/D durable checkpoints, atomic abort (`abort_unattempted_dispatch`), and process-interrupt recovery (`claim_executor`).
- `ResearchInferenceScheduler` sequential dispatch lock, single-use `DispatchApproval` permits, `_restore_provider_limits`, `recover_operations`, `release_executor`, and per-workflow attempt/token ceilings.
- `ExperimentConfiguration.fingerprint` and `FrozenBenchmark.fingerprints` from `phase6c5_runner` to bind cumulative pilot budgets to immutable run and corpus identities.

## 3. Files changed and reasons

| File | Change summary |
| --- | --- |
| `backend/src/scholarlens/core/evaluation_inference.py` | Added `PilotBudgetConflictError`, `QuotaError`, `PilotBudgetExhaustedError(QuotaError)`, `PilotBudgetConfig`, `compute_pilot_budget_identity`, `PilotBudgetBinding`, and `PilotBudgetSnapshot`. |
| `backend/src/scholarlens/storage/evaluation_inference.py` | Added `evaluation_pilot_budgets` and `evaluation_pilot_budget_charges` sidecar SQLite tables and transactional methods (`ensure_pilot_budget`, `pilot_budget_snapshot`, `check_pilot_budget_available`, `reserve_pilot_budget_charge`, `record_pilot_budget_outcome`, `release_unattempted_pilot_charge`, `reconcile_pilot_budget_attempts`); integrated atomic budget admission/outcome/unknown updates into `begin_attempt`, `complete_attempt`, and `recover_unknown`. |
| `backend/src/scholarlens/storage/research.py` | Extended `checkpoint_dispatch_start` with `additional_provider_windows` so both minute and daily windows are verified against `research_provider_quota_events` in one transaction; added `list_workspace_attempts_for_reconciliation` for durable B/C/D recovery reconciliation. |
| `backend/src/scholarlens/core/research_scheduler.py` | Re-exported `QuotaError` / `PilotBudgetExhaustedError`; added `PilotBudgetEnforcer`, multi-window `rate_limits` normalization and `_window_wait_seconds` + `_wait_until_expired` ULP progression fix, `max_quota_wait_seconds`, fail-closed `_ensure_executor` / `_restore_workspace` hardening, chronological `_restore_provider_limits`, and atomic pilot-budget admission/reservation/outcome/reconciliation across `dispatch_no_evidence` and `dispatch`/`_consume_approval`/`_record_attempt`. |
| `backend/src/scholarlens/phase6c5_composition.py` | Added `daily_rate_limit()` and `rate_limits()` to `EvaluationQuotaWindowCeilings`, added `make_synthetic_pilot_budget`, required explicit `PilotBudgetConfig` in `compose_multi_workspace_runtime`, bound `PilotBudgetBinding` and `PilotBudgetEnforcer`, wired minute+daily `rate_limits` and `max_quota_wait_seconds=120.0` into `build_evaluation_scheduler`, and added `budget_snapshot()` on `ComposedEvaluationRuntime`. |
| `backend/tests/test_phase6c5_composition.py` | Updated existing `compose_multi_workspace_runtime` calls to pass explicit synthetic `PilotBudgetConfig`, updated rate-limit assertion to check both minute (`9`/`7,200`) and daily (`90`/`180,000`) ceilings, and stepped multi-workspace pilot days (`+86,401s`) between cases to respect the daily ceiling under default quotas. |
| `backend/tests/test_phase6c5_budget.py` | New focused offline acceptance suite (7 tests) covering cumulative accounting across A/B/C/D and all workspace groups, exact boundaries and pre-transport rejection, incompatible/missing budget rejection, minute+daily window enforcement and expiration, oversized fast-fail, recovery without double-charge, `_ensure_executor` hardening, live-dispatch block, and non-evaluation preservation. |
| `docs/phase6-architecture.md` & `docs/phase6c5c2a2-implementation-report.md` | Documented Task 2A.2 implementation status, contracts, and verification results. |

## 4. Authoritative cumulative budget storage and identity

- Cumulative budgets are stored in the evaluation-only SQLite sidecar (`<repo_db>.evaluation-inference.sqlite3`) via two tables in `EvaluationInferenceStore`: `evaluation_pilot_budgets` and `evaluation_pilot_budget_charges`. Application schema version `9` in `storage/database.py` is preserved untouched.
- `PilotBudgetConfig` requires explicit `max_requests >= 1`, `max_reserved_tokens >= 1`, `label` (non-empty), and `synthetic: bool` (rejecting `"synthetic"` / `"fake"` labels marked non-synthetic, and rejecting synthetic mismatch with `EvaluationProviderConfiguration.synthetic`). No cumulative pilot limits are invented, defaulted, or derived from daily quota ceilings.
- `PilotBudgetBinding.build(...)` computes deterministic SHA-256 `budget_identity` over schema version `phase6c5-pilot-budget-v1`, `experiment_id`, `benchmark_version`, SHA-256 digest of `benchmark.fingerprints`, `ExperimentConfiguration.fingerprint`, `model_id` (`qwen/qwen3.8-27b`), `max_requests`, `max_reserved_tokens`, `budget_label`, and `synthetic`.
- `ensure_pilot_budget` enforces `UNIQUE(experiment_id)` and rejects reopening an `experiment_id` with any differing `budget_identity` or configuration field (`PilotBudgetConflictError`).

## 5. Admission and reservation transaction boundaries

Before transport dispatch executes, every attempt passes:
1. Authorization and manifest/request identity validation.
2. Request capacity accounting (`capacity_exceeded`) and single-window fit (`reserved_tokens <= min(window.max_reserved_tokens)`).
3. Per-operation allowance (`_check_budgets`).
4. Pilot-wide cumulative allowance (`PilotBudgetEnforcer.check_available`: remaining requests and reserved tokens).
5. Shared minute (`9` rpm, `7,200` tpm, `60s`) and daily (`90` rpd, `180,000` tpd, `86,400s`) quota-window ceilings (`max_quota_wait_seconds=120.0` prevents 24-hour blocking waits; oversized requests fail without sleeping).
6. Atomic reservation at single-use permit consumption (`Approval.consume`):
   - **Configuration A (`dispatch_no_evidence`):** `EvaluationInferenceStore.begin_attempt(..., budget_identity=..., workspace_id=...)` checks remaining cumulative requests/tokens and inserts `evaluation_attempts`, updates `evaluation_operations`, and inserts `evaluation_pilot_budget_charges` in one `BEGIN IMMEDIATE` SQLite transaction before provider transport runs.
   - **Configurations B/C/D (`_consume_approval`):** `ResearchPersistence.checkpoint_dispatch_start(..., additional_provider_windows=...)` atomically validates operation/stage versions, workflow ceilings, and both minute and daily quota rows in `research_provider_quota_events`; immediately thereafter `PilotBudgetEnforcer.reserve_charge` inserts the committed charge in `EvaluationInferenceStore`. If `reserve_charge` fails before HTTP dispatch, `_persistence.abort_unattempted_dispatch(..., terminal_state="authorized")` refunds the main-DB attempt and quota event cleanly without touching transport (or marks `outcome_unknown` conservatively if abort itself fails).

## 6. Request and token accounting semantics

- **Covered attempts:** A plain-LLM requests (`evaluation_attempts`), B text-only generation, C multimodal generation, D claim verification, D relationship verification, and bounded supplementary claim verification attempts (`research_attempts`) all debit the same `PilotBudgetBinding`.
- **Non-charged steps:** Local retrieval, index validation, cached completed-stage/operation opens, deterministic D finalization, and C-to-D continuation without C regeneration do not create provider attempts or debit cumulative allowance.
- **Reserved vs actual tokens:** `committed_reserved_tokens` sums each attempt's pre-dispatch `reserved_tokens`. Provider-reported usage (`actual_input_tokens`, `actual_output_tokens`, `actual_total_tokens`) is tracked in separate `known_actual_*_tokens` fields alongside `reported_usage_attempts` / `unavailable_usage_attempts`. Smaller provider-reported usage never reduces `committed_reserved_tokens` or restores spending allowance.

## 7. Recovery behavior for completed, interrupted, and unknown attempts

- Reclaiming a workspace or restarting the scheduler runs `EvaluationInferenceStore.recover_unknown()`, `_restore_provider_limits()`, `_restore_workspace(workspace_id)`, and `PilotBudgetEnforcer.reconcile(persistence, now_utc=...)`.
- **Completed attempts:** Retain their committed request and reserved-token charge (plus actual usage if reliably reported); completed operations/stages replay locally with zero provider calls and zero additional budget charges.
- **Unknown / failed attempts:** HTTP failures, transport errors, `outcome_unknown`, and `invalid_response` outcomes retain `committed_requests` and `committed_reserved_tokens` and remain blocked from automatic retry.
- **Interrupted in-flight attempts:** Any `in_flight` row in `evaluation_attempts` or uncompleted `research_attempts` row after process interruption is transitioned to `unknown` / `outcome_unknown` on recovery and reconciled idempotently into `evaluation_pilot_budget_charges` without double-charging across repeated reconciliations or workspace switches.
- **Quota expiry isolation:** Expiring the 60s or 86,400s provider windows restores local rate-window headroom but never resets or restores exhausted cumulative pilot allowances.

## 8. Task 2A.1 scheduler edge-case findings and corrections

- **Gap found in `_ensure_executor()`:** Task 2A.1's `_ensure_executor(workspace_id)` only called `recover_operations(workspace_id)` when `not _executor_claimed or (workspace_id not in _recovered_workspaces and not _active_dispatches and not _pending_approvals)`, which silently bypassed workspace recovery if the executor was already claimed on workspace A and another dispatch or permit was active while targeting unrecovered workspace B.
- **Fixes applied in `ResearchInferenceScheduler`:**
  1. `_ensure_executor(workspace_id)` now always calls `recover_operations(workspace_id)` whenever `not _executor_claimed or workspace_id not in _recovered_workspaces`, causing `recover_operations` to fail closed with `PermissionError` if `_active_dispatches` or `_pending_approvals` is non-empty; `dispatch_no_evidence` and `dispatch` also enforce `workspace_id in _recovered_workspaces` under the scheduler lock.
  2. `_restore_workspace` accumulates restored `_Operation` objects locally before updating `self._operations`, so partial recovery failure on one workspace leaves existing recovered state clean.
  3. `_restore_provider_limits` retains events across `max(window.window_seconds)` (covering both 60s and 86,400s windows) sorted chronologically without resetting across additional `recover_operations(other_workspace)` calls.
  4. `_wait_until_expired` uses `math.nextafter` at `now + wait` scale when IEEE-754 float64 addition leaves `(now + wait) - at < window_seconds` (preventing zero-progress retry loops at large synthetic clock values like `86,500s`).

## 9. Verification results

- `uv run --project backend --no-sync pytest -v backend/tests/test_phase6c5_budget.py` — **7 passed** in 114.80s (0:01:54), zero failures, zero skipped, zero warnings.
- `uv run --project backend --no-sync pytest -v backend/tests/test_research_scheduler.py backend/tests/test_evaluation_no_evidence.py backend/tests/test_phase6c5_runner.py backend/tests/test_phase6c5_runtime.py backend/tests/test_typed_research_inference.py backend/tests/test_verified_synthesis.py -k "test_multi_workspace_pilot or not test_slow"` — **198 passed** in 2136.40s (0:35:36), zero failures, zero skipped, zero warnings.
- `uv run --project backend --no-sync pytest -v backend/tests/test_phase6c5_composition.py` — **8 passed** in 593.78s (0:09:53), zero failures, zero skipped, zero warnings.
- `uv run --project backend --no-sync python -m compileall -q backend/src/scholarlens backend/tests` — passed (exit 0).
- `uv run --project backend --no-sync python evaluation/scripts/run_phase6c5.py validate` — passed (`valid: true`, `version: phase6c5-v1`, frozen SHA-256 fingerprints and counts unchanged: 8 corpus papers, 4 groups, 187 pages, 40 cases, 138 findings, 140 anchors, 44 structured-analysis annotations, 10 relationship annotations, 6 absence audits).
- Post-documentation `compileall`, `git diff --check`, and `run_phase6c5.py validate` confirmed clean immediately before closeout.

## 10. Remaining limitations and interface available to Task 2A.3

- `ComposedEvaluationRuntime` now exposes `pilot_budget: PilotBudgetConfig`, `budget_binding: PilotBudgetBinding`, `budget_enforcer: PilotBudgetEnforcer`, and `budget_snapshot(reconcile: bool = False) -> PilotBudgetSnapshot` alongside `scheduler`, `evaluation_store`, `boundary`, and `experiment_configuration`.
- Case-scoped execution authorization, owner approval gates, and the persisted TXT-01 smoke gate belong to Task 2A.3.
- Integrated Task 2A.4 offline acceptance and the full backend regression suite remain deferred to Task 2A.4.
- All verification used synthetic profiles, synthetic evidence, injected clocks, and `httpx.MockTransport`; live Groq dispatch (`allow_live_dispatch=True`) remains disabled and unverified against the live API.

## 11. Architecture note for owner awareness

- Keeping `evaluation_pilot_budgets` and `evaluation_pilot_budget_charges` in `EvaluationInferenceStore` preserved schema version `9` in `storage/database.py` without schema migration. Because Configuration B/C/D checkpoints live in the main SQLite database (`ResearchPersistence`) while cumulative pilot budget rows live in the evaluation sidecar DB, admission executes `checkpoint_dispatch_start` followed immediately by `reserve_pilot_budget_charge`, rolling back via `abort_unattempted_dispatch` if reservation fails before HTTP send and conservatively reconciling `research_attempts` into `evaluation_pilot_budget_charges` on recovery if an interruption ever separates the two writes.
