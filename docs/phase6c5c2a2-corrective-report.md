# Phase 6C.5c.2 Task 2A.2 Corrective Pass Report

## 1. Baseline

Verified via read-only Git checks before making corrective changes:

- Branch: `feat/v2-phase6c-research-synthesis`
- HEAD: `f49c224cca02f18a8e6a89f3ce42ac2a5c1fca45`
- Pre-correction tracked diff: 6 modified files, 1,019 insertions and 69 deletions, plus untracked Task 2A.1/2A.2 files and `evaluation/phase6c5/` (preserved untouched).
- Starting SQLite schema version: `9` (migrated additively to `10` for F02/F05 durability).
- Historical record [`docs/phase6c5c2a2-implementation-report.md`](phase6c5c2a2-implementation-report.md) is preserved unmodified.

Live Groq inference and Task 2A.3 (case-scoped authorization / TXT-01 smoke gate) remain disabled and unimplemented. No Git write operations were performed.

## 2. Finding-by-Finding Summary (F01–F06)

| Finding | Severity | Resolution | Primary Files |
| --- | --- | --- | --- |
| F01 — Global recovery safety and fail-closed dispatch | High | Added `_pilot_budget_ready` shared readiness invariant across initial and already-claimed `recover_operations`, `_ensure_executor`, `_require_pilot_budget_ready`, Config A (`dispatch_no_evidence`/`consume`), and B/C/D (`dispatch`/`_consume_approval`/`_record_attempt`). | `core/research_scheduler.py` |
| F02 — Authoritative experiment ownership | Medium | Enforced explicit `(experiment_id, budget_identity)` ownership in `evaluation_store_ownership`, `evaluation_operations`, `evaluation_attempts`, `EvaluationNoEvidenceAuthorization`, and `evaluation_attempt_ownership`. Rejects foreign or unowned attempts instead of absorbing them. | `core/evaluation_inference.py`, `storage/evaluation_inference.py`, `storage/research.py`, `phase6c5_runtime.py`, `storage/database.py` |
| F05 — Paired-store continuity protection | Medium | Added schema v10 `evaluation_paired_stores` (`initializing`/`active`), `evaluation_sidecar_checkpoints`, and sidecar `evaluation_store_ownership` (`store_identity`, `a_sequence`) with dual-subset verification in `PilotBudgetEnforcer.ensure_bound`. | `storage/database.py`, `storage/evaluation_inference.py`, `storage/research.py`, `core/research_scheduler.py`, `phase6c5_composition.py` |
| F03 — Cross-DB interruption & failure coverage | Medium | Added real SQLite transaction failure-injection tests for split-commit B/C/D attempts, second-workspace reconciliation failure, reservation + `abort_unattempted_dispatch()` failure, and interrupted outcome persistence. | `tests/test_phase6c5_budget.py` |
| F04 — Remove unused unsafe charge-release API | Low | Confirmed `release_unattempted_pilot_charge` had zero callers across `backend/` and removed it completely. | `storage/evaluation_inference.py`, `tests/test_phase6c5_budget.py` |
| F06 — Aggregate quota waiting deadline | Low | Enforced single cumulative `wait_started`/`accumulated_wait` deadline per dispatch against `max_quota_wait_seconds=120.0` across cooldown and repeated quota waits in `dispatch()`, while preserving Config A immediate quota deferral. | `core/research_scheduler.py`, `tests/test_phase6c5_budget.py` |

## 3. Shared Recovery Readiness Semantics (F01)

`ResearchInferenceScheduler` now maintains `_pilot_budget_ready: bool` (initialized `True` only when `_pilot_budget is None`, otherwise `False` until recovery + reconciliation complete):

1. Both initial executor acquisition and the already-claimed branch of `recover_operations(workspace_id)` set `_pilot_budget_ready = False` before reconciliation, stage `_prepare_workspace_recovery(workspace_id)` locally without updating `self._operations`, invoke `self._evaluation_store.recover_unknown()`, and run `self._pilot_budget.reconcile(self._persistence, now_utc=self._durable_time())` before setting `_pilot_budget_ready = True`, adding `workspace_id` to `_recovered_workspaces`, and committing `restored_ops` into `self._operations`.
2. If any error is raised during already-claimed recovery when `_pilot_budget is not None`, `recover_operations()` keeps `_pilot_budget_ready = False` and calls `self._recovered_workspaces.clear()`, invalidating shared dispatch readiness across **all** pilot workspaces (including previously recovered ones). On initial acquisition failure, executor lease ownership is released (`release_executor`) and `_executor_claimed` returns to `False`.
3. Every Config A entry (`dispatch_no_evidence`, `EvaluationNoEvidenceApproval.consume`) and B/C/D entry (`dispatch`, `_consume_approval`) checks `_require_pilot_budget_ready(workspace_id)` under `self._lock`, blocking dispatch until a full `recover_operations(workspace_id)` succeeds without active dispatches or pending permits.
4. `recover_operations()` and `release_executor()` reject calls while `_active_dispatches` or `_pending_approvals` is non-empty, preserving safe executor ownership while transport is active.
5. In `_consume_approval()`, if `self._pilot_budget.reserve_charge(...)` fails after `checkpoint_dispatch_start()` and `self._persistence.abort_unattempted_dispatch(...)` subsequently raises, `_pilot_budget_ready` is set to `False` and `_recovered_workspaces.clear()` is invoked immediately so no workspace can dispatch until recovery reconciles the orphaned attempt. Similarly, if `_record_attempt()` fails while persisting outcome/quota updates into `_pilot_budget`, shared readiness is invalidated (`_pilot_budget_ready = False`, `_recovered_workspaces.clear()`).

## 4. Authoritative Experiment Ownership Contract (F02)

- **Configuration A (Sidecar):**
  - `evaluation_store_ownership` (singleton `1`) binds the entire evaluation sidecar to one immutable `(store_identity, experiment_id, budget_identity)` and tracks monotonic `a_sequence`.
  - `evaluation_operations` requires non-null `experiment_id` and `budget_identity`; `EvaluationNoEvidenceAuthorization` carries `experiment_id` and `budget_identity` (populated in `ScholarLensRuntimeBoundary._run_a`), and `EvaluationInferenceStore.authorize()` verifies exact match with sidecar ownership (or rejects missing/mismatched ownership).
  - `evaluation_attempts` stores monotonically incremented `a_sequence`, assigned atomically alongside `evaluation_pilot_budget_charges` in `begin_attempt()`.
  - Sidecar inspection (`inspect_store_continuity`) and `ensure_bound()` verify every row in `evaluation_operations` and `evaluation_attempts` belongs to `(experiment_id, budget_identity)`. Unowned or foreign rows cause `PilotBudgetConflictError`.
- **Configurations B/C/D (Application DB):**
  - Schema v10 table `evaluation_attempt_ownership(workspace_id, attempt_id, operation_id, experiment_id, budget_identity, created_at_utc)` is populated atomically inside `ResearchPersistence.checkpoint_dispatch_start(..., pilot_ownership=(experiment_id, budget_identity))`.
  - `ResearchPersistence.list_workspace_attempts_for_reconciliation(..., expected_experiment_id=..., expected_budget_identity=...)` `LEFT JOIN`s `evaluation_attempt_ownership` onto `research_attempts` across `pilot_workspaces`. Missing ownership rows or mismatched `(experiment_id, budget_identity)` fail closed with `PilotBudgetConflictError`, preventing historical non-pilot or foreign-experiment attempts in reused workspaces from entering reconciliation or consuming budget.

## 5. Paired-Store Initialization, Continuity & Stale-Backup Analysis (F05)

`PilotBudgetEnforcer.ensure_bound(persistence, now_utc=...)` runs at composition and before dispatch via `EvaluationInferenceStore.inspect_store_continuity()` and `ResearchPersistence.inspect_paired_store_continuity(pilot_workspaces)`:

1. **Clean initialization:** Permitted **only** when both `pairing is None` and `ownership is None` **and** zero pre-existing sidecar budgets/operations/attempts/charges, zero `evaluation_sidecar_checkpoints`, zero `evaluation` quota events in `research_provider_quota_events`, and zero workspace `research_attempts` exist. Writes happen in three ordered steps:
   - App DB `begin_paired_store_init(..., pairing_state="initializing")`
   - Sidecar `initialize_pilot_ownership_and_budget(store_identity=..., binding=...)`
   - App DB `activate_paired_store(..., pairing_state="active")`
2. **Valid reopen:** Requires `pairing["pairing_state"] == "active"`, exact `(experiment_id, budget_identity, pilot_workspaces)` match, exact `expected_store_identity` match against `evaluation_store_ownership.store_identity`, and immutable `evaluation_pilot_budgets` match (`ensure_pilot_budget`).
3. **Missing / replaced / incompatible / interrupted sidecar behavior:**
   - Established App DB (`pairing` present) with an empty/missing/deleted sidecar (`ownership is None`, wrong `store_identity`, or missing mirrored Config A attempts): fails closed with `PilotBudgetConflictError`.
   - Unpaired existing sidecar (`pairing is None`, sidecar populated) or unrelated sidecar/App records with no pairing: fails closed with `PilotBudgetConflictError`.
   - Interrupted initialization (`pairing_state == "initializing"`): fails closed with `PilotBudgetConflictError` instead of resetting or completing partially initialized state.
4. **Asymmetric stale-backup detection & lockstep limitation:**
   - Config A checkpoints are dual-written: whenever Config A records/starts/completes an attempt (`dispatch_no_evidence`), the scheduler records `evaluation_sidecar_checkpoints` (`attempt_identity, experiment_id, budget_identity, operation_id, reserved_tokens, a_sequence`) in App DB (`record_sidecar_checkpoint` / `sync_sidecar_checkpoints`). `ensure_bound()` verifies that every App DB checkpoint + `evaluation`-type quota event exists with matching fields in the sidecar and `ownership.a_sequence >= max(ckpt.a_sequence)`, catching stale-backup restoration of the sidecar relative to a newer App DB.
   - Conversely, every non-A charge in sidecar `evaluation_pilot_budget_charges` must match a persisted owned row in App DB `research_attempts`, catching stale-backup restoration of the App DB relative to a newer sidecar.
   - **Documented architectural limitation:** If an external actor rolls back **both** independent SQLite files together in lockstep to an identical earlier consistent pair (before an attempt was recorded in either DB), neither local file retains evidence of the erased future state. Guaranteeing immunity against symmetric lockstep rollback of both local files requires external append-only storage or remote attestation outside this bounded two-SQLite design.

## 6. Cross-Database Interruption & Recovery Behavior (F03)

- If B/C/D `checkpoint_dispatch_start()` (in App DB) commits `research_attempts`, `evaluation_attempt_ownership`, and `research_provider_quota_events`, and interruption occurs before sidecar `reserve_charge()` commits:
  - Recovery marks any uncompleted `research_attempts` row conservatively as `outcome_unknown`, and `PilotBudgetEnforcer.reconcile()` reconstructs exactly one `evaluation_pilot_budget_charges` row with the committed `estimated_reserved_tokens`.
  - Repeated `reconcile()` and multi-workspace `recover_operations()` calls remain idempotent (never double-charging and never retrying unknown attempts).
- If `reconcile()` returns total historical committed charges exceeding the configured `max_requests` or `max_reserved_tokens`, all historical charges are preserved intact (never trimmed) and subsequent dispatch is blocked with `PilotBudgetExhaustedError` / exhaustion checks before transport.

## 7. Aggregate Quota Waiting Behavior (F06)

- In `ResearchInferenceScheduler.dispatch()` (B/C/D), a single dispatch captures `wait_started = self._now()` once on entry and tracks `accumulated_wait` across sequential cooldown sleeps and repeated multi-window quota-window sleeps (e.g., cooldown followed by minute quota wait, or sequential rate-window waits).
- `_quota_wait_seconds()` continues to check single-window capacity (`reserved_tokens <= min(window.max_reserved_tokens)`) immediately, failing oversized requests with `CapacityError` / `QuotaError` without sleeping.
- If a required wait exceeds the remaining budget (`self._max_quota_wait_seconds - accumulated_wait`, `120.0s` in evaluation composition), `dispatch()` raises `QuotaError` before consuming a permit or creating `research_attempts`, leaving cumulative pilot budget untouched. IEEE-754 ULP wait progression (`_wait_until_expired`), authorization expiry checks after sleep, and cancellation checks remain active.
- **Configuration A difference:** `dispatch_no_evidence()` preserves its original single bounded cooldown wait (`cooldown <= _max_quota_wait_seconds`) followed by immediate `QuotaError` deferral when rate-window ceilings are exhausted, without retrying quota sleeps.

## 8. Schema Compatibility & Migration Details (`v9 -> v10`)

Why v9 was insufficient: Application SQLite schema v9 contained corpus, workspace, and per-workspace `research_*` tables, with no experiment-wide pairing table, Config A sidecar mirror checkpoint table, or attempt-to-experiment ownership table. Reusing existing domain tables would conflate workspace research contracts with experiment budget continuity.

`backend/src/scholarlens/storage/database.py` increments `SCHEMA_VERSION = 10` and implements additive `_migrate_v9_to_v10(connection)` (and validates all three tables in `_validate_research_schema_structure`):

- `evaluation_paired_stores(singleton, experiment_id, budget_identity, sidecar_store_identity, pilot_workspaces_json, pairing_state, created_at_utc, updated_at_utc)`
- `evaluation_sidecar_checkpoints(attempt_identity, experiment_id, budget_identity, operation_id, reserved_tokens, a_sequence, created_at_utc)`
- `evaluation_attempt_ownership(workspace_id, attempt_id, operation_id, experiment_id, budget_identity, created_at_utc)` (`FOREIGN KEY(workspace_id, attempt_id) REFERENCES research_attempts(workspace_id, attempt_id) ON DELETE CASCADE`)

Existing v9 databases migrate cleanly in-place with all corpus, retrieval, and research records preserved. Sidecar `EvaluationInferenceStore` (`evaluation_store_ownership`, plus `experiment_id`/`budget_identity` columns on `evaluation_operations` and `a_sequence` on `evaluation_attempts`) upgrades non-destructively via `_ensure_column` / table creation while rejecting missing ownership when historical sidecar rows already exist.

Existing test helpers simulating legacy schema downgrades in `test_storage.py`, `test_local_retrieval.py`, `test_phase5c4b_retrieval.py`, `test_research_persistence.py`, `test_research_scheduler.py`, and `test_phase6c5_budget.py` were updated to expect `SCHEMA_VERSION == 10` (and drop v10 tables in rewind helpers), alongside a new `test_v9_to_v10_migration_preserves_existing_research_records` test.

## 9. Tests Added & Verification Results

### New Focused Corrective Tests

Added to `backend/tests/test_phase6c5_budget.py` (8 new tests, running alongside the 7 existing Task 2A.2 budget tests = **15 tests total**):
- `test_f01_failed_reconciliation_blocks_shared_dispatch_across_workspaces_until_recovered`
- `test_f02_authoritative_experiment_ownership_rejects_foreign_and_unowned_attempts`
- `test_f05_paired_store_continuity_missing_replaced_interrupted_and_stale_backups`
- `test_f03_split_commit_interruption_and_rollback_failures`
- `test_f04_unused_charge_release_api_removed`
- `test_f06_aggregate_quota_and_cooldown_wait_deadline`
- `test_concurrent_reservations_cannot_overspend_cumulative_budget`
- `test_exhausted_recovered_budget_preserves_overspend_and_blocks_dispatch`

Added to `backend/tests/test_research_persistence.py`:
- `test_v9_to_v10_migration_preserves_existing_research_records`

### Executed Verification Commands (Observed After Final Code Edits)

- **Stage 1 (fast focused corrective + migration checks):**
  - `uv run --project backend --no-sync python -m compileall -q backend/src/scholarlens backend/tests && git diff --check` -> exit `0`
  - `uv run --project backend --no-sync pytest -v backend/tests/test_phase6c5_budget.py -k "test_f01 or test_f02 or test_f03 or test_f04 or test_f05 or test_f06 or test_concurrent or test_exhausted"` -> **8 passed, 7 deselected in 10.10s**, zero warnings
  - `uv run --project backend --no-sync pytest -v backend/tests/test_research_persistence.py -k "migration"` -> **3 passed, 15 deselected in 0.44s**, zero warnings
- **Stage 2 (full Task 2A.2 acceptance suite):**
  - `uv run --project backend --no-sync pytest -v backend/tests/test_phase6c5_budget.py` -> **15 passed in 149.32s (0:02:29)**, zero failures, zero skipped, zero warnings
- **Stage 3A (scheduler, evaluation persistence, storage, retrieval, runner, typed synthesis):**
  - `uv run --project backend --no-sync pytest -v backend/tests/test_evaluation_no_evidence.py` -> **10 passed in 0.63s**, zero warnings
  - `uv run --project backend --no-sync pytest -q backend/tests/test_storage.py backend/tests/test_local_retrieval.py backend/tests/test_phase5c4b_retrieval.py backend/tests/test_research_persistence.py backend/tests/test_research_scheduler.py backend/tests/test_phase6c5_runner.py backend/tests/test_typed_research_inference.py` -> **182 passed in 20.48s**, zero failures, zero skipped
- **Stage 3B (multi-workspace composition and end-to-end offline runtime):**
  - `uv run --project backend --no-sync pytest -v backend/tests/test_phase6c5_runtime.py backend/tests/test_phase6c5_composition.py` -> **27 passed in 944.41s (0:15:44)**, zero failures, zero skipped, zero warnings
- **Stage 4 (final integrity, benchmark, compilation, and Git read-only checks):**
  - `uv run --project backend --no-sync python -m compileall -q backend/src/scholarlens backend/tests && git diff --check` -> exit `0`
  - `uv run --project backend --no-sync python evaluation/scripts/run_phase6c5.py validate` -> `valid: true`, `version: phase6c5-v1`, frozen SHA-256 fingerprints (`benchmark_cases.json`: `c9677d5567ff5f10ecc663315a17f388e0bc0f07fe98ca61358ed0ac78103a43`, `corpus_manifest.json`: `bda4874cba39cc7dab96fa29795d62945d19e87f25a69ef78f4946419ce7cfeb`, `validation_report.md`: `c1626be228454c7edc1e933832de681ba7999f67028535aa98867724e96c3d2b`) and counts (`40` cases, `8` corpus papers, `4` groups, `187` pages, `138` atomic findings, `140` evidence anchors, `44` structured-analysis annotations, `10` relationship annotations, `6` absence audits) unchanged.

Full backend regression and `test_verified_synthesis.py` were not re-run in this bounded corrective pass and remain scheduled for Task 2A.4 unless explicitly requested earlier.

## 10. Remaining Limitations & Deferred Work

- Symmetric lockstep restoration of both SQLite files to an older identical pair remains outside two-local-file tamper detection.
- Case-scoped execution authorization, owner approval gates, and the persisted TXT-01 smoke gate belong to Task 2A.3.
- Integrated offline acceptance and full backend regression belong to Task 2A.4.
- Live Groq dispatch (`allow_live_dispatch=True`) remains disabled; all verification used synthetic evidence, injected clocks, and `httpx.MockTransport`.

## 11. Final Targeted Correction Addendum (F01 Application Completion Checkpoint)

### Confirmed Defect & Root Cause

In `ResearchInferenceScheduler._record_attempt()` (`backend/src/scholarlens/core/research_scheduler.py`), when `self._persistence.checkpoint_dispatch_completion()` raised an exception after transport, the exception handler set `operation.state = "outcome_unknown"`, set `operation.remote_outcome_unknown = True`, popped the in-memory `_durable_attempts` entry, and raised `RuntimeError("durable completion checkpoint failed; response withheld and retry blocked")`, **without** invalidating `self._pilot_budget_ready` or `self._recovered_workspaces` when `self._pilot_budget is not None`. As a result, the scheduler kept shared pilot readiness active across recovered workspaces and skipped mandatory `recover_operations()` reconciliation on subsequent dispatches.

### Minimal Correction

Inside `ResearchInferenceScheduler._record_attempt()`, within the `checkpoint_dispatch_completion()` `except Exception:` handler:

```python
if self._pilot_budget is not None:
    self._pilot_budget_ready = False
    self._recovered_workspaces.clear()
```

This matches the existing synchronization and readiness-invalidation convention used in `_consume_approval()` and `record_outcome()`, preserves conservative `outcome_unknown` classification and cumulative charge retention, preserves `RuntimeError` propagation and `_cleanup_failed_dispatch` short-circuiting (`reservation_id not in self._durable_attempts`), and leaves non-evaluation schedulers (`_pilot_budget is None`) unchanged.

### Regression Coverage

Added `test_f01_application_completion_checkpoint_failure_invalidates_shared_readiness` to `backend/tests/test_phase6c5_budget.py` (bringing the suite to **16 tests total**):

1. Verified pre-fix failure on `_pilot_budget_ready` (`AssertionError: assert True is False`).
2. Verified post-fix that after multi-workspace recovery (`ws_a`, `ws_b`), injecting a `checkpoint_dispatch_completion()` failure after Config B transport classifies the operation conservatively as `outcome_unknown`, retains the single cumulative request/token reservation, sets `_pilot_budget_ready = False`, clears both `ws_a` and `ws_b` from `_recovered_workspaces`, blocks subsequent Configuration A and B/C/D dispatch before successful recovery (`0` additional transport calls), reconciles the attempt once on recovery without duplicating or releasing charges, and remains idempotent across repeated recoveries and full scheduler reopening.

### Final Verification Results (Post-Fix)

- Targeted regression: `uv run --project backend --no-sync pytest -v backend/tests/test_phase6c5_budget.py -k "test_f01_application_completion_checkpoint_failure_invalidates_shared_readiness"` -> **1 passed, 15 deselected in 1.72s**
- Complete budget suite: `uv run --project backend --no-sync pytest -v backend/tests/test_phase6c5_budget.py` -> **16 passed in 143.13s (0:02:23)**, 0 failures, 0 skipped, 0 warnings
- Scheduler & Config A suites: `uv run --project backend --no-sync pytest -v backend/tests/test_research_scheduler.py backend/tests/test_evaluation_no_evidence.py` -> **57 passed in 10.01s**, 0 failures, 0 skipped, 0 warnings
- Final post-edit integrity checks: `compileall`, `git diff --check`, and `uv run --project backend --no-sync python evaluation/scripts/run_phase6c5.py validate` (`valid: true`, `version: phase6c5-v1`) all exited `0`.

### Remaining Accepted Limitations

- Symmetric lockstep restoration of both local SQLite files to an identical earlier snapshot remains outside two-local-file detection.
- Case-scoped authorization and the TXT-01 smoke gate remain deferred to Task 2A.3; integrated offline acceptance and full backend regression remain deferred to Task 2A.4.
- Live Groq dispatch remains disabled.

## 12. Formal closeout — 2026-12-30

The project owner accepted and closed Task 2A.1 and Task 2A.2, including corrective findings F01–F06 and the final F01 application completion-checkpoint correction. The final accepted Task 2A.2 results are **16 budget acceptance tests passed** and **57 scheduler/no-evidence regression tests passed**. These post-correction suite results are implementation-reported and owner-accepted. The independent audit had run 15 budget tests and the same 57-test scheduler/no-evidence selection before the final F01 correction; it independently confirmed frozen benchmark integrity. The earlier verification sections remain historical records and are not rewritten.

Frozen benchmark validation remains `valid: true` for `phase6c5-v1`, with the frozen fingerprints recorded in Section 9. No benchmark artifact was modified during closeout. The full backend regression and integrated offline acceptance remain deferred to Task 2A.4. Task 2A.3 (case-scoped authorization and the persisted TXT-01 smoke gate) is next. Symmetric lockstep rollback of both local SQLite stores to the same earlier consistent snapshot remains an accepted limitation. Live Groq inference remains disabled.
