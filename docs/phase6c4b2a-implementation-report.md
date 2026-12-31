# Phase 6C.4b.2a implementation report

## Scope and result

Steps A–C establish durable logical-work ownership for `research_synthesis` at reservation creation, authorization attachment, and the final pre-inference dispatch checkpoint. The lifecycle correction closes the reproduced cancellation gap by terminalizing pending stages when durable cancellation, revocation, or expiry prevents future dispatch. This report preserves the D1 pre-correction regression and records D2 audit corrections and affected-area results; it does not claim coordinator-level exclusivity or empirical scientific accuracy.

The original concurrency defect was that separate reservations could bind the same grounded-generation workflow or overlapping claim candidates. SQLite `BEGIN IMMEDIATE` already serialized reservation writes, but the transaction did not compare the requested logical work against durable reservations, attempts, results, and associations. Schema v9 contains the required stage bindings, candidate identities, operation links, attempt records, result records, associations, and accounting. No schema change was needed.

## Implemented boundaries

`ResearchPersistence._validate_synthesis_logical_ownership_in_tx` in `backend/src/scholarlens/storage/research.py:702` accepts the caller's connection and does not manage a transaction. It evaluates durable reservations stage by stage. Grounded generation is protected by an unreleased eligible reservation, an attempted stage, associated result, recoverable or unknown work, and any existing `grounded_parent`, including historical reuse. Claim verification compares candidate identity sets without depending on order; independent candidates remain available. Attempted stages stay protected after release, while stages proven safely released without attempts can be reserved under new explicit authorization. Malformed or contradictory lifecycle evidence fails closed.

The helper is called by `_reserve_verified_workflow_child_in_tx` (line 828), `_attach_workflow_authorization` (line 969), and `checkpoint_dispatch_start` (line 1606). Creation preserves exact same-reservation-ID idempotency and validates distinct reservations before insertion and budget updates in one transaction. Attachment checks workflow identity and state, role/purpose contract, paper scope, exact operation authorization, stage bindings, and ownership against other reservations. Dispatch repeats the ownership check before committing an attempt and its accounting. Both latter boundaries exclude only the current reservation after validating its full binding; other reservations remain subject to the shared policy.

The dispatch checkpoint is inside the transaction that persists the attempt and workflow charge. A rejection rolls that transaction back, so no attempt or new charge is committed and transport is not called. The ownership policy is conditional on `workflow_type == 'research_synthesis'`; existing Q&A and structured-analysis behavior remains on its existing path.

## Lifecycle and accounting

`release_unattached_workflow_reservation` (line 1339) releases only a reserved, unattached operation and guards both counter and reservation updates. `release_terminal_workflow_reservation` (line 1358) requires a terminal operation, complete matching stage inventory, terminal stage states, and consistent attempt links. It returns only the capacity for stages with no attempt. Attempted stages retain their ownership and consumed accounting. Both counter and reservation state updates are guarded in the same transaction; mismatch rolls back both.

Cancellation and revocation use `request_operation_stop` (line 1983), which atomically updates operation stop state and changes only pending stages to `skipped`. `mark_operation_expired` (line 1998) and the authorized-operation expiry path in `claim_executor` (line 2015) do the same. `checkpoint_dispatch_completion` (line 1813) and `abort_unattempted_dispatch` (line 1921) preserve the existing attempt semantics: an in-flight attempt is not erased, completed responses remain available for recovery, and an unconsumed transport permit can be refunded only through the guarded abort path. The stage and operation transitions share SQLite transaction boundaries with dispatch start; the first committed transition decides whether dispatch can start. No recovery path automatically repairs previously persisted terminal operations whose stages remain pending.

Existing recovery persists completed grounded-generation and claim-verification responses without redispatch. `associate_verified_workflow_result` (line 1129) associates a persisted result with its exact existing reservation and operation idempotently. Invalid-response diagnostics remain operational failures and do not become grounded parents or scientific claim verdicts. Unknown outcomes retain conservative accounting and ownership. The existing release boundary remains explicit; scheduler cancellation does not release reservations automatically.

## D2 independent audit corrections

The independent Antigravity audit returned **CHANGES REQUIRED**. It independently passed 36 ownership tests, 21 selected scheduler tests, and 4 sibling workflow tests, and confirmed two defects.

**Finding 1 — workflow accounting on definitive pre-transport abort.** `checkpoint_dispatch_start` transfers the stage's reserved token and request capacity into consumed and attempted workflow accounting and increments the reservation's charge. `abort_unattempted_dispatch` reversed consumed tokens, attempted requests, and reservation charges but did not restore `tokens_reserved` or `requests_reserved`. The operation could expire and its stage become skipped while terminal release had no corresponding reserved capacity to return.

The correction in `abort_unattempted_dispatch` (line 1921) restores the same stage token amount to `tokens_reserved`, restores one `requests_reserved`, and reverses `tokens_consumed`, `request_attempts`, `tokens_charged`, and `requests_charged`. Workflow and reservation updates are guarded by row count; the reservation update also binds workspace, workflow, reservation, attached operation, state, and sufficient charges. Both updates run in the existing `BEGIN IMMEDIATE` transaction before the guarded operation/stage transitions and attempt cleanup. Any failed update raises and rolls back the complete abort, retaining the durable start and its conservative charge. The scheduler still reaches this path only when its approval callback proves transport approval was not consumed. Completed and unknown outcomes cannot use this refund path.

**Finding 2 — released claim record with a pending attached stage.** Claim ownership used `reservation.state == 'released'` as a blanket release proof, even when an attached operation still had a nonterminal pending stage. Claim ownership now uses only the existing `safely_released_stages` set, which requires the relevant stage to be unattempted and either unattached released work or an attached terminal/skipped stage. This preserves valid release and stage-level partial release while failing closed on the contradictory record.

The new SQLite tests include actual scheduler expiry after start commit; actual cancel and revoke interleavings after start commit but before transport approval; a completed first stage followed by a definitively unattempted expired stage; a separate active reservation; exact per-reservation and aggregate accounting before/after abort and release; fresh reservation for the released candidate; attempted-candidate protection; and one-time release. Trigger-controlled failures of the workflow update and reservation update each prove full abort rollback. A controlled released-but-attached pending claim reservation proves overlapping reservation rejection leaves counters, inventory, stage state, and state version unchanged. A controlled definitively unattempted abort to the existing `authorized` state confirms the original operation can continue under the same authorization after capacity is restored. Attempted/completed and unknown-outcome regressions remain in the complete scheduler and ownership runs.

## Invariant coverage

| Invariant | Production boundary | Test evidence | Evidence type |
|---|---|---|---|
| Grounded generation ownership and historical-parent exclusion | ownership helper; reservation creation | `test_generation_idempotency_and_distinct_ownership`, `test_attempted_invalid_generation_diagnostic_cannot_be_replayed`, `test_historical_parent_blocks_generation_and_workflows_are_independent` | SQLite fixtures; synthesis execution for diagnostic/history |
| Claim overlap, order independence, and independent candidates | ownership helper | `test_claim_overlap_independence_and_reordering`, `test_partial_attempt_protects_only_attempted_candidate_stage` | SQLite persisted state |
| Exact reservation idempotency | `_reserve_verified_workflow_child_in_tx` | `test_generation_idempotency_and_distinct_ownership`; `test_reservation_is_exact_idempotent_and_enforces_both_ceilings` | SQLite persistence |
| Concurrent reservations and cumulative ceilings | reservation transaction | `test_separate_persistence_instances_serialize_overlapping_reservations`, `test_concurrent_nonoverlap_preserves_cumulative_budget_ceiling`, `test_request_ceiling_and_concurrent_reservations_are_transactional` | Separate SQLite persistence instances; barrier synchronization |
| Attachment revalidation and rollback | `_attach_workflow_authorization` | `test_synthesis_authorization_attachment_succeeds_for_unique_reservation`, `test_synthesis_attachment_rejects_stale_or_malformed_bindings_atomically`, `test_synthesis_attachment_detects_preexisting_legacy_conflict_and_rolls_back` | Real attachment path; controlled legacy conflict insertion |
| Dispatch revalidation, rollback, and no provider call | `checkpoint_dispatch_start` | `test_synthesis_claim_dispatch_revalidates_legacy_conflict_before_attempt_or_transport`, `test_synthesis_generation_dispatch_rejects_new_legacy_conflict_atomically`, `test_synthesis_dispatch_rejects_malformed_candidate_membership_without_attempt` | Real dispatch path; transport spies and controlled persisted conflict |
| Completed and unknown work cannot replay; invalid diagnostic stays protected | ownership helper; recovery paths | `test_attempted_claim_work_blocks_distinct_reservation_dispatch`, `test_attempted_invalid_generation_diagnostic_cannot_be_replayed`, `test_restart_marks_interrupted_attempt_unknown_and_keeps_reservation` | Real persistence and transport; diagnostic fixture plus executed generation |
| Safe zero-attempt release and exact accounting | release methods; terminalization methods | `test_actual_scheduler_cancel_terminalizes_zero_attempt_stage_and_releases_once`, `test_attached_terminal_zero_attempt_release_allows_fresh_reservation`, `test_safely_released_unattached_work_can_be_reserved_again` | Actual scheduler cancellation for primary path; controlled terminal fixture for direct boundary |
| Partial release retains attempted candidate, releases unattempted candidate | release method; stop transition | `test_partially_attempted_release_only_releases_unattempted_stage`, `test_partial_attempt_protects_only_attempted_candidate_stage` | Actual dispatch, cancellation, recovery and SQLite state |
| Cancellation, expiry, revocation terminalize pending stages | stop and expiry transitions | `test_actual_scheduler_cancel_terminalizes_zero_attempt_stage_and_releases_once`, `test_revocation_and_expiry_terminalize_unattempted_stages_for_release`, scheduler cancellation/expiry regressions | Actual scheduler transitions; expiry tested through refresh and recovery |
| Definitively unattempted workflow abort restores capacity atomically | `abort_unattempted_dispatch` | `test_workflow_single_stage_expiry_abort_restores_capacity_for_terminal_release`, `test_workflow_expiry_abort_restores_accounting_releases_once_and_preserves_other_reservation`, `test_failed_workflow_abort_accounting_update_rolls_back_complete_abort` | Actual scheduler expiry; two-stage execution; controlled SQLite abort-update failures |
| Stop abort and authorized continuation preserve lifecycle rules | `abort_unattempted_dispatch`; scheduler stop paths | `test_workflow_stop_after_start_abort_restores_capacity_for_release`, `test_authorized_workflow_abort_restores_stage_for_same_authorization_continuation` | Actual scheduler cancellation/revocation interleaving; authorized continuation with mocked provider |
| Contradictory released claim reservation retains candidate ownership | ownership helper | `test_released_claim_reservation_with_pending_attached_stage_still_owns_candidates` | Controlled persisted contradiction; real reservation boundary |
| Cancellation versus dispatch ordering | dispatch start and stop transactions | `test_cancel_after_dispatch_checkpoint_preserves_inflight_attempt_and_response`; scheduler pre-permit and active-inference tests | Controlled transport event interleaving |
| Legitimate continuation | attached operation and stage-level ownership | `test_synthesis_claim_dispatch_allows_independent_stages_then_blocks_same_stage_replay`; selected verified Q&A/analysis denial-continuation tests | Actual scheduler and workflow executions |
| Completed response recovery and exact result association | recovery and association methods | `test_completed_generation_response_recovers_without_redispatch_and_associates_exactly`, `test_completed_claim_response_recovers_persisted_result_without_redispatch`; selected sibling recovery tests | Actual workflow recovery with mocked provider and transport-call counts |
| Historical reuse is zero-cost | historical binding path | `test_historical_result_reuse_has_no_current_workflow_consumption`; synthesis historical inventory tests | Real SQLite persistence |
| Q&A and structured-analysis compatibility | shared reservation, dispatch, release and recovery paths | selected progressive authorization, denial/continuation, recovery, unknown-outcome, and cumulative-budget tests listed in regression command | Actual workflow execution with mocked transport |

Some adversarial conflict cases use direct, narrowly scoped SQLite insertion to represent legacy state that current reservation creation would reject. These tests then call the real attachment or dispatch path. Safe attached terminal release tests also use controlled terminal state where the test isolates persistence validation; the actual scheduler cancellation acceptance test covers the full path.

## Regression evidence

The D1 result below is **pre-correction historical evidence**. It is not a post-D2 run and is retained to preserve the prior checkpoint record.

Locked offline command (run from the repository root):

```bash
UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q \
  backend/tests/test_synthesis_logical_ownership.py \
  backend/tests/test_research_scheduler.py \
  backend/tests/test_verified_workflow.py \
  backend/tests/test_verified_synthesis_inventory.py \
  backend/tests/test_grounded_synthesis.py \
  backend/tests/test_verified_qa.py::test_new_v2_generation_claim_and_relationship_verification_with_progressive_authorization \
  backend/tests/test_verified_qa.py::test_denied_claim_authorization_preserves_grounded_answer_and_allows_continuation \
  backend/tests/test_verified_qa.py::test_denied_relationship_authorization_preserves_claims_and_allows_continuation \
  backend/tests/test_verified_qa.py::test_recovery_of_completed_unassociated_child_results_and_pending_operations \
  backend/tests/test_verified_qa.py::test_unknown_remote_outcomes_never_automatically_redispatched \
  backend/tests/test_verified_qa.py::test_verified_qa_expiry_zero_release_observability_and_exact_unknown_attempt_ownership \
  backend/tests/test_verified_analysis.py::test_new_analysis_claim_verification_and_finalization_with_progressive_authorization \
  backend/tests/test_verified_analysis.py::test_claim_authorization_denial_preserves_completed_analysis_and_allows_continuation \
  backend/tests/test_verified_analysis.py::test_cumulative_token_and_request_attempt_budget_enforcement \
  backend/tests/test_verified_analysis.py::test_recovery_of_completed_unassociated_analysis_and_claim_results_without_transport \
  backend/tests/test_verified_analysis.py::test_unknown_remote_outcomes_are_never_automatically_redispatched \
  backend/tests/test_verified_analysis.py::test_reservation_cleanup_success_and_observable_persistence_failure \
  backend/tests/test_verification_workflow.py::test_multi_batch_partial_execution_persistence_failure_and_restart_recovery \
  backend/tests/test_verification_workflow.py::test_recovery_terminal_states_unknown_outcome_and_explicit_continuation \
  backend/tests/test_verification_workflow.py::test_stage_scoped_reopening_and_partial_recovery_when_other_batch_unavailable
```

Pre-correction D1 result: **184 passed in 988.49 seconds**; 0 failures, 0 skipped, 0 warnings; exit code 0. It included the five complete modules above plus 15 selected sibling Q&A, structured-analysis, and claim-verification recovery/continuation cases. One initial command invocation used the backend directory as its working directory while also passing `--project backend`; uv exited 2 before test collection because that resolved to `backend/backend`. The corrected repository-root invocation shown above was the D1 regression result.

Post-correction D2 complete ownership and scheduler modules:

```bash
UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q \
  backend/tests/test_synthesis_logical_ownership.py \
  backend/tests/test_research_scheduler.py
```

Final result after all D2 test additions: **91 passed in 34.68 seconds**; 0 failures, 0 skipped, 0 warnings; exit code 0. This includes the actual cancel/revoke interleavings and same-authorization continuation case.

Post-correction D2 shared-workflow accounting and sibling compatibility selection:

```bash
UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q \
  backend/tests/test_verified_workflow.py::test_reservation_is_exact_idempotent_and_enforces_both_ceilings \
  backend/tests/test_verified_workflow.py::test_request_ceiling_and_concurrent_reservations_are_transactional \
  backend/tests/test_verified_workflow.py::test_reservation_and_counter_update_roll_back_atomically \
  backend/tests/test_verified_workflow.py::test_unattached_unused_reservation_is_released_from_durable_state \
  backend/tests/test_verified_workflow.py::test_two_scheduler_managed_children_share_request_ceiling_and_recover_idempotently \
  backend/tests/test_verified_workflow.py::test_unknown_workflow_child_recovery_retains_charge_and_never_replays \
  backend/tests/test_verified_workflow.py::test_workflow_managed_scheduler_dispatch_binds_attempt_and_reconciles \
  backend/tests/test_verified_workflow.py::test_token_ceiling_counts_reconciled_usage_across_distinct_child_authorizations \
  backend/tests/test_verified_workflow.py::test_unknown_remote_outcome_keeps_request_and_token_charge \
  backend/tests/test_verified_workflow.py::test_workflow_completion_reconciliation_is_idempotent \
  backend/tests/test_verified_qa.py::test_new_v2_generation_claim_and_relationship_verification_with_progressive_authorization \
  backend/tests/test_verified_qa.py::test_denied_claim_authorization_preserves_grounded_answer_and_allows_continuation \
  backend/tests/test_verified_qa.py::test_recovery_of_completed_unassociated_child_results_and_pending_operations \
  backend/tests/test_verified_qa.py::test_unknown_remote_outcomes_never_automatically_redispatched \
  backend/tests/test_verified_qa.py::test_verified_qa_expiry_zero_release_observability_and_exact_unknown_attempt_ownership \
  backend/tests/test_verified_analysis.py::test_new_analysis_claim_verification_and_finalization_with_progressive_authorization \
  backend/tests/test_verified_analysis.py::test_claim_authorization_denial_preserves_completed_analysis_and_allows_continuation \
  backend/tests/test_verified_analysis.py::test_cumulative_token_and_request_attempt_budget_enforcement \
  backend/tests/test_verified_analysis.py::test_recovery_of_completed_unassociated_analysis_and_claim_results_without_transport \
  backend/tests/test_verified_analysis.py::test_unknown_remote_outcomes_are_never_automatically_redispatched \
  backend/tests/test_typed_research_inference.py::test_failed_unknown_attempt_charges_reliable_usage_above_estimate
```

Result: **21 passed in 196.29 seconds**; 0 failures, 0 skipped, 0 warnings; exit code 0. No test node was duplicated across the two post-correction commands. During development, two focused attempts each reported 3 failed / 1 passed (2.73 seconds and 2.56 seconds, exit 1); a later continuation assertion reported 1 failed (1.03 seconds, exit 1). These were test-harness defects: the fixture scheduler uses a separate persistence wrapper over the same database, and completed-stage accounting uses actual provider usage rather than the original estimate. The hook and assertions were corrected. Subsequent focused checks passed (7 in 4.40 seconds, 1 in 0.98 seconds, and 2 in 1.49 seconds; all exit 0), followed by the final 91-test complete-module run above. No full 184-test combined or full backend run was repeated.

## Files and limits

Accumulated production changes are confined to `backend/src/scholarlens/storage/research.py`; no change was needed in `core/research_scheduler.py`. Tests are in `backend/tests/test_synthesis_logical_ownership.py` and the four scheduler assertions in `backend/tests/test_research_scheduler.py`. `docs/phase6-architecture.md` records the A–C boundary and lifecycle. This report is the D1 closeout artifact. Schema remains v9.

The future coordinator must invoke eligible reservation release where appropriate and still needs progressive authorization, recovery decisions, complete synthesis coverage reporting, and relationship coordination. Attempted logical work is not automatically replayed. Previously persisted inconsistent terminal operations with pending stages are not automatically repaired. Scientific finalization and empirical scientific evaluation remain out of scope. The targeted independent re-audit of D2 is pending; full backend regression was not run.
