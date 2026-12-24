# Phase 6C.4b.3b relationship coordinator acceptance report

## Scope and repository state

The initial repository matched branch `feat/v2-phase6c-research-synthesis`, HEAD `31e76a1a1138c5215d6b80d94b9ce96f5ffdca3d`, and SQLite schema v9. The worktree already contained the accumulated changes in the coordinator module, both coordinator/inventory test modules, and `docs/phase6-architecture.md`; this report was already untracked. The final branch and HEAD are unchanged. The same five files remain the complete changed-file inventory. No Git metadata or file contents were staged, committed, pushed, merged, rebased, or otherwise changed through Git.

This pass completed the required coordinator integration evidence. It did not redesign the architecture, change shared production infrastructure, change schema v9, perform live inference, access credentials, or begin Phase 6C.4b.4. Provider transport in these coordinator tests is mocked; scientific semantic accuracy is not measured. Independent review remains pending.

The prior reported module increase from 40 to 43 passing tests came from these three relationship coordinator tests:

- `test_relationship_coordinator_uses_separate_authorization_and_associates_exact_result`
- `test_relationship_denial_is_visible_and_later_explicit_call_executes_once`
- `test_relationship_persisted_result_association_failure_recovers_without_redispatch`

The original acceptance pass extended the first and third tests and added the focused tests listed below. Its complete-module result was 55 passing cases; the correction-pass complete-module result is recorded under the current verification section below.

## L1-L12 evidence before this acceptance pass

| Group | Before-pass classification | Exact evidence and gap at that checkpoint |
| --- | --- | --- |
| L1 | Partially established by coordinator integration tests | `test_relationship_coordinator_uses_separate_authorization_and_associates_exact_result` proved separate authorization and exact result association, but did not assert the full reserved/consumed cumulative accounting or zero-capacity no-work boundary. |
| L2 | Partially established by shared tests | Inventory and claim workflow tests covered individual premise states, but no coordinator fixture combined supported, unsupported, insufficient, unattempted, and operationally unresolved premises while preserving every original proposition. |
| L3 | Missing coordinator integration evidence | Exact proposition membership was tested in shared inventory code; there was no coordinator test constructing distinct original proposition IDs that canonically deduplicate through persisted claims. |
| L4 | Established by coordinator integration tests | `test_relationship_denial_is_visible_and_later_explicit_call_executes_once` covered denial, no denied transport, and a later explicit call. |
| L5 | Partially established by coordinator and shared infrastructure tests | Coordinator tests covered ordinary success and zero/negative invocation caps; cumulative request/token exhaustion, exact charges, and interaction with eligible inventory were missing at the coordinator boundary. |
| L6 | Partially established by coordinator and shared infrastructure tests | Repeated successful invocation and shared ownership safeguards existed. Coordinator-level invalid and unknown response protection and repeat-call behavior were missing. |
| L7 | Missing coordinator integration evidence | Shared workflow recovery tests existed, but no injected coordinator failure after the relationship response had become durable and before its application result was saved. |
| L8 | Partially established by coordinator integration tests | `test_relationship_persisted_result_association_failure_recovers_without_redispatch` already injected an association failure and recovered; it lacked the complete competing-reservation, exact ownership, reconstructed coverage, and accounting assertions required here. |
| L9 | Partially established by shared infrastructure tests | Shared ownership/recovery tests protected attempted work, but the coordinator had no integration evidence for active/recoverable ownership and invalid/unknown repeat calls. |
| L10 | Explicitly permitted deferral | Existing shared stage-release tests covered release mechanics. The original prompt allowed deferring the dedicated coordinator regression if its required multi-stage fixture was materially unsuitable; this pass investigated and documented the exact fixture limit below. |
| L11 | Partially established by shared infrastructure tests | Relationship workflow recovery covered passive recovery and explicit continuation, but the coordinator’s `recover_child` path had no identity-preservation integration case. |
| L12 | Partially established by existing coordinator tests | Generation-only and claim-only compatibility and constructor dependency checks existed. Historical parent relationship execution, separate authorization, and cross-workflow result isolation were missing. |

## Acceptance evidence completed

| Group | Final classification | Exact test functions and assertions |
| --- | --- | --- |
| L1 | Established by coordinator integration tests | `test_relationship_coordinator_uses_separate_authorization_and_associates_exact_result` now proves zero request cap causes no consent, reservation, or transport; a later explicit call succeeds once; generation, claim, and relationship request attempts total exactly three; workflow reservations return to zero; consumed tokens equal reliable provider usage or conservative attempt estimates; and the relationship reservation binds the exact result. |
| L2 | Established by coordinator integration tests | `test_mixed_supported_unsupported_and_insufficient_premises_preserve_complete_blocked_coverage` leaves one proposition eligible while a second has independent unsupported and insufficient premises. It checks original proposition order and IDs, premise finding/candidate/result order, saved scientific verdicts and justifications, operational completion, intact conditions/limitations, no blocked relationship result/verdict, and dispatch only for the eligible proposition. `test_unattempted_premises_and_empty_inventory_create_no_relationship_authorization` checks capacity-limited unattempted claims, no relationship consent/reservation/transport, and an empty proposition inventory. `test_unresolved_claim_outcomes_block_relationship_execution_without_verdict` covers invalid and unknown claim responses without a relationship request or verdict. |
| L3 | Established by coordinator integration and inventory tests | `test_equivalent_original_propositions_deduplicate_candidate_and_keep_every_mapping` builds three authoritative persisted propositions with distinct original IDs; two share the existing canonical identity derived from the same persisted ordered premise results. It checks one canonical candidate/result for the equivalent pair, one result for the distinct candidate, two registered candidates, one associated result per candidate, all three original mappings, deterministic reconstruction, and no extra inference or charges on repeat invocation. The dry planner also confirms the two unique candidates fit one normal-capacity batch. Existing `test_synthesis_claim_and_relationship_reservation_compatibility` continues to reject altered premise order. |
| L4 | Established by coordinator integration tests | `test_relationship_denial_is_visible_and_later_explicit_call_executes_once` retains authorization denial as operational state, emits no relationship transport, and executes exactly once after a later explicit call without regenerating synthesis. |
| L5 | Established by coordinator and shared planner/recovery tests | `test_relationship_coordinator_uses_separate_authorization_and_associates_exact_result` covers explicit zero, negative pre-mutation rejection, positive cap, exact cumulative request/token accounting, and later explicit execution of work left unattempted by the zero-cap call. `test_exhausted_cumulative_request_capacity_prevents_relationship_consent` proves generation and claims exhaust request capacity without relationship consent/reservation/transport. `test_exhausted_cumulative_request_and_token_capacity_prevents_relationship_consent` uses authoritative claim results and provider-reported usage equal to their exact reservation to exhaust token capacity while keeping premises scientifically supported; coverage is capacity limited, not insufficient evidence. The mixed-premise test establishes partial eligibility. Run C also exercised shared capacity-limited candidate isolation and explicit continuation. |
| L6 | Established by coordinator integration tests | `test_invalid_and_unknown_relationship_responses_remain_operational_and_protected` injects invalid application output and unknown transport outcomes. It checks diagnostics remain operational, no scientific relationship verdict is fabricated, exact attempts/charges remain, attempted candidates stay protected, and repeat invocation causes no transport or charging. |
| L7 | Established by coordinator integration tests | `test_relationship_durable_response_persistence_failure_recovers_through_coordinator` injects an actual `save_result_bundles` failure after the scheduler response checkpoint. Before recovery it checks the durable response and attempt exist but no application result or verdict exists. A competing reservation is rejected. Default recovery and repeated recovery persist/associate the original result, preserve exact accounting, and perform no additional transport. |
| L8 | Established by coordinator integration tests | `test_relationship_persisted_result_association_failure_recovers_without_redispatch` injects a real failure in `associate_verified_workflow_result` after valid application persistence. It checks the result exists with the expected association absent, exact original reservation/operation/stage/attempt ownership, blocked competing reservation, exact result identity after recovery, idempotent association and coverage, and unchanged attempts/charges through repeated recovery. |
| L9 | Established by coordinator integration tests | The L6 test above also checks no replan after invalid/unknown attempts. `test_relationship_default_recovery_is_non_dispatching_and_explicit_continuation_keeps_ownership` verifies active authorized pending work survives default recovery without a new reservation or dispatch. |
| L10 | Explicitly permitted deferral with evidence | The authoritative coordinator fixture has three original propositions but two unique canonical candidates. `plan_relationship_batches` produces one stage for both under the fixture’s normal limits. The synthesis response contract permits at most 15 propositions, and relationship batches permit at most 15 candidates. Forcing the dedicated attempted-completed plus terminal-skipped multi-stage boundary through this fixture would require independent high-volume evidence payloads or different capacity fixtures so individually valid candidates split across stages. That fixture is materially outside the small two-paper text fixture used for this checkpoint. Existing `test_partially_attempted_release_only_releases_unattempted_stage` establishes shared stage-level release behavior. Only this specific regression remains for 6C.4b.4, as permitted by the original prompt. |
| L11 | Established by coordinator and shared workflow tests | `test_relationship_default_recovery_is_non_dispatching_and_explicit_continuation_keeps_ownership` checks default no-transport recovery, explicit continuation under the same authorization/reservation/operation/stage, one completed result, exact request accounting, and no replay on repeated continuation. Run C’s `test_relationship_recovery_unknown_outcome_cancellation_and_continuation` also checks completed-stage preservation and passive versus explicit continuation at the shared workflow boundary. |
| L12 | Established by coordinator integration tests | `test_historical_parent_requires_explicit_claim_and_relationship_authorization` opens an existing parent through `start_existing`, proves opening performs no generation/claim/relationship inference, explicitly verifies premise claims, then requires separate relationship consent/invocation and correct current workflow association/accounting. It creates a second persisted parent and workflow to prove no relationship-result reuse across workflows. The same test constructs an incompatible relationship dependency and confirms rejection before ledger mutation. Existing generation-only and claim-only coordinator tests remain in the full Run A module. |

## Production corrections justified by acceptance tests

Corrections remain confined to `backend/src/scholarlens/core/verified_synthesis.py`:

- Added a coordinator-local resolution path over all matching reservation/stage records. It validates workflow role, authorization, reservation and stage ownership; unique exact active or attempted stage evidence wins over terminal zero-attempt history; contradictory active or attempted owners fail closed.
- Reused one resolution mechanism for finding coverage, relationship premise coverage, relationship candidate coverage, and diagnostic attribution. Historical outcome rows stay write-once. Associated authoritative scientific results retain precedence.
- Preserved `awaiting_persistence` and added `awaiting_association` as distinct operational states. Neither can advance the relationship completion checkpoint.
- Added cleanup attempts around relationship association failures in direct execution and recovery/reconciliation paths. Existing cleanup failures are attached to the primary exception as notes; no attempted charges are refunded.
- Removed the unused premise-row construction and duplicate reservation scan from `verify_relationships` without removing authoritative premise membership or support checks.
- Corrected the stale module docstring. The prior `SynthesisPremiseCoverage.scientific_reason` authoritative justification addition remains in place.

No shared production module required a change.

## Verification

All pytest runs used locked offline execution from the repository root.

- **Run A final:** `time env UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q backend/tests/test_verified_synthesis.py` — **55 passed, 0 failed, 0 skipped**, **1009.16s / 16m49.16s**, no warnings, exit **0**.
- **Run A earlier development attempt:** the same command completed with **54 passed, 1 failed, 0 skipped** in **931.38s**, exit **1**. The only failure was a test assertion confusing two logical candidate requests with one transport batch. The assertion was corrected; the final Run A above reran the entire module.
- **Run B:** `time env UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q backend/tests/test_verified_synthesis_inventory.py::test_authoritative_synthesis_candidates_preserve_content_and_stable_reopening backend/tests/test_verified_synthesis_inventory.py::test_synthesis_claim_and_relationship_reservation_compatibility backend/tests/test_verified_synthesis_inventory.py::test_r2_direct_persistence_registration_enforces_authoritative_synthesis_membership` — **3 passed, 0 failed, 0 skipped**, **71.00s**, no warnings, exit **0**.
- **Run C:** `time env UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q backend/tests/test_relationship_verification.py::test_capacity_limited_multimodal_relationship_does_not_block_text_relationship backend/tests/test_relationship_verification.py::test_relationship_recovery_unknown_outcome_cancellation_and_continuation` — **2 passed, 0 failed, 0 skipped**, **338.28s / 5m38.28s**, no warnings, exit **0**.
- **Run D compile:** `UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline python -m compileall -q backend/src/scholarlens/core/verified_synthesis.py backend/tests/test_verified_synthesis.py backend/tests/test_verified_synthesis_inventory.py` — exit **0**.
- **Run D whitespace:** `git diff --check` — exit **0**. A Python scan of all five changed files confirmed final newlines and no trailing spaces or tabs — exit **0**.

The Run A count is the only count of coordinator module cases; Run B and C are targeted checks of existing independent suites and are not added to it. The full backend suite was not run. Earlier Phase 6C.4b.3b verification results remain historical evidence and are not counted as tests run in this acceptance pass.

## Changed-file inventory

- `backend/src/scholarlens/core/verified_synthesis.py`
- `backend/tests/test_verified_synthesis.py`
- `backend/tests/test_verified_synthesis_inventory.py`
- `docs/phase6-architecture.md` (existing status reference remains accurate; independent review is pending)
- `docs/phase6c4b3b-implementation-report.md`

## Remaining limitations and review readiness

The dedicated coordinator multi-stage terminal relationship release regression described under L10 is the only permitted 6C.4b.3b acceptance deferral. Grounded-generation association-failure injection, combined partial claim recovery followed by explicit continuation, direct coordinator `topic=None`, dedicated mid-transport overlap, integration audit/closeout, and scientific finalization remain in their previously assigned later phases. Scientific finalization remains in 6C.4c.

The mandatory coordinator acceptance groups L1-L9, L11, and L12 now have concrete integration evidence. This checkpoint is ready for independent review; it has not been independently accepted.

## Independent audit correction pass

The subsequent independent audit verdict was **CHANGES REQUIRED**. Its reported independent verification was 55 coordinator tests in 1043.91s and 10 focused supporting tests in 594.83s, with zero failures, skips, or warnings. The audit accepted the coordinator architecture and the previously reported eligibility, deduplication, authorization, accounting, recovery, continuation, and historical isolation evidence. It identified operational state-resolution findings F1–F4. The independent reproduction details below are the audit's temporary-SQLite observations; those pre-correction scenarios were not rerun against an archived copy of this accumulated implementation before editing.

### Findings and corrections

| Finding | Root cause | Correction and evidence |
| --- | --- | --- |
| F1: reservation shadowing | Relationship state used `setdefault`; premise state stopped at the first reservation. Safe terminal release retains a completed reservation row, so older zero-attempt history can coexist with later exact execution. | `VerifiedSynthesisWorkflow._resolve_candidate_state` now inspects every matching reservation, validates operation/authorization/stage ownership, and selects only unique attempted or active stage evidence. Multiple attempted/active owners raise instead of choosing arbitrarily. `test_released_zero_attempt_relationship_reservation_does_not_shadow_later_invalid_attempt` and the two `test_later_invalid_claim_execution_supersedes_pre_dispatch_limitation_consistently` parameter cases exercise relationship and claim sequences. |
| F2: obsolete pre-dispatch outcome | Finding coverage previously preferred immutable candidate-outcome rows over later execution evidence. | Historical rows remain unchanged. Current coverage gives exact active/attempted reservation-stage evidence precedence, while associated scientific results remain first. Both pre-dispatch states are covered by `test_later_invalid_claim_execution_supersedes_pre_dispatch_limitation_consistently`. |
| F3: finding/premise inconsistency | Findings, relationship premises, and relationship candidates used separate fallback logic. | All three views call the same coordinator-local resolver; invalid response diagnostics are found only through the exact attempted stage. The same parameterized test compares immediate findings with later premise coverage and reconstruction, including diagnostic identity and absence of a scientific verdict. |
| F4: operation-wide stage attribution | Relationship state used operation state for each attempted stage; operation-wide `outcome_unknown` could mislabel a different completed stage. | The resolver uses each candidate's exact bound stage, its attempts, stage result, and diagnostic. `test_claim_candidate_state_uses_its_exact_stage_when_invalid_stage_halts_later_stage` establishes a two-stage persisted operation with an invalid completed first stage and an active pending second stage. A same-operation invalid-completed plus later-unknown fixture could not be produced through either existing workflow: both `VerificationWorkflow` and `RelationshipVerificationWorkflow` halt after a non-completed batch, so a later stage remains pending and is terminalized without dispatch. The required exact F4 mixed invalid/unknown regression remains a concrete limitation for re-audit; it is not claimed as completed. |

The independent audit's F1–F3 baseline observations were: a later invalid relationship response was reported as unattempted; a later invalid claim response was hidden by an earlier limitation; and finding/premise views disagreed for the same invalid claim diagnostic. The corresponding correction-pass regressions pass after the changes. Source inspection of `verification_workflow.py` and `relationship_workflow.py` confirms that each execute loop halts when a batch result is not `completed`; the local multi-stage regression therefore asserts the reachable invalid-plus-pending lifecycle. The second-stage unknown path remains separately covered by the existing claim and relationship unknown-outcome tests, but those tests do not satisfy the audit's combined same-operation F4 condition.

### Additional audit observations

- C1: removed unused premise-row construction and redundant claim reservation scans from `verify_relationships`; authoritative candidate membership and supported-result checks remain.
- C2: `awaiting_persistence` and `awaiting_association` now remain distinct operational states and are excluded from terminal relationship checkpoint advancement.
- C3: relationship association failures in direct execution, reconciliation, and `recover_child` attempt existing eligible-capacity cleanup while re-raising the primary exception; cleanup errors are attached as exception notes by the existing release helper. Attempted charges are not refunded.
- C4: corrected the module docstring; scientific synthesis finalization remains outside this module.

### Corrected state policy

The coordinator-local resolver is read-only and uses the existing persistence and scheduler contracts. It binds candidate evidence to the current workspace/workflow/role, validates reservation authorization and stage membership, checks every matching reservation, preserves write-once outcome rows, and rejects contradictory attempted or active ownership. Unique later active or attempted stage evidence supersedes terminal zero-attempt history and unbound pre-dispatch outcomes for current coverage. Associated authoritative claim and relationship results remain scientific-result authority. Invalid diagnostics, durable responses awaiting persistence, valid persisted results awaiting association, unknown outcomes, pending work, and terminal unattempted stages remain distinct; none produces a fabricated scientific verdict. Coverage reconstruction does not dispatch inference.

The production changes are confined to `backend/src/scholarlens/core/verified_synthesis.py`. No shared infrastructure, schema, API, dependency, configuration, or Git metadata changed. Independent re-audit remains pending, and readiness for independent review is withheld until F4's exact combined-stage regression is established.

### Correction-pass verification

All pytest commands used locked offline execution from the repository root.

- **Run A:** `UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q backend/tests/test_verified_synthesis.py` — **58 passed, 0 failed, 0 skipped**, **1106.64s / 18m26.64s**, no warnings, exit **0**. This includes generation, claim, and relationship coordinator coverage. This is the module's 58 total cases, not 58 additional cases on top of the earlier 55.
- **Focused correction regressions:** the four collected cases for `test_later_invalid_claim_execution_supersedes_pre_dispatch_limitation_consistently` (two parameter values), `test_released_zero_attempt_relationship_reservation_does_not_shadow_later_invalid_attempt`, and `test_claim_candidate_state_uses_its_exact_stage_when_invalid_stage_halts_later_stage` first reported **3 passed, 1 failed** in **92.53s**. The remaining failure expected a later stage to be `not_attempted`; actual durable state was active `pending`. The assertion was corrected to the observed state. The corrected stage regression was then run directly: **1 passed, 0 failed, 0 skipped**, **3.67s**, no warnings, exit **0**. Run A above reran all four cases successfully.
- **Run B:** no inventory fixture or assertion was modified during this correction pass, so no separate inventory selection was run. Previously accumulated inventory-test changes remain in the five-file worktree.
- **Run C:** shared workflow and persistence production modules were not changed. Coordinator association, response recovery, ownership, accounting, and repeat-invocation boundaries were included in Run A; no separate shared-infrastructure selection was run.
- **Run D compile:** `UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline python -m compileall -q backend/src/scholarlens/core/verified_synthesis.py backend/tests/test_verified_synthesis.py backend/tests/test_verified_synthesis_inventory.py` — exit **0**.
- **Run D whitespace:** `git diff --check` — exit **0**.
- **Run D final newlines:** Python byte scan of all five changed files — **0 failures**, exit **0**.

No full backend suite was run. The complete-module result above is the only count for the coordinator module; targeted reruns are not added to it.

## Final independent re-audit and documentation closeout

The final focused independent re-audit verdict is **APPROVED WITH NON-BLOCKING LIMITATIONS**. The advisor accepts this verdict. All F1–F4 findings and C1–C4 observations are independently resolved. The corrected 58-test coordinator module was not independently rerun.

### Final F1–F4 dispositions

- **F1 — Reservation shadowing:** the resolver inspects every matching reservation, separates meaningful active/attempted evidence from obsolete terminal zero-attempt and released history, and rejects contradictory active or attempted ownership. Independent reproduction Cases 3 and 4 now report operational failure.
- **F2 — Obsolete pre-dispatch outcomes:** historical write-once capacity and authorization-denial outcomes are preserved unchanged. Later authoritative active or attempted execution supersedes those limitations in reconstructed coverage; associated scientific results retain highest precedence. Independent Case 1 now reports operational failure.
- **F3 — Coverage consistency:** finding, relationship premise, and relationship candidate coverage use the same coordinator-local resolver and diagnostic attribution. Independent Case 2 reports consistent operational failure in finding and premise coverage.
- **F4 — Stage-specific attribution:** state comes from the candidate's exact stage, attempt, result, diagnostic, and durable response evidence, not an unrelated operation-wide unknown state. After lifecycle clarification, the advisor revised the original exact combined-stage regression requirement. Both claim and relationship workflows halt on invalid application responses, including during explicit authorized continuation. The originally proposed invalid-completed-stage followed by later-unknown-stage history is unreachable through the established execution and continuation paths. This statement is limited to those paths; it does not claim that every persistence contract independently prohibits that history.

  Revised F4 acceptance is independently satisfied by the reachable multi-stage invalid/pending regression, exact stage attribution, independent source inspection of both role lifecycles, explicit claim continuation reproduction, defensive resolver inspection, and existing unknown-outcome coverage. Independent Case 5 recorded one total dispatch across initial execution and explicit continuation: stage 0 remained invalid and stage 1 was not attempted.

### Final C1–C4 dispositions

- **C1:** redundant unused proposition-input computation and reservation inspection removed; authoritative proposition membership and eligibility checks remain.
- **C2:** recoverable persistence/association states do not advance the advisory relationship completion checkpoint.
- **C3:** relationship association-failure cleanup preserves the primary exception and attempted ownership; no attempted charges are refunded.
- **C4:** module documentation correctly states that relationship coordination is implemented and scientific synthesis finalization remains deferred.

### Final verification history

These are distinct historical verification results and must not be summed as unique test coverage:

- **Original independent audit, before corrections:** 55 coordinator tests passed in **1043.91s**; 10 focused supporting tests passed in **594.83s**; zero failures, skips, or warnings. Verdict: **CHANGES REQUIRED**, with four operational state-resolution findings.
- **Codex corrected full coordinator regression:** **58 passed** in **1106.64s**; zero failures, skips, or warnings; exit **0**. The complete corrected module was not independently rerun.
- **Final independent focused re-audit:** **18 passed** in **772.04s**; zero failures, skips, or warnings; exit **0**.
- **Independent isolated SQLite reproductions:** Cases 1–5 passed their expected outcomes in **1m22s**; exit **0**. They resolved the original F1–F3 reproductions and established the explicit continuation restriction.
- **Independent static verification:** compileall on the three changed Python files passed; `git diff --check` passed; all five changed/untracked files passed whitespace and final-newline checks.

Transport in the coordinator tests was mocked. These results do not establish empirical scientific semantic accuracy.

### Remaining non-blocking limitations and 6C.4b.4 assignments

Phase 6C.4b.3b is independently accepted and ready for the user's manual commit. The following remain assigned to Phase 6C.4b.4:

1. Dedicated grounded-generation association-failure injection regression.
2. Combined partial claim recovery followed by explicit continuation regression.
3. Direct coordinator `topic=None` preparation/execution regression.
4. Dedicated mid-transport relationship overlap regression.
5. Dedicated multi-stage terminal relationship release coordinator regression (the existing L10 fixture limitation and permitted deferral).
6. Optional relationship dependency compatibility correction and regression. The reviewer noted that `_relationship_coverage` may call `_resolve_candidate_state` for a registered relationship candidate when the coordinator was constructed with `relationships=None`, potentially dereferencing `self.relationships.scheduler` and raising `AttributeError`. Normal relationship execution supplies the dependency. This limitation is not corrected here; 6C.4b.4 must establish intended behavior through source inspection and a focused regression.
7. Final synthesis integration audit and closeout.

Also deferred: the optional relationship-continuation flag on `verify_existing()`; deterministic scientific classification and synthesis finalization in 6C.4c; the full offline backend regression in 6C.4c closeout; empirical scientific semantic evaluation; and API/frontend integration in Phase 7. Phase 6C.4b.4 is not marked implemented or complete.
