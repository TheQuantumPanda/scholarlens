# Phase 6C.4b.4 implementation report

## Scope and baseline

This integration checkpoint uses the committed 6C.4b.3b baseline: branch `feat/v2-phase6c-research-synthesis`, HEAD `f39c00c5400cebb9a5edd47dc93ff489c0db4a87`, clean initial tree, SQLite schema v9. No Git metadata, schema, dependencies, configuration, credentials, V1 files, or external inference were changed. Provider transport in these regressions is mocked; semantic accuracy is not measured.

6C.4b.3b is independently accepted as **APPROVED WITH NON-BLOCKING LIMITATIONS**. The architecture opening status paragraph now reflects that accepted and documented checkpoint accurately.

## Integration acceptance

| Assignment | Executable evidence | Outcome |
| --- | --- | --- |
| I1 — Generation association interruption | `test_grounded_generation_association_failure_recovers_exact_result_without_replay` | Injects failure at actual parent association after a valid result is saved; recovers and repeatedly reopens the exact result with unchanged dispatch and accounting. |
| I2 — Partial claim recovery and continuation | `test_partial_multistage_checkpoint_recovery_associates_completed_stage_then_continues` | Interrupts Stage 0 application persistence, passively recovers without dispatch, then explicitly continues the original authorized pending stage and verifies durable associations and exact attempt accounting. |
| I3 — `topic=None` | `test_coordinator_topic_none_prepares_executes_and_reopens_exact_identity` | Preparation, workflow identity, persisted parent, historical reopening, and all selected paper/aspect positions preserve the absent topic. |
| I4 — In-flight ownership overlap | `test_relationship_overlap_is_rejected_while_mocked_transport_is_in_flight` | Event-gated transport proves the second canonical-candidate reservation conflicts while the original operation is in transport; original result and charge remain singular. |
| I5 — Multi-stage terminal release | `test_multistage_relationship_terminal_release_preserves_attempt_and_reuses_unattempted` | Legitimate evidence-capacity planning creates two stages; cancellation after the completed first stage retains its charge/ownership and releases only the unattempted stage. Repeated cleanup leaves the ledger unchanged. |
| I6 — Optional relationship dependency | `test_relationship_coverage_reopens_without_optional_execution_dependency` | Compares coverage from configured and dependency-free coordinators for registered pending and completed results; reopening adds no dispatch or charge. New relationship execution still returns the existing explicit dependency error. |

## Independent integration review

**Verdict: APPROVED WITH NON-BLOCKING LIMITATIONS.** The reviewer established I1–I7. Six named integration regressions independently passed in **271.25s**, with zero failures and warnings, exit 0. Independent collection confirmed **61 coordinator tests**. Compileall, diff checks, whitespace and final-newline checks passed. No blocking defects were found. This independent result is separate from implementation-agent verification below; overlapping executions are not counted as distinct test coverage.

The production correction remains narrowly scoped to I6.

### Accepted I6 limitation

When `relationships=None`, `_relationship_reservation_states` returns an empty mapping. For unresolved relationship reservations, operational state and diagnostic identity are correctly reconstructed through the shared scheduler, but the explanatory `limitations` tuple may omit the reservation reason.

The independent I6 regression covered capacity-limited work without a reservation and completed associated results, not an unresolved reservation row. Scientific verdicts, operational states, result identities, accounting, ownership and recovery are unaffected. Coverage equivalence is not claimed across every reservation history. The advisor recommends accepting this limitation without another correction cycle; revisit it only if finalization or application integration requires the missing explanatory reason.

## Production correction

Only `backend/src/scholarlens/core/verified_synthesis.py` changed in production. `_resolve_candidate_state()` and `_candidate_diagnostic_result()` now use the validated shared claim scheduler to read durable relationship attempt state when `relationships=None`. When the relationship workflow exists, its scheduler remains the source. Relationship execution and `recover_child()` dependency checks are unchanged; no inference or authorization is created during coverage reconstruction.

## Integration inspection

Focused source and regression inspection confirmed the existing boundaries remain connected: grounded synthesis persists and reopens its exact parent; inventory positions and findings are reconstructed from authoritative parent results; claim coordination retains separate authorization and durable association; relationship candidates are canonically registered and deduplicated; claim and relationship roles share scheduler accounting and transactional ownership; passive recovery and explicit pending continuation remain separate; and scientific verdicts remain distinct from operational state. No further production defect was demonstrated. Accepted F1–F4 and C1–C4 corrections remain in place.

## Verification

Commands use locked offline execution from the repository root.

- Run A — `UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q backend/tests/test_verified_synthesis.py::test_grounded_generation_association_failure_recovers_exact_result_without_replay backend/tests/test_verified_synthesis.py::test_partial_multistage_checkpoint_recovery_associates_completed_stage_then_continues backend/tests/test_verified_synthesis.py::test_coordinator_topic_none_prepares_executes_and_reopens_exact_identity backend/tests/test_verified_synthesis.py::test_relationship_coverage_reopens_without_optional_execution_dependency backend/tests/test_synthesis_logical_ownership.py::test_relationship_overlap_is_rejected_while_mocked_transport_is_in_flight backend/tests/test_synthesis_logical_ownership.py::test_multistage_relationship_terminal_release_preserves_attempt_and_reuses_unattempted`: **6 passed, 0 failed, 0 skipped, 0 warnings** in **254.35s**, exit 0.
- Run B — `UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q backend/tests/test_verified_synthesis.py`: **61 passed, 0 failed, 0 skipped, 0 warnings** in **1213.08s / 20:13.08**, exit 0.
- Run C — `UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q backend/tests/test_verified_synthesis_inventory.py::test_synthesis_claim_and_relationship_reservation_compatibility backend/tests/test_synthesis_logical_ownership.py::test_relationship_overlap_is_rejected_while_mocked_transport_is_in_flight backend/tests/test_synthesis_logical_ownership.py::test_multistage_relationship_terminal_release_preserves_attempt_and_reuses_unattempted`: **3 passed, 0 failed, 0 skipped, 0 warnings** in **188.96s**, exit 0.
- Static — compileall command above: exit 0 (0.10s). `git diff --check`: exit 0. Explicit whitespace and final-newline scan: 6 changed files, 0 findings, exit 0 (0.01s).

Independent verification is listed separately above and is not added to implementation-agent test totals.

The full backend suite was not run; it remains assigned to Phase 6C.4c closeout.

## Remaining limitations and review readiness

No empirical scientific semantic accuracy is established by mocked provider transport. This checkpoint is independently accepted with non-blocking limitations. Documentation closeout is complete pending the user's manual commit. Phase 6C.4c is next; its full offline backend regression remains assigned to that closeout.
