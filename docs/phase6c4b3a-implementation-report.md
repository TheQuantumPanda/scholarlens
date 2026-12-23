# Phase 6C.4b.3a transactional relationship ownership

## Scope and status

This checkpoint extends the existing schema-v9 synthesis logical-ownership and dispatch-start transactions to relationship verification. It does not add relationship coordination, a scheduler, persistence schema, retry behavior, or scientific finalization. The checkpoint is implemented and focused regressions pass; independent acceptance is pending. It is not committed.

## Initial state and baseline reproductions

- Initial branch: `feat/v2-phase6c-research-synthesis`.
- Initial HEAD: `893061aabc28727e3ec188cca9c9ac979d2ce8f4`.
- Initial working tree: clean.
- SQLite `SCHEMA_VERSION`: 9.

Tests used a synthetic persisted synthesis, authoritative proposition registration, authoritatively reopened supported claim results, the existing relationship planner and workflow, and mocked Groq transport.

Before the production correction, the reservation regression failed because a distinct reservation for the same registered canonical relationship candidate was accepted (`DID NOT RAISE ResearchPersistenceConflict`). Before dispatch correction, injecting a conflicting durable relationship reservation immediately before dispatch still let the valid relationship operation complete. Inspection confirmed that `checkpoint_dispatch_start` excluded `relationship_verification` from the workflow-managed synthesis role gate, so the operation did not receive the synthesis role, binding, and overlap revalidation applied to generation and claims. The observed behavior was a missing dispatch ownership check rather than the predicted `KeyError`; the correction follows the actual execution path.

Baseline reproduction commands, run with the production source temporarily restored to the requested HEAD implementation and then restored to the correction:

```text
UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q backend/tests/test_synthesis_logical_ownership.py::test_synthesis_relationship_reservations_are_candidate_scoped_and_transactional backend/tests/test_synthesis_logical_ownership.py::test_valid_synthesis_relationship_dispatch_uses_registered_contract_and_scheduler
UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q backend/tests/test_synthesis_logical_ownership.py::test_synthesis_relationship_dispatch_rechecks_conflict_before_transport
```

The first command showed the duplicate reservation was accepted (and the separate valid-dispatch case at that point was additionally blocked by the preexisting scheduler lease in the fixture). The second showed the conflict-injection case completed instead of being rejected before transport.

## Production correction

Only `backend/src/scholarlens/storage/research.py` changed in production.

`_validate_synthesis_logical_ownership_in_tx` now applies candidate overlap ownership to both `claim_verification` and `relationship_verification`. Relationship work uses canonical registered candidate IDs. Each requested relationship candidate must be nonempty, a 64-character lowercase hex identity, and registered in `research_workflow_relationship_candidates` under this exact workspace and workflow. Persisted relationship reservations are revalidated for candidate identity, uniqueness across stages, and registration before their ownership state is trusted. This preserves role isolation and the existing per-stage handling for active, attached, attempted, associated, unknown, completed, released, and safely released work.

The attachment path now requires nonempty candidate membership for relationship stages. It already validates the exact workflow/reservation, relationship role, compatible `relationship_verification:v1:` purpose, ordered paper scope, stage set, request and payload identities, and invokes the shared ownership helper inside its existing transaction. Registered candidate validation therefore also applies at attachment. A rejected attachment leaves the operation/authorization insert and workflow accounting changes rolled back.

The dispatch-start workflow gate now includes `relationship_verification`. Its role mapping uses the established `multimodal-relationship-plan-v2` workflow contract and `relationship_verification:v1:` purpose. It revalidates exact reservation, operation, role, scope, stages, candidate IDs, request and payload identities, and cross-reservation ownership before attempt/accounting commit. The existing generic checkpoint additionally binds the request, payload, accounting identity, and reserved token amount. A rejection rolls back before transport.

No scheduler or release/recovery code changed. No schema migration was made.

## Transaction and lifecycle evidence

| Lifecycle case | Result and evidence |
|---|---|
| Duplicate reservations and partial overlap | Rejected transactionally by canonical relationship candidate ID. Independent candidates remain reservable. A second `ResearchPersistence` instance against the same repository observes the same durable conflict. |
| Same reservation ID and exact content | Existing exact-idempotent reservation behavior remains. Conflicting content remains rejected by the existing reservation identity check. |
| Claim/relationship isolation | Same candidate identity in the different role does not create a cross-role conflict. |
| Active, unattached, attached pending | Candidate overlap remains protected. An unattached reservation can be released by the shared API; after safe release, the same relationship candidate can be reserved again. |
| In-flight, unknown, invalid attempted, completed scientific verdict | Attempted relationship stages remain protected across all outcomes; a new reservation for the candidate is rejected. |
| Completed durable response awaiting application persistence | Candidate remains protected after the completed remote response. Recovery persists and associates the result without a second provider call; ownership remains with the original reservation. |
| Persisted result association | A valid result is associated to its original relationship reservation and operation. Repeated recovery uses the same durable operation and result identities. |
| Terminal zero-attempt attached stage | Existing terminal release returns only that stage’s unused tokens and request reservation. The candidate can then be reserved under a new explicit reservation. |
| Partial terminal release | The shared helper evaluates attempted and unattempted stages individually. Existing claim-stage regressions continue to cover partial release and attempted-charge preservation. Relationship ownership is checked against the same durable stage lifecycle. |
| Malformed or contradictory binding | Empty or unregistered candidate membership is rejected. Malformed durable candidate/role bindings fail before attempt creation and transport. |

Unknown outcomes retain conservative charges. Attempted work is not automatically retried. No historical repair is performed. The existing dispatch-abort accounting behavior is unchanged.

## Regression coverage

New cases in `backend/tests/test_synthesis_logical_ownership.py` use real SQLite transactions, registered synthesis relationship candidates, supported premise results, the relationship workflow, and mocked transport. They cover candidate overlap, distinct persistence instances, independent candidates, idempotence, role isolation, malformed membership, attachment rollback, dispatch conflict rejection, valid authorized dispatch, unknown/invalid/completed results, durable-response recovery, and safe terminal release.

The prior compatibility test in `backend/tests/test_verified_synthesis_inventory.py` used an empty relationship stage with fabricated request identities. That stage is no longer a valid relationship reservation. The test now creates and registers an authoritative candidate from supported persisted premise results and reserves its exact relationship-plan stage, preserving the intended claim/relationship role compatibility assertion.

## Verification

All commands used locked offline uv execution. No full backend suite was run.

### Run A — complete logical-ownership module

Command:

```text
UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q backend/tests/test_synthesis_logical_ownership.py
```

Implementation-agent result: **58 passed, 0 failed, 0 skipped in 491.53s**, exit code 0. No warnings were reported.

Independent audit result: **58 passed in 481.15s**. See the independent verification section below.

### Run B — relationship and synthesis inventory integration

The initial selected command was:

```text
UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q backend/tests/test_relationship_verification.py::test_sqlite_supported_premises_prepare_groq_request_and_validate_canonical_response backend/tests/test_relationship_verification.py::test_relationship_consent_denial_expiry_mismatch_and_disabled_dispatch backend/tests/test_relationship_verification.py::test_atomic_rollback_invalid_response_diagnostic_and_partial_batch_recovery backend/tests/test_relationship_verification.py::test_relationship_recovery_unknown_outcome_cancellation_and_continuation backend/tests/test_verified_synthesis_inventory.py::test_synthesis_claim_and_relationship_reservation_compatibility backend/tests/test_verified_synthesis_inventory.py::test_synthesis_reservation_rejects_incompatible_workflows_roles_versions_and_purposes backend/tests/test_verified_synthesis_inventory.py::test_proposition_identity_derivation_and_outcome_validation
```

Implementation-agent result: **6 passed, 1 failed in 601.43s**, exit code 1. The sole failure was the compatibility test’s outdated empty-candidate fixture. That test was corrected as described above and rerun:

```text
UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q backend/tests/test_verified_synthesis_inventory.py::test_synthesis_claim_and_relationship_reservation_compatibility
```

Result: **1 passed in 11.44s**, exit code 0. The other six selected tests passed in the initial Run B command. The selection covered supported-premise relationship preparation/validation, consent denial and expiry, atomic invalid-response/recovery behavior, unknown-outcome/cancellation/continuation recovery, incompatible role/version/purpose rejection, and authoritative proposition derivation/registration.

The initial focused regression also included an interrupted attempt during a server restart; that run is excluded from all completed totals. The completed rerun is the evidence above.

### Run C — existing synthesis coordinator compatibility

Selected tests: duplicate generation protection; denied claim authorization and later continuation; completed unassociated child recovery; zero-attempt claim release; unknown claim charge preservation; cumulative token ceiling.

Implementation-agent result: **6 passed in 28.20s**, exit code 0. No warnings were reported.

Independent audit result: **6 passed in 25.69s**.

### Relationship-specific ownership selection

Command:

```text
UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q backend/tests/test_synthesis_logical_ownership.py -k 'relationship'
```

Result: **14 passed, 44 deselected in 469.92s**, exit code 0.

## Independent acceptance audit

**Verdict: APPROVED WITH NON-BLOCKING LIMITATIONS.** Zero confirmed production defects. All audit boundaries passed. The auditor accepted production changes confined to `storage/research.py`, schema v9 unchanged, and the modified synthesis inventory fixture as justified and preserving its original role-compatibility test intent.

Independent verification was executed separately from the implementation-agent results:

1. Complete ownership module: **58 passed in 481.15 seconds**.
2. Focused relationship, synthesis inventory, and shared infrastructure regression: **11 passed in 783.51 seconds**.
3. Synthesis coordinator compatibility: **6 passed in 25.69 seconds**.
4. Completed pytest total: **75 passed, zero failures, skips, or warnings**.
5. Isolated temporary-SQLite verification: **two cases passed in approximately 68 seconds**, exit code 0.
6. Compileall, tracked and untracked whitespace checks, and final-newline checks passed.

The independently established original dispatch behavior was a bypass: the synthesis-specific dispatch outer conditional excluded `relationship_verification`, so the missing relationship role-contract dictionary entry was unreachable. Generic accounting and dispatch could proceed despite competing relationship ownership. The original behavior was not a reproduced `KeyError`. The correction extends the outer conditional, exact role-contract mapping, and candidate-membership validation.

### Static checks

Compileall command:

```text
UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline python -m compileall -q backend/src/scholarlens/storage/research.py backend/tests/test_synthesis_logical_ownership.py backend/tests/test_verified_synthesis_inventory.py
```

Result: exit code 0. `git diff --check` reported no whitespace errors. All five changed files have final newlines.

## Changed files

- `backend/src/scholarlens/storage/research.py`
- `backend/tests/test_synthesis_logical_ownership.py`
- `backend/tests/test_verified_synthesis_inventory.py` (updated the directly affected empty-stage fixture)
- `docs/phase6-architecture.md`
- `docs/phase6c4b3a-implementation-report.md`

## Deferred scope and limitations

- Phase 6C.4b.3b relationship coordinator work remains deferred: proposition coverage, explicit `verify_relationships()`, candidate deduplication/mappings, cumulative relationship accounting coordination, reconciliation, and `recover_child` integration.
- The optional relationship continuation flag on `verify_existing()` remains deferred.
- Preserve the three 6C.4b.2b regression gaps for Phase 6C.4b.4: grounded-generation association-failure injection; combined partial recovery followed by explicit continuation; and direct `topic=None` preparation/execution coverage.
- Deterministic synthesis classification and finalization remain Phase 6C.4c work.
- Mocked provider transport does not establish scientific accuracy.
- Dedicated relationship-specific partial terminal release coverage is absent from the repository suite; this behavior was independently verified with isolated SQLite.
- Attached-pending relationship reservation rejection was independently verified with isolated SQLite.
- Dedicated mid-transport relationship overlap regression remains deferred to Phase 6C.4b.4.
- Persisted-but-unassociated relationship ownership needs coordinator-level recovery coverage in Phase 6C.4b.3b.
- Multiple original propositions mapping to one canonical candidate need dedicated coordinator coverage in Phase 6C.4b.3b.
- Relationship-specific partial release should receive dedicated regression coverage in Phase 6C.4b.3b or 6C.4b.4.
- A preexisting corrupted competing reservation with empty candidate IDs is not explicitly rejected by the ownership helper. This is accepted as non-blocking because it owns no candidates and corrected reservation, attachment, and dispatch paths reject empty membership.
- The three 6C.4b.2b regression gaps remain assigned to Phase 6C.4b.4.
- Mocked transport does not establish scientific accuracy; semantic accuracy is unmeasured, and the full backend regression remains deferred.
