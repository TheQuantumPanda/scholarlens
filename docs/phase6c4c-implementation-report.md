# Phase 6C.4c implementation report

## Scope and baseline

One consolidated implementation checkpoint on `feat/v2-phase6c-research-synthesis`, initially clean at `38ee933305504451a593bac5caa25879cc372831`. The finalization schema remains SQLite v9. No Git metadata, dependencies, configuration, credentials, live inference, or V1 files changed.

## Approved decisions and implementation

D1–D2 extend `VerifiedFinalizationSnapshot` with `verified-finalization-synthesis-v1`. Existing QA and analysis contract versions, JSON fields, and digest inputs remain on their prior branches. D3 produces Consensus only from an explicit authoritative supported and eligible agreement with supported premises. D4 maps supported eligible disagreement and contradiction to Potential disagreement and retains the original relationship kind. D5 retains supported contextual-difference and superiority assessments without assigning those classifications. D6 requires an explicit authoritative insufficiency verdict. D7 permits grounded-only and partially verified results. D8–D9 reuse immutable revisions, atomic persistence, exact result dependencies, and schema v9. D10 leaves the accepted I6 explanatory limitation deferred. D11 was implemented as one checkpoint.

`build_verified_finalization()` reopens the exact associated grounded parent, original candidates, claim assessments, registered relationship candidates, and relationship assessments. It preserves every parent position and explicit relationship proposition, including propositions that share one canonical relationship result. Finding wording, conditions, limitations, citations, evidence, and relationship context remain available through the immutable parent and verification result dependencies. Synthesis snapshot data captures parent candidate identity, ordered aspects, optional topic, positions, original limitations, retrieval gaps and representation/capacity exclusions.

Scoped conclusions bind their exact source finding or proposition, participating finding and paper IDs, aspect, scientific scope, classification, and verification result. Unsupported, withheld, blocked, and operationally incomplete work remains in coverage without scientific promotion. Empty and grounded-only results use `unverified` semantic status unless an authoritative insufficiency conclusion exists. Pending persistence and association are captured separately while retaining exact execution evidence. No narrative generation, relationship discovery, or transitive inference was added.

`VerifiedSynthesisWorkflow` exposes explicit build, persist, and open entrypoints over the shared finalization functions. Incomplete synthesis snapshots leave workflow state `partial`, so later explicit verification remains possible. Persistence validates a rebuilt authoritative snapshot in the existing transaction, idempotently reuses an unchanged semantic identity, and creates a new immutable revision when coverage changes. Historical reopening validates the captured parent, propositions, assessments, pending work, dependencies, and derived classifications without inference or substitution from newer results.

## Acceptance evidence

The completed focused acceptance command was:

`UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q backend/tests/test_verified_synthesis.py::test_f1_f5_scoped_consensus_and_immutable_revisions backend/tests/test_verified_synthesis.py::test_f2_f3_relationship_classification backend/tests/test_verified_synthesis.py::test_f3_claim_insufficiency_and_blocked_proposition backend/tests/test_verified_synthesis.py::test_f4_grounded_only_and_empty_positions backend/tests/test_verified_synthesis.py::test_f6_finalization_rejects_forgery_omission_and_dependency_tampering backend/tests/test_verified_synthesis_inventory.py::test_synthesis_finalization_accepts_associated_parent_and_rejects_unknown_revision backend/tests/test_verified_workflow.py::test_f7_existing_snapshot_serialization_excludes_synthesis_payload --tb=short`

Result: **14 passed**, **0 failed**, exit **0**, in **596.49 seconds**. This includes parameterized supported disagreement, contradiction, contextual difference, superiority, unsupported, blocked/insufficient, empty-position, revision, and compatibility cases. Existing accepted synthesis recovery tests were also extended to finalize and reopen awaiting-persistence and awaiting-association states.

Acceptance test mapping: **F1** and **F5** use `test_f1_f5_scoped_consensus_and_immutable_revisions`; **F2** and relationship-level **F3** use `test_f2_f3_relationship_classification` (the corrected insufficiency parameter is separately verified below); finding-level **F3** uses `test_f3_claim_insufficiency_and_blocked_proposition`; **F4** uses `test_f4_grounded_only_and_empty_positions`; **F6** uses `test_f6_finalization_rejects_forgery_omission_and_dependency_tampering`; **F7** uses `test_f7_existing_snapshot_serialization_excludes_synthesis_payload`. The inventory acceptance is `test_synthesis_finalization_accepts_associated_parent_and_rejects_unknown_revision`.

The first full regression process was interrupted by unexpected power loss. Its temporary log did not survive, so it has no completion count or exit status. It is not counted as a test result.

The restarted full regression command was:

`UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q backend/tests --tb=short`

Log: `/tmp/phase6c4c-full-restart.log`. Result: **1,249 passed, 1 failed, 175 subtests passed**, **1 StarletteDeprecationWarning**, in **5,615.03 seconds (1:33:35)**, exit **1**. The one failure was `backend/tests/test_verified_qa_finalization.py::test_historical_diagnostic_immutability_and_unattached_reservation_later_authorized`: an abstaining QA snapshot moved the workflow to `abstained` while a durable unattached claim reservation remained. `_attach_workflow_authorization()` then rejected legitimate continuation. The exact test failed on both current and committed baseline, confirming the defect predates 6C.4c.

The targeted correction in `finalization_workflow_state()` returns operational `partial` for an abstained QA snapshot only when its captured finding coverage proves a `not_attempted`, reserved, unattached claim stage. It leaves scientific snapshot status, serialized snapshot, semantic identity and captured evidence unchanged. Other abstentions retain the existing terminal mapping; synthesis and analysis mappings remain unchanged. `_attach_workflow_authorization()` and its ownership/authorization guards were not weakened.

After the QA lifecycle correction, implementation-agent Run A passed **1 test** in **64.04 seconds**, exit **0**. Run B, the QA finalization module, passed **10 tests** in **818.16 seconds (13:38)**, exit **0**. Run C repeated the original focused synthesis acceptance selection and passed **14 tests** in **641.94 seconds (10:41)**, exit **0**. These earlier runs are reported separately and are not summed as unique tests. They preceded the independent audit and F3 fixture correction.

The final corrected F3 parameter case passed **1 test** in **63.46 seconds**, with zero warnings and exit **0**. The first development attempt failed only because the new test assertion assumed proposition coverage exposed an `aspect_id`; that assertion was corrected to compare the conclusion against the exact selected aspect in the snapshot. No production defect was found.

The one final full backend regression command was `UV_CACHE_DIR=/tmp/scholarlens-uv-cache uv run --project backend --locked --offline pytest -q backend/tests --tb=short`. Pytest PID was **29026**. Persistent log: `/home/mash/.local/state/scholarlens/phase6c4c-final-regression.log`. Result: **1,250 passed, 0 failed, 175 subtests passed**, one `StarletteDeprecationWarning`, in **5,551.36 seconds (1:32:31)**; pytest exit **0**. The logging wrapper recorded `PYTEST_EXIT_STATUS=0`; total shell elapsed time was 5,551.962 seconds. This is the final all-backend run and is distinct from the interrupted run and earlier failed restarted run recorded above.

## Static checks and changed files

Compileall passed for all changed Python production and test files. `git diff --check` passed. All changed files have final newlines and no trailing whitespace. `SCHEMA_VERSION` remains 9.

Changed files:

- `backend/src/scholarlens/core/verified_workflow.py`
- `backend/src/scholarlens/core/verified_synthesis.py`
- `backend/src/scholarlens/storage/research.py`
- `backend/tests/test_verified_synthesis.py`
- `backend/tests/test_verified_synthesis_inventory.py`
- `backend/tests/test_verified_workflow.py`
- `docs/phase6-architecture.md`
- `docs/phase6c4c-implementation-report.md`

## Independent audit and final acceptance status

The independent implementation audit returned **APPROVED WITH NON-BLOCKING LIMITATIONS** and identified no material production defect. Independent verification, distinct from implementation-agent runs above, passed the exact QA regression (**1 passed**, 40.19 seconds) and the synthesis F1–F7 selection (**14 passed**, 605.96 seconds), with zero failures or warnings. Independent compileall and diff checks passed. The reviewer confirmed `test_verified_qa_finalization.py` was unchanged against the committed HEAD. The QA lifecycle correction described above was confirmed as a baseline-existing defect and is retained; it separates abstaining scientific snapshot status from an operationally partial workflow only when authoritative captured evidence proves a reserved unattached claim stage.

The final acceptance review corrected the relationship-level insufficiency test fixture: the `insufficient_evidence` mock now supplies an evidence-free verdict and unknown context dimensions, satisfying the existing relationship response contract. The workaround that skipped relationship result persistence and conclusion assertions was removed. The test now verifies the persisted authoritative insufficiency assessment and its conclusion's exact proposition, premise, paper, aspect, scope, relationship kind, and result attribution. The corrected parameter case passed (**1 passed**, 63.46 seconds, zero warnings, exit 0). Its first development execution reached the new attribution assertions and exposed a test-only assumption that proposition coverage has an `aspect_id`; the assertion was corrected to bind the conclusion to the snapshot's exact selected aspect, and the final focused execution passed.

The actual Phase 6C.4c inventory remains eight files: seven modified tracked files and this untracked report. No production file was changed by the final acceptance task. The final full backend regression completed successfully: 1,250 passed, 0 failed, 175 subtests, one `StarletteDeprecationWarning`, 5,551.36 seconds, exit 0; the command and persistent log are recorded above.

## Closure decision

Advisor approval for closure has been granted. Phase 6C.4c is **CLOSED AND ACCEPTED**. The independent implementation audit was **APPROVED WITH NON-BLOCKING LIMITATIONS**; the corrected F3 case passed; and the final full backend regression passed with **1,250 passed, 0 failed, 175 subtests, one `StarletteDeprecationWarning`, 5,551.36 seconds, exit 0**. All F1–F7 acceptance criteria are satisfied. Compileall and diff checks passed, and SQLite schema remains v9.

The accepted I6 explanatory limitation remains deferred. Mocked transport and deterministic structural validation do not establish empirical scientific accuracy; empirical evaluation remains unestablished. Phase 6C.5 is the next checkpoint. Its implementation and architecture planning have not begun.
