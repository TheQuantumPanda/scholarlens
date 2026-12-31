# Phase 6C.5b.2 Task 1 — Offline acceptance

**Status:** Task 1 implementation and focused offline verification are complete. Independent review and full backend regression remain separate required gates. This report does not accept all of Phase 6C.5b.

## Baseline and scope

Read-only Git inspection found branch `feat/v2-phase6c-research-synthesis` at `a6c33efcefc55075c9405746ce7d837c2b7a5322`. Existing uncommitted 6C.5b changes and the local, intentionally untracked `evaluation/phase6c5/` directory were preserved. No Git writes, frozen-artifact changes, source ingestion, real embedding execution, inference dispatch, dependency installation or schema changes occurred.

`run_phase6c5.py validate` accepted frozen version `phase6c5-v1` and all three approved artifact fingerprints. Inventory was 8 papers, 4 groups, 187 pages, 40 cases, 138 findings, 140 anchors, 44 analysis annotations, 10 relationships and 6 absence audits. Full planning returned 40 cases / 160 outcomes / 120 case-level generation paths; the approved pilot returned 7 / 28 / 21. These counts are not request estimates.

## Supplementary retrieval

The concrete D synthesis continuation uses `VerifiedSynthesisWorkflow.start_existing` and `verify_existing`, with a `VerificationSupplementaryPlan` tied to the exact C candidate, parent, paper and source index binding. The existing supplementary search path validates the historical source snapshot, derives the candidate-specific query, performs one same-paper search and carries canonical evidence bindings into claim verification. The runtime integration test covers an applied supplementary pass and an empty-result outcome. Both preserve the persisted C result; no initial synthesis request is repeated. The test checks the workflow request/token ceiling and the returned evidence bindings.

One boundary correction was needed: an injected search boundary returned more hits than its requested top-k. `claim_verification.py` now caps candidates in returned deterministic order at `max_candidates` before recording identities or adding them to the permitted verification batch. This keeps the approved one-pass budget even for a nonconforming adapter. The existing direct supplementary-reservation test also passes. No new retrieval strategy or retry was added.

## Recovery, quota and accounting evidence

The completed focused selection exercises existing A durable authorization, one-shot dispatch, completed-result recovery, interrupted-attempt unknown outcome, quota-mirror persistence failure, production-to-A quota restriction and runner checkpoint/configuration/unknown-outcome recovery tests. It also exercises production grounded and verified workflow regressions. The completed selection does not prove joint atomicity across the separate evaluation and production stores; provider dispatch remains blocked when the durable quota mirror fails, and recorded attempt state is retained conservatively.

Timing fields remain null where scheduler/workflow records do not expose reliable active-processing and quota-wait decomposition. Available end-to-end checkpoint values are kept separate. Metrics include configuration-attributed C generation duration for D only when exact parent identity matches and that duration is actually present. The full experiment elapsed duration remains unavailable; no idle C-to-D interval is charged as active D work. Supplementary retrieval and verification are included in D workflow execution where measurable, but are not separately timed today.

## Human review artifacts and metrics

Added `scholarlens.phase6c5_scoring` and `evaluation/scripts/score_phase6c5.py`. Packet creation verifies the frozen artifacts and run-manifest fingerprints, uses a reproducible seed to shuffle outputs, writes a separate owner-only `review_mapping.json`, and creates a blank `scores.csv`. The packet contains task/scope, output, frozen required findings, evidence anchors and applicable relationship/abstention material. It omits configuration/model labels, internal workflow identities, operational metrics and production verification verdicts. Blinding is partial: answer structure, citations and content can reveal a configuration.

CSV units keep required findings separate from generated substantive claims. Evidence grounding and citation accuracy are separate assessments per generated assertion. Equivalent claims are deduplicated by normalized text; reviewers can add a further claim unit by supplying its exact assertion text and stable digest identity, which is checked against the answer. Additional unsupported claims remain scoreable independently of required findings. A grounding and citation units are N/A; zero-claim outputs have zero claim denominator. Applicability is validated against the category/configuration; N/A cannot hide an omission or operational failure. Duplicate, unknown, mismatched-digest, invalid-score and missing-unit records fail validation. Blank scores remain unassessed. A reviewer identity and supporting rationale are required for each scored row.

Metrics are deterministic and unweighted means across applicable scored units. `metrics.json` and `summary.csv` expose numerator, scored denominator, applicable sample count and missing count by case, category, configuration and experiment. `evaluation_report.md` marks incomplete assessment sets. Metrics remain separate; no composite or significance calculation is produced. Operational state counts and deduplicated actual versus configuration-attributed provider accounting are carried alongside metrics. Reported, estimated and unavailable token usage remain distinct.

The synthetic arithmetic test independently checks finding correctness `1/2 = 0.5`, deduplicated unsupported-claim scoring, N/A handling and visibility of unknown operational outcomes. Full-size fake-outcome execution produced 160 completed checkpoints with `provider_called=false`; it generated 160 blinded rows and 1,296 assessment units. The blank worksheet correctly reported zero scored units and incomplete assessment. Repeated packet, mapping and worksheet generation with the same seed was byte-identical. These outputs are local under `/tmp/phase6c5b2-*`; they are not benchmark inference results or scientific scores.

## Verification

Completed broad directly affected regression selection (including the corrected fake-boundary preflight interface):

```bash
cd backend
uv run --locked --offline pytest -q tests/test_phase6c5_runner.py tests/test_phase6c5_runtime.py tests/test_evaluation_no_evidence.py tests/test_local_embedding.py tests/test_research_evidence_sources.py tests/test_research_preparation.py tests/test_research_retrieval.py tests/test_typed_research_inference.py tests/test_verified_qa.py tests/test_verified_analysis.py tests/test_grounded_synthesis.py
```

Result: **196 passed in 751.00s**, no warnings or failures.

Task 1 scoring and supplementary acceptance:

```bash
cd backend
uv run --locked --offline pytest -q tests/test_phase6c5_scoring.py tests/test_phase6c5_runtime.py::test_runtime_d_executes_bounded_supplementary_retrieval_and_preserves_c_parent tests/test_verified_synthesis.py::test_supplementary_expansion_stays_in_original_claim_reservation
```

Result: **9 passed in 128.25s**. The scoring-only selection passed **6 tests in 0.16s**, including per-claim grounding/citation, manually added claim units and reviewer/rationale enforcement. Python syntax compilation and `git diff --check` passed. Ruff was not installed in the existing environment and was not installed for this checkpoint.

CLI validation/planning, full-size fake execution, packet generation, blank worksheet validation and deterministic artifact comparison all passed. The full backend regression and independent review were not run. An initial accidentally overbroad selection that included the complete verified-synthesis file was stopped after over 25 minutes; that interrupted run is excluded from completed test counts. A test-only import issue found there was corrected before the completed selections above.

## Methodological qualifications and limitations

- B versus C changes retrieval representation and evidence modality together.
- C versus D is paired on the same persisted initial candidate; the shared generation consumption is counted once in actual totals and attributed to both configurations.
- Partial blinding is not full blinding.
- Synthetic execution does not establish real-corpus scientific accuracy, retrieval quality or live-provider feasibility.
- Active workflow and quota-wait timing remain unavailable without reliable existing persisted timing data.
- This checkpoint adds no human judgments; the generated worksheet is blank.
- The production-backed synthetic scenarios are representative, not 160 duplicated workflow runs.

## Independent review targets

Review the supplementary candidate cap and canonical binding path in `core/claim_verification.py`; the blinded packet/mapping and applicability/result-digest checks in `phase6c5_scoring.py`; the CLI artifact boundaries and file permissions; C/D shared accounting and latency attribution; and the distinction between fake-outcome and production-backed offline evidence. After review corrections, run the separately authorized full backend regression. No live pilot is authorized by this report.

## Task 3 targeted correction record

The complete Antigravity Task 2 review was read and its F-01 through F-08 requirements were applied against current workflow and persistence contracts. Grounded recovery now resolves exact prepared requests and authorization purposes, uses non-continuing recovery, blocks missing/ambiguous bindings, and marks partial B/C generations terminal. D binds its verified workflow identity to experiment, case, configuration, and parent; existing workflow reopen is idempotent for all three verified workflow families. Finalized D synthesis now verifies eligible relationships after claims, persists the deterministic finalization snapshot, and returns the exact finalized result identity separately from execution provenance.

Claim extraction now recognizes the supported A/B/C/D QA, analysis, synthesis and finalized response shapes. Evidence/citation payloads and verification justifications do not enter generated-claim inventories. Claim unit identity preserves case-sensitive assertions plus paper attribution, conditions and limitations with whitespace-only normalization. Review answer projection is an explicit scientific-answer/citation allowlist; production verification verdict and eligibility metadata are excluded. Manual added claims use the same digest/whitespace rules and do not create grounding/citation expectations for A. Relationship inventory validation now accepts the frozen protocol's list form consistently.

The supplementary retrieval fixture now distinguishes novel eligible evidence, duplicate-only evidence, no evidence, and a nonconforming over-returning adapter. The accepted candidate cap in production remains unchanged. No-evidence authorization expiry is checked before consent, following cooldown, and immediately before single-use permit consumption. Regression coverage now includes interruption after production quota mirroring and conflicting duplicate evaluation quota events during restoration; separate stores remain non-atomic and are handled conservatively. Text-only/multimodal preflight fails closed when authoritative search configuration cannot prove the policy.

Task 3 focused verification (run after these corrections):

```bash
uv run --project backend --locked --offline pytest backend/tests/test_evaluation_no_evidence.py backend/tests/test_phase6c5_runner.py backend/tests/test_phase6c5_runtime.py backend/tests/test_phase6c5_scoring.py backend/tests/test_verified_synthesis.py::test_supplementary_expansion_stays_in_original_claim_reservation
```

Result: **51 passed in 336.55s**, with no warnings or failures. This exact selection includes the supplementary retrieval variants and the corrected runtime/scoring tests. Additional targeted checks passed: 33 A/runner/scoring tests in 0.70s; 3 D QA/analysis/synthesis continuation tests in 117.57s; 7 scheduler expiry/quota/restart tests in 1.96s; 2 text-only embedding tests in 0.43s; and 10 directly affected grounded and verified recovery tests in 15.10s. Python `compileall` passed. The frozen benchmark validator passed with the authoritative three SHA-256 fingerprints and expected inventory. Full planning reported 40 cases / 160 configuration outcomes / 120 case-level generation paths; pilot planning reported 7 / 28 / 21. `git diff --check` is reported in the final Task 3 verification after the documentation update.

The code and synthetic tests cover F-01 through F-08, but they do not establish live-provider behavior, real-corpus scientific accuracy, or cross-store joint atomicity. The full backend regression and independent re-review remain pending. No live inference, actual benchmark indexing, or scoring with private annotations occurred in this correction task.

### Remaining acceptance correction pass

Read-only grounded recovery now has separate QA and structured-analysis preparation paths. They reconstruct the exact operation request for local recovery after the original authorization expires; they do not change authorization timestamps or permit a new dispatch. Recovery remains bound to the persisted experiment/case/configuration/request identities. A new-runtime/new-scheduler test and an `ExperimentRunner` checkpoint-failure test exercise reopening the same completed C result after expiry. Unknown/incomplete generation remains non-dispatching. New execution and verification continuation still use their existing authorization and ownership boundaries.

Scoring uses `_assessment_projection` as the common contract-aware answer and claim inventory for review projection, assessment units, reviewer-added claims, and metric denominators. It recognizes A's no-evidence QA/analysis/synthesis contracts; B/C QA, analysis workflow groups (`result.fields`), and synthesis candidates; and D finalized QA, analysis, and synthesis snapshots. Citations and canonical source payloads remain in the answer projection for scientific assessment but never enter generated claim inventory. All eleven analysis fields, QA relationships, synthesis positions, scientific scope, paper attribution and conditions remain represented. Repeated identical context-qualified claims deduplicate; different papers, conditions, units, or propositions remain distinct. Manual additions are matched case-sensitively after whitespace normalization against generated assertion text only.

The typed-response round-trip coverage invokes packet projection, complete score validation and metric calculation on concrete runtime outputs for A/B/C/D across QA, structured analysis and synthesis. Dedicated tests also cover an all-eleven-field A analysis response, source-only manual claim rejection, and a case-sensitive manual measurement sub-claim entering the metric inventory.

Verification for this correction pass:

```bash
uv run --project backend --locked --offline pytest backend/tests/test_evaluation_no_evidence.py backend/tests/test_phase6c5_runner.py backend/tests/test_phase6c5_runtime.py backend/tests/test_phase6c5_scoring.py backend/tests/test_verified_synthesis.py::test_supplementary_expansion_stays_in_original_claim_reservation
```

Result: **55 passed in 356.12s**, no warnings or failures. This includes the actual-runtime A/B/C/D QA, analysis, and synthesis scoring round-trips, expired B/C recovery, runtime/scheduler restart, runner checkpoint failure after durable completion, and unknown-outcome non-dispatch checks. The interrupted exploratory combined scoring/runtime run and initial test-fixture failures were corrected before this completed selection; they are not counted as passes.

```bash
uv run --project backend --locked --offline python -m compileall -q backend/src/scholarlens backend/tests
git diff --check
uv run --project backend --locked --offline python evaluation/scripts/run_phase6c5.py validate
uv run --project backend --locked --offline python evaluation/scripts/run_phase6c5.py plan
```

Compilation and diff checks passed. Frozen validation passed for `phase6c5-v1` with the three fingerprints recorded in `freeze_metadata.json` and inventory 8 papers, 4 groups, 187 pages, 40 cases, 138 findings, 140 anchors, 44 analysis-field annotations, 10 relationship annotations and 6 absence audits. Full planning reports 40 cases / 160 outcomes / 120 initial case-level generation paths. The approved pilot selection reports 7 / 28 / 21. Planning keeps live dispatch disabled. No full backend regression was run; independent re-review remains pending.

### Final F-03 proposition identity correction

The actual `FinalizedRelationship` contract carries `proposition_ids` separately from its candidate identity. The finalized scientific projection now adds those proposition IDs to its existing set of candidate and relationship IDs. Derived synthesis conclusions referencing a finalized proposition therefore stay visible in the scientific answer, while their proposition is counted once in the generated-claim inventory. Conclusions with unrelated source IDs remain separate assessable claims.

The concrete D synthesis runtime test serializes the actual verified finalization output and confirms one relationship and a conclusion referencing its proposition ID. Its corrected claim inventory is **3** (previously reproduced as 4), and the unsupported-claim metric denominator is **3**. The test also verifies that adding a genuinely distinct conclusion yields **4** claims, the relationship proposition and scientific scope remain assessable, citations remain projected, and the existing round-trip completes through score validation and metric calculation. The synthetic scoring regression independently checks the same duplicate-versus-distinct behavior.

```bash
uv run --project backend --locked --offline pytest backend/tests/test_phase6c5_scoring.py backend/tests/test_phase6c5_runtime.py::test_runtime_d_continues_synthesis_parent_without_regeneration
```

Result: **13 passed in 117.09s**, no warnings or failures. Syntax compilation and `git diff --check` passed. `uv run --project backend --locked --offline python evaluation/scripts/run_phase6c5.py validate` passed; all three frozen SHA-256 fingerprints match `freeze_metadata.json`, and the `phase6c5-v1` inventory is unchanged. No full backend regression, live inference, benchmark ingestion, or real embedding execution was run.

### Owner full-regression corrections

The owner's full backend run failed with **1,278 passed, 28 failed, 175 subtests passed**, one known `StarletteDeprecationWarning`, and exit status 1 after 4899.59s. The complete log was inspected. The failures reduce to two demonstrated source causes:

| Failing cases | Root cause | Correction |
|---|---|---|
| 25: `test_verified_analysis.py::test_grounded_analysis_comparison_and_verified_qa_compatibility`; 15 cases in `test_verified_qa.py` (`test_verified_qa_generation_is_reserved_and_associated_in_shared_ledger`, `test_new_v2_generation_claim_and_relationship_verification_with_progressive_authorization`, `test_denied_claim_authorization_preserves_grounded_answer_and_allows_continuation`, `test_denied_relationship_authorization_preserves_claims_and_allows_continuation`, `test_mixed_claim_verdicts_and_blocked_propositions_preserve_premise_outcomes`, `test_partial_batch_preparation_with_capacity_excluded_candidates`, `test_cumulative_token_and_request_attempt_limits_across_child_operations`, `test_existing_completed_claim_and_relationship_results_reused_without_transport`, `test_recovery_of_completed_unassociated_child_results_and_pending_operations`, `test_unknown_remote_outcomes_never_automatically_redispatched`, `test_unrelated_same_scope_grounded_parent_substitution_and_contract_mismatch_rejected`, `test_overlapping_execution_contexts_do_not_interfere_with_authorization_or_reservations`, `test_identical_propositions_share_verification_and_distinct_propositions_remain_separate`, `test_partial_grounded_answer_and_status_distinctions`, `test_verified_qa_expiry_zero_release_observability_and_exact_unknown_attempt_ownership`); 9 cases in `test_verified_qa_finalization.py` (`test_v2_single_paper_existing_and_multi_paper_without_relationships_finalization`, `test_supported_explicit_relationship_and_withheld_or_unsupported_assessments`, `test_mixed_findings_blocked_propositions_unregistered_and_duplicate_propositions`, `test_zero_finding_abstention_missing_parent_and_partial_grounded_answer`, `test_adversarial_parent_injected_relationship_tampered_snapshot_and_dependencies`, `test_recovery_before_and_after_persistence_invalid_response_and_stage_isolation`, `test_historical_reopening_across_continuation_in_flight_completion_and_later_cancellation`, `test_historical_diagnostic_immutability_and_unattached_reservation_later_authorized`, `test_authoritative_unregistered_proposition_exclusions_and_historical_reopening`) | `VerifiedQAWorkflow.prepare_new` looked up a durable workflow using an undefined local `workspace_id`. The correct owner is `workflow.workspace_id`, created from the retrieval request's `scope.workspace_id`. Fix that lookup and retain the `VerifiedQAPreparation` return contract when reopening an identical durable workflow. |
| 3: `test_analysis_workflow.py::test_changed_accounting_profile_invalidates_cache_when_request_payload_is_unchanged`, `test_completed_results_are_reused_without_consent_and_partial_cache_is_respected`, `test_earlier_failure_preserves_later_eligible_cached_groups` | A new purpose filter required every matched operation to equal a purpose derived from the current full plan identity. That identity changes when cache state or accounting profile changes, although existing stage matching already binds workspace, paper, stage, request, payload and manifest. The filter discarded valid historical operations, causing duplicate dispatch or incorrect completion classification. | Keep the purpose filter for experiment-bound executions, where authorization purpose now uses the stable `execution_binding`. Preserve existing production matching/reuse semantics for unbound analysis plans, including historical-accounting eligibility checks. |

The exact 28 failed node IDs were rerun after these corrections. The first rerun passed 27 and exposed a return-shape issue on the last node: an identical durable QA workflow was returned as a bare contract instead of `VerifiedQAPreparation`. The existing workflow is now reopened only after building a fresh non-dispatching grounded plan, and the public preparation type is preserved. The remaining node then passed independently.

The four directly affected modules were run together:

```bash
uv run --project backend --locked --offline pytest -q backend/tests/test_analysis_workflow.py backend/tests/test_verified_analysis.py backend/tests/test_verified_qa.py backend/tests/test_verified_qa_finalization.py
```

Result: **78 passed in 1234.26s**, no failures. This module run includes all 28 previously failing tests and adjacent tests in those modules.

The Phase 6C.5b acceptance selection was rerun:

```bash
uv run --project backend --locked --offline pytest backend/tests/test_evaluation_no_evidence.py backend/tests/test_phase6c5_runner.py backend/tests/test_phase6c5_runtime.py backend/tests/test_phase6c5_scoring.py backend/tests/test_verified_synthesis.py::test_supplementary_expansion_stays_in_original_claim_reservation
```

Result: **55 passed in 340.25s**, no warnings or failures. The final-source cache and execution-binding check also passed: **4 passed in 8.13s** across the three analysis cache/recovery regressions and bound C/D structured analysis. `uv run --project backend --locked --offline python -m compileall -q backend/src/scholarlens backend/tests` and `git diff --check` passed. Frozen validation passed for `phase6c5-v1` with the expected fingerprints and unchanged inventory (8 papers, 4 groups, 187 pages, 40 cases, 138 findings, 140 anchors, 44 analysis-field annotations, 10 relationship annotations, 6 absence audits). The second full backend regression remains for the owner to run after review. Phase 6C.5b is not closed.
