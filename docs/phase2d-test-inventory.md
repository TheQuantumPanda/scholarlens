# Phase 2D V1 test disposition

Every V1 test method in the six requested files is listed below. **Migrated** means its original assertions run in V2 (async test bridge where needed). **Replaced** means its behavior is exercised by the named V2 fake-provider suites, but its original transport/mock assertions are not run verbatim. **Deferred** means no equivalent infrastructure or fixture check ran in Phase 2D. Test names identify the original guarantee; the V1 file at the recorded source commit remains the authoritative full assertion text.

The replacement suites are `test_cross_paper_selection.py`, `test_cross_paper_workflow.py`, `test_verification_core.py`, and `test_verification_pipeline.py`. Fake retrievers do not prove PostgreSQL pre-filtering or tenant isolation; fake LLMs do not prove provider schema enforcement or academic correctness.
Current counts after Phase 2E: **99 migrated**, **40 replaced**, **1 adapted**, **1 deferred** (total 141). The historical size-fixture case was adapted in `test_historical_budget.py`: original selection counts and reference numbers remain recorded, and the exact three-token prompt difference is asserted without altering the fixture.


## `test_cross_paper.py`

| V1 test method | Status | V2 evidence / remaining work |
| --- | --- | --- |
| `CrossPaperTests.test_only_selected_papers_and_top_three_requested` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_top_three_cap_defends_against_overreturning_backend` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_each_paper_has_own_quota_and_local_order` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_real_chroma_filters_before_each_paper_top_three` | deferred | Real scoped pgvector integration required. |
| `CrossPaperTests.test_fewer_than_three_and_empty_paper` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_deterministic_order_and_ids` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_duplicate_entries_occupy_one_slot_without_losing_provenance` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_weaker_paper_can_lose_bounded_competition_without_cutoff` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_even_large_distances_are_not_thresholded` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_equal_distance_ties_follow_selected_order` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_prompt_budget_checked_with_final_ids_and_intact_text` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_oversized_chunk_skipped_not_truncated_and_later_candidate_can_fit` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_oversized_question_rejected_before_retrieval` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_all_chunks_too_large_returns_empty_pool` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_large_first_passage_cannot_starve_a_fitting_two_paper_pool` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_selection_validation` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_blank_question_rejected` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_invalid_budget_rejected` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_budget_environment_configuration` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_partial_failure_preserves_two_successes_without_exposing_exception` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_scope_leakage_marks_failed_paper_and_keeps_others` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_nonfinite_distance_marks_retrieval_failed` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_empty_or_single_paper_pool_skips_generation` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_one_paper_after_budget_selection_skips_generation` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_structured_provider_neutral_generation_uses_only_final_evidence` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_prompt_rules_and_selected_papers_without_evidence` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_formatted_ids_resolve_exact_application_provenance` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_unknown_citation_rejected` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_empty_structured_response_becomes_insufficient` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_model_generated_provenance_never_changes_evidence_mapping` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_final_budget_rechecked_before_transport` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_foreign_evidence_snapshot_rejected` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |
| `CrossPaperTests.test_provider_failure_propagates_without_mutating_pool` | replaced | Offline selection/Q&A fake suites; real adapter coverage remains due. |

## `test_cross_paper_aliases.py`

| V1 test method | Status | V2 evidence / remaining work |
| --- | --- | --- |
| `AliasTests.test_deterministic_selected_order_mapping` | migrated | Original assertions run in V2. |
| `AliasTests.test_aliases_do_not_shift_when_paper_has_zero_retained_evidence` | migrated | Original assertions run in V2. |
| `AliasTests.test_request_metadata_contains_only_aliases_and_evidence_ids` | migrated | Original assertions run in V2. |
| `AliasTests.test_unknown_alias_and_canonical_id_in_response_are_rejected` | migrated | Original assertions run in V2. |
| `AliasTests.test_p1_evidence_cannot_support_p2_claim` | migrated | Original assertions run in V2. |
| `AliasTests.test_canonical_provenance_unchanged_through_generation` | replaced | Offline Q&A provenance and evidence-view checks. |
| `AliasTests.test_long_provenance_does_not_change_request_or_budget` | migrated | Original assertions run in V2. |
| `AliasTests.test_failed_paper_alias_uses_canonical_fallback_label` | migrated | Original assertions run in V2. |
| `AliasTests.test_q1_q2_size_fixtures_and_selection` | adapted in Phase 2E | `test_historical_budget.py` preserves Q1/Q2 fixture selection and historical numbers, with the exact three-token V2 prompt difference asserted; real adapter wire-budget parity remains due. |

## `test_cross_paper_contract.py`

| V1 test method | Status | V2 evidence / remaining work |
| --- | --- | --- |
| `ContractTests.test_valid_two_paper_response_and_selected_order` | migrated | Original assertions run in V2. |
| `ContractTests.test_unknown_id` | migrated | Original assertions run in V2. |
| `ContractTests.test_wrong_paper` | migrated | Original assertions run in V2. |
| `ContractTests.test_duplicate_refs` | migrated | Original assertions run in V2. |
| `ContractTests.test_q3_style_missing_selected_side_becomes_explicit_insufficiency` | migrated | Original assertions run in V2. |
| `ContractTests.test_q6_style_missing_selected_side_preserves_generated_claims` | migrated | Original assertions run in V2. |
| `ContractTests.test_missing_side_with_retained_evidence_still_gets_no_claim` | migrated | Original assertions run in V2. |
| `ContractTests.test_valid_explicit_insufficient_side_is_preserved` | migrated | Original assertions run in V2. |
| `ContractTests.test_omission_does_not_bypass_invalid_supplied_sides` | replaced | Offline Q&A, strict validation, and verification pipeline checks. |
| `ContractTests.test_omission_normalization_is_per_aspect_and_idempotent` | migrated | Original assertions run in V2. |
| `ContractTests.test_normalization_cannot_create_a_comparison_or_a_repair_call` | replaced | Offline Q&A, strict validation, and verification pipeline checks. |
| `ContractTests.test_normalized_response_still_requires_verifier_approval` | replaced | Offline Q&A, strict validation, and verification pipeline checks. |
| `ContractTests.test_malformed_or_schema_invalid_output_is_not_padded` | migrated | Original assertions run in V2. |
| `ContractTests.test_duplicate_paper` | migrated | Original assertions run in V2. |
| `ContractTests.test_unselected_paper` | migrated | Original assertions run in V2. |
| `ContractTests.test_exact_anchor_success` | migrated | Original assertions run in V2. |
| `ContractTests.test_invalid_anchors` | migrated | Original assertions run in V2. |
| `ContractTests.test_altered_hyphenation_anchor_rejected` | migrated | Original assertions run in V2. |
| `ContractTests.test_null_anchor_allowed` | migrated | Original assertions run in V2. |
| `ContractTests.test_prompt_requires_exact_optional_anchors_and_null_for_uncertainty` | migrated | Original assertions run in V2. |
| `ContractTests.test_prompt_allows_related_asymmetric_cross_paper_evidence` | migrated | Original assertions run in V2. |
| `ContractTests.test_blank_anchor_rejected` | migrated | Original assertions run in V2. |
| `ContractTests.test_claim_without_evidence` | migrated | Original assertions run in V2. |
| `ContractTests.test_null_claim_with_evidence` | migrated | Original assertions run in V2. |
| `ContractTests.test_blank_claim_and_aspect_rejected` | migrated | Original assertions run in V2. |
| `ContractTests.test_one_qualifying_and_one_one_sided_aspect` | migrated | Original assertions run in V2. |
| `ContractTests.test_no_qualifying_aspect_exact_fallback` | migrated | Original assertions run in V2. |
| `ContractTests.test_extra_fields_at_every_level_rejected` | migrated | Original assertions run in V2. |
| `ContractTests.test_strict_types_and_limits` | migrated | Original assertions run in V2. |
| `ContractTests.test_invalid_output_not_rendered_or_repaired` | replaced | Offline Q&A, strict validation, and verification pipeline checks. |
| `ContractTests.test_provider_neutral_schema_and_snapshot` | replaced | Offline Q&A, strict validation, and verification pipeline checks. |
| `ContractTests.test_inline_citations_cannot_bypass_refs` | migrated | Original assertions run in V2. |
| `ContractTests.test_markdown_in_claim_cannot_create_links` | migrated | Original assertions run in V2. |
| `ContractTests.test_unsupported_paraphrase_can_pass_structural_validation` | migrated | Original assertions run in V2. |
| `ContractTests.test_schema_charged_at_message_rate_with_full_framing` | migrated | Original assertions run in V2. |
| `ContractTests.test_schema_adaptation_counted` | migrated | Original assertions run in V2. |
| `ContractTests.test_historical_diagnostic_accounting_without_private_pdf_fixture` | migrated | Original assertions run in V2. |
| `ContractTests.test_selection_and_preflight_share_exact_accounting` | replaced | Offline Q&A, strict validation, and verification pipeline checks. |
| `ContractTests.test_fixed_oversized_pool_rejected_without_provider_call` | replaced | Offline Q&A, strict validation, and verification pipeline checks. |
| `ContractTests.test_individual_analysis_accounting_unchanged` | migrated | Original assertions run in V2. |

## `test_verification.py`

| V1 test method | Status | V2 evidence / remaining work |
| --- | --- | --- |
| `VerificationTests.test_one_batched_structured_request_with_same_paper_deduplicated_evidence` | migrated | Original assertions run in V2. |
| `VerificationTests.test_qualification_and_compound_cases_are_passed_intact_to_semantic_verifier` | migrated | Original assertions run in V2. |
| `VerificationTests.test_captured_q2_qualification_failures_are_resolved_locally` | migrated | Original assertions run in V2. |
| `VerificationTests.test_captured_q2_qualified_claims_reach_llm_verifier` | migrated | Original assertions run in V2. |
| `VerificationTests.test_local_and_llm_decisions_merge_by_claim_key` | migrated | Original assertions run in V2. |
| `VerificationTests.test_local_gate_covers_only_clear_status_strengthening` | migrated | Original assertions run in V2. |
| `VerificationTests.test_scope_upgrade_cases_are_rejected_locally` | migrated | Original assertions run in V2. |
| `VerificationTests.test_captured_q2_run2_p2_scope_upgrade_is_rejected_locally` | migrated | Original assertions run in V2. |
| `VerificationTests.test_scoped_subject_paraphrase_and_article_plural_changes_are_retained` | migrated | Original assertions run in V2. |
| `VerificationTests.test_another_cited_passage_supporting_broader_scope_prevents_local_rejection` | migrated | Original assertions run in V2. |
| `VerificationTests.test_unrelated_narrow_scope_does_not_restrict_another_proposition` | migrated | Original assertions run in V2. |
| `VerificationTests.test_exact_phase6b_q1_preserves_advanced_rag_subject` | migrated | Original assertions run in V2. |
| `VerificationTests.test_limitation_scope_does_not_cross_explicit_subject_transition` | migrated | Original assertions run in V2. |
| `VerificationTests.test_scoped_coordination_does_not_exempt_new_generic_subject` | migrated | Original assertions run in V2. |
| `VerificationTests.test_captured_phase6b_q5_model_scope_upgrade_is_rejected_locally` | migrated | Original assertions run in V2. |
| `VerificationTests.test_specific_rag_models_cannot_become_the_general_class` | migrated | Original assertions run in V2. |
| `VerificationTests.test_specific_model_name_and_author_owned_paraphrase_preserve_scope` | migrated | Original assertions run in V2. |
| `VerificationTests.test_second_passage_can_support_the_broader_rag_model_result` | migrated | Original assertions run in V2. |
| `VerificationTests.test_unrelated_specific_model_mention_does_not_restrict_broad_claim` | migrated | Original assertions run in V2. |
| `VerificationTests.test_verifier_prompt_limits_reasons_to_120_characters` | migrated | Original assertions run in V2. |
| `VerificationTests.test_reason_length_160_passes_schema` | migrated | Original assertions run in V2. |
| `VerificationTests.test_multiple_passages_can_jointly_support_one_compound_claim` | migrated | Original assertions run in V2. |
| `VerificationTests.test_missing_citations_are_insufficient_without_provider_call` | migrated | Original assertions run in V2. |
| `VerificationTests.test_invalid_result_sets_and_extra_fields_fail_closed` | migrated | Original assertions run in V2. |
| `VerificationTests.test_provider_failure_and_mismatched_input_are_safe` | migrated | Original assertions run in V2. |
| `VerificationTests.test_current_provider_config_is_reused` | migrated | Original assertions run in V2. |
| `PipelineTests.test_supported_rendering_preserves_provenance` | migrated | Original assertions run in V2. |
| `PipelineTests.test_unsupported_claim_is_suppressed_without_a_supporting_citation` | migrated | Original assertions run in V2. |
| `PipelineTests.test_insufficient_claim_uses_scoped_message` | migrated | Original assertions run in V2. |
| `PipelineTests.test_no_aspect_with_two_supported_claims_uses_fallback` | migrated | Original assertions run in V2. |
| `PipelineTests.test_generation_abstention_skips_verifier_request` | migrated | Original assertions run in V2. |
| `PipelineTests.test_structural_validation_precedes_verifier_and_missing_citations_fail` | migrated | Original assertions run in V2. |
| `PipelineTests.test_wrong_paper_evidence_never_reaches_verifier` | migrated | Original assertions run in V2. |
| `PipelineTests.test_verifier_failure_withholds_answer_and_raw_output` | migrated | Original assertions run in V2. |
| `PipelineTests.test_verifier_cannot_add_a_claim_or_replace_provenance` | migrated | Original assertions run in V2. |

## `test_synthesis.py`

| V1 test method | Status | V2 evidence / remaining work |
| --- | --- | --- |
| `SynthesisTests.test_two_paper_consensus_and_evidence_view` | migrated | Original assertions run in V2. |
| `SynthesisTests.test_different_datasets_are_potential_disagreement_with_context` | migrated | Original assertions run in V2. |
| `SynthesisTests.test_materially_different_results_in_same_context` | migrated | Original assertions run in V2. |
| `SynthesisTests.test_context_difference_prevents_consensus_label` | migrated | Original assertions run in V2. |
| `SynthesisTests.test_identical_positions_cannot_be_labeled_disagreement` | migrated | Original assertions run in V2. |
| `SynthesisTests.test_one_paper_evidence_fails_closed_without_generation` | migrated | Original assertions run in V2. |
| `SynthesisTests.test_failed_verifier_side_downgrades_and_withholds_claim` | migrated | Original assertions run in V2. |
| `SynthesisTests.test_missing_side_evidence_downgrades` | migrated | Original assertions run in V2. |
| `SynthesisTests.test_invalid_reference_is_rejected` | migrated | Original assertions run in V2. |
| `SynthesisTests.test_order_follows_selected_papers_not_model_order` | migrated | Original assertions run in V2. |
| `SynthesisOutputContractTests.test_recorded_live_failure_shape_is_rejected` | migrated | Original assertions run in V2. |
| `SynthesisOutputContractTests.test_duplicate_alias_is_rejected_independently` | migrated | Original assertions run in V2. |
| `SynthesisOutputContractTests.test_claim_without_evidence_is_rejected_independently` | migrated | Original assertions run in V2. |
| `SynthesisOutputContractTests.test_null_claim_and_empty_evidence_are_accepted` | migrated | Original assertions run in V2. |
| `SynthesisOutputContractTests.test_one_entry_per_paper_with_owned_evidence_is_accepted` | migrated | Original assertions run in V2. |
| `SynthesisOutputContractTests.test_unknown_evidence_id_is_rejected` | migrated | Original assertions run in V2. |
| `SynthesisOutputContractTests.test_wrong_paper_evidence_id_is_rejected` | migrated | Original assertions run in V2. |

## `test_evidence_view.py`

| V1 test method | Status | V2 evidence / remaining work |
| --- | --- | --- |
| `EvidenceViewTests.test_multiple_references_preserve_citation_order_and_exact_provenance` | migrated | Original assertions run in V2. |
| `EvidenceViewTests.test_unsupported_claim_keeps_status_and_cited_source_for_inspection` | migrated | Original assertions run in V2. |
| `EvidenceViewTests.test_missing_or_wrong_paper_reference_is_never_presented_as_valid` | migrated | Original assertions run in V2. |
| `EvidenceViewTests.test_unverified_claim_is_not_labeled_supported` | migrated | Original assertions run in V2. |
| `EvidenceViewTests.test_answer_snapshot_must_match_pool` | migrated | Original assertions run in V2. |
| `EvidenceViewTests.test_analysis_and_matrix_fields_use_resolved_evidence_without_copying` | migrated | Original assertions run in V2. |
| `EvidenceViewTests.test_insufficient_and_missing_analysis_evidence` | migrated | Original assertions run in V2. |