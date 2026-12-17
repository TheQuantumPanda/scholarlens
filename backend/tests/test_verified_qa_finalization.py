import asyncio
import hashlib
import json
from datetime import datetime, timezone

import pytest

from scholarlens.core.accounting import accounting_identity
from scholarlens.core.claim_verification import (
    VerificationCandidate,
    candidates_from_persisted_result,
    plan_verification_batches,
)
from scholarlens.core.relationship_verification import (
    RelationshipCandidate,
    RelationshipCandidateInput,
    RelationshipProposition,
    plan_relationship_batches,
)
from scholarlens.core.research_evidence import AssemblyRequirements, CapacityLimits, ResearchScope
from scholarlens.core.research_retrieval import ResearchRetrievalRequest
from scholarlens.core.research_scheduler import ResearchInferenceScheduler
from scholarlens.core.verified_workflow import (
    QA_FINALIZATION_CONTRACT_VERSION,
    VerifiedFinalizationSnapshot,
    VerifiedWorkflowContract,
    build_verified_finalization,
    open_finalized_workflow_result,
    persist_verified_finalization,
    register_relationship_proposition,
)
from scholarlens.storage.repository import PersistenceValidationError
from scholarlens.storage.research import (
    ResearchAttemptContract,
    ResearchAttemptOutcome,
    ResearchPersistence,
    binary_safe_dumps,
)
from test_verified_qa import _harness


def test_v2_single_paper_existing_and_multi_paper_without_relationships_finalization(tmp_path):
    # 1) New single-paper v2 answer -> generation, claim verification, finalization, zero-client reopen.
    env1 = _harness(tmp_path / "single")
    coord1 = env1["coordinator"]
    single_req = ResearchRetrievalRequest(
        scope=ResearchScope(workspace_id="w", paper_ids=("p1",)),
        query_text="What accuracy does p1 report?",
        index_bindings=(env1["bindings"][0],),
        task_kind="single_paper",
    )
    prep1 = coord1.prepare_new(
        env1["search"],
        single_req,
        configuration_identity=env1["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env1["limits"],
        token_ceiling=100_000,
        request_ceiling=4,
        authorization_expires_at=1000.0,
    )
    exec1 = asyncio.run(
        coord1.execute_new(
            prep1,
            continue_verification=True,
            claim_configuration_identity=env1["cfg_id"],
            relationship_configuration_identity=env1["cfg_id"],
            limits=env1["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    assert [c["kind"] for c in env1["calls"]] == ["qa", "claims"]
    assert exec1.finalized_result_id is not None and exec1.finalization is not None
    snap1 = exec1.finalization
    assert snap1.contract_version == QA_FINALIZATION_CONTRACT_VERSION
    assert snap1.status == "complete" and snap1.semantic_status == "supported"
    assert snap1.requested_operation_coverage == "complete"
    assert snap1.answer_completeness == "complete"
    assert len(snap1.findings) == 1 and snap1.relationships == () and snap1.proposition_coverage == ()

    # Reopen with a standalone persistence (no registered inference clients or retrieval indexes) and 0 transport.
    bare_persistence = ResearchPersistence(env1["repo"])
    assert open_finalized_workflow_result(bare_persistence, "w", exec1.finalized_result_id) == snap1
    assert coord1.open_finalized("w", exec1.finalized_result_id) == snap1
    assert len(env1["calls"]) == 2

    # Idempotent finalization reuses the exact revision and result ID.
    again = coord1.persist_finalization(prep1.workflow)
    assert again.result_id == exec1.finalized_result_id

    # 2) Existing answer verification without regeneration.
    env2 = _harness(tmp_path / "existing")
    coord2 = env2["coordinator"]
    plan_existing = env2["qa"].prepare(
        env2["search"],
        env2["request"],
        configuration_identity=env2["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env2["limits"],
        reservation_limit=100_000,
        response_version="grounded-qa-v2",
        authorization_expires_at=1000.0,
    )
    generated = asyncio.run(env2["qa"].execute(plan_existing))
    calls_before = len(env2["calls"])
    wf_existing = coord2.start_existing("w", generated.result_id, token_ceiling=100_000, request_ceiling=4)
    exec2 = asyncio.run(
        coord2.verify_existing(
            wf_existing,
            claim_configuration_identity=env2["cfg_id"],
            relationship_configuration_identity=env2["cfg_id"],
            limits=env2["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    assert [c["kind"] for c in env2["calls"][calls_before:]] == ["claims", "relationships"]
    assert exec2.finalized_result_id is not None and exec2.finalization is not None
    assert exec2.finalization.status == "complete"
    parent_rows = coord2.persistence.workflow_results("w", wf_existing.workflow_id, role="grounded_parent")
    assert parent_rows[0]["association_kind"] == "historical_reuse"

    # 3) Multi-paper v2 answer without relationship propositions.
    def no_rel_qa(paper_refs, supplied, _prompt, _schema):
        return {
            "completeness": "complete",
            "findings": [
                {
                    "finding_ref": "f1",
                    "paper_ref": paper_refs["p1"],
                    "text": "Paper p1 reports 91.2% accuracy.",
                    "evidence_aliases": [supplied["p1"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
                {
                    "finding_ref": "f2",
                    "paper_ref": paper_refs["p2"],
                    "text": "Paper p2 reports 89.4% accuracy.",
                    "evidence_aliases": [supplied["p2"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
            ],
            "relationships": [],
        }

    env3 = _harness(tmp_path / "no_rels", qa_builder=no_rel_qa)
    coord3 = env3["coordinator"]
    prep3 = coord3.prepare_new(
        env3["search"],
        env3["request"],
        configuration_identity=env3["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env3["limits"],
        token_ceiling=100_000,
        request_ceiling=4,
        authorization_expires_at=1000.0,
    )
    exec3 = asyncio.run(
        coord3.execute_new(
            prep3,
            continue_verification=True,
            claim_configuration_identity=env3["cfg_id"],
            relationship_configuration_identity=env3["cfg_id"],
            limits=env3["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    assert [c["kind"] for c in env3["calls"]] == ["qa", "claims"]
    assert exec3.finalization is not None
    assert exec3.finalization.status == "complete"
    assert len(exec3.finalization.findings) == 2
    assert exec3.finalization.relationships == ()
    assert exec3.finalization.proposition_coverage == ()
    assert exec3.finalization.requested_operation_coverage == "complete"


def test_supported_explicit_relationship_and_withheld_or_unsupported_assessments(tmp_path):
    # 1) Supported explicit relationship with supported premises.
    env_sup = _harness(tmp_path / "supported")
    coord_sup = env_sup["coordinator"]
    prep_sup = coord_sup.prepare_new(
        env_sup["search"],
        env_sup["request"],
        configuration_identity=env_sup["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env_sup["limits"],
        token_ceiling=200_000,
        request_ceiling=5,
        authorization_expires_at=1000.0,
    )
    exec_sup = asyncio.run(
        coord_sup.execute_new(
            prep_sup,
            continue_verification=True,
            claim_configuration_identity=env_sup["cfg_id"],
            relationship_configuration_identity=env_sup["cfg_id"],
            limits=env_sup["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    snap_sup = exec_sup.finalization
    assert snap_sup is not None and snap_sup.status == "complete"
    assert len(snap_sup.findings) == 2 and len(snap_sup.relationships) == 1
    assert snap_sup.relationships[0].proposition_ids == (snap_sup.proposition_coverage[0].proposition_id,)
    assert snap_sup.proposition_coverage[0].eligible_for_conclusion is True
    assert snap_sup.proposition_coverage[0].status_reason_category == "supported"
    assert coord_sup.open_finalized("w", exec_sup.finalized_result_id) == snap_sup

    # 2) Withheld superiority assessment (unknown baseline context triggers Phase 6C.2 withholding).
    def superiority_qa(paper_refs, supplied, _prompt, _schema):
        return {
            "completeness": "complete",
            "findings": [
                {
                    "finding_ref": "f1",
                    "paper_ref": paper_refs["p1"],
                    "text": "Paper p1 achieves 91.2% accuracy.",
                    "evidence_aliases": [supplied["p1"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
                {
                    "finding_ref": "f2",
                    "paper_ref": paper_refs["p2"],
                    "text": "Paper p2 achieves 88.0% accuracy.",
                    "evidence_aliases": [supplied["p2"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
            ],
            "relationships": [
                {
                    "relationship_ref": "rel-sup",
                    "kind": "superiority",
                    "text": "Paper p1 outperforms p2 on accuracy.",
                    "scientific_scope": "Accuracy comparison",
                    "material_dimensions": ["baseline", "metric", "scope"],
                    "target_dimensions": [],
                    "premise_refs": ["f1", "f2"],
                }
            ],
        }

    env_withheld = _harness(tmp_path / "withheld", qa_builder=superiority_qa)
    coord_wh = env_withheld["coordinator"]
    prep_wh = coord_wh.prepare_new(
        env_withheld["search"],
        env_withheld["request"],
        configuration_identity=env_withheld["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env_withheld["limits"],
        token_ceiling=200_000,
        request_ceiling=5,
        authorization_expires_at=1000.0,
    )
    exec_wh = asyncio.run(
        coord_wh.execute_new(
            prep_wh,
            continue_verification=True,
            claim_configuration_identity=env_withheld["cfg_id"],
            relationship_configuration_identity=env_withheld["cfg_id"],
            limits=env_withheld["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    snap_wh = exec_wh.finalization
    assert snap_wh is not None
    assert snap_wh.status == "partial" and snap_wh.semantic_status == "supported"
    assert len(snap_wh.findings) == 2 and snap_wh.relationships == ()
    pcov = snap_wh.proposition_coverage[0]
    assert pcov.scientific_outcome == "withheld"
    assert pcov.status_reason_category == "withheld"
    assert pcov.eligible_for_conclusion is False
    assert pcov.exclusion_or_withholding_reason is not None
    assert "withheld_relationship_assessments" in snap_wh.exclusion_reasons
    assert coord_wh.open_finalized("w", exec_wh.finalized_result_id) == snap_wh

    # 3) Unsupported relationship assessment stays out of finalized relationships.
    env_unsup = _harness(tmp_path / "unsupported_rel", relationship_verdict="unsupported")
    coord_un = env_unsup["coordinator"]
    prep_un = coord_un.prepare_new(
        env_unsup["search"],
        env_unsup["request"],
        configuration_identity=env_unsup["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env_unsup["limits"],
        token_ceiling=200_000,
        request_ceiling=5,
        authorization_expires_at=1000.0,
    )
    exec_un = asyncio.run(
        coord_un.execute_new(
            prep_un,
            continue_verification=True,
            claim_configuration_identity=env_unsup["cfg_id"],
            relationship_configuration_identity=env_unsup["cfg_id"],
            limits=env_unsup["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    snap_un = exec_un.finalization
    assert snap_un is not None and snap_un.status == "partial"
    assert len(snap_un.findings) == 2 and snap_un.relationships == ()
    assert snap_un.proposition_coverage[0].scientific_outcome == "unsupported"
    assert snap_un.proposition_coverage[0].status_reason_category == "unsupported"
    assert snap_un.proposition_coverage[0].eligible_for_conclusion is False
    assert coord_un.open_finalized("w", exec_un.finalized_result_id) == snap_un


def test_mixed_findings_blocked_propositions_unregistered_and_duplicate_propositions(tmp_path):
    def build_qa(paper_refs, supplied, _prompt, _schema):
        return {
            "completeness": "complete",
            "findings": [
                {
                    "finding_ref": "f1",
                    "paper_ref": paper_refs["p1"],
                    "text": "Alpha supported claim.",
                    "evidence_aliases": [supplied["p1"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
                {
                    "finding_ref": "f2",
                    "paper_ref": paper_refs["p1"],
                    "text": "Beta unsupported claim.",
                    "evidence_aliases": [supplied["p1"][1]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
                {
                    "finding_ref": "f3",
                    "paper_ref": paper_refs["p2"],
                    "text": "Gamma supported claim.",
                    "evidence_aliases": [supplied["p2"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
                {
                    "finding_ref": "f4",
                    "paper_ref": paper_refs["p2"],
                    "text": "Delta insufficient claim.",
                    "evidence_aliases": [supplied["p2"][1]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
            ],
            "relationships": [
                {
                    "relationship_ref": "rel-dup-1",
                    "kind": "agreement",
                    "text": "Alpha and gamma agree.",
                    "scientific_scope": "Accuracy",
                    "material_dimensions": ["scope"],
                    "target_dimensions": [],
                    "premise_refs": ["f1", "f3"],
                },
                {
                    "relationship_ref": "rel-dup-2",
                    "kind": "agreement",
                    "text": "Alpha and gamma agree.",
                    "scientific_scope": "Accuracy",
                    "material_dimensions": ["scope"],
                    "target_dimensions": [],
                    "premise_refs": ["f1", "f3"],
                },
                {
                    "relationship_ref": "rel-blocked",
                    "kind": "disagreement",
                    "text": "Beta and delta disagree.",
                    "scientific_scope": "Accuracy",
                    "material_dimensions": ["scope"],
                    "target_dimensions": [],
                    "premise_refs": ["f2", "f4"],
                },
            ],
        }

    env = _harness(
        tmp_path / "mixed",
        items_per_paper=2,
        qa_builder=build_qa,
        claim_verdicts={
            "Beta unsupported": "unsupported",
            "Delta insufficient": "insufficient_evidence",
        },
    )
    coord = env["coordinator"]
    prep = coord.prepare_new(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    # First execute with relationship verification skipped -> eligible propositions are NOT registered yet!
    partial_no_rel = asyncio.run(
        coord.execute_new(
            prep,
            continue_verification=True,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=None,
            limits=env["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    snap1 = partial_no_rel.finalization
    assert snap1 is not None and snap1.status == "partial"
    assert len(snap1.findings) == 2 and snap1.relationships == ()
    assert len(snap1.proposition_coverage) == 3
    p_dup1, p_dup2, p_blk = snap1.proposition_coverage
    assert p_dup1.canonical_candidate_id is None
    assert p_dup1.status_reason_category == "configuration_unavailable"
    assert p_dup1.execution_state == "authorization_denied_or_unavailable"
    assert p_dup1.execution_evidence is not None
    assert p_dup1.execution_evidence.candidate_id == p_dup1.canonical_request_identity
    assert p_dup2.canonical_candidate_id is None and p_dup2.status_reason_category == "configuration_unavailable"
    assert p_dup1.shared_with_proposition_ids == (p_dup2.proposition_id,)
    assert p_blk.execution_state == "blocked_by_premise" and p_blk.status_reason_category == "unsupported_premise"
    assert p_blk.premise_scientific_outcomes == ("unsupported", "insufficient_evidence")
    assert coord.open_finalized("w", partial_no_rel.finalized_result_id) == snap1

    # Continue with relationship verification -> Rev 2 shares 1 assessment for rel-dup-1 & rel-dup-2.
    res2 = asyncio.run(
        coord.verify_existing(
            prep.workflow,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    snap2 = res2.finalization
    assert snap2 is not None and snap2.status == "partial"
    assert len(snap2.findings) == 2
    assert len(snap2.relationships) == 1
    assert snap2.relationships[0].proposition_ids == (p_dup1.proposition_id, p_dup2.proposition_id)
    assert len(snap2.proposition_coverage) == 3
    assert snap2.proposition_coverage[0].eligible_for_conclusion is True
    assert snap2.proposition_coverage[1].eligible_for_conclusion is True
    assert snap2.proposition_coverage[0].relationship_result_id == snap2.proposition_coverage[1].relationship_result_id
    assert snap2.proposition_coverage[2].eligible_for_conclusion is False
    assert snap2.proposition_coverage[2].status_reason_category == "unsupported_premise"
    assert coord.open_finalized("w", partial_no_rel.finalized_result_id) == snap1
    assert coord.open_finalized("w", res2.finalized_result_id) == snap2


def test_zero_finding_abstention_missing_parent_and_partial_grounded_answer(tmp_path):
    # 1) Zero-finding grounded answer finalizes as explicit deterministic abstention.
    def abstained_qa(_paper_refs, _supplied, _prompt, _schema):
        return {"completeness": "abstained", "findings": [], "relationships": []}

    env1 = _harness(tmp_path / "abstained", qa_builder=abstained_qa)
    coord1 = env1["coordinator"]
    prep1 = coord1.prepare_new(
        env1["search"],
        env1["request"],
        configuration_identity=env1["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env1["limits"],
        token_ceiling=100_000,
        request_ceiling=3,
        authorization_expires_at=1000.0,
    )
    exec1 = asyncio.run(
        coord1.execute_new(
            prep1,
            continue_verification=True,
            claim_configuration_identity=env1["cfg_id"],
            relationship_configuration_identity=env1["cfg_id"],
            limits=env1["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    assert [c["kind"] for c in env1["calls"]] == ["qa"]
    snap1 = exec1.finalization
    assert snap1 is not None
    assert snap1.status == "abstained" and snap1.semantic_status == "insufficient"
    assert snap1.requested_operation_coverage == "abstained"
    assert snap1.answer_completeness == "abstained"
    assert snap1.findings == () and snap1.relationships == () and snap1.proposition_coverage == ()
    assert coord1.open_finalized("w", exec1.finalized_result_id) == snap1

    # 2) Workflow without completed grounded parent remains recoverable and refuses finalization.
    env2 = _harness(tmp_path / "no_parent", allow_qa=False)
    coord2 = env2["coordinator"]
    prep2 = coord2.prepare_new(
        env2["search"],
        env2["request"],
        configuration_identity=env2["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env2["limits"],
        token_ceiling=100_000,
        request_ceiling=3,
        authorization_expires_at=1000.0,
    )
    denied = asyncio.run(coord2.execute_new(prep2, continue_verification=True, finalize=True))
    assert denied.parent_result_id is None and denied.finalized_result_id is None and denied.finalization is None
    assert coord2.persistence.workflow_record("w", prep2.workflow.workflow_id)["state"] == "active"
    with pytest.raises(ValueError, match="no durably associated grounded parent"):
        coord2.build_finalization(prep2.workflow)

    # 3) Partial grounded answer stays partial in finalization even when all available findings are supported.
    def partial_qa(paper_refs, supplied, _prompt, _schema):
        return {
            "completeness": "partial",
            "findings": [
                {
                    "finding_ref": "f1",
                    "paper_ref": paper_refs["p1"],
                    "text": "Only p1 has evidence.",
                    "evidence_aliases": [supplied["p1"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                }
            ],
            "relationships": [],
        }

    env3 = _harness(tmp_path / "partial_ans", qa_builder=partial_qa)
    coord3 = env3["coordinator"]
    prep3 = coord3.prepare_new(
        env3["search"],
        env3["request"],
        configuration_identity=env3["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env3["limits"],
        token_ceiling=100_000,
        request_ceiling=4,
        authorization_expires_at=1000.0,
    )
    exec3 = asyncio.run(
        coord3.execute_new(
            prep3,
            continue_verification=True,
            claim_configuration_identity=env3["cfg_id"],
            relationship_configuration_identity=env3["cfg_id"],
            limits=env3["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    snap3 = exec3.finalization
    assert snap3 is not None
    assert len(snap3.findings) == 1
    assert snap3.answer_completeness == "partial"
    assert snap3.covered_paper_ids == ("p1",) and snap3.missing_paper_ids == ("p2",)
    assert snap3.requested_operation_coverage == "partial"
    assert snap3.status == "partial"
    assert coord3.open_finalized("w", exec3.finalized_result_id) == snap3


def test_legacy_v1_single_and_cross_paper_finalization_policy(tmp_path):
    env = _harness(tmp_path)
    coord = env["coordinator"]

    single_req = ResearchRetrievalRequest(
        scope=ResearchScope(workspace_id="w", paper_ids=("p1",)),
        query_text="Single paper v1 question.",
        index_bindings=(env["bindings"][0],),
        task_kind="single_paper",
    )
    v1_single_plan = env["qa"].prepare(
        env["search"],
        single_req,
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        reservation_limit=100_000,
        response_version="grounded-qa-v1",
        authorization_expires_at=1000.0,
    )
    v1_single = asyncio.run(env["qa"].execute(v1_single_plan))
    wf_single = coord.start_existing("w", v1_single.result_id, token_ceiling=100_000, request_ceiling=4)
    exec_single = asyncio.run(
        coord.verify_existing(
            wf_single,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    assert exec_single.finalization is not None
    assert exec_single.finalization.status == "complete"
    assert len(exec_single.finalization.findings) == 1
    assert coord.open_finalized("w", exec_single.finalized_result_id) == exec_single.finalization

    v1_cross_plan = env["qa"].prepare(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        reservation_limit=100_000,
        response_version="grounded-qa-v1",
        authorization_expires_at=1000.0,
    )
    v1_cross = asyncio.run(env["qa"].execute(v1_cross_plan))
    wf_cross = coord.start_existing("w", v1_cross.result_id, token_ceiling=100_000, request_ceiling=4)
    exec_cross = asyncio.run(
        coord.verify_existing(
            wf_cross,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    snap_cross = exec_cross.finalization
    assert snap_cross is not None
    assert snap_cross.status == "abstained" and snap_cross.semantic_status == "insufficient"
    assert snap_cross.findings == ()
    assert all(item.scientific_outcome == "supported" and not item.eligible_for_conclusion for item in snap_cross.finding_coverage)
    assert "legacy_cross_paper_qa_v1_excluded" in snap_cross.exclusion_reasons
    assert coord.open_finalized("w", exec_cross.finalized_result_id) == snap_cross


def test_adversarial_parent_injected_relationship_tampered_snapshot_and_dependencies(tmp_path):
    env = _harness(tmp_path)
    coord = env["coordinator"]
    # Prepare v2 answer WITHOUT relationship propositions in the original answer.
    def no_rel_qa(paper_refs, supplied, _prompt, _schema):
        return {
            "completeness": "complete",
            "findings": [
                {
                    "finding_ref": "f1",
                    "paper_ref": paper_refs["p1"],
                    "text": "Paper p1 achieves 91.2%.",
                    "evidence_aliases": [supplied["p1"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
                {
                    "finding_ref": "f2",
                    "paper_ref": paper_refs["p2"],
                    "text": "Paper p2 achieves 91.2%.",
                    "evidence_aliases": [supplied["p2"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
            ],
            "relationships": [],
        }

    env_no_rel = _harness(tmp_path / "inject", qa_builder=no_rel_qa)
    coord_nr = env_no_rel["coordinator"]
    prep_nr = coord_nr.prepare_new(
        env_no_rel["search"],
        env_no_rel["request"],
        configuration_identity=env_no_rel["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env_no_rel["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    exec_nr = asyncio.run(
        coord_nr.execute_new(
            prep_nr,
            continue_verification=True,
            claim_configuration_identity=env_no_rel["cfg_id"],
            relationship_configuration_identity=env_no_rel["cfg_id"],
            limits=env_no_rel["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    snap_nr = exec_nr.finalization
    assert snap_nr is not None and snap_nr.status == "complete"

    # 1) Caller omitting findings or altering snapshot fails closed.
    with pytest.raises(PersistenceValidationError, match="authoritative inventory and eligibility"):
        coord_nr.persist_finalization(
            prep_nr.workflow, snap_nr.model_copy(update={"finding_coverage": snap_nr.finding_coverage[1:]})
        )

    # 2) Injected relationship absent from original grounded answer is rejected!
    claim_rids = tuple(item.claim_result_id for item in snap_nr.finding_coverage if item.claim_result_id)
    injected_input = RelationshipCandidateInput(
        premise_result_ids=claim_rids,
        proposition=RelationshipProposition(
            kind="agreement",
            text="Injected unauthored agreement.",
            scientific_scope="Injected",
            material_dimensions=("scope",),
        ),
    )
    injected_plan = plan_relationship_batches(
        persistence=coord_nr.persistence,
        workspace_id="w",
        candidates=(injected_input,),
        configuration_identity=env_no_rel["cfg_id"],
        scheduler=env_no_rel["scheduler"],
        limits=env_no_rel["limits"],
        aggregate_token_budget=100_000,
        paper_ids=("p1", "p2"),
    )
    # Re-open workflow state to 'partial' in test only to verify build_verified_finalization rejects injection.
    with coord_nr.persistence.database.transaction() as db:
        db.execute(
            "UPDATE research_workflows SET state='active' WHERE workspace_id=? AND workflow_id=?",
            ("w", prep_nr.workflow.workflow_id),
        )
    register_relationship_proposition(coord_nr.persistence, prep_nr.workflow, injected_plan.outcomes[0].candidate)
    with pytest.raises(ValueError, match="absent from or incompatible with the authoritative grounded answer"):
        coord_nr.build_finalization(prep_nr.workflow)

    # 3) Substituted proposition text/dimensions on an explicit-proposition workflow fails closed,
    # and tampering finalized snapshot/dependencies fails open_finalized with 0 transport.
    prep_sub = coord.prepare_new(
        env["search"],
        env["request"].model_copy(update={"query_text": "Compare accuracy (substituted prop check)."}),
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    gen_sub = asyncio.run(coord.execute_new(prep_sub, continue_verification=False))
    cands_sub = candidates_from_persisted_result(coord.persistence, "w", gen_sub.parent_result_id, "grounded_qa")
    # First attach claims cleanly so premise results exist, then register a substituted proposition candidate.
    exec_sub_claims = asyncio.run(
        coord.verify_existing(
            prep_sub.workflow,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=None,
            limits=env["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert exec_sub_claims.claims is not None
    sub_by_cid = {item.candidate_id: item.result_id for item in exec_sub_claims.claims.candidate_results if item.result_id is not None}
    sub_claim_rids = tuple(sub_by_cid[c.candidate_id] for c in cands_sub)
    sub_input = RelationshipCandidateInput(
        premise_result_ids=sub_claim_rids,
        proposition=RelationshipProposition(
            kind="agreement",
            text="Substituted proposition text not authored in original answer.",
            scientific_scope="Reported validation accuracy",
            material_dimensions=("task", "metric", "baseline"),
        ),
    )
    sub_plan = plan_relationship_batches(
        persistence=coord.persistence,
        workspace_id="w",
        candidates=(sub_input,),
        configuration_identity=env["cfg_id"],
        scheduler=env["scheduler"],
        limits=env["limits"],
        aggregate_token_budget=100_000,
        paper_ids=("p1", "p2"),
    )
    register_relationship_proposition(coord.persistence, prep_sub.workflow, sub_plan.outcomes[0].candidate)
    with pytest.raises(ValueError, match="absent from or incompatible with the authoritative grounded answer"):
        coord.build_finalization(prep_sub.workflow)

    prep = coord.prepare_new(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    exec_full = asyncio.run(
        coord.execute_new(
            prep,
            continue_verification=True,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    assert exec_full.finalized_result_id is not None
    # Verify tampering dependencies on the finalized result fails open_finalized with 0 transport.
    calls_before = len(env["calls"])
    with coord.persistence.database.transaction() as db:
        db.execute(
            "DELETE FROM research_result_dependencies WHERE workspace_id=? AND result_id=? AND dependency_number=0",
            ("w", exec_full.finalized_result_id),
        )
    with pytest.raises(PersistenceValidationError, match="dependencies"):
        coord.open_finalized("w", exec_full.finalized_result_id)
    assert len(env["calls"]) == calls_before

    # 4) Multiple grounded parents or wrong parent association fails authoritative reconstruction.
    with coord.persistence.database.transaction() as db:
        db.execute(
            "INSERT INTO research_workflow_results(workspace_id,workflow_id,role,result_id,association_kind,operation_id,reservation_id,created_at_utc) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (
                "w",
                prep.workflow.workflow_id,
                "grounded_parent",
                gen_sub.parent_result_id,
                "historical_reuse",
                None,
                None,
                "2026-06-01T12:00:00+00:00",
            ),
        )
    with pytest.raises(ValueError, match="exactly one authoritative grounded parent"):
        coord.build_finalization(prep.workflow)

    # 5) Forged / incompatible claim verification association for another parent fails reconstruction.
    prep_other = coord.prepare_new(
        env["search"],
        env["request"].model_copy(update={"query_text": "Compare accuracy (forged claim check)."}),
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    gen_other = asyncio.run(coord.execute_new(prep_other, continue_verification=False))
    wrong_claim_rid = next(iter(sub_by_cid.values()))
    with coord.persistence.database.transaction() as db:
        db.execute(
            "INSERT INTO research_workflow_results(workspace_id,workflow_id,role,result_id,association_kind,operation_id,reservation_id,created_at_utc) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (
                "w",
                prep_other.workflow.workflow_id,
                "claim_verification",
                wrong_claim_rid,
                "historical_reuse",
                None,
                None,
                "2026-06-01T12:00:00+00:00",
            ),
        )
    with pytest.raises(ValueError, match="persisted claim verification does not match the full parent candidate inventory"):
        coord.build_finalization(prep_other.workflow)


def test_recovery_before_and_after_persistence_invalid_response_and_stage_isolation(tmp_path, monkeypatch):
    # 1) awaiting_persistence before recovery -> finalizes with pending_persistence; recovers cleanly with 0 transport.
    env = _harness(tmp_path / "awaiting")
    coord = env["coordinator"]
    prep = coord.prepare_new(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    orig_rel_persist = env["relationships"]._persist_batch_assessments
    monkeypatch.setattr(
        env["relationships"],
        "_persist_batch_assessments",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("injected relationship persistence failure")),
    )
    awaiting = asyncio.run(
        coord.execute_new(
            prep,
            continue_verification=True,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    assert awaiting.relationships is not None and awaiting.relationships.status == "awaiting_persistence"
    snap1 = awaiting.finalization
    assert snap1 is not None and snap1.status == "partial"
    assert snap1.proposition_coverage[0].status_reason_category == "pending_persistence"
    assert coord.open_finalized("w", awaiting.finalized_result_id) == snap1

    monkeypatch.setattr(env["relationships"], "_persist_batch_assessments", orig_rel_persist)
    calls_before = len(env["calls"])
    recovered_exec = asyncio.run(
        coord.verify_existing(
            prep.workflow,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    assert len(env["calls"]) == calls_before
    assert recovered_exec.finalization is not None and recovered_exec.finalization.status == "complete"
    assert coord.open_finalized("w", awaiting.finalized_result_id) == snap1
    assert coord.open_finalized("w", recovered_exec.finalized_result_id) == recovered_exec.finalization

    # 2) Multi-batch claim stage isolation: batch 0 succeeds, batch 1 fails validation after transport!
    env2 = _harness(tmp_path / "stage_iso")
    coord2 = env2["coordinator"]
    prep2 = coord2.prepare_new(
        env2["search"],
        env2["request"],
        configuration_identity=env2["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env2["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    gen2 = asyncio.run(coord2.execute_new(prep2, continue_verification=False))
    cands2 = candidates_from_persisted_result(coord2.persistence, "w", gen2.parent_result_id, "grounded_qa")
    # Force 2 separate claim batches (1 per paper/candidate).
    batch_limits = CapacityLimits(max_evidence_objects=1, max_representations=1, max_content_bytes=1_000_000)
    from scholarlens.core import claim_verification as cv_mod
    orig_validate = cv_mod.validate_verification_response

    def fail_second_batch(content, batch):
        if batch.batch_index == 1:
            raise ValueError("synthetic invalid claim response on batch 1")
        return orig_validate(content, batch)

    from scholarlens.core import verification_workflow as vw_mod
    monkeypatch.setattr(vw_mod, "validate_verification_response", fail_second_batch)
    iso_exec = asyncio.run(
        coord2.verify_existing(
            prep2.workflow,
            claim_configuration_identity=env2["cfg_id"],
            relationship_configuration_identity=env2["cfg_id"],
            limits=batch_limits,
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    snap_iso = iso_exec.finalization
    assert snap_iso is not None and snap_iso.status == "partial"
    assert len(snap_iso.findings) == 1
    assert snap_iso.finding_coverage[0].eligible_for_conclusion is True
    assert snap_iso.finding_coverage[1].eligible_for_conclusion is False
    assert snap_iso.finding_coverage[1].execution_state == "operational_failure"
    assert snap_iso.proposition_coverage[0].status_reason_category == "operational_failure"
    assert coord2.open_finalized("w", iso_exec.finalized_result_id) == snap_iso


def test_historical_reopening_across_continuation_in_flight_completion_and_later_cancellation(tmp_path):
    # 1) Historical reopening after captured in_flight attempt later receives durable outcome.
    env1 = _harness(tmp_path / "inflight")
    coord1 = env1["coordinator"]
    prep1 = coord1.prepare_new(
        env1["search"],
        env1["request"],
        configuration_identity=env1["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env1["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    gen1 = asyncio.run(coord1.execute_new(prep1, continue_verification=False))
    cands1 = candidates_from_persisted_result(coord1.persistence, "w", gen1.parent_result_id, "grounded_qa")
    cplan1 = plan_verification_batches(
        coord1.persistence,
        ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
        cands1,
        registration=env1["claims"].scheduler.registered_client(env1["cfg_id"]),
        limits=env1["limits"],
        aggregate_token_budget=100_000,
    )
    # Manually authorize and checkpoint dispatch start (leaving attempt in_flight with no outcome row).
    bind1 = coord1._make_authorization_binder(prep1.workflow, "claim_verification")
    auth1 = bind1(env1["claims"]._build_authorization(cplan1, authorization_expires_at=1000.0), cplan1)
    grant1 = asyncio.run(env1["consent"].confirm_exact_verification(cplan1, auth1))
    op_id1 = asyncio.run(env1["scheduler"].authorize_operation(auth1, expected_receipt_id=grant1.receipt_id))
    batch1 = cplan1.batches[0]
    stage1 = "verification_batch_0"
    attempt1 = ResearchAttemptContract(
        workspace_id="w",
        attempt_id="att-" + hashlib.sha256(f"{op_id1}:{stage1}:1".encode("utf-8")).hexdigest()[:32],
        operation_id=op_id1,
        stage_id=stage1,
        attempt_number=1,
        request_identity=batch1.request.request_identity,
        payload_identity=batch1.payload.payload_identity,
        accounting_identity=accounting_identity(batch1.accounting),
        estimated_reserved_tokens=batch1.accounting.total_token_reservation,
        started_at_utc=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
    )
    op_ver, stage_ver = coord1.persistence.checkpoint_dispatch_start(
        manifest=batch1.manifest,
        request=batch1.request,
        payload=batch1.payload,
        accounting=batch1.accounting,
        attempt=attempt1,
        provider_id=auth1.stages[0].provider_id,
        now_utc=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
        expected_operation_version=1,
        expected_stage_version=1,
        max_attempts=auth1.max_request_attempts,
        max_reserved_tokens=auth1.max_reserved_tokens,
        provider_window_seconds=60.0,
        provider_max_requests=50,
        provider_max_tokens=500_000,
    )
    rev1_inflight = coord1.persist_finalization(prep1.workflow)
    snap1_inflight = coord1.open_finalized("w", rev1_inflight.result_id)
    assert snap1_inflight.finding_coverage[0].execution_state == "unknown_remote_outcome"
    assert snap1_inflight.finding_coverage[0].execution_evidence.attempts[0].outcome == "in_flight"
    assert snap1_inflight.finding_coverage[0].execution_evidence.attempts[0].durable_outcome is None

    # Now complete the in-flight attempt with a durable outcome.
    outcome1 = ResearchAttemptOutcome(
        workspace_id="w",
        attempt_id=attempt1.attempt_id,
        outcome="outcome_unknown",
        failure_category="timeout",
        completed_at_utc=datetime(2026, 6, 1, 12, 1, tzinfo=timezone.utc),
    )
    coord1.persistence.checkpoint_dispatch_completion(
        outcome=outcome1,
        response=None,
        operation_id=op_id1,
        stage_id=stage1,
        expected_operation_version=op_ver,
        expected_stage_version=stage_ver,
        operation_state="outcome_unknown",
        now_utc=datetime(2026, 6, 1, 12, 1, tzinfo=timezone.utc),
    )
    assert coord1.open_finalized("w", rev1_inflight.result_id) == snap1_inflight

    # 2) Historical reopening after subsequent cancellation of an authorized pending operation.
    env2 = _harness(tmp_path / "cancel_later")
    coord2 = env2["coordinator"]
    prep2 = coord2.prepare_new(
        env2["search"],
        env2["request"],
        configuration_identity=env2["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env2["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    gen2 = asyncio.run(coord2.execute_new(prep2, continue_verification=False))
    cands2 = candidates_from_persisted_result(coord2.persistence, "w", gen2.parent_result_id, "grounded_qa")
    cplan2 = plan_verification_batches(
        coord2.persistence,
        ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
        cands2,
        registration=env2["claims"].scheduler.registered_client(env2["cfg_id"]),
        limits=env2["limits"],
        aggregate_token_budget=100_000,
    )
    bind2 = coord2._make_authorization_binder(prep2.workflow, "claim_verification")
    auth2 = bind2(env2["claims"]._build_authorization(cplan2, authorization_expires_at=1000.0), cplan2)
    grant2 = asyncio.run(env2["consent"].confirm_exact_verification(cplan2, auth2))
    op_id2 = asyncio.run(env2["scheduler"].authorize_operation(auth2, expected_receipt_id=grant2.receipt_id))

    rev1_pending = coord2.persist_finalization(prep2.workflow)
    snap1_pending = coord2.open_finalized("w", rev1_pending.result_id)
    assert snap1_pending.finding_coverage[0].execution_state == "not_attempted"
    assert snap1_pending.finding_coverage[0].execution_evidence.operation_state_at_finalization == "authorized"

    # Subsequently cancel the pending operation.
    env2["scheduler"].cancel(op_id2)
    assert coord2.open_finalized("w", rev1_pending.result_id) == snap1_pending


def test_historical_diagnostic_immutability_and_unattached_reservation_later_authorized(tmp_path, monkeypatch):
    # 1) Claim invalid-response diagnostic persistence failure -> Rev 1 (pending_persistence) ->
    # recovery persists diagnostic without redispatch -> Rev 2 (operational_failure); both revisions reopen!
    from scholarlens.core import claim_verification as cv_mod
    from scholarlens.core import verification_workflow as vw_mod
    from scholarlens.core import relationship_workflow as rw_mod

    env_c = _harness(tmp_path / "claim_diag")
    coord_c = env_c["coordinator"]
    prep_c = coord_c.prepare_new(
        env_c["search"],
        env_c["request"],
        configuration_identity=env_c["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env_c["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    orig_claim_val = cv_mod.validate_verification_response
    orig_claim_diag = env_c["claims"]._persist_invalid_diagnostic
    monkeypatch.setattr(
        vw_mod,
        "validate_verification_response",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("synthetic invalid claim response")),
    )
    monkeypatch.setattr(
        env_c["claims"],
        "_persist_invalid_diagnostic",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("injected claim diagnostic failure")),
    )
    c_fail = asyncio.run(
        coord_c.execute_new(
            prep_c,
            continue_verification=True,
            claim_configuration_identity=env_c["cfg_id"],
            relationship_configuration_identity=env_c["cfg_id"],
            limits=env_c["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    assert c_fail.claims is not None and c_fail.claims.status == "awaiting_persistence"
    rev1_c = c_fail.finalization
    assert rev1_c is not None and rev1_c.status == "abstained"
    assert rev1_c.finding_coverage[0].execution_state == "operational_failure"
    assert rev1_c.finding_coverage[0].execution_evidence.diagnostic_result_id is None
    assert rev1_c.proposition_coverage[0].execution_state == "blocked_by_premise"
    assert rev1_c.proposition_coverage[0].status_reason_category == "pending_persistence"
    assert coord_c.open_finalized("w", c_fail.finalized_result_id) == rev1_c

    # Recover invalid diagnostic without redispatch -> persists invalid diagnostic row.
    monkeypatch.setattr(env_c["claims"], "_persist_invalid_diagnostic", orig_claim_diag)
    calls_before_c = len(env_c["calls"])
    c_rec = asyncio.run(
        coord_c.verify_existing(
            prep_c.workflow,
            claim_configuration_identity=env_c["cfg_id"],
            relationship_configuration_identity=env_c["cfg_id"],
            limits=env_c["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    assert len(env_c["calls"]) == calls_before_c
    rev2_c = c_rec.finalization
    assert rev2_c is not None and rev2_c.result_id != rev1_c.semantic_identity if hasattr(rev2_c, "result_id") else True
    assert c_rec.finalized_result_id != c_fail.finalized_result_id
    assert rev2_c.finding_coverage[0].execution_state == "operational_failure"
    assert rev2_c.finding_coverage[0].execution_evidence.diagnostic_result_id is not None
    assert rev2_c.proposition_coverage[0].execution_state == "blocked_by_premise"
    assert rev2_c.proposition_coverage[0].status_reason_category == "operational_failure"
    # Critical check: earlier Rev 1 STILL reopens with pending_persistence!
    assert coord_c.open_finalized("w", c_fail.finalized_result_id) == rev1_c
    assert coord_c.open_finalized("w", c_rec.finalized_result_id) == rev2_c

    # Restore claim validation before relationship diagnostic test.
    monkeypatch.setattr(vw_mod, "validate_verification_response", orig_claim_val)

    # 2) Relationship invalid-response diagnostic persistence failure -> Rev 1 (pending_persistence) ->
    # recovery persists diagnostic without redispatch -> Rev 2 (operational_failure); both revisions reopen!
    env_r = _harness(tmp_path / "rel_diag")
    coord_r = env_r["coordinator"]
    prep_r = coord_r.prepare_new(
        env_r["search"],
        env_r["request"],
        configuration_identity=env_r["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env_r["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    orig_rel_diag = env_r["relationships"]._persist_invalid_diagnostic
    monkeypatch.setattr(
        rw_mod,
        "validate_relationship_response",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("synthetic invalid relationship response")),
    )
    monkeypatch.setattr(
        env_r["relationships"],
        "_persist_invalid_diagnostic",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("injected rel diagnostic failure")),
    )
    r_fail = asyncio.run(
        coord_r.execute_new(
            prep_r,
            continue_verification=True,
            claim_configuration_identity=env_r["cfg_id"],
            relationship_configuration_identity=env_r["cfg_id"],
            limits=env_r["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    assert r_fail.relationships is not None and r_fail.relationships.status == "awaiting_persistence"
    rev1_r = r_fail.finalization
    assert rev1_r is not None and rev1_r.status == "partial"
    assert rev1_r.proposition_coverage[0].status_reason_category == "pending_persistence"
    assert rev1_r.proposition_coverage[0].execution_evidence.diagnostic_result_id is None
    assert coord_r.open_finalized("w", r_fail.finalized_result_id) == rev1_r

    monkeypatch.setattr(env_r["relationships"], "_persist_invalid_diagnostic", orig_rel_diag)
    calls_before_r = len(env_r["calls"])
    r_rec = asyncio.run(
        coord_r.verify_existing(
            prep_r.workflow,
            claim_configuration_identity=env_r["cfg_id"],
            relationship_configuration_identity=env_r["cfg_id"],
            limits=env_r["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    assert len(env_r["calls"]) == calls_before_r
    rev2_r = r_rec.finalization
    assert rev2_r is not None and r_rec.finalized_result_id != r_fail.finalized_result_id
    assert rev2_r.proposition_coverage[0].status_reason_category == "operational_failure"
    diag_id = rev2_r.proposition_coverage[0].execution_evidence.diagnostic_result_id
    assert diag_id is not None
    # Both Rev 1 and Rev 2 reopen with 0 transport.
    assert coord_r.open_finalized("w", r_fail.finalized_result_id) == rev1_r
    assert coord_r.open_finalized("w", r_rec.finalized_result_id) == rev2_r

    # Tampered diagnostic binding fails closed without accepting non-diagnostic results.
    from scholarlens.core.verified_workflow import _validate_revision_execution_evidence

    bad_diag_ev = rev2_r.proposition_coverage[0].execution_evidence.model_copy(
        update={"diagnostic_result_id": r_rec.parent_result_id}
    )
    with pytest.raises(PersistenceValidationError, match="diagnostic binding is invalid"):
        _validate_revision_execution_evidence(
            coord_r.persistence,
            prep_r.workflow.workflow_id,
            "w",
            rev2_r.relationship_coverage[0].candidate,
            "operational_failure",
            bad_diag_ev,
            "relationship_verification",
        )

    # 3) Previously unattached reserved operation subsequently receives authorization -> Rev 1 still reopens!
    env_u = _harness(tmp_path / "unattached")
    coord_u = env_u["coordinator"]
    prep_u = coord_u.prepare_new(
        env_u["search"],
        env_u["request"],
        configuration_identity=env_u["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env_u["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    gen_u = asyncio.run(coord_u.execute_new(prep_u, continue_verification=False))
    cands_u = candidates_from_persisted_result(coord_u.persistence, "w", gen_u.parent_result_id, "grounded_qa")
    cplan_u = plan_verification_batches(
        coord_u.persistence,
        ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
        cands_u,
        registration=env_u["claims"].scheduler.registered_client(env_u["cfg_id"]),
        limits=env_u["limits"],
        aggregate_token_budget=100_000,
    )
    bind_u = coord_u._make_authorization_binder(prep_u.workflow, "claim_verification")
    auth_u = bind_u(env_u["claims"]._build_authorization(cplan_u, authorization_expires_at=1000.0), cplan_u)
    # Persist Rev 1 BEFORE authorize_operation attaches an operation_id to the reservation!
    rev1_u = coord_u.persist_finalization(prep_u.workflow)
    snap1_u = coord_u.open_finalized("w", rev1_u.result_id)
    assert snap1_u.finding_coverage[0].execution_state == "not_attempted"
    assert snap1_u.finding_coverage[0].execution_evidence.source == "reservation"
    assert snap1_u.finding_coverage[0].execution_evidence.operation_id is None
    assert snap1_u.finding_coverage[0].execution_evidence.reservation_state_at_finalization == "reserved"

    # Now authorize the previously unattached reservation (attaching operation_id and updating state='attached').
    grant_u = asyncio.run(env_u["consent"].confirm_exact_verification(cplan_u, auth_u))
    op_id_u = asyncio.run(env_u["scheduler"].authorize_operation(auth_u, expected_receipt_id=grant_u.receipt_id))
    res_row = next(
        item
        for item in coord_u.persistence.workflow_record("w", prep_u.workflow.workflow_id)["reservations"]
        if item["reservation_id"] == bind_u.reservation
    )
    assert res_row["operation_id"] == op_id_u and res_row["state"] == "attached"
    # Rev 1 STILL reopens with its exact pre-authorization captured evidence and zero transport!
    assert coord_u.open_finalized("w", rev1_u.result_id) == snap1_u


def test_authoritative_unregistered_proposition_exclusions_and_historical_reopening(tmp_path):
    # 1) Unavailable configuration with duplicate propositions -> persisted authoritative exclusion,
    # continuation to completion, and independent reopening of both revisions.
    def dup_qa(paper_refs, supplied, _prompt, _schema):
        return {
            "completeness": "complete",
            "findings": [
                {
                    "finding_ref": "f1",
                    "paper_ref": paper_refs["p1"],
                    "text": "Paper p1 achieves 91.2% accuracy.",
                    "evidence_aliases": [supplied["p1"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
                {
                    "finding_ref": "f2",
                    "paper_ref": paper_refs["p2"],
                    "text": "Paper p2 achieves 91.2% accuracy.",
                    "evidence_aliases": [supplied["p2"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
            ],
            "relationships": [
                {
                    "relationship_ref": "r1",
                    "kind": "agreement",
                    "text": "Both papers report 91.2% accuracy.",
                    "scientific_scope": "Validation accuracy",
                    "material_dimensions": ["metric", "scope"],
                    "target_dimensions": [],
                    "premise_refs": ["f1", "f2"],
                },
                {
                    "relationship_ref": "r2",
                    "kind": "agreement",
                    "text": "Both papers report 91.2% accuracy.",
                    "scientific_scope": "Validation accuracy",
                    "material_dimensions": ["metric", "scope"],
                    "target_dimensions": [],
                    "premise_refs": ["f1", "f2"],
                },
            ],
        }

    env_cfg = _harness(tmp_path / "cfg_unavail", qa_builder=dup_qa)
    coord_cfg = env_cfg["coordinator"]
    prep_cfg = coord_cfg.prepare_new(
        env_cfg["search"],
        env_cfg["request"],
        configuration_identity=env_cfg["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env_cfg["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    exec_cfg = asyncio.run(
        coord_cfg.execute_new(
            prep_cfg,
            continue_verification=True,
            claim_configuration_identity=env_cfg["cfg_id"],
            relationship_configuration_identity=None,
            limits=env_cfg["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    snap_cfg1 = exec_cfg.finalization
    assert snap_cfg1 is not None and snap_cfg1.status == "partial"
    assert len(snap_cfg1.proposition_coverage) == 2
    for pc in snap_cfg1.proposition_coverage:
        assert pc.canonical_candidate_id is None
        assert pc.canonical_request_identity is not None
        assert pc.status_reason_category == "configuration_unavailable"
        assert pc.execution_state == "authorization_denied_or_unavailable"
        assert pc.execution_evidence is not None
        assert pc.execution_evidence.source == "explicit_outcome"
        assert pc.execution_evidence.candidate_id == pc.canonical_request_identity
    assert coord_cfg.open_finalized("w", exec_cfg.finalized_result_id) == snap_cfg1

    # Tampering snapshot status_reason_category without durable evidence fails closed.
    bad_forged = snap_cfg1.model_copy(
        update={
            "proposition_coverage": (
                snap_cfg1.proposition_coverage[0].model_copy(
                    update={"execution_evidence": None, "status_reason_category": "unverified", "execution_state": "not_attempted"}
                ),
                snap_cfg1.proposition_coverage[1],
            )
        }
    )
    with pytest.raises(PersistenceValidationError, match="authoritative inventory and eligibility"):
        coord_cfg.persist_finalization(prep_cfg.workflow, bad_forged)

    # Continue with relationship configuration -> Rev 2 completes and both revisions reopen.
    exec_cfg2 = asyncio.run(
        coord_cfg.verify_existing(
            prep_cfg.workflow,
            claim_configuration_identity=env_cfg["cfg_id"],
            relationship_configuration_identity=env_cfg["cfg_id"],
            limits=env_cfg["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    snap_cfg2 = exec_cfg2.finalization
    assert snap_cfg2 is not None and snap_cfg2.status == "complete"
    assert len(snap_cfg2.relationships) == 1
    assert len(snap_cfg2.relationships[0].proposition_ids) == 2
    assert coord_cfg.open_finalized("w", exec_cfg.finalized_result_id) == snap_cfg1
    assert coord_cfg.open_finalized("w", exec_cfg2.finalized_result_id) == snap_cfg2

    # 2) Exhausted workflow request ceiling before relationships -> capacity_limited persisted & reopened.
    env_cap = _harness(tmp_path / "wf_cap")
    coord_cap = env_cap["coordinator"]
    prep_cap = coord_cap.prepare_new(
        env_cap["search"],
        env_cap["request"],
        configuration_identity=env_cap["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env_cap["limits"],
        token_ceiling=200_000,
        request_ceiling=2,
        authorization_expires_at=1000.0,
    )
    exec_cap = asyncio.run(
        coord_cap.execute_new(
            prep_cap,
            continue_verification=True,
            claim_configuration_identity=env_cap["cfg_id"],
            relationship_configuration_identity=env_cap["cfg_id"],
            limits=env_cap["limits"],
            authorization_expires_at=1000.0,
            finalize=True,
        )
    )
    snap_cap = exec_cap.finalization
    assert snap_cap is not None and snap_cap.status == "partial"
    assert snap_cap.proposition_coverage[0].canonical_candidate_id is None
    assert snap_cap.proposition_coverage[0].status_reason_category == "capacity_limited"
    assert snap_cap.proposition_coverage[0].execution_state == "capacity_limited"
    assert "budget exhausted" in (snap_cap.proposition_coverage[0].exclusion_or_withholding_reason or "")
    assert coord_cap.open_finalized("w", exec_cap.finalized_result_id) == snap_cap

    # 3) Explicit per-invocation max_relationship_requests=0 -> capacity_limited -> continuation succeeds!
    env_inv = _harness(tmp_path / "per_inv_cap")
    coord_inv = env_inv["coordinator"]
    prep_inv = coord_inv.prepare_new(
        env_inv["search"],
        env_inv["request"],
        configuration_identity=env_inv["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env_inv["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    exec_inv1 = asyncio.run(
        coord_inv.execute_new(
            prep_inv,
            continue_verification=True,
            claim_configuration_identity=env_inv["cfg_id"],
            relationship_configuration_identity=env_inv["cfg_id"],
            limits=env_inv["limits"],
            authorization_expires_at=1000.0,
            max_relationship_requests=0,
            finalize=True,
        )
    )
    snap_inv1 = exec_inv1.finalization
    assert snap_inv1 is not None and snap_inv1.status == "partial"
    assert snap_inv1.proposition_coverage[0].canonical_candidate_id is None
    assert snap_inv1.proposition_coverage[0].status_reason_category == "capacity_limited"
    assert snap_inv1.proposition_coverage[0].execution_state == "capacity_limited"
    assert "request limit" in (snap_inv1.proposition_coverage[0].exclusion_or_withholding_reason or "")
    assert coord_inv.open_finalized("w", exec_inv1.finalized_result_id) == snap_inv1

    exec_inv2 = asyncio.run(
        coord_inv.verify_existing(
            prep_inv.workflow,
            claim_configuration_identity=env_inv["cfg_id"],
            relationship_configuration_identity=env_inv["cfg_id"],
            limits=env_inv["limits"],
            authorization_expires_at=1000.0,
            max_relationship_requests=None,
            finalize=True,
        )
    )
    snap_inv2 = exec_inv2.finalization
    assert snap_inv2 is not None and snap_inv2.status == "complete"
    assert len(snap_inv2.relationships) == 1
    assert coord_inv.open_finalized("w", exec_inv1.finalized_result_id) == snap_inv1
    assert coord_inv.open_finalized("w", exec_inv2.finalized_result_id) == snap_inv2

    # 4) Forged unregistered exclusion reason in stored snapshot fails open_finalized without durable row!
    env_unv = _harness(tmp_path / "forged_unreg")
    coord_unv = env_unv["coordinator"]
    prep_unv = coord_unv.prepare_new(
        env_unv["search"],
        env_unv["request"],
        configuration_identity=env_unv["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env_unv["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    gen_unv = asyncio.run(coord_unv.execute_new(prep_unv, continue_verification=False))
    cands_unv = candidates_from_persisted_result(coord_unv.persistence, "w", gen_unv.parent_result_id, "grounded_qa")
    # Verify claims using ClaimVerificationWorkflow directly so no relationship step ran at all.
    asyncio.run(
        coord_unv.verify_existing(
            prep_unv.workflow,
            claim_configuration_identity=env_unv["cfg_id"],
            relationship_configuration_identity=None,
            limits=env_unv["limits"],
            authorization_expires_at=1000.0,
        )
    )
    # Remove the durable req_key outcome row while testing that unbacked snapshot forgery fails open_finalized.
    with coord_unv.persistence.database.transaction() as db:
        db.execute(
            "DELETE FROM research_workflow_candidate_outcomes WHERE workspace_id=? AND workflow_id=?",
            ("w", prep_unv.workflow.workflow_id),
        )
    snap_unv = coord_unv.build_finalization(prep_unv.workflow)
    assert snap_unv.proposition_coverage[0].status_reason_category == "unverified"
    assert snap_unv.proposition_coverage[0].execution_evidence is None
    with pytest.raises(PersistenceValidationError, match="authoritative inventory and eligibility"):
        coord_unv.persist_finalization(
            prep_unv.workflow,
            snap_unv.model_copy(
                update={
                    "proposition_coverage": (
                        snap_unv.proposition_coverage[0].model_copy(update={"status_reason_category": "capacity_limited"}),
                    )
                }
            ),
        )
