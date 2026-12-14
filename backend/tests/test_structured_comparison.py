import asyncio
from datetime import datetime, timezone

import pytest

from scholarlens.adapters.groq import GroqClient, groq_configuration_identity, groq_research_registration
from scholarlens.core.accounting import AccountingPolicy, ModelCapabilityProfile
from scholarlens.core.analysis import FIELD_DEFINITIONS
from scholarlens.core.analysis_workflow import StructuredAnalysisWorkflow
from scholarlens.core.research_evidence import AssemblyRequirements, CapacityLimits
from scholarlens.core.research_scheduler import ProviderRateLimit, ResearchInferenceScheduler
from scholarlens.core.structured_comparison import build_structured_comparison_matrix
from test_analysis_workflow import _setup


def _comparison_setup(tmp_path, **options):
    repo, retrieval, client, consent, scheduler, workflow, plan, calls = _setup(tmp_path,
        two_papers=True, **options)
    results = asyncio.run(workflow.execute(plan))
    return repo, retrieval, client, consent, scheduler, workflow, plan, results, calls


def test_matrix_preserves_order_findings_citations_conditions_and_never_executes(tmp_path, monkeypatch):
    repo, _retrieval, _client, _consent, _scheduler, workflow, plan, results, calls = _comparison_setup(
        tmp_path, findings=True, multiple_findings=True, partial_first_field=True)
    initial_call_count = len(calls)
    monkeypatch.setattr(workflow, "execute", lambda *_args, **_kwargs: pytest.fail("comparison executed analysis"))
    validation_calls = []
    original_revalidate = workflow.revalidate_result_for_comparison
    def counted_revalidate(*args, **kwargs):
        validation_calls.append((args[1].paper_id, args[1].group_name))
        return original_revalidate(*args, **kwargs)
    monkeypatch.setattr(workflow, "revalidate_result_for_comparison", counted_revalidate)
    matrix = build_structured_comparison_matrix(workflow, plan, results)
    assert matrix.paper_ids == plan.paper_ids == ("p1", "p2")
    assert matrix.fields == tuple(item.name for item in FIELD_DEFINITIONS)
    assert len(matrix.cells) == 22
    cell = matrix.get_cell("p1", "research_problem")
    assert cell.status == "partial_findings" and len(cell.findings) == 2
    assert cell.semantic_status == "unverified"
    assert cell.findings[0].value == "Accuracy was 91.2% under five-fold validation."
    assert cell.findings[0].scientific_conditions == ("five-fold validation",)
    assert cell.findings[0].relevant_limitations == ("single synthetic cohort",)
    assert len(cell.findings[0].evidence) == len(cell.findings[0].evidence_aliases)
    assert all(item.ownership.paper_id == "p1" for item in cell.findings[0].evidence)
    assert len(calls) == initial_call_count
    assert len(validation_calls) == len(set(validation_calls)) == 6


def test_matrix_distinguishes_insufficiency_missing_groups_and_failures(tmp_path):
    _repo, _retrieval, _client, _consent, _scheduler, workflow, plan, results, _calls = _comparison_setup(tmp_path)
    matrix = build_structured_comparison_matrix(workflow, plan, results)
    assert matrix.get_cell("p1", "research_problem").status == "insufficient_evidence"
    altered = results.model_copy(update={"groups": tuple(item for item in results.groups
        if not (item.paper_id == "p1" and item.group_name == "research_framing"))})
    missing = build_structured_comparison_matrix(workflow, plan, altered)
    assert missing.get_cell("p1", "research_problem").status == "missing_analysis"
    group = next(item for item in results.groups if item.paper_id == "p1" and item.group_name == "research_framing")
    failed_group = group.model_copy(update={"status": "execution_failed", "result_id": None, "result": None})
    failed = results.model_copy(update={"groups": tuple(failed_group if item is group else item
        for item in results.groups)})
    matrix = build_structured_comparison_matrix(workflow, plan, failed)
    assert matrix.get_cell("p1", "research_problem").status == "execution_failure"
    capacity_group = group.model_copy(update={"status": "capacity_limited", "result_id": None, "result": None})
    capacity = results.model_copy(update={"groups": tuple(capacity_group if item is group else item
        for item in results.groups)})
    matrix = build_structured_comparison_matrix(workflow, plan, capacity)
    assert matrix.get_cell("p1", "research_problem").status == "capacity_limited"
    prep_group = group.model_copy(update={"status": "preparation_failed", "result_id": None, "result": None})
    preparation = results.model_copy(update={"groups": tuple(prep_group if item is group else item
        for item in results.groups)})
    matrix = build_structured_comparison_matrix(workflow, plan, preparation)
    assert matrix.get_cell("p1", "research_problem").status == "preparation_failure"


def test_matrix_rejects_cross_paper_result_reference_and_stale_sources(tmp_path):
    repo, _retrieval, _client, _consent, _scheduler, workflow, plan, results, _calls = _comparison_setup(
        tmp_path, findings=True)
    p1 = next(item for item in results.groups if item.paper_id == "p1" and item.group_name == "research_framing")
    p2 = next(item for item in results.groups if item.paper_id == "p2" and item.group_name == "research_framing")
    swapped = results.model_copy(update={"groups": tuple(
        p1.model_copy(update={"result_id": p2.result_id}) if item is p1 else item for item in results.groups)})
    with pytest.raises(ValueError, match="cached analysis result binding"):
        build_structured_comparison_matrix(workflow, plan, swapped)
    with repo.database.transaction() as db:
        db.execute("UPDATE retrieval_indexes SET state='failed' WHERE workspace_id=? AND index_id=?",
            ("w", plan.papers[0].groups[0].index_ids[0]))
    with pytest.raises(ValueError, match="planned index binding is stale"):
        build_structured_comparison_matrix(workflow, plan, results)


def test_matrix_revalidates_plan_and_rejects_unexpected_result_group_membership(tmp_path):
    _repo, _retrieval, _client, _consent, _scheduler, workflow, plan, results, _calls = _comparison_setup(tmp_path)
    unexpected = results.model_copy(update={"groups": results.groups + (
        results.groups[0].model_copy(update={"group_name": "unexpected_group"}),)})
    with pytest.raises(ValueError):
        build_structured_comparison_matrix(workflow, plan, unexpected)
    mismatched = plan.model_copy(update={"paper_ids": ("p2", "p1")})
    with pytest.raises(ValueError):
        build_structured_comparison_matrix(workflow, mismatched, results)


def test_matrix_rejects_historical_findings_under_incompatible_configuration(tmp_path):
    repo, retrieval, client, consent, _old_scheduler, _old_workflow, _old_plan, old_results, _calls = _comparison_setup(
        tmp_path, findings=True)
    profile = ModelCapabilityProfile(profile_id="analysis-test", version="changed", model_id=client.config.model,
        supports_images=True, context_tokens=99_000, max_completion_tokens=4096,
        max_payload_bytes=2_000_000, max_images=20, max_image_bytes=1_000_000,
        max_encoded_image_bytes=2_000_000)
    policy = AccountingPolicy(policy_id="analysis-test", version="changed", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)
    changed_client = GroqClient(client.config, client=client._client, enable_typed_research_transport=True)
    scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=consent,
        registrations=(groq_research_registration(changed_client, profile=profile, policy=policy),),
        rate_limits={"groq": ProviderRateLimit(window_seconds=60, max_requests=50,
            max_reserved_tokens=200_000)}, dispatch_enabled=True, clock=lambda: 10.0,
        sleep=lambda _seconds: asyncio.sleep(0))
    workflow = StructuredAnalysisWorkflow(repository=repo, scheduler=scheduler, consent=consent,
        utc_now=lambda: datetime.now(timezone.utc), monotonic=lambda: 10.0)
    plan = workflow.plan(retrieval, paper_ids=("p1", "p2"),
        configuration_identity=groq_configuration_identity(client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0,
        requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    forged_flags = old_results.model_copy(update={"plan_identity": plan.plan_identity,
        "groups": tuple(item.model_copy(update={"current_configuration_eligible": True})
            for item in old_results.groups)})
    matrix = build_structured_comparison_matrix(workflow, plan, forged_flags)
    assert matrix.get_cell("p1", "research_problem").status == "ineligible_historical"
