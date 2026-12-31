import asyncio
import json
import types

import httpx
import pytest

from scholarlens.adapters.groq import groq_configuration_identity, groq_research_registration
from scholarlens.core.accounting import AccountingPolicy, ModelCapabilityProfile
from scholarlens.core.grounded_qa import (GroundedQAConsentGrant, GroundedQAWorkflow,
    _grounded_answer_response_schema, validate_grounded_answer, validate_grounded_answer_v2)
from scholarlens.core.inference import EvidenceImage, EvidenceTable
from scholarlens.core.research_evidence import AssemblyRequirements, CapacityLimits, ResearchScope
from scholarlens.core.research_retrieval import ResearchRetrievalRequest
from scholarlens.core.research_scheduler import (ConsentConfirmation, ProviderRateLimit,
    ResearchInferenceScheduler)
from scholarlens.core.retrieval import PreparedQueryVector
from test_analysis_workflow import BatchConsent, _setup
from test_typed_research_inference import _client
from scholarlens.core.models import EvidenceRetrievalHit, ResolvedEvidenceHit


class _Search:
    def __init__(self, repository, bindings, candidates, *, empty=False, omit_papers=()):
        self.repository, self.bindings, self.candidates = repository, bindings, candidates
        self.configuration_identity = bindings[0].config_id
        self.empty = empty
        self.omit_papers = set(omit_papers)
        self.calls = []

    def validate_index_binding(self, binding):
        assert binding in self.bindings

    def embed_query_vector(self, query_text):
        return PreparedQueryVector(query_text=query_text, configuration_identity=self.configuration_identity,
            values=(1.0, 0.0))

    def query_with_vector(self, workspace_id, query_text, query_vector, *, top_k=5, paper_ids=None,
                          index_id=None, index_ids=None, ranking_policy=None):
        selected = tuple(paper_ids or tuple(item.paper_id for item in self.bindings))
        self.calls.append((query_text, selected))
        if self.empty:
            return ()
        items = []
        for paper in selected:
            if paper in self.omit_papers:
                continue
            matching = [item for item in self.candidates if item.paper_id == paper]
            for rank, candidate in enumerate(matching, 1):
                snapshot = self.repository.completed_snapshot(workspace_id, candidate.snapshot_id)
                evidence = next(item for item in snapshot.collection.evidence
                    if item.evidence_id == candidate.evidence_id)
                items.append(ResolvedEvidenceHit(EvidenceRetrievalHit(candidate.evidence_id,
                    rank if len(selected) == 1 else len(items) + 1, 0.9), evidence))
        return tuple(items)


def _qa_system(tmp_path, *, task_kind="single_paper", multimodal=False, paper_count=1,
               response="findings", deny=False, empty=False, omit_papers=(), limits=None,
               reservation_limit=100_000, response_version="grounded-qa-v1"):
    repo, retrieval, client, consent, _scheduler, _workflow, _old_plan, _old_calls = _setup(
        tmp_path, two_papers=paper_count == 2, multimodal=multimodal)
    original_bindings = retrieval.query_results[0].result.index_bindings
    bindings, candidates = [], []
    for original in original_bindings:
        latest = repo.latest_completed("w", original.document_id)
        binding = original.model_copy(update={"snapshot_id": latest.snapshot.snapshot_id,
            "extraction_revision": latest.snapshot.extraction_revision,
            "pipeline_version": latest.snapshot.pipeline_version,
            "schema_version": latest.snapshot.schema_version})
        bindings.append(binding)
        for evidence in latest.collection.evidence:
            from scholarlens.core.research_evidence import EvidenceCandidate
            candidates.append(EvidenceCandidate(paper_id=binding.paper_id,
                document_id=binding.document_id, snapshot_id=binding.snapshot_id,
                evidence_id=evidence.evidence_id, pdf_sha256=evidence.pdf_sha256,
                extraction_revision=evidence.extraction_revision,
                pipeline_version=evidence.pipeline_version, schema_version=evidence.schema_version))
        with repo.database.transaction() as db:
            db.execute("UPDATE retrieval_indexes SET snapshot_id=? WHERE workspace_id=? AND index_id=?",
                (binding.snapshot_id, "w", binding.index_id))
    bindings, candidates = tuple(bindings), tuple(candidates)
    search = _Search(repo, bindings, candidates, empty=empty, omit_papers=omit_papers)
    paper_ids = retrieval.scope.paper_ids
    request = ResearchRetrievalRequest(scope=ResearchScope(workspace_id="w", paper_ids=paper_ids),
        query_text="What experimental results and limitations are reported?", index_bindings=bindings,
        task_kind=task_kind)
    response_calls = []
    context = {}

    def handler(http_request):
        response_calls.append(http_request)
        if response == "unknown":
            raise httpx.ReadTimeout("synthetic timeout after request")
        plan = context["plan"]
        if response == "abstained":
            body = {"completeness": "abstained", "findings": []}
        elif response == "invalid_alias":
            body = {"completeness": "complete", "findings": [{"paper_ref": "P1",
                "text": "Unsupported attribution", "evidence_aliases": ["UNKNOWN"]}]}
        else:
            aliases = {item.evidence_id: item.alias for item in plan.manifest.aliases}
            source_papers = {item.evidence.evidence_id: item.evidence.ownership.paper_id
                for item in plan.manifest.sources}
            findings = []
            selected_papers = plan.paper_ids[:1] if response in {"partial", "general_subset"} else plan.paper_ids
            for index, paper_id in enumerate(selected_papers, 1):
                evidence_id = next(key for key, owner in source_papers.items() if owner == paper_id)
                item = {"paper_ref": f"P{index}",
                    "text": "Accuracy was 91.2% under five-fold validation.",
                    "evidence_aliases": [aliases[evidence_id]],
                    "scientific_conditions": ["five-fold validation"],
                    "relevant_limitations": ["single synthetic cohort"]}
                if response_version == "grounded-qa-v2":
                    item["finding_ref"] = f"finding-{index}"
                findings.append(item)
            body = {"completeness": "partial" if response == "partial" else "complete",
                "findings": findings}
            if response_version == "grounded-qa-v2":
                rel = {"relationship_ref": "rel-1", "kind": "agreement",
                    "text": "Both papers report results under their stated conditions.",
                    "scientific_scope": "Reported validation results", "material_dimensions": ["task", "metric"],
                    "target_dimensions": [], "premise_refs": ["finding-1", "finding-2"]}
                body["relationships"] = ([rel, dict(rel, relationship_ref="rel-2", kind="contextual_difference",
                    text="The stated contexts differ.", target_dimensions=["dataset"])]
                    if response == "multiple_relationships" else [rel] if response == "relationship" else [])
        payload = json.loads(http_request.content)
        return httpx.Response(200, json={"model": payload["model"], "choices": [{"index": 0,
            "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(body)}}],
            "usage": {"prompt_tokens": 300, "completion_tokens": 30, "total_tokens": 330}})

    qa_client = _client(handler, max_retries=0)
    old_registration = _scheduler.registered_client(groq_configuration_identity(client.config))
    profile, policy = old_registration.capability_profile, old_registration.accounting_policy
    registration = groq_research_registration(qa_client, profile=profile, policy=policy)
    if deny:
        consent.deny = True

    async def confirm(self, plan, authorization):
        self.qa_calls = getattr(self, "qa_calls", 0) + 1
        if self.deny:
            return None
        receipt = "qa-receipt-0123456789"
        self.bound[authorization.identity] = ConsentConfirmation(
            authorization_identity=authorization.identity, receipt_id=receipt)
        return GroundedQAConsentGrant(plan_identity=plan.plan_identity,
            authorization_identity=authorization.identity, receipt_id=receipt,
            reserved_tokens=plan.accounting.total_token_reservation)

    consent.confirm_exact_question = types.MethodType(confirm, consent)
    scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=consent,
        registrations=(registration,), rate_limits={"groq": ProviderRateLimit(window_seconds=60,
            max_requests=50, max_reserved_tokens=200_000)}, dispatch_enabled=True,
        clock=lambda: 10.0, sleep=lambda _seconds: asyncio.sleep(0))
    workflow = GroundedQAWorkflow(repository=repo, scheduler=scheduler, consent=consent,
        monotonic=lambda: 10.0)
    plan = workflow.prepare(search, request,
        configuration_identity=groq_configuration_identity(qa_client.config),
        requirements=AssemblyRequirements(),
        limits=limits or CapacityLimits(max_evidence_objects=10, max_representations=20,
            max_content_bytes=1_000_000), reservation_limit=reservation_limit,
        response_version=response_version, authorization_expires_at=1000.0)
    context["plan"] = plan
    return repo, search, consent, scheduler, workflow, plan, response_calls


@pytest.mark.parametrize("task_kind,paper_count", [("single_paper", 1), ("general_qa", 2), ("cross_paper", 2)])
def test_grounded_qa_task_modes_keep_explicit_paper_scope_and_persist_findings(tmp_path, task_kind, paper_count):
    repo, search, consent, scheduler, workflow, plan, calls = _qa_system(tmp_path,
        task_kind=task_kind, paper_count=paper_count)
    assert plan.preparation_status == "prepared"
    from scholarlens.core.grounded_qa import _request_prompt
    assert "Any cross-paper relationship is unverified." in _request_prompt(plan.request)
    assert len(search.calls) == (2 if task_kind == "cross_paper" else 1) and all(
        len(scope) == (2 if task_kind == "general_qa" else 1)
        for _query, scope in search.calls)
    result = asyncio.run(workflow.execute(plan))
    assert result.status == "answered" and len(calls) == 1, (result, len(calls))
    assert result.answer.semantic_status == "unverified"
    assert result.answer.question == plan.question and result.answer.paper_ids == plan.paper_ids
    assert len(result.answer.findings) == paper_count
    finding = result.answer.findings[0]
    assert finding.text == "Accuracy was 91.2% under five-fold validation."
    assert finding.scientific_conditions == ("five-fold validation",)
    assert finding.relevant_limitations == ("single synthetic cohort",)
    assert finding.citations[0].evidence.ownership.paper_id == finding.paper_id
    saved = workflow.open_saved_answer("w", result.result_id)
    assert saved.answer == result.answer and saved.execution_source == "saved_history"
    assert len(scheduler._persistence.result_ids_for_stage("w", result.operation_id, "grounded_qa")) == 1


@pytest.mark.parametrize("paper_count,response", [(1, "findings"), (2, "findings"), (2, "relationship"),
    (2, "multiple_relationships")])
def test_grounded_qa_v2_generation_persistence_and_reopening(tmp_path, paper_count, response):
    repo, _search, _consent, _scheduler, workflow, plan, calls = _qa_system(tmp_path,
        task_kind="single_paper" if paper_count == 1 else "cross_paper", paper_count=paper_count,
        response=response, response_version="grounded-qa-v2")
    assert plan.preparation_status == "prepared"
    assert '"finding_ref"' in plan.request.response_schema_json
    from scholarlens.core.grounded_qa import _request_prompt
    prompt = _request_prompt(plan.request)
    assert "Do not claim that a relationship is verified" in prompt
    assert "Any cross-paper relationship is unverified" not in prompt
    result = asyncio.run(workflow.execute(plan))
    assert result.status == "answered" and len(calls) == 1, (result, len(calls))
    assert result.answer.contract_version == "grounded-qa-v2"
    assert len({item.finding_id for item in result.answer.findings}) == paper_count
    assert all(item.citations and item.finding_id for item in result.answer.findings)
    if response == "relationship":
        relation = result.answer.relationships[0]
        assert relation.premise_finding_ids == tuple(item.finding_id for item in result.answer.findings)
    if response == "multiple_relationships":
        assert len(result.answer.relationships) == 2
        assert all(item.premise_finding_ids == tuple(f.finding_id for f in result.answer.findings)
            for item in result.answer.relationships)
    reopened = workflow.open_saved_answer("w", result.result_id)
    assert reopened.answer == result.answer and reopened.execution_source == "saved_history"
    from scholarlens.core.claim_verification import candidates_from_persisted_result
    candidates = candidates_from_persisted_result(workflow.persistence, "w", result.result_id, "grounded_qa")
    assert len(candidates) == paper_count
    assert tuple(item.finding_location for item in candidates) == tuple(
        f"findings_by_id.{item.finding_id}" for item in result.answer.findings)


def test_grounded_qa_scoped_schema_prompt_payload_and_local_validation(tmp_path):
    one = _qa_system(tmp_path / "one", paper_count=1, response_version="grounded-qa-v2")[5]
    two = _qa_system(tmp_path / "two", task_kind="cross_paper", paper_count=2,
        response_version="grounded-qa-v2")[5]
    def schema(plan):
        return json.loads(plan.request.response_schema_json)
    one_schema, two_schema = schema(one), schema(two)
    paper_path = ("$defs", "GroundedAnswerFindingV2Response", "properties", "paper_ref")
    alias_path = ("$defs", "GroundedAnswerFindingV2Response", "properties", "evidence_aliases", "items")
    def at(value, path):
        for part in path: value = value[part]
        return value
    assert at(one_schema, paper_path)["enum"] == ["P1"]
    assert at(two_schema, paper_path)["enum"] == ["P1", "P2"]
    assert at(one_schema, alias_path)["enum"] == sorted(item.alias for item in one.manifest.aliases)
    assert "P0" not in at(one_schema, paper_path)["enum"]
    assert "Canonical paper IDs identify application scope" in one.request.messages[0].content[0].text
    assert "Never invent or substitute identifiers." in one.request.messages[0].content[0].text
    outbound = json.loads(one.payload.body)
    wire = outbound["response_format"]["json_schema"]
    assert wire["strict"] is True
    assert at(wire["schema"], paper_path)["enum"] == ["P1"]
    assert one.payload.payload_identity == one.accounting.payload_identity
    assert one.request.request_identity != two.request.request_identity
    assert _grounded_answer_response_schema(one.manifest, "grounded-qa-v2", ())[
        "$defs"]["GroundedAnswerFindingV2Response"]["properties"]["evidence_aliases"]["items"].get("enum") is None

    alias = one.request.selected_aliases[0]
    invalid = {"completeness": "complete", "findings": [{"finding_ref": "f1", "paper_ref": "P0",
        "text": "synthetic claim", "evidence_aliases": [alias], "scientific_conditions": [],
        "relevant_limitations": []}], "relationships": []}
    with pytest.raises(ValueError, match="provenance validation"):
        validate_grounded_answer_v2(json.dumps(invalid), one.manifest, one.request, one.question,
            one.task_kind, one.representation_exclusions, durable_namespace="scope-test")

    evidence_owner = {item.evidence.evidence_id: item.evidence.ownership.paper_id
        for item in two.manifest.sources}
    p2_alias = next(item.alias for item in two.manifest.aliases
        if evidence_owner[item.evidence_id] == two.paper_ids[1])
    wrong_owner = {**invalid, "findings": [{**invalid["findings"][0], "paper_ref": "P1",
        "evidence_aliases": [p2_alias]}]}
    with pytest.raises(ValueError):
        validate_grounded_answer_v2(json.dumps(wrong_owner), two.manifest, two.request, two.question,
            two.task_kind, two.representation_exclusions, durable_namespace="scope-test")
    invented = {**invalid, "findings": [{**invalid["findings"][0], "paper_ref": "P1",
        "evidence_aliases": ["invented"]}]}
    with pytest.raises(ValueError):
        validate_grounded_answer_v2(json.dumps(invented), one.manifest, one.request, one.question,
            one.task_kind, one.representation_exclusions, durable_namespace="scope-test")
@pytest.mark.parametrize("change", ["duplicate_finding", "duplicate_relationship", "dangling",
    "duplicate_premise", "same_paper", "out_of_scope_paper", "unsupported_kind"])
def test_grounded_qa_v2_contract_rejects_invalid_relationship_graph(tmp_path, change):
    from scholarlens.core.grounded_qa import GroundedAnswerResponseV2
    first = {"finding_ref": "f1", "paper_ref": "P1", "text": "A", "evidence_aliases": ["E1"],
        "scientific_conditions": [], "relevant_limitations": []}
    second = {"finding_ref": "f2", "paper_ref": "P2", "text": "B", "evidence_aliases": ["E2"],
        "scientific_conditions": [], "relevant_limitations": []}
    rel = {"relationship_ref": "r1", "kind": "agreement", "text": "A and B agree", "scientific_scope": "scope",
        "material_dimensions": ["task"], "target_dimensions": [], "premise_refs": ["f1", "f2"]}
    body = {"completeness": "complete", "findings": [first, second], "relationships": [rel]}
    if change == "duplicate_finding":
        body["findings"] = [first, first]
    elif change == "duplicate_relationship":
        body["relationships"] = [rel, dict(rel)]
    elif change == "dangling":
        rel["premise_refs"] = ["f1", "missing"]
    elif change == "duplicate_premise":
        rel["premise_refs"] = ["f1", "f1"]
    elif change == "same_paper":
        second["paper_ref"] = "P1"
    elif change == "out_of_scope_paper":
        first["paper_ref"] = "P3"
    elif change == "unsupported_kind":
        rel["kind"] = "causes"
    with pytest.raises(Exception):
        GroundedAnswerResponseV2.model_validate(body)


def test_grounded_qa_v2_references_and_relationship_text_must_not_be_whitespace():
    from scholarlens.core.grounded_qa import GroundedAnswerFindingV2Response, GroundedAnswerRelationshipV2Response
    with pytest.raises(Exception):
        GroundedAnswerFindingV2Response(finding_ref="  ", paper_ref="P1", text="x",
            evidence_aliases=("E1",), scientific_conditions=(), relevant_limitations=())
    for field in ("relationship_ref", "text", "scientific_scope"):
        values = {"relationship_ref": "r1", "kind": "agreement", "text": "claim",
            "scientific_scope": "scope", "material_dimensions": ("task",),
            "target_dimensions": (), "premise_refs": ("f1", "f2")}
        values[field] = "  "
        with pytest.raises(Exception):
            GroundedAnswerRelationshipV2Response(**values)


def test_grounded_qa_v2_rejects_fabricated_evidence_alias(tmp_path):
    from scholarlens.core.grounded_qa import validate_grounded_answer_v2
    _repo, _search, _consent, _scheduler, _workflow, plan, _calls = _qa_system(tmp_path,
        response_version="grounded-qa-v2")
    response = {"completeness": "complete", "findings": [{"finding_ref": "f1", "paper_ref": "P1",
        "text": "Finding", "evidence_aliases": ["FAKE"], "scientific_conditions": [],
        "relevant_limitations": []}], "relationships": []}
    with pytest.raises(ValueError):
        validate_grounded_answer_v2(json.dumps(response), plan.manifest, plan.request,
            plan.question, plan.task_kind, plan.representation_exclusions, durable_namespace="test-operation")


def test_grounded_qa_v2_reopening_rejects_substituted_premise_mapping(tmp_path, monkeypatch):
    _repo, _search, _consent, _scheduler, workflow, plan, _calls = _qa_system(tmp_path,
        task_kind="cross_paper", paper_count=2, response="relationship", response_version="grounded-qa-v2")
    result = asyncio.run(workflow.execute(plan))
    assert result.result_id
    original_loader = workflow.persistence.load_attempt_response

    def substitute(workspace_id, attempt_id):
        saved = original_loader(workspace_id, attempt_id)
        body = json.loads(saved.content)
        body["relationships"][0]["premise_refs"] = ["finding-1", "finding-1"]
        return saved.model_copy(update={"content": json.dumps(body)})

    monkeypatch.setattr(workflow.persistence, "load_attempt_response", substitute)
    with pytest.raises(ValueError):
        workflow.open_saved_answer("w", result.result_id)


def test_multimodal_manifest_retains_original_table_figure_and_caption_context(tmp_path):
    _repo, _search, _consent, _scheduler, _workflow, plan, _calls = _qa_system(tmp_path,
        multimodal=True)
    message = plan.request.messages[0]
    assert any(isinstance(item, EvidenceTable) for item in message.content)
    assert any(isinstance(item, EvidenceImage) for item in message.content)
    assert plan.manifest.caption_links


def test_cross_paper_response_cannot_attribute_another_papers_alias(tmp_path):
    _repo, _search, _consent, _scheduler, _workflow, plan, _calls = _qa_system(
        tmp_path, task_kind="cross_paper", paper_count=2)
    aliases_by_paper = {paper: next(item.alias for item in plan.manifest.aliases
        if next(source.evidence.ownership.paper_id for source in plan.manifest.sources
            if source.evidence.evidence_id == item.evidence_id) == paper) for paper in plan.paper_ids}
    body = {"completeness": "partial", "findings": [{"paper_ref": "P1",
        "text": "Misattributed finding", "evidence_aliases": [aliases_by_paper["p2"]],
        "scientific_conditions": [], "relevant_limitations": []}]}
    with pytest.raises(ValueError, match="structural or provenance"):
        validate_grounded_answer(json.dumps(body), plan.manifest, plan.request, plan.question,
            plan.task_kind, plan.representation_exclusions)


def test_general_subset_can_be_complete_but_cross_paper_needs_each_paper_finding(tmp_path):
    _repo, _search, _consent, _scheduler, _workflow, general, _calls = _qa_system(
        tmp_path / "general", task_kind="general_qa", paper_count=2, omit_papers=("p2",))
    assert general.preparation_status == "prepared"
    assert tuple(item.paper_id for item in general.index_bindings) == ("p1", "p2")
    alias = general.manifest.aliases[0].alias
    one_finding = json.dumps({"completeness": "complete", "findings": [{"paper_ref": "P1",
        "text": "The relevant subset reports 91.2% accuracy.", "evidence_aliases": [alias],
        "scientific_conditions": ["five-fold validation"], "relevant_limitations": ["one paper"]}]})
    answer = validate_grounded_answer(one_finding, general.manifest, general.request,
        general.question, general.task_kind, general.representation_exclusions)
    assert answer.completeness == "complete" and answer.covered_paper_ids == ("p1",)

    _repo2, _search2, _consent2, _scheduler2, _workflow2, cross, _calls2 = _qa_system(
        tmp_path / "cross", task_kind="cross_paper", paper_count=2, omit_papers=("p2",))
    cross_answer = validate_grounded_answer(one_finding, cross.manifest, cross.request,
        cross.question, cross.task_kind, cross.representation_exclusions)
    assert cross_answer.completeness == "partial" and cross_answer.covered_paper_ids == ("p1",)


def test_prepared_question_rejects_stale_index_before_consent_or_dispatch(tmp_path):
    repo, _search, consent, _scheduler, workflow, plan, calls = _qa_system(tmp_path)
    index_id = plan.index_bindings[0].index_id
    with repo.database.transaction() as db:
        db.execute("UPDATE retrieval_indexes SET state='failed' WHERE workspace_id=? AND index_id=?",
            ("w", index_id))
    with pytest.raises(ValueError, match="retrieval index or authoritative source changed"):
        asyncio.run(workflow.execute(plan))
    assert calls == [] and getattr(consent, "qa_calls", 0) == 0


def test_self_consistent_but_changed_question_or_request_fails_plan_reconstruction(tmp_path):
    from scholarlens.core.grounded_qa import _question_plan_identity

    _repo, _search, consent, _scheduler, workflow, plan, calls = _qa_system(tmp_path)
    changed_question = plan.model_copy(update={"question": "A different question"})
    changed_question = changed_question.model_copy(update={
        "plan_identity": _question_plan_identity(changed_question)})
    with pytest.raises(ValueError, match="retrieval input"):
        asyncio.run(workflow.execute(changed_question))
    altered_request = plan.request.model_copy(update={"messages": ()})
    changed_request = plan.model_copy(update={"request": altered_request})
    changed_request = changed_request.model_copy(update={"plan_identity": _question_plan_identity(changed_request)})
    with pytest.raises(ValueError):
        asyncio.run(workflow.execute(changed_request))
    assert calls == [] and getattr(consent, "qa_calls", 0) == 0


def test_qa_denial_abstention_invalid_citations_and_empty_retrieval_are_distinct(tmp_path):
    _repo, _search, _consent, _scheduler, denied_workflow, denied_plan, denied_calls = _qa_system(
        tmp_path / "denied", deny=True)
    denied_result = asyncio.run(denied_workflow.execute(denied_plan))
    assert denied_result.status == "cancelled" and denied_calls == []

    _repo, _search, _consent, _scheduler, workflow, plan, calls = _qa_system(
        tmp_path / "abstained", response="abstained")
    result = asyncio.run(workflow.execute(plan))
    assert result.status == "abstained" and result.answer.findings == ()

    _repo_partial, _search_partial, _consent_partial, _scheduler_partial, workflow_partial, plan_partial, _calls_partial = _qa_system(
        tmp_path / "partial", task_kind="general_qa", paper_count=2, response="partial")
    partial = asyncio.run(workflow_partial.execute(plan_partial))
    assert partial.status == "partial" and len(partial.answer.findings) == 1
    assert partial.answer.findings[0].scientific_conditions == ("five-fold validation",)

    _repo2, _search2, _consent2, _scheduler2, workflow2, plan2, calls2 = _qa_system(
        tmp_path / "invalid", response="invalid_alias")
    invalid = asyncio.run(workflow2.execute(plan2))
    assert invalid.status == "invalid_response" and invalid.answer is None
    assert len(calls2) == 1

    _repo3, _search3, consent3, scheduler3, workflow3, empty_plan, empty_calls = _qa_system(
        tmp_path / "empty", empty=True)
    empty = asyncio.run(workflow3.execute(empty_plan))
    assert empty.status == "insufficient_evidence" and empty_calls == [] and consent3.batch_calls == 0


def test_capacity_and_preparation_failure_do_not_become_insufficient_evidence(tmp_path, monkeypatch):
    limits = CapacityLimits(max_evidence_objects=1, max_representations=1, max_content_bytes=100_000)
    *_prefix, plan, _calls = _qa_system(tmp_path / "capacity", multimodal=True, limits=limits)
    assert plan.preparation_status == "capacity_limited"

    _repo_budget, _search_budget, consent_budget, _scheduler_budget, workflow_budget, budget_plan, budget_calls = _qa_system(
        tmp_path / "budget", reservation_limit=1)
    assert budget_plan.preparation_status == "budget_limited"
    assert asyncio.run(workflow_budget.execute(budget_plan)).status == "budget_limited"
    assert getattr(consent_budget, "qa_calls", 0) == 0 and budget_calls == []

    import scholarlens.core.grounded_qa as qa_module
    _repo, search, _consent, _scheduler, workflow, plan2, _calls2 = _qa_system(tmp_path / "failure")
    monkeypatch.setattr(qa_module, "prepare_research_operation",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("synthetic preparation error")))
    rebuilt = workflow.prepare(search, ResearchRetrievalRequest(scope=plan2.retrieval.scope,
        query_text=plan2.question, index_bindings=plan2.retrieval.query_results[0].result.index_bindings,
        task_kind=plan2.task_kind), configuration_identity=plan2.client_configuration_identity,
        requirements=AssemblyRequirements(), limits=CapacityLimits(max_evidence_objects=10,
            max_representations=20, max_content_bytes=1_000_000), reservation_limit=100_000,
        authorization_expires_at=1000.0)
    assert rebuilt.preparation_status == "preparation_failed"
    assert asyncio.run(workflow.execute(rebuilt)).status == "preparation_failed"


@pytest.mark.parametrize("terminal", ["revoke", "cancel", "expire"])
def test_completed_response_recovers_before_result_persistence_and_unknown_outcome_is_not_replayed(
        tmp_path, monkeypatch, terminal):
    repo, _search, consent, scheduler, workflow, plan, calls = _qa_system(tmp_path / "recovery")
    monkeypatch.setattr(workflow, "_persist_result",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("injected result checkpoint failure")))
    failed = asyncio.run(workflow.execute(plan))
    assert failed.status == "execution_failed" and len(calls) == 1
    registration = scheduler.registered_client(plan.client_configuration_identity)
    if terminal == "revoke":
        scheduler.revoke(failed.operation_id)
    elif terminal == "cancel":
        scheduler.cancel(failed.operation_id)
    else:
        with repo.database.transaction() as db:
            db.execute("UPDATE research_operation_state SET state='expired' WHERE workspace_id=? AND operation_id=?",
                ("w", failed.operation_id))
    scheduler.release_executor()
    recovery_client = _client(lambda _request: pytest.fail("recovery attempted a new inference request"), max_retries=0)
    recovery_registration = groq_research_registration(recovery_client,
        profile=registration.capability_profile, policy=registration.accounting_policy)
    recovery_scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=consent,
        registrations=(recovery_registration,), rate_limits={"groq": ProviderRateLimit(window_seconds=60,
            max_requests=50, max_reserved_tokens=200_000)}, dispatch_enabled=True,
        clock=lambda: 10.0, sleep=lambda _seconds: asyncio.sleep(0))
    recovery_workflow = GroundedQAWorkflow(repository=repo, scheduler=recovery_scheduler,
        consent=consent, monotonic=lambda: 10.0)
    recovered = asyncio.run(recovery_workflow.recover_operation("w", failed.operation_id))
    assert recovered.status == "answered" and recovered.execution_source == "durable_recovery"
    assert len(calls) == 1
    assert len(recovery_scheduler._persistence.result_ids_for_stage("w", failed.operation_id, "grounded_qa")) == 1

    _repo2, _search2, consent2, _scheduler2, workflow2, plan2, unknown_calls = _qa_system(
        tmp_path / "unknown", response="unknown")
    unknown = asyncio.run(workflow2.execute(plan2))
    assert unknown.status == "outcome_unknown" and len(unknown_calls) == 1
    resumed = asyncio.run(workflow2.execute(plan2, continuation_operation_id=unknown.operation_id))
    assert resumed.status == "outcome_unknown" and len(unknown_calls) == 1
    assert consent2.qa_calls == 1


def test_unattempted_authorized_question_continues_from_persisted_descriptor(tmp_path, monkeypatch):
    repo, _search, consent, scheduler, workflow, plan, old_calls = _qa_system(tmp_path / "pending")

    async def interrupt_before_attempt(**_kwargs):
        raise RuntimeError("synthetic interruption before scheduler dispatch")

    monkeypatch.setattr(scheduler, "dispatch", interrupt_before_attempt)
    pending = asyncio.run(workflow.execute(plan))
    assert pending.status == "execution_failed" and pending.operation_id and old_calls == []
    assert consent.qa_calls == 1
    saved_manifest = workflow.persistence.load_prepared_manifest("w", pending.operation_id, "grounded_qa")
    saved_request, _saved_payload, _saved_accounting = workflow.persistence.load_prepared_request(
        "w", pending.operation_id, "grounded_qa", saved_manifest)
    answer_alias = saved_request.selected_aliases[0]
    registration = scheduler.registered_client(plan.client_configuration_identity)
    scheduler.release_executor()

    def completed_response(request):
        body = json.loads(request.content)
        message = {"completeness": "complete", "findings": [{"paper_ref": "P1",
            "text": "The paper reports 91.2% accuracy under five-fold validation.",
            "evidence_aliases": [answer_alias], "scientific_conditions": ["five-fold validation"],
            "relevant_limitations": ["synthetic fixture"]}]}
        return httpx.Response(200, json={"model": body["model"], "choices": [{"index": 0,
            "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(message)}}],
            "usage": {"prompt_tokens": 300, "completion_tokens": 20, "total_tokens": 320}})

    continuation_client = _client(completed_response, max_retries=0)
    continuation_registration = groq_research_registration(continuation_client,
        profile=registration.capability_profile, policy=registration.accounting_policy)
    continuation_scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=consent,
        registrations=(continuation_registration,), rate_limits={"groq": ProviderRateLimit(window_seconds=60,
            max_requests=50, max_reserved_tokens=200_000)}, dispatch_enabled=True,
        clock=lambda: 10.0, sleep=lambda _seconds: asyncio.sleep(0))
    continuation_workflow = GroundedQAWorkflow(repository=repo, scheduler=continuation_scheduler,
        consent=consent, monotonic=lambda: 10.0)
    resumed = asyncio.run(continuation_workflow.recover_operation("w", pending.operation_id,
        continue_pending=True))
    assert resumed.status == "answered" and resumed.execution_source == "durable_continuation", resumed
    assert consent.qa_calls == 1
