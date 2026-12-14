import asyncio
import json
import secrets
from dataclasses import replace
from datetime import datetime, timezone

import httpx
import pytest

from scholarlens.adapters.groq import (GroqClient, groq_configuration_identity,
    groq_research_registration)
from scholarlens.core.accounting import AccountingPolicy, ModelCapabilityProfile
from scholarlens.core.inference import InferenceSettings
from scholarlens.core.inference import EvidenceImage, EvidenceTable
from scholarlens.core.research_evidence import AssemblyRequirements, CapacityLimits, EvidenceCandidate
from scholarlens.core.research_retrieval import (QueryCoverage, ResearchIndexBinding,
    ResearchOrchestrationResult, ResearchQueryRetrieval, ResearchRetrievedCandidate,
    ResearchRetrievalResult)
from scholarlens.core.research_scheduler import (ConsentConfirmation, ProviderRateLimit,
    ResearchInferenceScheduler)
from scholarlens.core.analysis_workflow import (AnalysisBatchPlan, BatchConsentGrant,
    PaperOperationReceipt, StructuredAnalysisWorkflow, _plan_identity)
from scholarlens.storage.research import ResearchCacheContract, ResearchPersistence
from test_research_evidence_sources import _source
from test_typed_research_inference import _client


# Legacy Phase 3/4 workflow tests import these local fakes from this module.
class FakeEmbedder:
    model_id = "fake-embeddings"

    def __init__(self):
        self.batch_calls = []

    async def embed_queries(self, queries):
        self.batch_calls.append(tuple(queries))
        return [[0.0, 1.0] for _ in queries]

    async def embed_query(self, query):
        return [0.0, 1.0]


class FakeRetriever:
    embedding_model_id = "fake-embeddings"

    def __init__(self):
        self.calls = []

    async def query_paper(self, workspace_id, paper_id, query_text, top_k=5, *, query_embedding=None):
        self.calls.append((workspace_id, paper_id, query_text, top_k, tuple(query_embedding or ())))
        from scholarlens.core.models import RetrievalResult
        return [RetrievalResult(rank=1, paper_id=paper_id, source_filename=f"{paper_id}.pdf", page_number=2,
            chunk_id=f"{paper_id}:chunk-1", text=f"Original passage 1 for {paper_id}.", distance=0.1)]


class FakeLLM:
    provider_id = "fake"
    model_id = "fake-model"

    def __init__(self):
        self.calls = []

    async def generate(self, messages, *, response_schema=None):
        self.calls.append((messages, response_schema))
        properties = response_schema["properties"]
        return json.dumps({name: {"status": "supported", "value": f"Supported {name}",
            "evidence_ids": ["E1"]} for name in properties})


class BatchConsent:
    def __init__(self, *, deny=False, replay=False, approve_change=False, mismatch_receipt=False,
                 deny_bind_at=None):
        self.deny = deny
        self.replay = replay
        self.approve_change = approve_change
        self.mismatch_receipt = mismatch_receipt
        self.deny_bind_at = deny_bind_at
        self.batch_calls = 0
        self.bind_calls = 0
        self.bound = {}
        self.receipt_ids = set()

    async def obtain_batch_confirmation(self, plan, authorizations, existing_operations):
        self.batch_calls += 1
        if self.deny:
            return None
        papers = tuple(item.paper_ids[0] for item in authorizations)
        new_budget = sum(item.max_reserved_tokens for item in authorizations)
        budget = new_budget + sum(item[2] for item in existing_operations)
        identity = "0" * 64 if self.approve_change else plan.plan_identity
        return BatchConsentGrant(plan_identity=identity, receipt_id="batch-" + secrets.token_hex(12),
            approved_paper_ids=papers, approved_reserved_tokens=budget, new_reserved_tokens=new_budget,
            authorization_identities=tuple(item.identity for item in authorizations),
            existing_operations=existing_operations)

    async def bind_paper_receipt(self, grant, plan, authorization):
        self.bind_calls += 1
        if self.deny_bind_at == self.bind_calls:
            return None
        if self.replay:
            receipt_id = "paper-receipt-shared-0001"
        else:
            receipt_id = "paper-receipt-" + secrets.token_hex(12)
        consumed_id = receipt_id + "-mismatch" if self.mismatch_receipt else receipt_id
        self.bound[authorization.identity] = ConsentConfirmation(
            authorization_identity=authorization.identity, receipt_id=consumed_id)
        return PaperOperationReceipt(plan_identity=plan.plan_identity,
            paper_id=authorization.paper_ids[0], authorization_identity=authorization.identity,
            receipt_id=receipt_id)

    async def obtain_consent(self, authorization):
        return self.bound.pop(authorization.identity, None)


def _retrieval(tmp_path, *, two_papers=False, paper_count=None):
    repo, _docs, _snapshots, _evidence, candidate = _source(tmp_path)
    papers = tuple(f"p{i}" for i in range(1, paper_count + 1)) if paper_count else (
        ("p1", "p2") if two_papers else ("p1",))
    scope = __import__("scholarlens.core.research_evidence", fromlist=["ResearchScope"]).ResearchScope(
        workspace_id="w", paper_ids=papers)
    by_paper = {paper: candidate(0 if paper == "p1" else 2) for paper in papers if paper in {"p1", "p2"}}
    if len(papers) > 2:
        from scholarlens.core.evidence import EvidenceCollection, ExtractionState, TextEvidence, canonical_evidence_id
        for paper in papers[2:]:
            document = repo.register_pdf("w", paper_id=paper, source_filename=f"{paper}.pdf",
                pdf_bytes=b"%PDF-1.4\\n" + paper.encode())
            snapshot = repo.create_snapshot("w", document.document_id, pdf_sha256=document.pdf_sha256,
                extraction_revision="r1", pipeline_version="pipe", schema_version="schema")
            values = dict(modality="text", ownership=dict(workspace_id="w", paper_id=paper,
                document_id=document.document_id), pdf_sha256=document.pdf_sha256,
                extraction_revision="r1", pipeline_version="pipe", schema_version="schema",
                page_number=None, regions=(), extraction=ExtractionState(status="partial"),
                original_text=f"source {paper}", extraction_origin="synthetic")
            evidence = TextEvidence(evidence_id=canonical_evidence_id(document.document_id,
                document.pdf_sha256, "r1", values), **values)
            repo.publish_snapshot("w", snapshot.snapshot_id, EvidenceCollection(evidence=(evidence,)))
            by_paper[paper] = EvidenceCandidate(paper_id=paper, document_id=document.document_id,
                snapshot_id=snapshot.snapshot_id, evidence_id=evidence.evidence_id,
                pdf_sha256=document.pdf_sha256, extraction_revision="r1",
                pipeline_version="pipe", schema_version="schema")
    bindings = tuple(ResearchIndexBinding(workspace_id="w", paper_id=paper,
        document_id=value.document_id, snapshot_id=value.snapshot_id, index_id=f"index-{paper}",
        config_id="a" * 64, pdf_sha256=value.pdf_sha256, extraction_revision=value.extraction_revision,
        pipeline_version=value.pipeline_version, schema_version=value.schema_version)
        for paper, value in by_paper.items())
    with repo.database.transaction() as db:
        for binding in bindings:
            db.execute("INSERT INTO retrieval_indexes(workspace_id,index_id,document_id,snapshot_id,config_id,dimension,state,created_at) VALUES (?,?,?,?,?,2,'ready',?)",
                (binding.workspace_id, binding.index_id, binding.document_id, binding.snapshot_id,
                 binding.config_id, "2026-12-13T00:00:00+00:00"))
    from scholarlens.core.analysis import FIELD_DEFINITIONS
    query_results, coverage = [], []
    for definition in FIELD_DEFINITIONS:
        candidates = tuple(ResearchRetrievedCandidate(candidate_priority=i, retrieval_rank=i,
            cosine_similarity=0.9, candidate=by_paper[paper], index_binding=bindings[i - 1])
            for i, paper in enumerate(papers, 1))
        result = ResearchRetrievalResult(scope=scope, query_text=definition.query,
            status="hits", index_bindings=bindings, candidates=candidates)
        query_results.append(ResearchQueryRetrieval(query_key=definition.name,
            query_text=definition.query, result=result))
        coverage.extend(QueryCoverage(query_key=definition.name, paper_id=paper,
            retrieved_count=1, status="hits") for paper in papers)
    result = ResearchOrchestrationResult(scope=scope, task_kind="structured_analysis",
        query_results=tuple(query_results), coverage=tuple(coverage), query_vector_count=11)
    return repo, result


def _multimodal_retrieval(tmp_path):
    from test_research_evidence_sources import _assembly_fixture
    repo, snapshot, _evidence, candidates = _assembly_fixture(tmp_path)
    scope = __import__("scholarlens.core.research_evidence", fromlist=["ResearchScope"]).ResearchScope(
        workspace_id="w", paper_ids=("p",))
    binding = ResearchIndexBinding(workspace_id="w", paper_id="p", document_id=candidates[0].document_id,
        snapshot_id=snapshot.snapshot_id, index_id="index-multimodal", config_id="b" * 64,
        pdf_sha256=candidates[0].pdf_sha256, extraction_revision=snapshot.extraction_revision,
        pipeline_version=snapshot.pipeline_version, schema_version=snapshot.schema_version)
    with repo.database.transaction() as db:
        db.execute("INSERT INTO retrieval_indexes(workspace_id,index_id,document_id,snapshot_id,config_id,dimension,state,created_at) "
            "VALUES (?,?,?,?,?,2,'ready',?)", ("w", binding.index_id, binding.document_id,
            binding.snapshot_id, binding.config_id, "2026-12-13T00:00:00+00:00"))
    from scholarlens.core.analysis import FIELD_DEFINITIONS
    queries, coverage = [], []
    for definition in FIELD_DEFINITIONS:
        hits = tuple(ResearchRetrievedCandidate(candidate_priority=rank, retrieval_rank=rank,
            cosine_similarity=0.9, candidate=candidate, index_binding=binding)
            for rank, candidate in enumerate(candidates, 1))
        result = ResearchRetrievalResult(scope=scope, query_text=definition.query,
            status="hits", index_bindings=(binding,), candidates=hits)
        queries.append(ResearchQueryRetrieval(query_key=definition.name, query_text=definition.query,
            result=result))
        coverage.append(QueryCoverage(query_key=definition.name, paper_id="p", retrieved_count=len(hits),
            status="hits"))
    return repo, ResearchOrchestrationResult(scope=scope, task_kind="structured_analysis",
        query_results=tuple(queries), coverage=tuple(coverage), query_vector_count=11)


def _retrieval_with_group_snapshot(repo, retrieval, paper_id, group):
    original = next(binding for query in retrieval.query_results for binding in query.result.index_bindings
        if binding.paper_id == paper_id)
    with repo.database.connection() as db:
        row = db.execute("SELECT snapshot_id FROM snapshots WHERE workspace_id=? AND document_id=? "
            "AND extraction_revision='r2'", (retrieval.scope.workspace_id, original.document_id)).fetchone()
    snapshot_id = row["snapshot_id"]
    extraction = repo.completed_snapshot(retrieval.scope.workspace_id, snapshot_id)
    evidence = extraction.collection.evidence[0]
    candidate = EvidenceCandidate(paper_id=paper_id, document_id=original.document_id,
        snapshot_id=snapshot_id, evidence_id=evidence.evidence_id, pdf_sha256=original.pdf_sha256,
        extraction_revision="r2", pipeline_version=original.pipeline_version,
        schema_version=original.schema_version)
    binding = ResearchIndexBinding(workspace_id=original.workspace_id, paper_id=paper_id,
        document_id=original.document_id, snapshot_id=snapshot_id, index_id=f"index-{paper_id}-r2",
        config_id=original.config_id, pdf_sha256=original.pdf_sha256, extraction_revision="r2",
        pipeline_version=original.pipeline_version, schema_version=original.schema_version)
    with repo.database.transaction() as db:
        db.execute("INSERT INTO retrieval_indexes(workspace_id,index_id,document_id,snapshot_id,config_id,dimension,state,created_at) "
            "VALUES (?,?,?,?,?,2,'ready',?)", (binding.workspace_id, binding.index_id, binding.document_id,
            binding.snapshot_id, binding.config_id, "2026-12-13T00:00:00+00:00"))
    target = {field.name for field in group.fields}
    queries, coverage = [], []
    for query in retrieval.query_results:
        if query.query_key in target:
            hit = ResearchRetrievedCandidate(candidate_priority=1, retrieval_rank=1,
                cosine_similarity=0.9, candidate=candidate, index_binding=binding)
            result = ResearchRetrievalResult(scope=retrieval.scope, query_text=query.query_text,
                status="hits", index_bindings=(binding,), candidates=(hit,))
            queries.append(ResearchQueryRetrieval(query_key=query.query_key,
                query_text=query.query_text, result=result))
            coverage.extend(item.model_copy(update={"query_key": query.query_key, "paper_id": paper_id,
                "retrieved_count": 1, "status": "hits"}) for item in retrieval.coverage
                if item.query_key == query.query_key and item.paper_id == paper_id)
        else:
            queries.append(query)
            coverage.extend(item for item in retrieval.coverage if item.query_key == query.query_key)
    return ResearchOrchestrationResult(scope=retrieval.scope, task_kind=retrieval.task_kind,
        query_results=tuple(queries), coverage=tuple(coverage), query_vector_count=retrieval.query_vector_count)


def _response_handler(calls, *, fail_at=None, status_at=None, status_code=503,
                      finding_alias=None, multiple_findings=False, partial_first_field=False):
    def handler(request):
        calls.append(request)
        payload = json.loads(request.content)
        schema = payload["response_format"]["json_schema"]["schema"]
        fields = schema["properties"]
        if status_at is not None and len(calls) == status_at:
            error_type = "rate_limit_error" if status_code == 429 else "server_error"
            return httpx.Response(status_code, headers={"retry-after": "30"},
                json={"error": {"type": error_type}})
        if fail_at is not None and len(calls) == fail_at:
            content = "not json"
        elif finding_alias:
            content = json.dumps({key: {"status": "partial_evidence" if partial_first_field and key == "research_problem" else "extracted", "findings": [
                {"value": f"Accuracy was {91.2 + index}% under five-fold validation.",
                    "evidence_aliases": [finding_alias[0]],
                    "scientific_conditions": ["five-fold validation"],
                    "relevant_limitations": ["single synthetic cohort"]}
                for index in range(2 if multiple_findings else 1)]} for key in fields})
        else:
            content = json.dumps({key: {"status": "insufficient_evidence", "findings": []}
                for key in fields})
        return httpx.Response(200, json={"model": payload["model"], "choices": [{"index": 0,
            "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 300, "completion_tokens": 20, "total_tokens": 320}})
    return handler


def _setup(tmp_path, *, two_papers=False, paper_count=None, fail_at=None, status_at=None, status_code=503,
           consent_options=None, multimodal=False, findings=False, multiple_findings=False,
           partial_first_field=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    repo, retrieval = _multimodal_retrieval(tmp_path) if multimodal else _retrieval(tmp_path,
        two_papers=two_papers, paper_count=paper_count)
    calls = []
    finding_alias = []
    client = _client(_response_handler(calls, fail_at=fail_at, status_at=status_at,
        status_code=status_code, finding_alias=finding_alias if findings else None,
        multiple_findings=multiple_findings, partial_first_field=partial_first_field), max_retries=0)
    profile = ModelCapabilityProfile(profile_id="analysis-test", version="v1", model_id=client.config.model,
        supports_images=True, context_tokens=100_000, max_completion_tokens=4096,
        max_payload_bytes=2_000_000, max_images=20, max_image_bytes=1_000_000,
        max_encoded_image_bytes=2_000_000)
    policy = AccountingPolicy(policy_id="analysis-test", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)
    registration = groq_research_registration(client, profile=profile, policy=policy)
    consent = BatchConsent(**(consent_options or {}))
    scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=consent,
        registrations=(registration,), rate_limits={"groq": ProviderRateLimit(window_seconds=60,
            max_requests=50, max_reserved_tokens=200_000)}, dispatch_enabled=True,
        clock=lambda: 10.0, sleep=lambda _seconds: asyncio.sleep(0))
    workflow = StructuredAnalysisWorkflow(repository=repo, scheduler=scheduler, consent=consent,
        persistence=ResearchPersistence(repo), utc_now=lambda: datetime.now(timezone.utc), monotonic=lambda: 10.0)
    plan = workflow.plan(retrieval, paper_ids=retrieval.scope.paper_ids,
        configuration_identity=groq_configuration_identity(client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    if findings:
        finding_alias.append(plan.papers[0].groups[0].manifest.aliases[0].alias)
    return repo, retrieval, client, consent, scheduler, workflow, plan, calls


def test_complete_single_and_multi_paper_analysis_keeps_paper_scope_and_one_batch_consent(tmp_path):
    repo, _, _, consent, scheduler, workflow, plan, calls = _setup(tmp_path / "single")
    result = asyncio.run(workflow.execute(plan))
    assert result.status == "completed"
    assert {item.status for item in result.groups} == {"insufficient_evidence"}
    assert len(calls) == 3
    assert consent.batch_calls == 1 and consent.bind_calls == 1
    for group in result.groups:
        assert group.result.semantic_status == "unverified"
        assert group.result.paper_id == "p1"
    repo2, _, _, consent2, scheduler2, workflow2, plan2, calls2 = _setup(tmp_path / "multi", two_papers=True)
    result2 = asyncio.run(workflow2.execute(plan2))
    assert result2.status == "completed" and len(calls2) == 6
    assert consent2.batch_calls == 1 and consent2.bind_calls == 2
    assert {item.result.paper_id for item in result2.groups} == {"p1", "p2"}
    auths = [scheduler2._persistence.load_authorization("w", scheduler2._persistence.load_operation_contract("w", op).authorization_id)
        for op in scheduler2._persistence.list_operation_ids("w")]
    assert {authorization.paper_ids for authorization in auths} == {("p1",), ("p2",)}
    assert all(len(item.result.fields) == 4 or len(item.result.fields) == 3 for item in result2.groups)


def test_five_paper_boundary_executes_independent_groups_within_one_batch(tmp_path):
    _, _, _, consent, scheduler, workflow, plan, calls = _setup(tmp_path, paper_count=5)
    assert plan.paper_ids == ("p1", "p2", "p3", "p4", "p5")
    result = asyncio.run(workflow.execute(plan))
    assert result.status == "completed" and len(calls) == 15
    assert consent.batch_calls == 1 and consent.bind_calls == 5
    assert {scheduler.operation_authorization(operation_id).paper_ids
        for operation_id in scheduler._persistence.list_operation_ids("w")} == {
            (paper_id,) for paper_id in plan.paper_ids}


def test_denied_new_consent_preserves_completed_historical_results(tmp_path):
    repo, retrieval, client, consent, scheduler, workflow, plan, calls = _setup(
        tmp_path, two_papers=True, fail_at=2)
    first = asyncio.run(workflow.execute(plan))
    assert first.status == "partial" and first.groups[0].result_id is not None
    operations = scheduler._persistence.list_operation_ids("w")
    for operation_id in operations:
        scheduler.revoke(operation_id)
    planned = plan.papers[0].groups[0]
    cache = ResearchCacheContract.build(workspace_id="w",
        configuration_identity=planned.configuration_identity, input_identity=planned.group_identity,
        workflow_identity=planned.workflow_identity, prompt_identity=planned.prompt_identity,
        schema_identity=planned.schema_identity, source_snapshot_ids=planned.source_snapshot_ids,
        manifest_ids=(planned.manifest.manifest_id,), index_ids=planned.index_ids,
        index_bindings=planned.index_bindings, cache=None, created_at_utc=datetime.now(timezone.utc))
    workflow.persistence.invalidate_cache("w", cache.cache_identity)
    retry = workflow.plan(retrieval, paper_ids=plan.paper_ids,
        configuration_identity=groq_configuration_identity(client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    consent.deny = True
    denied = asyncio.run(workflow.execute(retry))
    recovered = next(item for item in denied.groups if item.paper_id == "p1" and item.group_name == "research_framing")
    assert recovered.status == "insufficient_evidence" and recovered.execution_source == "recovered"
    assert recovered.result_id == first.groups[0].result_id
    assert len(calls) == 2 and consent.batch_calls == 2


@pytest.mark.parametrize("options", [{"deny": True}, {"approve_change": True}, {"replay": True},
    {"mismatch_receipt": True}])
def test_consent_denial_plan_mismatch_and_receipt_replay_never_dispatch(tmp_path, options):
    _, _, _, consent, _, workflow, plan, calls = _setup(tmp_path, two_papers=options.get("replay"), consent_options=options)
    result = asyncio.run(workflow.execute(plan))
    assert result.status == "cancelled"
    assert calls == []
    assert consent.batch_calls == 1


def test_interrupted_batch_authorization_leaves_no_partially_active_operations(tmp_path):
    repo, _retrieval_result, _client_result, consent, scheduler, workflow, plan, calls = _setup(
        tmp_path, two_papers=True)
    with repo.database.transaction() as db:
        db.execute("CREATE TRIGGER interrupt_second_batch_operation BEFORE INSERT ON research_operations "
            "WHEN (SELECT count(*) FROM research_operations WHERE workspace_id=NEW.workspace_id)>0 "
            "BEGIN SELECT RAISE(ABORT, 'injected process interruption'); END")
    result = asyncio.run(workflow.execute(plan))
    assert result.status == "cancelled" and calls == []
    operation_ids = scheduler._persistence.list_operation_ids("w")
    assert operation_ids == ()
    assert consent.batch_calls == 1 and consent.bind_calls == 2


@pytest.mark.parametrize("terminal", ["revoke", "cancel", "expire"])
def test_terminal_authorization_does_not_hide_historical_completed_responses(tmp_path, terminal):
    repo, retrieval, client, consent, scheduler, workflow, plan, calls = _setup(tmp_path, findings=True)
    first = asyncio.run(workflow.execute(plan))
    assert first.status == "completed" and len(calls) == 3
    for operation_id in scheduler._persistence.list_operation_ids("w"):
        if terminal == "revoke":
            scheduler.revoke(operation_id)
        elif terminal == "cancel":
            scheduler.cancel(operation_id)
        else:
            with repo.database.transaction() as db:
                db.execute("UPDATE research_operation_state SET state='expired' WHERE workspace_id=? AND operation_id=?",
                    ("w", operation_id))
    with repo.database.transaction() as db:
        db.execute("DELETE FROM research_cache_entries WHERE workspace_id=?", ("w",))
    retry_plan = workflow.plan(retrieval, paper_ids=("p1",),
        configuration_identity=groq_configuration_identity(client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    recovered = asyncio.run(workflow.execute(retry_plan))
    assert recovered.status == "completed"
    assert len(calls) == 3 and consent.batch_calls == 1
    assert all(group.execution_source == "recovered" for group in recovered.groups)
    assert all(group.current_configuration_eligible is True for group in recovered.groups)
    assert all(group.result.semantic_status == "unverified" for group in recovered.groups)


def test_mixed_previously_authorized_and_new_papers_bind_exact_confirmation_scope(tmp_path):
    repo, _retrieval_result, client, consent, scheduler, workflow, plan, calls = _setup(
        tmp_path, two_papers=True, fail_at=1)
    first = asyncio.run(workflow.execute(plan))
    assert first.groups[0].status == "invalid_response"
    initial_operations = scheduler._persistence.list_operation_ids("w")
    p2_operation = next(operation_id for operation_id in initial_operations
        if scheduler.operation_authorization(operation_id).paper_ids == ("p2",))
    scheduler.revoke(p2_operation)
    second = asyncio.run(workflow.execute(plan))
    assert second.groups[0].status == "execution_failed", second.groups[0]
    assert second.groups[0].reason == "invalid_structured_response"
    assert consent.batch_calls == 2
    new_operations = scheduler._persistence.list_operation_ids("w")
    p2_operations = [operation_id for operation_id in new_operations
        if scheduler.operation_authorization(operation_id).paper_ids == ("p2",)]
    assert len(p2_operations) == 2
    assert {scheduler.operation_state(operation_id).state for operation_id in p2_operations} == {"authorized", "revoked"}
    assert len(calls) == 1


def test_aggregate_budget_checked_before_authorization(tmp_path):
    repo, retrieval, client, consent, scheduler, workflow, _plan, calls = _setup(tmp_path)
    with pytest.raises(ValueError, match="aggregate token budget"):
        workflow.plan(retrieval, paper_ids=("p1",),
            configuration_identity=groq_configuration_identity(client.config), aggregate_budget=1,
            authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
            limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    assert consent.batch_calls == 0 and calls == []


def test_empty_retrieval_is_insufficient_but_preparation_failure_stays_distinct(tmp_path, monkeypatch):
    import scholarlens.core.analysis_workflow as workflow_module
    from scholarlens.core.structured_analysis import AnalysisPreparationError

    repo, retrieval, client, consent, scheduler, workflow, _plan, calls = _setup(tmp_path)
    empty_queries = tuple(query.model_copy(update={"result": query.result.model_copy(
        update={"status": "empty", "candidates": ()})}) for query in retrieval.query_results)
    empty_coverage = tuple(item.model_copy(update={"status": "empty", "retrieved_count": 0})
        for item in retrieval.coverage)
    empty_retrieval = retrieval.model_copy(update={"query_results": empty_queries, "coverage": empty_coverage})
    empty_plan = workflow.plan(empty_retrieval, paper_ids=("p1",),
        configuration_identity=groq_configuration_identity(client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    assert {group.status for group in empty_plan.papers[0].groups} == {"insufficient_evidence"}
    empty_result = asyncio.run(workflow.execute(empty_plan))
    assert empty_result.status == "completed" and calls == [] and consent.batch_calls == 0

    monkeypatch.setattr(workflow_module, "prepare_group_manifest",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AnalysisPreparationError("injected source failure")))
    failed_plan = workflow.plan(retrieval, paper_ids=("p1",),
        configuration_identity=groq_configuration_identity(client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    assert {group.status for group in failed_plan.papers[0].groups} == {"preparation_failed"}
    failed_result = asyncio.run(workflow.execute(failed_plan))
    assert failed_result.status == "failed" and calls == [] and consent.batch_calls == 0


def test_rate_limited_group_stops_without_retry_or_later_dispatch(tmp_path):
    _repo, _retrieval_result, _client_result, consent, _scheduler, workflow, plan, calls = _setup(
        tmp_path, status_at=1, status_code=429)
    result = asyncio.run(workflow.execute(plan))
    assert result.status == "rate_limited"
    assert result.groups[0].status == "rate_limited"
    assert len(calls) == 1 and consent.batch_calls == 1


def test_changed_plan_and_inference_configuration_invalidate_eligibility(tmp_path):
    repo, retrieval, client, consent, scheduler, workflow, plan, calls = _setup(tmp_path)
    completed = asyncio.run(workflow.execute(plan))
    assert completed.status == "completed"
    initial_calls = len(calls)
    changed_plan = plan.model_copy(update={"aggregate_budget": plan.aggregate_budget - 1})
    with pytest.raises(ValueError, match="plan identity"):
        asyncio.run(workflow.execute(changed_plan))

    changed_config = replace(client.config, temperature=0.4)
    changed_client = GroqClient(changed_config, client=client._client,
        enable_typed_research_transport=True)
    profile = ModelCapabilityProfile(profile_id="analysis-test", version="v1", model_id=changed_client.config.model,
        supports_images=True, context_tokens=100_000, max_completion_tokens=4096,
        max_payload_bytes=2_000_000, max_images=20, max_image_bytes=1_000_000,
        max_encoded_image_bytes=2_000_000)
    policy = AccountingPolicy(policy_id="analysis-test", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)
    changed_scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=consent,
        registrations=(groq_research_registration(changed_client, profile=profile, policy=policy),),
        rate_limits={"groq": ProviderRateLimit(window_seconds=60, max_requests=50,
            max_reserved_tokens=200_000)}, dispatch_enabled=True, clock=lambda: 10.0,
        sleep=lambda _seconds: asyncio.sleep(0))
    changed_workflow = StructuredAnalysisWorkflow(repository=repo, scheduler=changed_scheduler,
        consent=consent, utc_now=lambda: datetime.now(timezone.utc), monotonic=lambda: 10.0)
    changed = changed_workflow.plan(retrieval, paper_ids=("p1",),
        configuration_identity=groq_configuration_identity(changed_client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    assert all(group.status == "ready" for group in changed.papers[0].groups)
    assert len(calls) == initial_calls  # planning and cache invalidation are local


def test_changed_accounting_profile_invalidates_cache_when_request_payload_is_unchanged(tmp_path):
    repo, retrieval, client, consent, old_scheduler, workflow, plan, calls = _setup(tmp_path)
    asyncio.run(workflow.execute(plan))
    old = plan.papers[0].groups[0]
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
    changed_workflow = StructuredAnalysisWorkflow(repository=repo, scheduler=scheduler, consent=consent,
        utc_now=lambda: datetime.now(timezone.utc), monotonic=lambda: 10.0)
    cached_old_plan = workflow.plan(retrieval, paper_ids=("p1",),
        configuration_identity=groq_configuration_identity(client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    stale_cache = asyncio.run(changed_workflow.execute(cached_old_plan))
    assert stale_cache.status == "failed"
    assert all(item.status == "preparation_failed" for item in stale_cache.groups)
    assert len(calls) == 3 and consent.batch_calls == 1
    changed = changed_workflow.plan(retrieval, paper_ids=("p1",),
        configuration_identity=groq_configuration_identity(client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    new = changed.papers[0].groups[0]
    assert new.status == "ready"
    assert new.request == old.request and new.payload == old.payload
    assert new.configuration_identity != old.configuration_identity
    old_scheduler.release_executor()
    result = asyncio.run(changed_workflow.execute(changed))
    assert result.status == "completed" and all(item.execution_source == "recovered" for item in result.groups), result.groups
    assert all(item.current_configuration_eligible is False for item in result.groups)
    assert len(calls) == 3 and consent.batch_calls == 1
    with repo.database.connection() as db:
        assert db.execute("SELECT count(*) FROM research_results WHERE application_validation='valid'").fetchone()[0] == 3
        assert db.execute("SELECT count(*) FROM research_cache_entries").fetchone()[0] == 3


def test_changed_authoritative_source_snapshot_invalidates_cache(tmp_path):
    repo, retrieval, client, consent, _scheduler, workflow, plan, calls = _setup(tmp_path)
    asyncio.run(workflow.execute(plan))
    original_binding = retrieval.query_results[0].result.index_bindings[0]
    with repo.database.connection() as db:
        row = db.execute("SELECT snapshot_id FROM snapshots WHERE workspace_id='w' AND document_id=? "
            "AND extraction_revision='r2'", (original_binding.document_id,)).fetchone()
    snapshot_id = row["snapshot_id"]
    extraction = repo.completed_snapshot("w", snapshot_id)
    evidence = extraction.collection.evidence[0]
    candidate = EvidenceCandidate(paper_id="p1", document_id=original_binding.document_id,
        snapshot_id=snapshot_id, evidence_id=evidence.evidence_id,
        pdf_sha256=original_binding.pdf_sha256, extraction_revision="r2",
        pipeline_version=original_binding.pipeline_version, schema_version=original_binding.schema_version)
    changed_binding = ResearchIndexBinding(workspace_id="w", paper_id="p1",
        document_id=original_binding.document_id, snapshot_id=snapshot_id, index_id="index-p1-r2",
        config_id=original_binding.config_id, pdf_sha256=original_binding.pdf_sha256,
        extraction_revision="r2", pipeline_version=original_binding.pipeline_version,
        schema_version=original_binding.schema_version)
    with repo.database.transaction() as db:
        db.execute("INSERT INTO retrieval_indexes(workspace_id,index_id,document_id,snapshot_id,config_id,dimension,state,created_at) VALUES (?,?,?,?,?,2,'ready',?)",
            ("w", changed_binding.index_id, changed_binding.document_id, changed_binding.snapshot_id,
             changed_binding.config_id, "2026-12-13T00:00:00+00:00"))
    queries, coverages = [], []
    for query in retrieval.query_results:
        hit = ResearchRetrievedCandidate(candidate_priority=1, retrieval_rank=1,
            cosine_similarity=0.9, candidate=candidate, index_binding=changed_binding)
        result = ResearchRetrievalResult(scope=retrieval.scope, query_text=query.query_text,
            status="hits", index_bindings=(changed_binding,), candidates=(hit,))
        queries.append(ResearchQueryRetrieval(query_key=query.query_key,
            query_text=query.query_text, result=result))
        coverages.append(QueryCoverage(query_key=query.query_key, paper_id="p1",
            retrieved_count=1, status="hits"))
    changed_retrieval = ResearchOrchestrationResult(scope=retrieval.scope,
        task_kind="structured_analysis", query_results=tuple(queries), coverage=tuple(coverages),
        query_vector_count=11)
    changed = workflow.plan(changed_retrieval, paper_ids=("p1",),
        configuration_identity=groq_configuration_identity(client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    assert all(group.status == "ready" for group in changed.papers[0].groups)
    assert len(calls) == 3


def test_completed_results_are_reused_without_consent_and_partial_cache_is_respected(tmp_path):
    repo, retrieval, client, consent, scheduler, workflow, plan, calls = _setup(tmp_path)
    first = asyncio.run(workflow.execute(plan))
    assert first.status == "completed" and len(calls) == 3
    second_plan = workflow.plan(retrieval, paper_ids=("p1",),
        configuration_identity=groq_configuration_identity(client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    assert all(group.status == "cached" for group in second_plan.papers[0].groups)
    second = asyncio.run(workflow.execute(second_plan))
    assert second.status == "completed" and len(calls) == 3 and consent.batch_calls == 1
    assert all(group.current_configuration_eligible is True for group in second.groups)
    with repo.database.connection() as db:
        row = db.execute("SELECT cache_identity,cache_json FROM research_cache_entries LIMIT 1").fetchone()
    from scholarlens.storage.research import ResearchCacheContract, deserialize_binary_record
    cache = deserialize_binary_record(row["cache_json"], ResearchCacheContract)
    workflow.persistence.invalidate_cache("w", cache.cache_identity)
    partial_plan = workflow.plan(retrieval, paper_ids=("p1",),
        configuration_identity=groq_configuration_identity(client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    assert sorted(group.status for group in partial_plan.papers[0].groups) == ["cached", "cached", "ready"]
    partial = asyncio.run(workflow.execute(partial_plan))
    assert partial.status == "completed" and len(calls) == 3 and consent.batch_calls == 1
    assert all(group.current_configuration_eligible is True for group in partial.groups if group.status == "cached")


def test_cached_group_validation_rejects_extra_missing_and_mismatched_citations(tmp_path):
    from scholarlens.core.analysis import EXTRACTION_GROUPS

    _repo, _retrieval_result, _client_result, _consent, _scheduler, workflow, plan, _calls = _setup(
        tmp_path, multimodal=True, findings=True)
    result = asyncio.run(workflow.execute(plan)).groups[0].result
    group = EXTRACTION_GROUPS[0]
    field_name = group.fields[0].name
    field = result.fields[field_name]
    finding = field.findings[0]
    aliases = tuple(item.alias for item in plan.papers[0].groups[0].manifest.aliases)
    alternatives = [alias for alias in aliases if alias != finding.evidence_aliases[0]]
    assert alternatives
    variants = (
        finding.model_copy(update={"evidence_aliases": (*finding.evidence_aliases, "extra-alias")}),
        finding.model_copy(update={"evidence_aliases": ()}),
        finding.model_copy(update={"evidence_aliases": (alternatives[0],)}),
    )
    for invalid in variants:
        mutated_field = field.model_copy(update={"findings": (invalid,)})
        mutated = result.model_copy(update={"fields": {**result.fields, field_name: mutated_field}})
        with pytest.raises(ValueError):
            workflow._revalidate_group_payload(mutated, plan.papers[0].groups[0].manifest, "p", group)


def test_cache_invalidation_between_planning_and_execution_never_dispatches_replacement(tmp_path):
    repo, retrieval, client, consent, _scheduler, workflow, plan, calls = _setup(tmp_path)
    asyncio.run(workflow.execute(plan))
    cached = workflow.plan(retrieval, paper_ids=("p1",),
        configuration_identity=groq_configuration_identity(client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    assert all(group.status == "cached" for group in cached.papers[0].groups)
    with repo.database.transaction() as db:
        db.execute("UPDATE retrieval_indexes SET state='failed' WHERE workspace_id='w' AND index_id='index-p1'")
    result = asyncio.run(workflow.execute(cached))
    assert result.status == "failed"
    assert all(group.status == "preparation_failed" for group in result.groups)
    assert len(calls) == 3 and consent.batch_calls == 1


@pytest.mark.parametrize("identity_field", ["workflow_identity", "prompt_identity", "schema_identity"])
def test_execution_rejects_changed_cache_contract_identities_before_consent(tmp_path, identity_field):
    _repo, _retrieval_result, _client_result, consent, _scheduler, workflow, plan, calls = _setup(tmp_path)
    first = plan.papers[0].groups[0]
    changed_group = first.model_copy(update={identity_field: "f" * 64})
    changed_paper = plan.papers[0].model_copy(update={"groups": (changed_group, *plan.papers[0].groups[1:])})
    changed = plan.model_copy(update={"papers": (changed_paper,)})
    changed = AnalysisBatchPlan.model_validate({**changed.model_dump(mode="python"),
        "plan_identity": _plan_identity(changed)})
    with pytest.raises(ValueError, match="changed before authorization"):
        asyncio.run(workflow.execute(changed))
    assert consent.batch_calls == 0 and calls == []


def test_earlier_failure_preserves_later_eligible_cached_groups(tmp_path, monkeypatch):
    repo, retrieval, client, consent, scheduler, workflow, plan, calls = _setup(tmp_path)
    asyncio.run(workflow.execute(plan))
    from scholarlens.storage.research import ResearchCacheContract, deserialize_binary_record
    with repo.database.connection() as db:
        rows = db.execute("SELECT cache_identity,cache_json FROM research_cache_entries").fetchall()
    target = plan.papers[0].groups[0].group_identity
    for row in rows:
        cached = deserialize_binary_record(row["cache_json"], ResearchCacheContract)
        if cached.input_identity == target:
            workflow.persistence.invalidate_cache("w", cached.cache_identity)
            break
    mixed = workflow.plan(retrieval, paper_ids=("p1",),
        configuration_identity=groq_configuration_identity(client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    assert [group.status for group in mixed.papers[0].groups] == ["ready", "cached", "cached"]
    completed_response = scheduler.completed_response
    monkeypatch.setattr(scheduler, "completed_response", lambda operation_id, stage:
        None if stage == mixed.papers[0].groups[0].group_name else completed_response(operation_id, stage))
    result = asyncio.run(workflow.execute(mixed))
    assert result.status == "partial"
    assert [group.status for group in result.groups] == ["execution_failed", "cached", "cached"]
    assert all(group.result is not None for group in result.groups[1:])
    assert all(group.current_configuration_eligible is True for group in result.groups[1:])
    assert len(calls) == 3 and consent.batch_calls == 1


def test_earlier_failure_fallback_keeps_recovered_historical_results(tmp_path):
    _repo, _retrieval, _client, _consent, _scheduler, workflow, plan, _calls = _setup(tmp_path)
    prior = asyncio.run(workflow.execute(plan))
    recovered_group = prior.groups[1].model_copy(update={"execution_source": "recovered",
        "current_configuration_eligible": False})
    fallback = workflow._without_dispatch(plan, "failed", "earlier execution failed",
        recovered_results={(recovered_group.paper_id, recovered_group.group_name): recovered_group})
    retained = next(item for item in fallback.groups if item.group_name == recovered_group.group_name)
    assert retained.execution_source == "recovered"
    assert retained.result_id == recovered_group.result_id


def test_denied_continuation_preserves_cached_group_results(tmp_path):
    repo, retrieval, client, consent, _scheduler, workflow, plan, calls = _setup(tmp_path)
    asyncio.run(workflow.execute(plan))
    from scholarlens.core.analysis import EXTRACTION_GROUPS
    changed_retrieval = _retrieval_with_group_snapshot(repo, retrieval, "p1", EXTRACTION_GROUPS[0])
    continuation = workflow.plan(changed_retrieval, paper_ids=("p1",),
        configuration_identity=groq_configuration_identity(client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    assert [group.status for group in continuation.papers[0].groups] == ["ready", "cached", "cached"]
    consent.deny = True
    result = asyncio.run(workflow.execute(continuation))
    assert result.status == "cancelled"
    assert [item.status for item in result.groups] == ["not_attempted", "cached", "cached"]
    assert all(item.result is not None for item in result.groups[1:])
    assert all(item.current_configuration_eligible is True for item in result.groups[1:])
    assert len(calls) == 3


def test_multimodal_findings_persist_reload_and_reuse_exact_provenance(tmp_path):
    repo, retrieval, _client_result, consent, _scheduler, workflow, plan, calls = _setup(
        tmp_path, multimodal=True, findings=True)
    first_group = plan.papers[0].groups[0]
    assert any(isinstance(part, EvidenceImage) for message in first_group.request.messages for part in message.content)
    assert any(isinstance(part, EvidenceTable) for message in first_group.request.messages for part in message.content)
    initial = asyncio.run(workflow.execute(plan))
    assert initial.status == "completed" and len(calls) == 3
    for group in initial.groups:
        finding = next(iter(group.result.fields.values())).findings[0]
        assert finding.value == "Accuracy was 91.2% under five-fold validation."
        assert finding.evidence_aliases and finding.evidence
        assert finding.scientific_conditions == ("five-fold validation",)
        assert finding.relevant_limitations == ("single synthetic cohort",)
        assert finding.semantic_status == "unverified"
        assert group.execution_source == "new_authorization"
    with repo.database.connection() as db:
        before = db.execute("SELECT count(*) FROM research_results WHERE application_validation='valid'").fetchone()[0]
    reload_plan = workflow.plan(retrieval, paper_ids=("p",),
        configuration_identity=groq_configuration_identity(_client_result.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    reloaded = asyncio.run(workflow.execute(reload_plan))
    assert reloaded.status == "completed" and len(calls) == 3 and consent.batch_calls == 1
    assert all(group.execution_source == "cache" for group in reloaded.groups)
    assert tuple(group.result_id for group in reloaded.groups) == tuple(group.result_id for group in initial.groups)
    with repo.database.connection() as db:
        after = db.execute("SELECT count(*) FROM research_results WHERE application_validation='valid'").fetchone()[0]
    assert before == after == 3


def test_later_invalid_group_preserves_prior_result_and_recovery_uses_checkpointed_response(tmp_path, monkeypatch):
    repo, retrieval, client, consent, scheduler, workflow, plan, calls = _setup(tmp_path, fail_at=2)
    result = asyncio.run(workflow.execute(plan))
    assert result.status == "partial"
    assert result.groups[0].status == "insufficient_evidence"
    assert result.groups[1].status == "invalid_response"
    with repo.database.connection() as db:
        assert db.execute("SELECT count(*) FROM research_results WHERE application_validation='valid'").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM research_results WHERE application_validation='invalid'").fetchone()[0] == 1
    # A successful durable response with a failed result write is recovered without another provider call.
    repo2, retrieval2, client2, consent2, scheduler2, workflow2, plan2, calls2 = _setup(tmp_path / "recovery")
    original = workflow2._persist_group_result
    failed = {"done": False}
    def fail_once(*args, **kwargs):
        if not failed["done"]:
            failed["done"] = True
            raise RuntimeError("injected local result checkpoint failure")
        return original(*args, **kwargs)
    monkeypatch.setattr(workflow2, "_persist_group_result", fail_once)
    interrupted = asyncio.run(workflow2.execute(plan2))
    assert interrupted.status == "failed" and len(calls2) == 1
    scheduler2.release_executor()
    recovered_client = _client(_response_handler(calls2), max_retries=0)
    profile = ModelCapabilityProfile(profile_id="analysis-test", version="v1", model_id=recovered_client.config.model,
        supports_images=True, context_tokens=100_000, max_completion_tokens=4096,
        max_payload_bytes=2_000_000, max_images=20, max_image_bytes=1_000_000,
        max_encoded_image_bytes=2_000_000)
    policy = AccountingPolicy(policy_id="analysis-test", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)
    scheduler3 = ResearchInferenceScheduler(repository=repo2, consent_provider=consent2,
        registrations=(groq_research_registration(recovered_client, profile=profile, policy=policy),),
        rate_limits={"groq": ProviderRateLimit(window_seconds=60, max_requests=50, max_reserved_tokens=200_000)},
        dispatch_enabled=True, clock=lambda: 10.0, sleep=lambda _seconds: asyncio.sleep(0))
    workflow3 = StructuredAnalysisWorkflow(repository=repo2, scheduler=scheduler3, consent=consent2,
        utc_now=lambda: datetime.now(timezone.utc), monotonic=lambda: 10.0)
    retry_plan = workflow3.plan(retrieval2, paper_ids=("p1",),
        configuration_identity=groq_configuration_identity(recovered_client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    resumed = asyncio.run(workflow3.execute(retry_plan))
    assert resumed.groups[0].status == "insufficient_evidence"
    assert len(calls2) == 3 and consent2.batch_calls == 1
    with repo2.database.connection() as db:
        assert db.execute("SELECT count(*) FROM research_results WHERE application_validation='valid'").fetchone()[0] == 3


def test_recovery_after_result_before_cache_write_does_not_duplicate_persistence(tmp_path, monkeypatch):
    repo, retrieval, _client_result, consent, scheduler, workflow, plan, calls = _setup(tmp_path)
    original = workflow._save_group_cache
    fail_once = {"done": False}

    def fail_cache_once(*args, **kwargs):
        if not fail_once["done"]:
            fail_once["done"] = True
            raise RuntimeError("injected cache checkpoint failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(workflow, "_save_group_cache", fail_cache_once)
    interrupted = asyncio.run(workflow.execute(plan))
    assert interrupted.status == "failed" and len(calls) == 1
    with repo.database.connection() as db:
        assert db.execute("SELECT count(*) FROM research_results WHERE application_validation='valid'").fetchone()[0] == 1
    scheduler.release_executor()
    client = _client(_response_handler(calls), max_retries=0)
    profile = ModelCapabilityProfile(profile_id="analysis-test", version="v1", model_id=client.config.model,
        supports_images=True, context_tokens=100_000, max_completion_tokens=4096,
        max_payload_bytes=2_000_000, max_images=20, max_image_bytes=1_000_000,
        max_encoded_image_bytes=2_000_000)
    policy = AccountingPolicy(policy_id="analysis-test", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)
    scheduler2 = ResearchInferenceScheduler(repository=repo, consent_provider=consent,
        registrations=(groq_research_registration(client, profile=profile, policy=policy),),
        rate_limits={"groq": ProviderRateLimit(window_seconds=60, max_requests=50,
            max_reserved_tokens=200_000)}, dispatch_enabled=True, clock=lambda: 10.0,
        sleep=lambda _seconds: asyncio.sleep(0))
    workflow2 = StructuredAnalysisWorkflow(repository=repo, scheduler=scheduler2, consent=consent,
        utc_now=lambda: datetime.now(timezone.utc), monotonic=lambda: 10.0)
    resumed_plan = workflow2.plan(retrieval, paper_ids=("p1",),
        configuration_identity=groq_configuration_identity(client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    resumed = asyncio.run(workflow2.execute(resumed_plan))
    assert resumed.status == "completed" and len(calls) == 3
    assert resumed.groups[0].execution_source == "recovered"
    with repo.database.connection() as db:
        assert db.execute("SELECT count(*) FROM research_results WHERE application_validation='valid'").fetchone()[0] == 3


def test_unknown_remote_outcome_is_not_redispatched_after_restart(tmp_path):
    repo, retrieval, client, consent, scheduler, workflow, plan, calls = _setup(tmp_path, status_at=1)
    failed = asyncio.run(workflow.execute(plan))
    assert failed.status == "outcome_unknown"
    assert failed.groups[0].status == "outcome_unknown"
    assert len(calls) == 1
    scheduler.release_executor()
    recovered_client = _client(_response_handler(calls), max_retries=0)
    profile = ModelCapabilityProfile(profile_id="analysis-test", version="v1", model_id=recovered_client.config.model,
        supports_images=True, context_tokens=100_000, max_completion_tokens=4096,
        max_payload_bytes=2_000_000, max_images=20, max_image_bytes=1_000_000,
        max_encoded_image_bytes=2_000_000)
    policy = AccountingPolicy(policy_id="analysis-test", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)
    scheduler2 = ResearchInferenceScheduler(repository=repo, consent_provider=consent,
        registrations=(groq_research_registration(recovered_client, profile=profile, policy=policy),),
        rate_limits={"groq": ProviderRateLimit(window_seconds=60, max_requests=50,
            max_reserved_tokens=200_000)}, dispatch_enabled=True, clock=lambda: 10.0,
        sleep=lambda _seconds: asyncio.sleep(0))
    workflow2 = StructuredAnalysisWorkflow(repository=repo, scheduler=scheduler2, consent=consent,
        utc_now=lambda: datetime.now(timezone.utc), monotonic=lambda: 10.0)
    plan2 = workflow2.plan(retrieval, paper_ids=("p1",),
        configuration_identity=groq_configuration_identity(recovered_client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    recovered = asyncio.run(workflow2.execute(plan2))
    assert recovered.status == "outcome_unknown"
    assert len(calls) == 1 and consent.batch_calls == 1


def test_terminal_unknown_operation_still_recovers_earlier_completed_group(tmp_path):
    repo, retrieval, client, consent, scheduler, workflow, plan, calls = _setup(tmp_path, status_at=2)
    first = asyncio.run(workflow.execute(plan))
    assert first.status == "outcome_unknown" and first.groups[0].result_id is not None
    planned = plan.papers[0].groups[0]
    cache = ResearchCacheContract.build(workspace_id="w",
        configuration_identity=planned.configuration_identity, input_identity=planned.group_identity,
        workflow_identity=planned.workflow_identity, prompt_identity=planned.prompt_identity,
        schema_identity=planned.schema_identity, source_snapshot_ids=planned.source_snapshot_ids,
        manifest_ids=(planned.manifest.manifest_id,), index_ids=planned.index_ids,
        index_bindings=planned.index_bindings, cache=None, created_at_utc=datetime.now(timezone.utc))
    workflow.persistence.invalidate_cache("w", cache.cache_identity)
    recovered = asyncio.run(workflow.execute(plan))
    assert recovered.status == "outcome_unknown"
    assert recovered.groups[0].execution_source == "recovered"
    assert recovered.groups[0].result_id == first.groups[0].result_id
    assert len(calls) == 2 and consent.batch_calls == 1
