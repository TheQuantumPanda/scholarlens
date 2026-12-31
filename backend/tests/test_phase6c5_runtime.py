import asyncio
import json
from dataclasses import replace
import pytest

from scholarlens.core.evaluation_inference import EvaluationQAResponse
from scholarlens.phase6c5_runtime import RuntimeLimits, ScholarLensRuntimeBoundary
from scholarlens.phase6c5_runner import (ExperimentRunner, ExperimentStore, TaskProjection,
    load_frozen_benchmark, ExperimentConfiguration)
from scholarlens.phase6c5_runner import summarize_accounting


@pytest.fixture(autouse=True)
def _isolate_runtime_tests_from_runner_gate(monkeypatch):
    monkeypatch.setattr(ExperimentStore, "has_valid_txt01_smoke_gate", lambda self, **_kwargs: True)

from test_evaluation_no_evidence import _setup
from test_verified_qa import _harness
from test_research_orchestration import FakeEmbedder, _config
from scholarlens.core.research_evidence import (TEXT_ONLY_ASSEMBLY_REQUIREMENTS,
    AssemblyRequirements, CapacityLimits)
from scholarlens.embedding import LocalEmbeddingService
from scholarlens.storage.retrieval import SQLiteEvidenceRetriever
from scholarlens.core.retrieval import EmbeddingConfiguration
from scholarlens.embedding.planning import TEXT_ONLY_POLICY_VERSION
from scholarlens.core.research_retrieval import ResearchIndexBinding
from test_verified_analysis import _build_system as _analysis_system
from test_phase6c5_runner import synthetic_benchmark
from test_phase6c5_scoring import assert_response_roundtrip
from scholarlens.phase6c5_scoring import _assessment_projection
from test_grounded_synthesis import _synthesis_harness
from scholarlens.core.grounded_synthesis import ASPECT_IDS, prepare_grounded_synthesis
from test_verified_synthesis_inventory import _build_synthesis_env, _limits as _synthesis_limits


def test_runtime_a_uses_evaluation_scheduler_and_reopens_durable_response(tmp_path):
    body = {"findings": ["Synthetic outcome."], "conditions": [], "limitations": [],
        "relationship_propositions": [], "abstain": False, "abstention_reason": None}
    calls = []
    scheduler, store, _, authorization, client = _setup(tmp_path,
        handler=lambda request: calls.append(request) or __import__("test_typed_research_inference")._ok(
            request, content=json.dumps(body)))
    boundary = ScholarLensRuntimeBoundary(workspace_id="synthetic", experiment_id="runtime-test",
        repository=scheduler._repository, scheduler=scheduler, evaluation_scheduler=scheduler,
        evaluation_registration_identity=authorization.client_configuration_identity, evaluation_store=store)
    projection = TaskProjection(task_kind="qa", task_text="Answer the synthetic task.",
        paper_scope=("Paper A",), task_scope="synthetic paper scope")
    handle = boundary.prepare("QA-01", projection, "A", None)
    with pytest.raises(PermissionError, match="case-scoped authorization"):
        asyncio.run(boundary.dispatch(handle, configuration="B"))
    first = asyncio.run(boundary.dispatch(handle, configuration="A"))
    second = asyncio.run(boundary.reconcile(first.handle, configuration="A"))
    assert first.state == second.state == "completed"
    assert EvaluationQAResponse.model_validate_json(json.dumps(first.response)).findings == ("Synthetic outcome.",)
    assert len(calls) == 1
    assert store.get_operation(first.handle.result_identity)["operation_state"] == "completed"
    assert first.accounting["request_count"] == 1
    assert first.accounting["usage_state"] == "provider_reported"
    assert_response_roundtrip(first.response, case_id="TXT-01", category="text_qa", configuration="A")
    scheduler.release_executor()
    asyncio.run(client.aclose())


@pytest.mark.parametrize("kind,scope,response", [
    ("structured_analysis", ("Paper A",), {
        "research_framing": {name: {"value": None, "status": "insufficient_information", "conditions": [], "limitations": []}
            for name in ("research_problem", "research_question", "research_gap", "contributions")},
        "technical_approach": {name: {"value": None, "status": "insufficient_information", "conditions": [], "limitations": []}
            for name in ("methodology", "dataset", "proposed_method")},
        "evaluation_outcomes": {name: {"value": None, "status": "insufficient_information", "conditions": [], "limitations": []}
            for name in ("evaluation_metrics", "key_results", "limitations", "future_work")}}),
    ("research_synthesis", ("Paper A", "Paper B"), {
        aspect: {"synthesis": None, "per_paper_positions": [
            {"paper_id": paper, "position": None, "conditions": [], "limitations": []}
            for paper in ("Paper A", "Paper B")]} for aspect in ASPECT_IDS}),
])
def test_runtime_a_dispatches_analysis_and_synthesis_contracts(tmp_path, kind, scope, response):
    scheduler, store, _, authorization, client = _setup(tmp_path,
        handler=lambda request: __import__("test_typed_research_inference")._ok(
            request, content=json.dumps(response)))
    boundary = ScholarLensRuntimeBoundary(workspace_id="synthetic", experiment_id=f"runtime-a-{kind}",
        repository=scheduler._repository, scheduler=scheduler, evaluation_scheduler=scheduler,
        evaluation_registration_identity=authorization.client_configuration_identity, evaluation_store=store)
    projection = TaskProjection(task_kind=kind, task_text="Use the synthetic task contract.",
        paper_scope=scope, task_scope="synthetic paper scope")
    outcome = asyncio.run(boundary.dispatch(boundary.prepare("A-contract", projection, "A", None), configuration="A"))
    assert outcome.state == "completed"
    assert outcome.response
    assert_response_roundtrip(outcome.response, case_id="ANA-01" if kind == "structured_analysis" else "SYN-01",
        category=kind, configuration="A")
    scheduler.release_executor()
    asyncio.run(client.aclose())


def test_experiment_runner_dispatches_and_reopens_concrete_runtime_a(tmp_path):
    body = {"findings": ["Synthetic result."], "conditions": [], "limitations": [],
        "relationship_propositions": [], "abstain": False, "abstention_reason": None}
    calls = []
    scheduler, store, _, authorization, client = _setup(tmp_path,
        handler=lambda request: calls.append(request) or __import__("test_typed_research_inference")._ok(
            request, content=json.dumps(body)))
    benchmark = synthetic_benchmark(tmp_path)
    run_store = ExperimentStore(tmp_path / "experiment", benchmark=benchmark,
        configuration=ExperimentConfiguration(benchmark_version=benchmark.version,
            artifact_fingerprints=tuple(sorted(benchmark.fingerprints.items()))), experiment_id="runtime-e2e")
    boundary = ScholarLensRuntimeBoundary(workspace_id="synthetic", experiment_id="runtime-e2e",
        repository=scheduler._repository, scheduler=scheduler, evaluation_scheduler=scheduler,
        evaluation_registration_identity=authorization.client_configuration_identity, evaluation_store=store)
    runner = ExperimentRunner(benchmark, run_store, boundary)
    first = asyncio.run(runner.run((benchmark.cases[0],), ("A",)))
    second = asyncio.run(runner.run((benchmark.cases[0],), ("A",)))
    assert first[0]["state"] == second[0]["state"] == "completed"
    assert len(calls) == 1
    scheduler.release_executor()
    asyncio.run(client.aclose())


def test_runtime_c_uses_grounded_qa_workflow_and_persists_parent(tmp_path):
    harness = _harness(tmp_path)
    now = [100.0]
    harness["search"].configuration = replace(_config(), evidence_representation="canonical-multimodal-v1")
    boundary = ScholarLensRuntimeBoundary(workspace_id="w", experiment_id="runtime-c",
        repository=harness["repo"], scheduler=harness["scheduler"],
        generation_configuration_identity=harness["cfg_id"], searches={"C/D": harness["search"]},
        bindings=lambda papers, _configuration: tuple(b for b in harness["bindings"] if b.paper_id in papers),
        expected_source_fingerprints={b.paper_id: b.pdf_sha256 for b in harness["bindings"]},
        qa_workflow=harness["qa"], verified_qa=harness["coordinator"], limits=harness["limits"],
        runtime_limits=RuntimeLimits(authorization_seconds=5), clock=lambda: now[0])
    projection = TaskProjection(task_kind="qa", task_text="Compare the paper results.",
        paper_scope=("p1", "p2"), task_scope="synthetic scope")
    prereqs = boundary.preflight("XQA-test", projection, "C")
    assert all(item.state == "ready" for item in prereqs), prereqs
    harness["search"].configuration = replace(_config(), evidence_representation="canonical-text-only-v1")
    assert any(item.state == "incompatible" for item in boundary.preflight("XQA-test", projection, "C"))
    harness["search"].configuration = replace(_config(), evidence_representation="canonical-multimodal-v1")
    handle = boundary.prepare("XQA-test", projection, "C", None)
    outcome = asyncio.run(boundary.dispatch(handle, configuration="C"))
    assert outcome.state == "completed"
    assert_response_roundtrip(outcome.response, case_id="XQA-01", category="cross_paper_qa", configuration="C")
    assert outcome.handle.result_identity
    assert outcome.handle.operation_identities
    assert len(harness["calls"]) == 1
    saved = harness["qa"].open_saved_answer("w", outcome.handle.result_identity)
    assert saved.result_id == outcome.handle.result_identity
    harness["scheduler"].release_executor()


def test_concrete_runner_checkpoint_failure_recovers_expired_c_result_after_scheduler_restart(tmp_path):
    from scholarlens.core.grounded_qa import GroundedQAWorkflow
    from scholarlens.core.research_scheduler import ProviderRateLimit, ResearchInferenceScheduler
    benchmark = synthetic_benchmark(tmp_path)
    case = {**benchmark.cases[0], "paper_scope": ["p1"], "model_facing_input": {
        **benchmark.cases[0]["model_facing_input"], "paper_scope": ["p1"]}}
    harness = _harness(tmp_path / "runtime")
    search_config = replace(_config(), evidence_representation="canonical-multimodal-v1")
    search = LocalEmbeddingService(harness["repo"], SQLiteEvidenceRetriever(harness["repo"]),
        FakeEmbedder(search_config))
    bindings = []
    for old in harness["bindings"]:
        indexed = search.index_document("w", old.document_id, index_id=f"runner-multi-{old.paper_id}")
        snapshot = harness["repo"].latest_completed("w", old.document_id).snapshot
        bindings.append(ResearchIndexBinding.model_validate({**old.model_dump(mode="python"),
            "index_id": indexed.index_id, "config_id": search.configuration_identity,
            "snapshot_id": snapshot.snapshot_id, "pdf_sha256": snapshot.pdf_sha256,
            "extraction_revision": snapshot.extraction_revision, "pipeline_version": snapshot.pipeline_version,
            "schema_version": snapshot.schema_version}))
    bindings = tuple(bindings)
    for binding in bindings:
        search.validate_index_binding(binding)
    now = [100.0]
    store = ExperimentStore(tmp_path / "run", benchmark=benchmark,
        configuration=ExperimentConfiguration(benchmark_version=benchmark.version,
            artifact_fingerprints=tuple(sorted(benchmark.fingerprints.items()))), experiment_id="runner-runtime-recovery")

    def make_boundary(scheduler, qa):
        return ScholarLensRuntimeBoundary(workspace_id="w", experiment_id="runner-runtime-recovery",
            repository=harness["repo"], scheduler=scheduler, generation_configuration_identity=harness["cfg_id"],
            searches={"C/D": search},
            bindings=lambda papers, _configuration: tuple(binding for binding in bindings
                if binding.paper_id in papers),
            expected_source_fingerprints={binding.paper_id: binding.pdf_sha256 for binding in bindings},
            qa_workflow=qa, limits=harness["limits"], runtime_limits=RuntimeLimits(authorization_seconds=5),
            clock=lambda: now[0])

    boundary = make_boundary(harness["scheduler"], harness["qa"])
    assert all(item.state == "ready" for item in boundary.preflight(case["case_id"],
        __import__("scholarlens.phase6c5_runner", fromlist=["project_task"]).project_task(case), "C")), \
        boundary.preflight(case["case_id"], __import__("scholarlens.phase6c5_runner", fromlist=["project_task"]).project_task(case), "C")
    original_save = store.save_checkpoint
    fail_once = {"value": True}

    def fail_completed_checkpoint(payload):
        if payload.get("state") == "completed" and fail_once["value"]:
            fail_once["value"] = False
            raise OSError("runtime checkpoint write failed")
        return original_save(payload)

    store.save_checkpoint = fail_completed_checkpoint
    runner = ExperimentRunner(benchmark, store, boundary)
    try:
        asyncio.run(runner.run((case,), ("C",)))
    except OSError as exc:
        assert "checkpoint write failed" in str(exc)
    else:
        pytest.fail(f"concrete runtime did not complete dispatch: {store.list_checkpoints()}")
    assert len([call for call in harness["calls"] if call["kind"] == "qa"]) == 1
    durable_id = harness["qa"].persistence.result_ids_for_stage("w",
        harness["scheduler"]._persistence.list_operation_ids("w")[0], "grounded_qa")[0]

    now[0] = 1000.0
    harness["scheduler"].release_executor()
    prior_registration = harness["scheduler"].registered_client(harness["cfg_id"])
    from test_typed_research_inference import _client
    from scholarlens.adapters.groq import groq_research_registration
    restarted_client = _client(lambda _request: __import__("httpx").Response(500, json={"error": "must not dispatch"}),
        max_retries=0)
    registration = groq_research_registration(restarted_client, profile=prior_registration.capability_profile,
        policy=prior_registration.accounting_policy)
    assert registration.configuration_identity == harness["cfg_id"]
    restarted_scheduler = ResearchInferenceScheduler(repository=harness["repo"],
        consent_provider=harness["consent"], registrations=(registration,),
        rate_limits={"groq": ProviderRateLimit(max_requests=50, window_seconds=60, max_reserved_tokens=500_000)},
        dispatch_enabled=True, clock=lambda: now[0], sleep=lambda _s: asyncio.sleep(0))
    restarted_qa = GroundedQAWorkflow(repository=harness["repo"], scheduler=restarted_scheduler,
        consent=harness["consent"], monotonic=lambda: now[0])
    restarted_boundary = make_boundary(restarted_scheduler, restarted_qa)
    store.save_checkpoint = original_save
    recovered = asyncio.run(ExperimentRunner(benchmark, store, restarted_boundary).run((case,), ("C",)))
    assert recovered[0]["state"] == "completed"
    assert recovered[0]["result_identity"] == durable_id
    assert len([call for call in harness["calls"] if call["kind"] == "qa"]) == 1
    reopened = restarted_qa.open_saved_answer("w", durable_id)
    assert reopened.result_id == durable_id
    restarted_scheduler.release_executor()
    asyncio.run(restarted_client.aclose())


def test_unknown_grounded_generation_after_expiry_remains_non_dispatching(tmp_path):
    harness = _harness(tmp_path, fail_stage="qa", fail_status=0)
    now = [100.0]
    boundary = ScholarLensRuntimeBoundary(workspace_id="w", experiment_id="expired-unknown",
        repository=harness["repo"], scheduler=harness["scheduler"], generation_configuration_identity=harness["cfg_id"],
        searches={"C/D": harness["search"]},
        bindings=lambda papers, _configuration: tuple(binding for binding in harness["bindings"]
            if binding.paper_id in papers),
        expected_source_fingerprints={binding.paper_id: binding.pdf_sha256 for binding in harness["bindings"]},
        qa_workflow=harness["qa"], limits=harness["limits"],
        runtime_limits=RuntimeLimits(authorization_seconds=5), clock=lambda: now[0])
    projection = TaskProjection(task_kind="qa", task_text="Compare the synthetic results.",
        paper_scope=("p1", "p2"), task_scope="synthetic scope")
    handle = boundary.prepare("UNKNOWN-01", projection, "C", None)
    first = asyncio.run(boundary.dispatch(handle, configuration="C"))
    assert first.state == "unknown"
    request_count = len(harness["calls"])
    assert request_count == 1
    now[0] = 1000.0
    harness["scheduler"]._clock = lambda: now[0]
    harness["qa"].monotonic = lambda: now[0]
    reopened = asyncio.run(boundary.reconcile(handle, configuration="C"))
    assert reopened.state == "unknown"
    assert len(harness["calls"]) == request_count
    harness["scheduler"].release_executor()


def test_runtime_c_reconciliation_without_any_operation_binding_blocks_dispatch(tmp_path):
    harness = _harness(tmp_path)
    harness["search"].configuration = replace(_config(), evidence_representation="canonical-multimodal-v1")
    boundary = ScholarLensRuntimeBoundary(workspace_id="w", experiment_id="runtime-c-missing-bind",
        repository=harness["repo"], scheduler=harness["scheduler"],
        generation_configuration_identity=harness["cfg_id"], searches={"C/D": harness["search"]},
        bindings=lambda papers, _configuration: tuple(b for b in harness["bindings"] if b.paper_id in papers),
        expected_source_fingerprints={b.paper_id: b.pdf_sha256 for b in harness["bindings"]},
        qa_workflow=harness["qa"], limits=harness["limits"])
    projection = TaskProjection(task_kind="qa", task_text="Compare the paper results.",
        paper_scope=("p1", "p2"), task_scope="synthetic scope")
    before = len(harness["calls"])
    result = asyncio.run(boundary.reconcile(boundary.prepare("XQA-missing", projection, "C", None), configuration="C"))
    assert result.state == "unknown"
    assert "no unique durable operation binding" in result.limitations[0]
    assert len(harness["calls"]) == before
    harness["scheduler"].release_executor()


def test_runtime_d_continues_from_exact_saved_c_qa_parent(tmp_path):
    harness = _harness(tmp_path)
    now = [100.0]
    harness["search"].configuration = replace(_config(), evidence_representation="canonical-multimodal-v1")
    boundary = ScholarLensRuntimeBoundary(workspace_id="w", experiment_id="runtime-d",
        repository=harness["repo"], scheduler=harness["scheduler"],
        generation_configuration_identity=harness["cfg_id"], searches={"C/D": harness["search"]},
        bindings=lambda papers, _configuration: tuple(b for b in harness["bindings"] if b.paper_id in papers),
        expected_source_fingerprints={b.paper_id: b.pdf_sha256 for b in harness["bindings"]},
        qa_workflow=harness["qa"], verified_qa=harness["coordinator"], limits=harness["limits"],
        runtime_limits=RuntimeLimits(authorization_seconds=5), clock=lambda: now[0])
    projection = TaskProjection(task_kind="qa", task_text="Compare the paper results.",
        paper_scope=("p1", "p2"), task_scope="synthetic scope")
    c_handle = boundary.prepare("XQA-test", projection, "C", None)
    c = asyncio.run(boundary.dispatch(c_handle, configuration="C"))
    assert c.state == "completed" and c.handle.result_identity
    generation_calls = len(harness["calls"])
    now[0] = 1000.0
    harness["scheduler"]._clock = lambda: now[0]
    harness["qa"].monotonic = lambda: now[0]
    recovered_c = asyncio.run(boundary.reconcile(c_handle, configuration="C"))
    assert recovered_c.state == "completed" and recovered_c.handle.result_identity == c.handle.result_identity
    assert len(harness["calls"]) == generation_calls
    original = harness["qa"].open_saved_answer("w", c.handle.result_identity)
    d_handle = boundary.prepare("XQA-test", projection, "D", c.handle.result_identity)
    assert all(item.state == "ready" for item in boundary.preflight("XQA-test", projection, "D", c.handle.result_identity))
    d = asyncio.run(boundary.dispatch(d_handle, configuration="D"))
    assert_response_roundtrip(d.response, case_id="XQA-01", category="cross_paper_qa", configuration="D")
    reopened = harness["qa"].open_saved_answer("w", c.handle.result_identity)
    assert d.handle.parent_result_identity == c.handle.result_identity
    assert d.state in {"completed", "partial"}
    assert d.handle.operation_identities
    assert reopened == original
    assert len([call for call in harness["calls"] if call["kind"] == "qa"]) == 1
    summary = summarize_accounting((
        {"case_id": "XQA-test", "configuration": "C", "result_identity": c.handle.result_identity,
            "accounting": c.accounting},
        {"case_id": "XQA-test", "configuration": "D", "parent_result_identity": c.handle.result_identity,
            "result_identity": d.handle.result_identity, "accounting": d.accounting}))
    assert summary["unique_actual_events"] == len({item["event_identity"] for item in c.accounting["events"] + d.accounting["events"]})
    assert summary["configuration_attribution"]["D"]["request_count"] >= summary["configuration_attribution"]["C"]["request_count"]
    harness["scheduler"].release_executor()


def test_runtime_b_executes_with_text_only_index_and_image_free_payload(tmp_path):
    harness = _harness(tmp_path)
    now = [100.0]
    config = _config()
    config = replace(config, evidence_representation=TEXT_ONLY_POLICY_VERSION)
    embedder = FakeEmbedder(config)
    search = LocalEmbeddingService(harness["repo"], SQLiteEvidenceRetriever(harness["repo"]), embedder)
    bindings = []
    for old in harness["bindings"]:
        outcome = search.index_document("w", old.document_id, index_id=f"text-only-{old.paper_id}")
        bindings.append(ResearchIndexBinding.model_validate({**old.model_dump(mode="python"),
            "index_id": outcome.index_id, "config_id": config.identity}))
    boundary = ScholarLensRuntimeBoundary(workspace_id="w", experiment_id="runtime-b",
        repository=harness["repo"], scheduler=harness["scheduler"],
        generation_configuration_identity=harness["cfg_id"], searches={"B": search},
        bindings=lambda papers, _configuration: tuple(b for b in bindings if b.paper_id in papers),
        expected_source_fingerprints={b.paper_id: b.pdf_sha256 for b in bindings},
        qa_workflow=harness["qa"], limits=harness["limits"],
        requirements=TEXT_ONLY_ASSEMBLY_REQUIREMENTS,
        runtime_limits=RuntimeLimits(authorization_seconds=5), clock=lambda: now[0])
    projection = TaskProjection(task_kind="qa", task_text="Compare the paper results.",
        paper_scope=("p1", "p2"), task_scope="synthetic scope")
    prereqs = boundary.preflight("XQA-text", projection, "B")
    assert all(item.state == "ready" for item in prereqs), prereqs
    handle = boundary.prepare("XQA-text", projection, "B", None)
    outcome = asyncio.run(boundary.dispatch(handle, configuration="B"))
    assert outcome.state == "completed"
    assert_response_roundtrip(outcome.response, case_id="XQA-01", category="cross_paper_qa", configuration="B")
    payload = harness["calls"][0]["payload"]["messages"][0]["content"]
    assert all(item.get("type") != "image_url" for item in payload if isinstance(item, dict))
    assert all(binding.config_id == config.identity for binding in bindings)
    now[0] = 1000.0
    harness["scheduler"]._clock = lambda: now[0]
    harness["qa"].monotonic = lambda: now[0]
    before = len(harness["calls"])
    reopened = asyncio.run(boundary.reconcile(handle, configuration="B"))
    assert reopened.state == "completed" and reopened.handle.result_identity == outcome.handle.result_identity
    assert len(harness["calls"]) == before
    harness["scheduler"].release_executor()


def test_runtime_c_and_d_reuse_structured_analysis_group_parents(tmp_path):
    system = _analysis_system(tmp_path, analysis_findings_by_field={
        "research_problem": [{"value": "Synthetic research problem."}]})
    old_bindings = system["retrieval"].query_results[0].result.index_bindings
    config = replace(_config(), evidence_representation="canonical-multimodal-v1")
    search = LocalEmbeddingService(system["repo"], SQLiteEvidenceRetriever(system["repo"]), FakeEmbedder(config))
    bindings = []
    for old in old_bindings:
        outcome = search.index_document("w", old.document_id, index_id=f"multi-{old.paper_id}")
        snapshot = system["repo"].latest_completed("w", old.document_id).snapshot
        bindings.append(ResearchIndexBinding.model_validate({**old.model_dump(mode="python"),
            "index_id": outcome.index_id, "config_id": search.configuration_identity,
            "snapshot_id": snapshot.snapshot_id, "pdf_sha256": snapshot.pdf_sha256,
            "extraction_revision": snapshot.extraction_revision,
            "pipeline_version": snapshot.pipeline_version, "schema_version": snapshot.schema_version}))
    boundary = ScholarLensRuntimeBoundary(workspace_id="w", experiment_id="runtime-analysis",
        repository=system["repo"], scheduler=system["scheduler"],
        generation_configuration_identity=system["config_id"], searches={"C/D": search},
        bindings=lambda papers, _configuration: tuple(b for b in bindings if b.paper_id in papers),
        expected_source_fingerprints={b.paper_id: b.pdf_sha256 for b in bindings},
        analysis_workflow=system["analysis"], verified_analysis=system["verified"], limits=system["limits"],
        runtime_limits=RuntimeLimits(authorization_seconds=5), clock=lambda: system["clock"][0])
    projection = TaskProjection(task_kind="structured_analysis", task_text="Extract the paper profile.",
        paper_scope=("p1",), task_scope="synthetic scope")
    c = asyncio.run(boundary.dispatch(boundary.prepare("ANA-test", projection, "C", None), configuration="C"))
    assert c.state in {"completed", "partial"} and c.handle.result_identity
    parent_ids = tuple(json.loads(c.handle.result_identity))
    assert len(parent_ids) == 3
    saved = tuple(system["analysis"].open_saved_group("w", result_id) for result_id in parent_ids)
    calls_before_recovery = len(system["calls"])
    system["clock"][0] = 1000.0
    recovered = asyncio.run(boundary.reconcile(c.handle, configuration="C"))
    assert recovered.state in {"completed", "partial"}
    assert recovered.handle.result_identity == c.handle.result_identity
    assert len(system["calls"]) == calls_before_recovery
    d = asyncio.run(boundary.dispatch(boundary.prepare("ANA-test", projection, "D", c.handle.result_identity), configuration="D"))
    assert_response_roundtrip(c.response, case_id="ANA-01", category="structured_analysis", configuration="C")
    assert_response_roundtrip(d.response, case_id="ANA-01", category="structured_analysis", configuration="D")
    assert d.handle.parent_result_identity == c.handle.result_identity
    assert d.handle.operation_identities
    assert len([call for call in system["calls"] if call["kind"] == "structured_analysis"]) == 3
    assert tuple(system["analysis"].open_saved_group("w", result_id) for result_id in parent_ids) == saved
    assert d.state in {"completed", "partial"}
    system["scheduler"].release_executor()


def test_runtime_b_executes_structured_analysis_with_text_only_requests(tmp_path):
    system = _analysis_system(tmp_path, analysis_findings_by_field={
        "research_problem": [{"value": "Synthetic research problem."}]})
    old = system["retrieval"].query_results[0].result.index_bindings[0]
    config = replace(_config(), evidence_representation=TEXT_ONLY_POLICY_VERSION)
    search = LocalEmbeddingService(system["repo"], SQLiteEvidenceRetriever(system["repo"]), FakeEmbedder(config),
        evidence_representation=TEXT_ONLY_POLICY_VERSION)
    outcome = search.index_document("w", old.document_id, index_id="text-analysis-p1")
    snapshot = system["repo"].latest_completed("w", old.document_id).snapshot
    binding = ResearchIndexBinding.model_validate({**old.model_dump(mode="python"),
        "index_id": outcome.index_id, "config_id": search.configuration_identity,
        "snapshot_id": snapshot.snapshot_id, "pdf_sha256": snapshot.pdf_sha256,
        "extraction_revision": snapshot.extraction_revision, "pipeline_version": snapshot.pipeline_version,
        "schema_version": snapshot.schema_version})
    boundary = ScholarLensRuntimeBoundary(workspace_id="w", experiment_id="runtime-text-analysis",
        repository=system["repo"], scheduler=system["scheduler"],
        generation_configuration_identity=system["config_id"], searches={"B": search},
        bindings=lambda papers, _configuration: (binding,) if "p1" in papers else (),
        expected_source_fingerprints={"p1": binding.pdf_sha256},
        analysis_workflow=system["analysis"], limits=system["limits"],
        requirements=TEXT_ONLY_ASSEMBLY_REQUIREMENTS,
        runtime_limits=RuntimeLimits(authorization_seconds=5), clock=lambda: system["clock"][0])
    projection = TaskProjection(task_kind="structured_analysis", task_text="Extract the paper profile.",
        paper_scope=("p1",), task_scope="synthetic scope")
    assert all(item.state == "ready" for item in boundary.preflight("ANA-text", projection, "B"))
    handle = boundary.prepare("ANA-text", projection, "B", None)
    result = asyncio.run(boundary.dispatch(handle, configuration="B"))
    assert result.state in {"completed", "partial"}
    assert_response_roundtrip(result.response, case_id="ANA-01", category="structured_analysis", configuration="B")
    assert len(result.handle.result_identity)
    for call in system["calls"]:
        content = call["payload"]["messages"][0]["content"]
        assert all(item.get("type") != "image_url" for item in content if isinstance(item, dict))
    calls_before_recovery = len(system["calls"])
    system["clock"][0] = 1000.0
    reopened = asyncio.run(boundary.reconcile(handle, configuration="B"))
    assert reopened.state in {"completed", "partial"}
    assert reopened.handle.result_identity == result.handle.result_identity
    assert len(system["calls"]) == calls_before_recovery
    system["scheduler"].release_executor()


def test_runtime_c_executes_persisted_research_synthesis_candidate(tmp_path):
    env = _synthesis_harness(tmp_path)
    registration = env["registration"]
    prep = prepare_grounded_synthesis(env["repo"], env["search"],
        env["request"].model_copy(update={"aspect_ids": ASPECT_IDS}), index_bindings=env["bindings"],
        registration=registration, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=30, max_representations=60, max_content_bytes=2_000_000),
        reservation_limit=100_000)
    env["state"]["preparation"] = prep
    boundary = ScholarLensRuntimeBoundary(workspace_id="w", experiment_id="runtime-synthesis",
        repository=env["repo"], scheduler=env["scheduler"],
        generation_configuration_identity=registration.configuration_identity,
        searches={"C/D": env["search"]},
        bindings=lambda papers, _configuration: tuple(b for b in env["bindings"] if b.paper_id in papers),
        expected_source_fingerprints={b.paper_id: b.pdf_sha256 for b in env["bindings"]},
        synthesis_workflow=env["workflow"], limits=CapacityLimits(max_evidence_objects=30,
            max_representations=60, max_content_bytes=2_000_000))
    projection = TaskProjection(task_kind="research_synthesis", task_text="Synthetic topic.",
        paper_scope=("p1", "p2"), task_scope="synthetic scope")
    c_handle = boundary.prepare("SYN-test", projection, "C", None)
    result = asyncio.run(boundary.dispatch(c_handle, configuration="C"))
    assert result.state == "completed" and result.handle.result_identity
    assert_response_roundtrip(result.response, case_id="SYN-01", category="research_synthesis", configuration="C")
    from scholarlens.core.grounded_synthesis import open_saved_synthesis
    saved = open_saved_synthesis(env["workflow"].persistence, "w", result.handle.result_identity)
    assert saved.result_id == result.handle.result_identity
    before = len(env["calls"])
    recovered = asyncio.run(boundary.reconcile(c_handle, configuration="C"))
    assert recovered.state == "completed" and recovered.handle.result_identity == result.handle.result_identity
    assert len(env["calls"]) == before
    env["scheduler"].release_executor()


def test_runtime_d_continues_synthesis_parent_without_regeneration(tmp_path):
    env = _build_synthesis_env(tmp_path, aspect_ids=("evaluation_results",), with_relationships=True)
    from scholarlens.core.verified_synthesis import VerifiedSynthesisWorkflow
    verified = VerifiedSynthesisWorkflow(synthesis=env["syn_workflow"], claims=env["claim_workflow"],
        persistence=env["persistence"])
    from test_verified_synthesis import _enable_relationships, _track_claim_plan
    _track_claim_plan(env, verified)
    _enable_relationships(env, verified)
    parent = env["executed"]
    assert parent.status == "synthesized" and parent.result_id
    def generation_call_count():
        return sum("positions" in json.loads(call.content)["response_format"]["json_schema"]["schema"]["properties"]
            for call in env["calls"])
    generation_calls = generation_call_count()
    boundary = ScholarLensRuntimeBoundary(workspace_id="w", experiment_id="runtime-synthesis-d",
        repository=env["repo"], scheduler=env["scheduler"],
        generation_configuration_identity=env["registration"].configuration_identity,
        searches={"C/D": env["search"]},
        bindings=lambda papers, _configuration: tuple(b for b in env["bindings"] if b.paper_id in papers),
        expected_source_fingerprints={b.paper_id: b.pdf_sha256 for b in env["bindings"]},
        synthesis_workflow=env["syn_workflow"], verified_synthesis=verified,
        limits=_synthesis_limits())
    projection = TaskProjection(task_kind="research_synthesis", task_text="Existing topic.",
        paper_scope=parent.candidate.paper_ids, task_scope="synthetic scope")
    handle = boundary.prepare("SYN-test", projection, "D", parent.result_id)
    result = asyncio.run(boundary.dispatch(handle, configuration="D"))
    projected, metrics = assert_response_roundtrip(result.response, case_id="SYN-01",
        category="research_synthesis", configuration="D")
    finalized = result.response["finalized"]
    assert len(finalized["relationships"]) == 1
    proposition_ids = finalized["relationships"][0]["proposition_ids"]
    assert proposition_ids
    assert any(item["source_id"] in proposition_ids for item in finalized["synthesis"]["conclusions"])
    assert any("text" in claim and claim["text"] == finalized["relationships"][0]["candidate"]["proposition"]["text"]
        for claim in projected["assessment_claims"])
    assert len(projected["assessment_claims"]) == 3
    unsupported_metric = next(item for item in metrics["metrics"]
        if item["aggregation"] == "experiment" and item["dimension"] == "unsupported_claim")
    assert unsupported_metric["denominator"] == 3
    assert all("cited_evidence" in finding for finding in projected["answer"]["findings"])
    proposition = finalized["relationships"][0]["candidate"]["proposition"]
    assert proposition["scientific_scope"] in next(claim["context"] for claim in projected["assessment_claims"]
        if claim["text"] == proposition["text"])
    distinct_response = json.loads(json.dumps(result.response))
    distinct_response["finalized"]["synthesis"]["conclusions"].append({
        "source_id": "synthetic-distinct-conclusion", "aspect_id": "evaluation_results",
        "finding_ids": [], "paper_ids": list(parent.candidate.paper_ids),
        "classification": "potential_disagreement", "scientific_scope": "Independent synthetic conclusion.",
        "verification_result_id": "synthetic-verification", "relationship_kind": "contextual_difference"})
    distinct_projection = _assessment_projection(distinct_response)
    assert len(distinct_projection["assessment_claims"]) == 4
    assert any(claim["text"] == "Independent synthetic conclusion."
        for claim in distinct_projection["assessment_claims"])
    assert result.handle.parent_result_identity == parent.result_id
    assert result.state in {"completed", "partial"}
    assert result.handle.operation_identities
    assert result.response["finalized"] is not None
    assert result.response["finalized_result_identity"] == result.handle.result_identity
    ledger = env["persistence"].workflow_record("w", result.stage_outcomes["workflow_identity"])
    assert env["state"]["relationship_plan_history"], (parent.candidate.relationships,
        result.response["execution"].get("relationship_coverage"),
        [(row["role"], row["state"], row["operation_id"]) for row in ledger["reservations"]])
    assert any(row["role"] == "relationship_verification" and row["operation_id"]
               for row in ledger["reservations"])
    d_calls = len(env["calls"])
    recovered = asyncio.run(boundary.reconcile(handle, configuration="D"))
    assert recovered.handle.workflow_identity == result.handle.workflow_identity
    assert recovered.handle.result_identity == result.handle.result_identity
    assert len(env["calls"]) == d_calls
    assert generation_call_count() == generation_calls
    reopened = __import__("scholarlens.core.grounded_synthesis", fromlist=["open_saved_synthesis"]).open_saved_synthesis(
        env["persistence"], "w", parent.result_id)
    assert reopened == parent
    env["scheduler"].release_executor()


@pytest.mark.parametrize("scenario, expected_applied", [("novel_bounded", True), ("duplicate_only", False),
    ("no_evidence", False), ("adapter_overflow", True)])
def test_runtime_d_executes_bounded_supplementary_retrieval_and_preserves_c_parent(
        tmp_path, scenario, expected_applied):
    from scholarlens.core.claim_verification import VerificationSupplementaryPlan, candidates_from_persisted_result
    from scholarlens.core.models import EvidenceRetrievalHit, ResolvedEvidenceHit
    from test_claim_verification import _VerificationSearchDouble
    from scholarlens.core.grounded_synthesis import open_saved_synthesis
    from test_verified_synthesis import _prepare_coordinator

    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path, supplementary_evidence=True,
        aspect_ids=("evaluation_results",))
    c = asyncio.run(coordinator.execute_new(prepared))
    assert c.parent_result_id
    original = open_saved_synthesis(env["persistence"], "w", c.parent_result_id)
    candidates = candidates_from_persisted_result(env["persistence"], "w", c.parent_result_id,
        "grounded_synthesis", synthesis_workflow=coordinator.synthesis)
    candidate = candidates[0]
    binding = next(item for item in env["bindings"] if item.paper_id == candidate.paper_id)
    source_by_id = {source.evidence.evidence_id: source.evidence for source in env["prep"].manifest.sources}
    if scenario == "no_evidence":
        env["search"].empty = True
    elif scenario == "duplicate_only":
        cited_id = candidate.cited_evidence[0].evidence_id
        env["search"] = _VerificationSearchDouble({binding.index_id: (ResolvedEvidenceHit(
            EvidenceRetrievalHit(cited_id, 1, 0.99), source_by_id[cited_id]),)}, repository=env["repo"])
    else:
        extra = next(source_by_id[eid] for eid in source_by_id if source_by_id[eid].ownership.paper_id == candidate.paper_id
                     and eid not in {item.evidence_id for item in candidate.cited_evidence})
        overflow = next(source_by_id[eid] for eid in source_by_id if source_by_id[eid].ownership.paper_id == candidate.paper_id
                        and eid not in {extra.evidence_id, *(item.evidence_id for item in candidate.cited_evidence)})
        hits = (ResolvedEvidenceHit(EvidenceRetrievalHit(extra.evidence_id, 1, 0.99), extra),
                ResolvedEvidenceHit(EvidenceRetrievalHit(overflow.evidence_id, 2, 0.98), overflow))
        env["search"] = _VerificationSearchDouble({binding.index_id: hits}, repository=env["repo"])
    supplementary = VerificationSupplementaryPlan(workspace_id="w", paper_id=candidate.paper_id,
        target_candidate_id=candidate.candidate_id, parent_result_id=c.parent_result_id,
        workflow="grounded_synthesis", finding_location=candidate.finding_location,
        justification="The persisted finding requires a second same-paper evidence source.",
        index_binding=binding, max_candidates=1)
    runtime = ScholarLensRuntimeBoundary(workspace_id="w", experiment_id="runtime-supplementary",
        repository=env["repo"], scheduler=env["scheduler"],
        generation_configuration_identity=env["registration"].configuration_identity,
        verification_configuration_identity=env["registration"].configuration_identity,
        searches={"C/D": env["search"]}, bindings=lambda papers, _config:
            tuple(item for item in env["bindings"] if item.paper_id in papers),
        expected_source_fingerprints={item.paper_id: item.pdf_sha256 for item in env["bindings"]},
        synthesis_workflow=env["syn_workflow"], verified_synthesis=coordinator,
        limits=_synthesis_limits(), supplementary_plan_factory=lambda _case, _projection: supplementary)
    projection = TaskProjection(task_kind="research_synthesis", task_text="Synthetic synthesis task.",
        paper_scope=tuple(item.paper_id for item in env["bindings"]), task_scope="synthetic scope")
    before_generation = sum("positions" in json.loads(call.content)["response_format"]["json_schema"]["schema"]["properties"]
        for call in env["calls"])
    outcome = asyncio.run(runtime.dispatch(runtime.prepare("SYN-supplementary", projection, "D", c.parent_result_id),
        configuration="D"))
    assert outcome.handle.parent_result_identity == c.parent_result_id
    assert outcome.state in {"completed", "partial"}
    assert env["state"]["claim_plan"].supplementary_outcome.target_candidate_id == candidate.candidate_id
    assert env["state"]["claim_plan"].supplementary_outcome.applied is expected_applied
    supp_outcome = env["state"]["claim_plan"].supplementary_outcome
    assert len(supp_outcome.retrieved_evidence_ids) <= supplementary.max_candidates
    assert all(item.evidence_id in supp_outcome.retrieved_evidence_ids
        for item in supp_outcome.supplementary_bindings)
    workflow_id = outcome.stage_outcomes["workflow_identity"]
    ledger = env["persistence"].workflow_record("w", workflow_id)
    assert ledger["request_attempts"] <= ledger["request_ceiling"]
    assert ledger["tokens_consumed"] <= ledger["token_ceiling"]
    if scenario == "no_evidence":
        assert supp_outcome.status == "no_additional_evidence"
    assert sum("positions" in json.loads(call.content)["response_format"]["json_schema"]["schema"]["properties"]
        for call in env["calls"]) == before_generation
    assert open_saved_synthesis(env["persistence"], "w", c.parent_result_id) == original
    env["scheduler"].release_executor()


def test_runtime_b_executes_synthesis_with_text_only_payload(tmp_path):
    env = _synthesis_harness(tmp_path)
    config = replace(_config(), evidence_representation=TEXT_ONLY_POLICY_VERSION)
    search = LocalEmbeddingService(env["repo"], SQLiteEvidenceRetriever(env["repo"]), FakeEmbedder(config),
        evidence_representation=TEXT_ONLY_POLICY_VERSION)
    bindings = []
    for old in env["bindings"]:
        outcome = search.index_document("w", old.document_id, index_id=f"text-syn-{old.paper_id}")
        snapshot = env["repo"].latest_completed("w", old.document_id).snapshot
        bindings.append(ResearchIndexBinding.model_validate({**old.model_dump(mode="python"),
            "index_id": outcome.index_id, "config_id": search.configuration_identity,
            "snapshot_id": snapshot.snapshot_id, "pdf_sha256": snapshot.pdf_sha256,
            "extraction_revision": snapshot.extraction_revision,
            "pipeline_version": snapshot.pipeline_version, "schema_version": snapshot.schema_version}))
    request = env["request"].model_copy(update={"aspect_ids": ASPECT_IDS, "topic": "Synthetic topic."})
    limits = CapacityLimits(max_evidence_objects=30, max_representations=60, max_content_bytes=2_000_000)
    env["state"]["preparation"] = prepare_grounded_synthesis(env["repo"], search, request,
        index_bindings=tuple(bindings), registration=env["registration"],
        requirements=TEXT_ONLY_ASSEMBLY_REQUIREMENTS, limits=limits, reservation_limit=100_000,
        text_only=True)
    boundary = ScholarLensRuntimeBoundary(workspace_id="w", experiment_id="runtime-text-synthesis",
        repository=env["repo"], scheduler=env["scheduler"],
        generation_configuration_identity=env["registration"].configuration_identity,
        searches={"B": search}, bindings=lambda papers, _configuration:
            tuple(binding for binding in bindings if binding.paper_id in papers),
        expected_source_fingerprints={binding.paper_id: binding.pdf_sha256 for binding in bindings},
        synthesis_workflow=env["workflow"], limits=limits,
        requirements=TEXT_ONLY_ASSEMBLY_REQUIREMENTS)
    projection = TaskProjection(task_kind="research_synthesis", task_text="Synthetic topic.",
        paper_scope=("p1", "p2"), task_scope="synthetic scope")
    assert all(item.state == "ready" for item in boundary.preflight("SYN-text", projection, "B"))
    result = asyncio.run(boundary.dispatch(boundary.prepare("SYN-text", projection, "B", None), configuration="B"))
    assert result.state == "completed"
    assert_response_roundtrip(result.response, case_id="SYN-01", category="research_synthesis", configuration="B")
    payload = json.loads(env["calls"][-1].content)["messages"][0]["content"]
    assert all(item.get("type") != "image_url" for item in payload if isinstance(item, dict))
    env["scheduler"].release_executor()
