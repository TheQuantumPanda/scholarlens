"""Synthetic offline acceptance for the Phase 6C.5 evaluation runner boundary."""
from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from scholarlens.phase6c5_runner import (
    DurableExecutionHandle,
    ExecutionOutcome,
    ExperimentConfiguration,
    ExperimentIdentityError,
    ExperimentRunner,
    ExperimentStore,
    FrozenBenchmark,
    Prerequisite,
    WorkflowExecutionBoundary,
    initial_generation_paths,
    load_frozen_benchmark,
    plan_outcomes,
    project_task,
    select_cases,
    summarize_accounting,
)


def synthetic_benchmark(tmp_path: Path) -> FrozenBenchmark:
    root = tmp_path / "benchmark"
    root.mkdir()
    papers = [
        {"paper_id": "P01", "physical_pdf_pages": 3, "expected_sha256": "a" * 64,
            "sha256": "a" * 64, "fingerprint_match": True, "expected_pages_match": True},
        {"paper_id": "P02", "physical_pdf_pages": 4, "expected_sha256": "b" * 64,
            "sha256": "b" * 64, "fingerprint_match": True, "expected_pages_match": True},
    ]
    categories = ("text_qa", "table_qa", "figure_qa", "cross_paper_qa", "unanswerable",
                  "structured_analysis", "research_synthesis")
    cases = []
    for index, category in enumerate(categories):
        scope = ["P01", "P02"] if category in {"cross_paper_qa", "research_synthesis"} else ["P01"]
        case = {"case_id": f"CASE-{index:02d}", "category": category, "paper_scope": scope,
            "group_assignment": "G1", "model_facing_input": {"task": f"Synthetic task {index}",
                "paper_scope": scope, "ground_truth_excluded": True},
            "atomic_required_findings": [{"reference_only": "secret"}],
            "supporting_evidence_anchors": [{"reference_only": "secret"}],
            "structured_relationship_annotations": None}
        if category == "structured_analysis":
            case["structured_contract_mapping"] = {"required_fields": ["a", "b"]}
        if category == "cross_paper_qa":
            case["scientific_relationship_annotations"] = {"reference_only": True}
        if category == "unanswerable":
            case["absence_audit"] = {"reference_only": True}
        cases.append(case)
    payloads = {"corpus_manifest.json": {"papers": papers}, "benchmark_cases.json": {"cases": cases},
        "validation_report.md": "synthetic validation"}
    fingerprints = {}
    for name, payload in payloads.items():
        content = payload if isinstance(payload, str) else json.dumps(payload, sort_keys=True)
        (root / name).write_text(content, encoding="utf-8")
        fingerprints[name] = hashlib.sha256(content.encode()).hexdigest()
    metadata = {"benchmark_version": "synthetic-v1", "artifact_sha256": fingerprints}
    (root / "freeze_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    expected = {"corpus_papers": 2, "research_groups": 1, "physical_pdf_pages": 7, "cases": 7,
        "atomic_findings": 7, "evidence_anchors": 7, "structured_analysis_field_annotations": 2,
        "relationship_annotations": 1, "absence_audits": 1}
    allocation = {category: 1 for category in categories}
    return load_frozen_benchmark(root, expected_version="synthetic-v1", expected_artifacts=fingerprints,
        expected_counts=expected, expected_categories=allocation)


class FakeBoundary:
    def __init__(self):
        self.preflights = []
        self.prepared = []
        self.dispatched = []
        self.reconciled = []
        self.durable = {}
        self.network_calls = 0
        self.blocked = ()

    def preflight(self, case_id, projection, configuration, parent_result_identity=None):
        self.preflights.append((case_id, configuration, projection))
        return self.blocked

    def prepare(self, case_id, projection, configuration, parent_result_identity):
        self.prepared.append((case_id, configuration, parent_result_identity, projection))
        handle = DurableExecutionHandle(operation_identities=(f"op-{case_id}-{configuration}",),
            result_identity=f"result-{case_id}-{configuration}" if configuration == "C" else None,
            parent_result_identity=parent_result_identity)
        return handle

    async def dispatch(self, handle, *, configuration):
        self.network_calls += 0
        self.dispatched.append(configuration)
        if handle.result_identity is None:
            handle = DurableExecutionHandle(operation_identities=handle.operation_identities,
                workflow_identity=handle.workflow_identity, result_identity=f"result-{configuration}",
                parent_result_identity=handle.parent_result_identity, metadata=handle.metadata)
        outcome = ExecutionOutcome(state="completed", handle=handle,
            accounting={"request_count": 1, "reserved_tokens": 28, "attempts": [{
                "attempt_identity": f"attempt-{configuration}",
                "state": "completed" if configuration == "A" else "succeeded", "reserved_tokens": 28}]},
            response={"synthetic": True}, stage_outcomes={"generation": "completed"})
        self.durable[handle.operation_identities] = outcome
        return outcome

    async def reconcile(self, handle, *, configuration):
        self.reconciled.append(configuration)
        return self.durable[handle.operation_identities]

    def validate_persisted_smoke_result(self, checkpoint):
        handle = DurableExecutionHandle.from_json(checkpoint["handle"])
        outcome = self.durable.get(handle.operation_identities)
        return outcome is not None and outcome.state == "completed"


def _store(tmp_path, benchmark, config=None, *, gate_open=True):
    store = ExperimentStore(tmp_path / "run", benchmark=benchmark,
        configuration=config or ExperimentConfiguration(), experiment_id="exp-1")
    if gate_open:
        # Legacy runner tests isolate recovery/preflight behavior; gate-specific tests opt out.
        store.has_valid_txt01_smoke_gate = lambda **_kwargs: True
    return store


def test_synthetic_integrity_validation_and_tamper_rejection(tmp_path):
    benchmark = synthetic_benchmark(tmp_path)
    assert benchmark.inventory["cases"] == 7
    target = benchmark.root / "validation_report.md"
    target.write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprints"):
        load_frozen_benchmark(benchmark.root, expected_version="synthetic-v1",
            expected_artifacts=benchmark.fingerprints,
            expected_counts={"corpus_papers": 2, "research_groups": 1, "physical_pdf_pages": 7,
                "cases": 7, "atomic_findings": 7, "evidence_anchors": 7,
                "structured_analysis_field_annotations": 2, "relationship_annotations": 1,
                "absence_audits": 1},
            expected_categories={key: 1 for key in ("text_qa", "table_qa", "figure_qa", "cross_paper_qa",
                "unanswerable", "structured_analysis", "research_synthesis")})


def test_category_task_mapping_and_positive_model_input_allowlist(tmp_path):
    benchmark = synthetic_benchmark(tmp_path)
    assert {project_task(case).task_kind for case in benchmark.cases} == {
        "qa", "structured_analysis", "research_synthesis"}
    for case in benchmark.cases:
        projection = project_task(case)
        contract_json = projection.no_evidence_contract().model_dump_json()
        assert "reference_only" not in contract_json
        assert "secret" not in contract_json
        assert case["model_facing_input"]["task"] in contract_json
        assert case["case_id"] not in contract_json


def test_selection_and_plan_counts_for_all_and_pilot(tmp_path):
    benchmark = synthetic_benchmark(tmp_path)
    all_cases = select_cases(benchmark)
    all_outcomes = plan_outcomes(all_cases, ("A", "B", "C", "D"))
    assert len(all_outcomes) == 28
    assert initial_generation_paths(all_outcomes) == 21
    pilot_fixture = tuple({**case, "case_id": case["case_id"]} for case in benchmark.cases[:1])
    pilot = plan_outcomes(pilot_fixture, ("A", "B", "C", "D"))
    assert len(pilot) == 4
    assert initial_generation_paths(pilot) == 3
    d_only = plan_outcomes((benchmark.cases[0],), ("D",))
    assert d_only[0].dependency == "C initial candidate"


def test_txt01_smoke_runs_in_order_and_persists_gate_for_reopen(tmp_path):
    benchmark = synthetic_benchmark(tmp_path)
    case = {**benchmark.cases[0], "case_id": "TXT-01", "category": "text_qa"}
    benchmark = replace(benchmark, cases=(case,) + benchmark.cases[1:])
    store = _store(tmp_path, benchmark, gate_open=False)
    boundary = FakeBoundary()
    result = asyncio.run(ExperimentRunner(benchmark, store, boundary).run((case,), ("A", "B", "C", "D")))
    assert [item["configuration"] for item in result] == ["A", "B", "C", "D"]
    assert result[3]["parent_result_identity"] == result[2]["result_identity"]
    assert store.has_valid_txt01_smoke_gate(validate_persisted_result=boundary.validate_persisted_smoke_result)
    reopened = ExperimentStore(tmp_path / "run", benchmark=benchmark,
        configuration=ExperimentConfiguration(), experiment_id="exp-1")
    assert reopened.has_valid_txt01_smoke_gate(validate_persisted_result=boundary.validate_persisted_smoke_result)
    broader = asyncio.run(ExperimentRunner(benchmark, reopened, boundary).run((benchmark.cases[1],), ("A",)))
    assert broader[0]["state"] == "completed"
    gate_path = reopened.root / "txt01-smoke-gate.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    gate["configuration_fingerprint"] = "0" * 64
    gate_path.write_text(json.dumps(gate), encoding="utf-8")
    assert not reopened.has_valid_txt01_smoke_gate(validate_persisted_result=boundary.validate_persisted_smoke_result)
    with pytest.raises(PermissionError, match="smoke gate"):
        asyncio.run(ExperimentRunner(benchmark, reopened, boundary).run((benchmark.cases[2],), ("A",)))


def test_broader_execution_and_incomplete_txt01_sequence_are_blocked(tmp_path):
    benchmark = synthetic_benchmark(tmp_path)
    store = _store(tmp_path, benchmark, gate_open=False)
    boundary = FakeBoundary()
    with pytest.raises(PermissionError, match="smoke gate"):
        asyncio.run(ExperimentRunner(benchmark, store, boundary).run((benchmark.cases[1],), ("A",)))
    txt = {**benchmark.cases[0], "case_id": "TXT-01", "category": "text_qa"}
    assert asyncio.run(ExperimentRunner(benchmark, store, boundary).run((txt,), ("A",)))[0]["state"] == "completed"
    with pytest.raises(PermissionError, match="A, B, C, D"):
        asyncio.run(ExperimentRunner(benchmark, store, boundary).run((txt,), ("B",)))


def test_failed_or_unknown_smoke_stops_without_retry_or_gate(tmp_path):
    benchmark = synthetic_benchmark(tmp_path)
    case = {**benchmark.cases[0], "case_id": "TXT-01", "category": "text_qa"}
    benchmark = replace(benchmark, cases=(case,) + benchmark.cases[1:])
    store = _store(tmp_path, benchmark, gate_open=False)
    boundary = FakeBoundary()

    async def unknown_at_b(handle, *, configuration):
        boundary.dispatched.append(configuration)
        if configuration == "B":
            outcome = ExecutionOutcome(state="unknown", handle=handle,
                limitations=("remote outcome unknown",))
        else:
            outcome = ExecutionOutcome(state="completed", handle=handle,
                accounting={"request_count": 1, "reserved_tokens": 28, "attempts": [{
                    "attempt_identity": f"attempt-{configuration}",
                    "state": "completed" if configuration == "A" else "succeeded", "reserved_tokens": 28}]},
                response={"synthetic": True}, stage_outcomes={"generation": "completed"})
        boundary.durable[handle.operation_identities] = outcome
        return outcome

    boundary.dispatch = unknown_at_b
    runner = ExperimentRunner(benchmark, store, boundary)
    first = asyncio.run(runner.run((case,), ("A", "B", "C", "D")))
    assert [item["configuration"] for item in first] == ["A", "B"]
    assert first[-1]["state"] == "unknown"
    resumed = asyncio.run(runner.run((case,), ("A", "B", "C", "D")))
    assert [item["configuration"] for item in resumed] == ["A", "B"]
    assert boundary.dispatched == ["A", "B"]
    assert not (store.root / "txt01-smoke-gate.json").exists()


def test_full_benchmark_and_approved_pilot_counts_against_local_freeze():
    allocations = (("text_qa", "TXT", 8), ("table_qa", "TBL", 6), ("figure_qa", "FIG", 6),
        ("cross_paper_qa", "XQA", 6), ("unanswerable", "UNA", 6),
        ("structured_analysis", "ANA", 4), ("research_synthesis", "SYN", 4))
    synthetic_cases = []
    for category, prefix, count in allocations:
        for index in range(1, count + 1):
            scope = ("P01", "P02") if category in {"cross_paper_qa", "research_synthesis"} else ("P01",)
            synthetic_cases.append({"case_id": f"{prefix}-{index:02d}", "category": category,
                "model_facing_input": {"task": "synthetic task", "paper_scope": scope,
                    "ground_truth_excluded": True}, "paper_scope": scope,
                })
    benchmark = FrozenBenchmark(Path("synthetic"), "synthetic-v1", {}, tuple(synthetic_cases), {}, {})
    all_outcomes = plan_outcomes(benchmark.cases, ("A", "B", "C", "D"))
    assert len(all_outcomes) == 160
    assert initial_generation_paths(all_outcomes) == 120
    pilot = tuple(case for case in benchmark.cases if case["case_id"] in
        {"TXT-01", "TBL-03", "FIG-04", "ANA-01", "XQA-01", "SYN-03", "UNA-03"})
    pilot_outcomes = plan_outcomes(pilot, ("A", "B", "C", "D"))
    assert len(pilot_outcomes) == 28
    assert initial_generation_paths(pilot_outcomes) == 21


def test_resume_configuration_mismatch_and_concurrent_lock_rejection(tmp_path):
    benchmark = synthetic_benchmark(tmp_path)
    store = _store(tmp_path, benchmark)
    store.save_checkpoint({"experiment_id": "exp-1", "case_id": "CASE-00", "configuration": "A",
        "state": "pending", "benchmark_fingerprint": "x", "configuration_fingerprint": "x"})
    with pytest.raises(ExperimentIdentityError, match="fingerprint"):
        store.load_checkpoint("CASE-00", "A")
    store = _store(tmp_path, benchmark)
    with store.locked():
        with pytest.raises(PermissionError, match="locked"):
            with store.locked():
                pass
    with pytest.raises(ExperimentIdentityError, match="configuration"):
        ExperimentStore(tmp_path / "run", benchmark=benchmark,
            configuration=replace(ExperimentConfiguration(), generation_model_identity="changed",
                verification_model_identity="changed"),
            experiment_id="exp-1")


def test_c_d_share_exact_parent_and_resume_reconciles_without_redispatch(tmp_path):
    benchmark = synthetic_benchmark(tmp_path)
    store = _store(tmp_path, benchmark)
    boundary = FakeBoundary()
    runner = ExperimentRunner(benchmark, store, boundary)
    cases = (benchmark.cases[0],)
    result = asyncio.run(runner.run(cases, ("A", "B", "C", "D")))
    assert [item[1] for item in boundary.prepared] == ["A", "B", "C", "D"]
    assert all(item[3] == boundary.prepared[0][3] for item in boundary.prepared)
    assert boundary.prepared[3][2] == result[2]["result_identity"]
    assert result[3]["parent_result_identity"] == result[2]["result_identity"]
    assert all(item["state"] == "completed" for item in result)
    original_c_response = result[2]["response"]
    previous_dispatches = len(boundary.dispatched)
    resumed = asyncio.run(runner.run(cases, ("A", "B", "C", "D")))
    assert len(boundary.dispatched) == previous_dispatches
    assert len(resumed) == 4
    assert resumed[2]["response"] == original_c_response


def test_d_selected_without_c_parent_does_not_dispatch_generation(tmp_path):
    benchmark = synthetic_benchmark(tmp_path)
    store = _store(tmp_path, benchmark)
    boundary = FakeBoundary()
    runner = ExperimentRunner(benchmark, store, boundary)
    result = asyncio.run(runner.run((benchmark.cases[0],), ("D",)))
    assert result[0]["state"] == "authorization_blocked"
    assert "C" in result[0]["limitations"][0]
    assert boundary.prepared == []
    assert boundary.dispatched == []


def test_unknown_outcome_is_not_redispatched_after_resume(tmp_path):
    benchmark = synthetic_benchmark(tmp_path)
    store = _store(tmp_path, benchmark)
    boundary = FakeBoundary()
    original = boundary.dispatch

    async def unknown(handle, *, configuration):
        boundary.dispatched.append(configuration)
        outcome = ExecutionOutcome(state="unknown", handle=handle, limitations=("remote outcome unknown",))
        boundary.durable[handle.operation_identities] = outcome
        return outcome

    boundary.dispatch = unknown
    runner = ExperimentRunner(benchmark, store, boundary)
    case = (benchmark.cases[0],)
    first = asyncio.run(runner.run(case, ("A",)))
    assert first[0]["state"] == "unknown"
    calls = len(boundary.dispatched)
    second = asyncio.run(runner.run(case, ("A",)))
    assert second[0]["state"] == "unknown"
    assert len(boundary.dispatched) == calls
    boundary.dispatch = original


def test_checkpoint_failure_after_durable_completion_reconciles(tmp_path):
    benchmark = synthetic_benchmark(tmp_path)
    store = _store(tmp_path, benchmark)
    boundary = FakeBoundary()
    original_save = store.save_checkpoint
    fail_once = {"value": True}

    def flaky_save(payload):
        if payload["state"] == "completed" and fail_once["value"]:
            fail_once["value"] = False
            raise OSError("synthetic checkpoint failure")
        original_save(payload)

    store.save_checkpoint = flaky_save
    runner = ExperimentRunner(benchmark, store, boundary)
    case = (benchmark.cases[0],)
    with pytest.raises(OSError, match="checkpoint failure"):
        asyncio.run(runner.run(case, ("C",)))
    assert len(boundary.dispatched) == 1
    store.save_checkpoint = original_save
    resumed = asyncio.run(runner.run(case, ("C",)))
    assert resumed[0]["state"] == "completed"
    assert len(boundary.dispatched) == 1
    assert boundary.reconciled == ["C"]


def test_changed_prerequisite_identity_blocks_pending_resume(tmp_path):
    benchmark = synthetic_benchmark(tmp_path)
    store = _store(tmp_path, benchmark)
    boundary = FakeBoundary()

    async def partial(handle, *, configuration):
        boundary.dispatched.append(configuration)
        outcome = ExecutionOutcome(state="partial", handle=handle, limitations=("verification incomplete",))
        boundary.durable[handle.operation_identities] = outcome
        return outcome

    boundary.dispatch = partial
    runner = ExperimentRunner(benchmark, store, boundary)
    case = (benchmark.cases[0],)
    first = asyncio.run(runner.run(case, ("C", "D")))
    assert first[1]["state"] == "partial"
    assert len(boundary.dispatched) == 2
    boundary.blocked = (Prerequisite("multimodal_index", "stale", identity="new-index"),)
    result = asyncio.run(runner.run(case, ("D",)))
    assert result[0]["state"] == "failed"
    assert "identity changed" in result[0]["limitations"][0]
    assert boundary.reconciled == []


def test_prerequisite_states_are_persisted_and_no_network_boundary_is_used(tmp_path):
    benchmark = synthetic_benchmark(tmp_path)
    store = _store(tmp_path, benchmark)
    boundary = FakeBoundary()
    boundary.blocked = (Prerequisite("text_only_index", "missing"),
        Prerequisite("source_snapshot", "stale"), Prerequisite("embedding_profile", "incompatible"))
    runner = ExperimentRunner(benchmark, store, boundary)
    result = asyncio.run(runner.run((benchmark.cases[0],), ("B",)))
    assert result[0]["state"] == "failed"
    assert {item["state"] for item in result[0]["prerequisite_records"]} == {"missing", "stale", "incompatible"}
    assert boundary.dispatched == []
    assert boundary.network_calls == 0


def test_missing_authorization_is_blocked_without_transport(tmp_path):
    benchmark = synthetic_benchmark(tmp_path)
    store = _store(tmp_path, benchmark)
    boundary = FakeBoundary()
    boundary.blocked = (Prerequisite("authorization", "missing"),)
    result = asyncio.run(ExperimentRunner(benchmark, store, boundary).run((benchmark.cases[0],), ("A",)))
    assert result[0]["state"] == "authorization_blocked"
    assert boundary.dispatched == []


def test_shared_accounting_deduplicates_events_and_marks_unknown_usage():
    checkpoints = (
        {"case_id": "X", "configuration": "C", "result_identity": "parent", "accounting": {"events": [
            {"event_identity": "g", "request_count": 1, "usage_status": "reported", "input_tokens": 30,
             "output_tokens": 7}]}},
        {"case_id": "X", "configuration": "D", "parent_result_identity": "parent", "accounting": {"events": [
            {"event_identity": "g", "request_count": 1, "usage_status": "reported", "input_tokens": 30,
             "output_tokens": 7},
            {"event_identity": "v", "request_count": 2, "usage_status": "unavailable"}] }},
    )
    summary = summarize_accounting(checkpoints)
    assert summary["unique_actual_events"] == 2
    assert summary["provider_reported_input_tokens"] == 30
    assert summary["unavailable_usage_event_count"] == 1
    assert summary["configuration_attribution"]["C"]["event_identities"] == ["g"]
    assert summary["configuration_attribution"]["D"]["event_identities"] == ["g", "v"]
    assert summary["configuration_attribution"]["C"]["request_count"] == 1
    assert summary["configuration_attribution"]["D"]["request_count"] == 3
    assert summary["configuration_attribution"]["C"]["provider_reported_input_tokens"] == 30
    assert summary["configuration_attribution"]["D"]["provider_reported_input_tokens"] == 30
    assert summary["configuration_attribution"]["D"]["unavailable_usage_event_count"] == 1
    conflict = ({"accounting": {"events": [{"event_identity": "x", "request_count": 1,
        "usage_status": "reported", "input_tokens": 1, "output_tokens": 0}]}},
        {"accounting": {"events": [{"event_identity": "x", "request_count": 2,
        "usage_status": "reported", "input_tokens": 1, "output_tokens": 0}]}})
    with pytest.raises(ValueError, match="conflicting"):
        summarize_accounting(conflict)
