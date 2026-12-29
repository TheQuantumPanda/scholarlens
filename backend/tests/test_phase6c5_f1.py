"""Focused regressions for Task 2A.3 F1 runtime and scheduler gate enforcement."""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest

from scholarlens.phase6c5_runtime import ScholarLensRuntimeBoundary
from scholarlens.phase6c5_composition import MultiWorkspaceRuntimeBoundary
from scholarlens.phase6c5_runner import (ExperimentConfiguration, ExperimentRunner, ExperimentStore,
    TaskProjection)
from test_phase6c5_runner import synthetic_benchmark
from test_evaluation_no_evidence import _setup


@pytest.mark.parametrize("configuration", ("A", "B", "C", "D"))
def test_direct_runtime_entry_rejects_non_smoke_before_transport_or_accounting(tmp_path, configuration):
    calls = []
    scheduler, store, _, authorization, client = _setup(tmp_path,
        handler=lambda request: calls.append(request) or __import__("test_typed_research_inference")._ok(
            request, content=json.dumps({"findings": ["synthetic"]})))
    boundary = ScholarLensRuntimeBoundary(workspace_id="synthetic", experiment_id="f1-runtime",
        repository=scheduler._repository, scheduler=scheduler, evaluation_scheduler=scheduler,
        evaluation_registration_identity=authorization.client_configuration_identity, evaluation_store=store,
        benchmark_version="synthetic-v1", benchmark_fingerprint="b" * 64,
        configuration_fingerprint="c" * 64)
    boundary.bind_smoke_eligibility(lambda *_args: False)
    projection = TaskProjection(task_kind="qa", task_text="synthetic task", paper_scope=("Paper A",),
        task_scope="synthetic scope")
    handle = boundary.prepare("CASE-01", projection, configuration,
        "persisted-c-result" if configuration == "D" else None)
    with pytest.raises(PermissionError, match="not eligible"):
        asyncio.run(boundary.dispatch(handle, configuration=configuration))
    assert calls == []
    assert store.list_provider_events(authorization.provider_id) == ()
    asyncio.run(client.aclose())


def test_direct_scheduler_admission_fails_closed_without_runtime_case_scope(tmp_path):
    consent_calls = []
    scheduler, store, request, authorization, client = _setup(tmp_path)
    class Consent:
        async def obtain_consent(self, auth):
            consent_calls.append(auth)
            return None
    scheduler._consent_provider = Consent()
    # The pilot budget marks this shared scheduler as an evaluation scheduler.
    # The test never reserves against the stub; the missing bound scope must reject first.
    scheduler._pilot_budget = object()
    scheduler.bind_evaluation_eligibility(lambda *_args: False)
    with pytest.raises(PermissionError, match="eligibility is unavailable"):
        asyncio.run(scheduler.authorize_no_evidence(authorization=authorization, request=request))
    assert consent_calls == []
    assert store.get_operation(authorization.operation_id) is None
    assert scheduler._events[authorization.provider_id] == []
    asyncio.run(client.aclose())


def test_bound_gate_enforces_txt01_predecessors_and_exact_d_parent(tmp_path):
    benchmark = synthetic_benchmark(tmp_path)
    case = {**benchmark.cases[0], "case_id": "TXT-01", "group_assignment": "A"}
    benchmark = replace(benchmark, cases=(case,) + benchmark.cases[1:])
    store = ExperimentStore(tmp_path / "run", benchmark=benchmark,
        configuration=ExperimentConfiguration(benchmark_version=benchmark.version,
            artifact_fingerprints=tuple(sorted(benchmark.fingerprints.items()))), experiment_id="f1-sequence")

    class Scheduler:
        def bind_evaluation_eligibility(self, check):
            self.check = check

    class Boundary:
        def __init__(self):
            self.scheduler = self.evaluation_scheduler = Scheduler()
            self.generation_configuration_identity = "generation"
            self.verification_configuration_identity = "verification"
            self.evaluation_registration_identity = "evaluation"

        def bind_smoke_eligibility(self, check):
            self.check = check

    boundary = Boundary()
    multi = object.__new__(MultiWorkspaceRuntimeBoundary)
    multi.workspace_by_group = {group: f"ws-{group}" for group in "ABCD"}
    multi.workspace_boundaries = {f"ws-{group}": boundary for group in "ABCD"}
    multi._cases_by_id = {item["case_id"]: item for item in benchmark.cases}
    multi.validate_persisted_smoke_result = lambda _record: True
    multi.bind_smoke_gate(store)
    eligible = boundary.scheduler.check
    runner = ExperimentRunner(benchmark, store, object())

    assert not eligible("OTHER-01", "A", "ws-A", ("P01",), None, "generation")
    assert not eligible("TXT-01", "B", "ws-A", ("P01",), None, "grounded_qa")
    store.save_checkpoint(runner._checkpoint(case, "A", "completed", result_identity="result-A"))
    assert eligible("TXT-01", "B", "ws-A", ("P01",), None, "grounded_qa")
    assert not eligible("TXT-01", "C", "ws-A", ("P01",), None, "grounded_qa")
    store.save_checkpoint(runner._checkpoint(case, "B", "completed", result_identity="result-B"))
    assert eligible("TXT-01", "C", "ws-A", ("P01",), None, "grounded_qa")
    assert not eligible("TXT-01", "D", "ws-A", ("P01",), "wrong-parent", "claim_verification")
    store.save_checkpoint(runner._checkpoint(case, "C", "completed", result_identity="result-C"))
    assert not eligible("TXT-01", "D", "ws-A", ("P01",), "wrong-parent", "claim_verification")
    assert eligible("TXT-01", "D", "ws-A", ("P01",), "result-C", "claim_verification")
