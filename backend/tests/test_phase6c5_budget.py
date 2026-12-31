"""Focused offline acceptance tests for Phase 6C.5c.2 Task 2A.2 durable budget and recovery."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from scholarlens.phase6c5_runner import ExperimentStore


@pytest.fixture(autouse=True)
def _isolate_budget_tests_from_txt01_gate(monkeypatch):
    monkeypatch.setattr(ExperimentStore, "has_valid_txt01_smoke_gate", lambda self, **_kwargs: True)

from scholarlens.core.accounting import (
    AccountingPolicy,
    ModelCapabilityProfile,
    account_payload,
)
from scholarlens.core.evaluation_inference import (
    EvaluationNoEvidenceAuthorization,
    EvaluationNoEvidenceRequest,
    EvaluationTaskContract,
    PilotBudgetConflictError,
    PilotBudgetConfig,
    PilotBudgetExhaustedError,
    QuotaError,
    make_evaluation_request,
)
from scholarlens.core.inference import InferenceTransportMetadata, serialize_manifest_request
from scholarlens.core.research_evidence import CapacityLimits, prepare_manifest
from scholarlens.core.research_scheduler import (
    ConsentConfirmation,
    OperationAuthorization,
    ProviderRateLimit,
    ResearchInferenceScheduler,
    StagePermission,
)
from scholarlens.core.claim_verification import plan_verification_batches
from scholarlens.core.verified_synthesis import VerificationSupplementaryPlan, candidates_from_persisted_result
from scholarlens.phase6c5_composition import (
    APPROVED_LOCAL_QUOTA_CEILINGS,
    EvaluationProviderConfiguration,
    compose_multi_workspace_runtime,
    make_synthetic_pilot_budget,
    make_synthetic_qwen_configuration,
    select_pilot_cases,
)
from scholarlens.phase6c5_runner import ExperimentRunner, ExperimentStore, TaskProjection
from scholarlens.storage.assets import AssetStore
from scholarlens.storage.database import SCHEMA_VERSION, SQLiteDatabase
from scholarlens.storage.repository import LocalRepository
from scholarlens.storage.research import (
    ResearchAttemptContract,
    ResearchAuthorizationContract,
    ResearchOperationContract,
    ResearchPersistence,
    ResearchStageContract,
)
from test_phase6c5_composition import (
    GROUP_WORKSPACES,
    SECRET_MARKER,
    _EvaluationTestConsent,
    _build_synthetic_multi_workspace_corpus,
    _fake_qwen_handler,
)


def _measure_no_evidence_reservation(composed, case: dict) -> int:
    task = EvaluationTaskContract(
        kind="qa",
        task=case["model_facing_input"]["task"],
        paper_scope=tuple(case["paper_scope"]),
        task_scope="Answer using only the supplied task and permitted paper scope.",
    )
    req = make_evaluation_request(task, composed.provider_config.to_inference_settings())
    payload = composed.registration.prepare_payload(req)
    acc = account_payload(
        request_identity=req.request_identity,
        payload=payload,
        profile=composed.registration.capability_profile,
        policy=composed.registration.accounting_policy,
    )
    return acc.total_token_reservation


def test_cumulative_budget_spans_a_b_c_d_workspaces_and_supplementary_verification(tmp_path):
    repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path)
    calls: list[dict] = []
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls)))
    config = make_synthetic_qwen_configuration(visual_tokens_per_image=64, text_chars_per_token=6, schema_chars_per_token=6)
    clock_now = [100.0]

    async def fast_sleep(seconds: float) -> None:
        clock_now[0] += max(0.0, seconds)

    composed = compose_multi_workspace_runtime(
        experiment_id="cumulative-abcd",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=make_synthetic_pilot_budget(max_requests=50, max_reserved_tokens=500_000),
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=http_client,
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        sleep=fast_sleep,
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    pilot_cases = {c["case_id"]: c for c in select_pilot_cases(benchmark)}
    binding = composed.budget_binding
    case_auth = composed.budget_enforcer.validate_case_binding
    assert case_auth(case_id="TXT-01", workspace_id=GROUP_WORKSPACES["A"], paper_ids=("P01",),
        benchmark_version=binding.benchmark_version,
        benchmark_fingerprint=binding.benchmark_fingerprints_digest,
        configuration_fingerprint=binding.configuration_fingerprint, experiment_id=binding.experiment_id)
    assert not case_auth(case_id="TXT-01", workspace_id=GROUP_WORKSPACES["B"], paper_ids=("P01",),
        benchmark_version=binding.benchmark_version,
        benchmark_fingerprint=binding.benchmark_fingerprints_digest,
        configuration_fingerprint=binding.configuration_fingerprint, experiment_id=binding.experiment_id)
    assert not case_auth(case_id="TXT-01", workspace_id=GROUP_WORKSPACES["A"], paper_ids=("P02",),
        benchmark_version=binding.benchmark_version,
        benchmark_fingerprint=binding.benchmark_fingerprints_digest,
        configuration_fingerprint=binding.configuration_fingerprint, experiment_id=binding.experiment_id)
    assert not case_auth(case_id="UNA-03", workspace_id=GROUP_WORKSPACES["A"], paper_ids=("P01",),
        benchmark_version=binding.benchmark_version,
        benchmark_fingerprint=binding.benchmark_fingerprints_digest,
        configuration_fingerprint=binding.configuration_fingerprint, experiment_id=binding.experiment_id)
    store = ExperimentStore(
        tmp_path / "run",
        benchmark=benchmark,
        configuration=composed.experiment_configuration,
        experiment_id="cumulative-abcd",
    )
    runner = ExperimentRunner(benchmark, store, composed.boundary)

    # Confirm main SQLite DB uses schema version 10 (additive paired-store continuity & ownership)
    with repo.database.connection() as conn:
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    assert version == SCHEMA_VERSION == 10

    # Run TXT-01 (Group A) through A, B, C, D and XQA-01 (Group A) through C, D (relationships + claims)
    txt_outcomes = asyncio.run(runner.run((pilot_cases["TXT-01"],), ("A", "B", "C", "D")))
    txt_by_cfg = {item["configuration"]: item for item in txt_outcomes}
    assert txt_by_cfg["D"]["parent_result_identity"] == txt_by_cfg["C"]["result_identity"]
    clock_now[0] += 86_401.0
    xqa_c = asyncio.run(runner.run((pilot_cases["XQA-01"],), ("C",)))[0]
    assert xqa_c["state"] == "completed"
    calls_before_xqa_d = len(calls)
    xqa_d = asyncio.run(runner.run((pilot_cases["XQA-01"],), ("D",)))[0]
    assert xqa_d["parent_result_identity"] == xqa_c["result_identity"]
    assert len(calls) - calls_before_xqa_d >= 2  # claim + relationship verification without regenerating C
    snap_after_txt = composed.budget_snapshot()
    assert snap_after_txt.committed_requests == len(calls) >= 6
    assert snap_after_txt.committed_reserved_tokens > snap_after_txt.known_actual_total_tokens > 0
    assert snap_after_txt.remaining_reserved_tokens == 500_000 - snap_after_txt.committed_reserved_tokens

    # Run UNA-03 (Group B) A and C across a different workspace on the exact same pilot budget
    clock_now[0] += 86_401.0
    reqs_before_b = snap_after_txt.committed_requests
    toks_before_b = snap_after_txt.committed_reserved_tokens
    calls_before_b = len(calls)
    b_outcomes = asyncio.run(runner.run((pilot_cases["UNA-03"],), ("A", "C")))
    assert all(item["state"] == "completed" for item in b_outcomes)
    snap_after_b = composed.budget_snapshot()
    assert snap_after_b.committed_requests - reqs_before_b == len(calls) - calls_before_b == 2
    assert snap_after_b.committed_reserved_tokens > toks_before_b

    # Now run SYN-03 C -> bounded D supplementary verification in Group D on the exact same budget
    clock_now[0] += 86_401.0
    syn_c = asyncio.run(runner.run((pilot_cases["SYN-03"],), ("C",)))[0]
    assert syn_c["state"] == "completed"
    ws_d = GROUP_WORKSPACES["D"]
    boundary_d = composed.workspace_boundaries[ws_d]
    persistence = ResearchPersistence(repo)
    candidates = candidates_from_persisted_result(
        persistence,
        ws_d,
        syn_c["result_identity"],
        "grounded_synthesis",
        synthesis_workflow=boundary_d.synthesis_workflow,
    )
    target = candidates[0]
    supp_plan = VerificationSupplementaryPlan(
        workspace_id=ws_d,
        paper_id=target.paper_id,
        target_candidate_id=target.candidate_id,
        parent_result_id=target.parent_result_id,
        workflow="grounded_synthesis",
        finding_location=target.finding_location,
        justification="Verify supplementary claim budget charging in D.",
        index_binding=paper_bindings[target.paper_id].multimodal_binding,
        max_candidates=3,
    )
    from scholarlens.core.research_evidence import ResearchScope

    plan = plan_verification_batches(
        persistence,
        ResearchScope(workspace_id=ws_d, paper_ids=("P06", "P07", "P08")),
        (target,),
        registration=composed.registration,
        limits=CapacityLimits(max_evidence_objects=32, max_representations=64, max_content_bytes=2_000_000),
        aggregate_token_budget=50_000,
        max_requests=1,
        supplementary_plan=supp_plan,
        search=multi_search,
    )
    assert plan.supplementary_outcome is not None and plan.supplementary_outcome.applied
    calls_before_d = len(calls)
    snap_before_d = composed.budget_snapshot()
    clock_now[0] += 61.0
    supp_res = asyncio.run(
        boundary_d.verified_synthesis.claims.execute(
            plan,
            authorization_expires_at=1_800_000_000.0,
        )
    )
    assert supp_res.status == "completed"
    snap_after_d = composed.budget_snapshot()
    d_new_calls = len(calls) - calls_before_d
    assert d_new_calls >= 1
    assert snap_after_d.committed_requests == snap_before_d.committed_requests + d_new_calls == len(calls)
    assert snap_after_d.committed_reserved_tokens > snap_before_d.committed_reserved_tokens
    # Confirm actual reported usage (160/call) did NOT restore reserved allowance
    assert snap_after_d.known_actual_total_tokens == len(calls) * 160
    assert snap_after_d.remaining_reserved_tokens == 500_000 - snap_after_d.committed_reserved_tokens
    asyncio.run(composed.aclose())


def test_exact_budget_boundary_admission_and_exhaustion_rejected_before_transport(tmp_path):
    repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path)
    calls: list[dict] = []
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls)))
    config = make_synthetic_qwen_configuration()
    clock_now = [100.0]

    pilot = {c["case_id"]: c for c in select_pilot_cases(benchmark)}
    # Probe reservation token count for TXT-01 A using a separate composed helper instance
    probe_repo = LocalRepository(SQLiteDatabase(tmp_path / "probe.sqlite3"), AssetStore(tmp_path / "probe-assets"))
    probe_repo.initialize()
    probe = compose_multi_workspace_runtime(
        experiment_id="probe",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=50_000),
        repository=probe_repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler([]))),
        dispatch_enabled=False,
        validate_persisted_indexes=False,
    )
    tok_txt = _measure_no_evidence_reservation(probe, pilot["TXT-01"])
    tok_una = _measure_no_evidence_reservation(probe, pilot["UNA-03"])
    asyncio.run(probe.aclose())

    # Case 1: exact cumulative token boundary (TXT-01 A + UNA-03 A fit exactly; 3rd fails before transport)
    composed = compose_multi_workspace_runtime(
        experiment_id="exact-boundary",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=tok_txt + tok_una),
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=http_client,
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    store = ExperimentStore(
        tmp_path / "run",
        benchmark=benchmark,
        configuration=composed.experiment_configuration,
        experiment_id="exact-boundary",
    )
    runner = ExperimentRunner(benchmark, store, composed.boundary)
    first = asyncio.run(runner.run((pilot["TXT-01"],), ("A",)))[0]
    assert first["state"] == "completed"
    clock_now[0] += 61.0
    second = asyncio.run(runner.run((pilot["UNA-03"],), ("A",)))[0]
    assert second["state"] == "completed"
    snap = composed.budget_snapshot()
    assert snap.committed_requests == 2
    assert snap.committed_reserved_tokens == tok_txt + tok_una
    assert snap.remaining_reserved_tokens == 0

    calls_before = len(calls)
    clock_now[0] += 61.0
    with pytest.raises(PilotBudgetExhaustedError, match="reserved-token budget exhausted"):
        asyncio.run(runner.run((pilot["ANA-01"],), ("A",)))
    assert len(calls) == calls_before
    # Exhausted rejection on grounded configuration B also rejected before transport
    b_exhausted = asyncio.run(runner.run((pilot["TXT-01"],), ("A", "B")))[-1]
    assert b_exhausted["state"] == "failed"
    assert "PilotBudgetExhaustedError" in json.dumps(b_exhausted)
    assert len(calls) == calls_before
    # Verify no orphan charge rows were written for rejected attempts
    assert composed.budget_snapshot() == snap
    asyncio.run(composed.aclose())

    # Case 2: exact request-count boundary (max_requests=1 allows B once, 2nd request C fails before transport)
    repo2, _, text2, multi2, bindings2 = _build_synthetic_multi_workspace_corpus(tmp_path / "req-cap")
    calls2: list[dict] = []
    composed2 = compose_multi_workspace_runtime(
        experiment_id="req-limit",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=make_synthetic_pilot_budget(max_requests=1, max_reserved_tokens=500_000),
        repository=repo2,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=bindings2,
        text_only_search=text2,
        multimodal_search=multi2,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls2))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    store2 = ExperimentStore(
        tmp_path / "run2",
        benchmark=benchmark,
        configuration=composed2.experiment_configuration,
        experiment_id="req-limit",
    )
    runner2 = ExperimentRunner(benchmark, store2, composed2.boundary)
    b_out = asyncio.run(runner2.run((pilot["UNA-03"],), ("B",)))[0]
    assert b_out["state"] == "completed"
    assert composed2.budget_snapshot().remaining_requests == 0
    clock_now[0] += 61.0
    c_exhausted = asyncio.run(runner2.run((pilot["UNA-03"],), ("C",)))[0]
    assert c_exhausted["state"] == "failed"
    assert "PilotBudgetExhaustedError" in json.dumps(c_exhausted)
    assert len(calls2) == 1
    with repo2.database.connection() as conn:
        attempts_count = conn.execute("SELECT count(*) FROM research_attempts").fetchone()[0]
        events_count = conn.execute("SELECT count(*) FROM research_provider_quota_events").fetchone()[0]
    assert attempts_count == 1
    assert events_count == 1

    # Case 3: simulated race where reserve_pilot_budget_charge fails inside _consume_approval
    # after checkpoint_dispatch_start -> abort_unattempted_dispatch rolls back attempt cleanly.
    orig_check = composed2.scheduler._pilot_budget.check_available
    try:
        composed2.scheduler._pilot_budget.check_available = lambda _ws, _tok: None  # bypass precheck to test consume lock
        clock_now[0] += 61.0
        race_out = asyncio.run(runner2.run((pilot["XQA-01"],), ("B",)))[0]
        assert race_out["state"] == "failed"
        assert "PilotBudgetExhaustedError" in json.dumps(race_out)
        assert len(calls2) == 1
        with repo2.database.connection() as conn:
            assert conn.execute("SELECT count(*) FROM research_attempts").fetchone()[0] == 1
            assert conn.execute("SELECT count(*) FROM research_provider_quota_events").fetchone()[0] == 1
    finally:
        composed2.scheduler._pilot_budget.check_available = orig_check
    asyncio.run(composed2.aclose())


def test_missing_and_incompatible_budget_configuration_fails_closed(tmp_path):
    repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path)
    config = make_synthetic_qwen_configuration()
    fake_http = httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler([])))

    # Missing pilot_budget raises TypeError / ValueError and never composes unlimited execution
    with pytest.raises(TypeError):
        compose_multi_workspace_runtime(  # type: ignore[call-arg]
            experiment_id="no-budget",
            benchmark=benchmark,
            provider_config=config,
            repository=repo,
            consent_provider=_EvaluationTestConsent(),
            workspace_by_group=GROUP_WORKSPACES,
            paper_bindings=paper_bindings,
            text_only_search=text_search,
            multimodal_search=multi_search,
            http_client=fake_http,
        )

    with pytest.raises(ValueError, match="PilotBudgetConfig"):
        compose_multi_workspace_runtime(
            experiment_id="bad-type",
            benchmark=benchmark,
            provider_config=config,
            pilot_budget=None,  # type: ignore[arg-type]
            repository=repo,
            consent_provider=_EvaluationTestConsent(),
            workspace_by_group=GROUP_WORKSPACES,
            paper_bindings=paper_bindings,
            text_only_search=text_search,
            multimodal_search=multi_search,
            http_client=fake_http,
        )

    with pytest.raises(ValueError):
        PilotBudgetConfig(max_requests=0, max_reserved_tokens=100, synthetic=True, label="synthetic-zero")
    with pytest.raises(ValueError):
        PilotBudgetConfig(max_requests=10, max_reserved_tokens=0, synthetic=True, label="synthetic-zero-tok")
    with pytest.raises(ValueError, match="cannot be marked non-synthetic"):
        PilotBudgetConfig(max_requests=10, max_reserved_tokens=100, synthetic=False, label="synthetic-fake-label")

    # Initial valid budget composition
    composed = compose_multi_workspace_runtime(
        experiment_id="conflict-exp",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=100_000),
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=fake_http,
        dispatch_enabled=True,
    )
    asyncio.run(composed.aclose())

    # Attempting to expand/alter budget on same experiment_id rejects cleanly
    with pytest.raises(PilotBudgetConflictError, match="different experiment or scope"):
        compose_multi_workspace_runtime(
            experiment_id="conflict-exp",
            benchmark=benchmark,
            provider_config=config,
            pilot_budget=make_synthetic_pilot_budget(max_requests=20, max_reserved_tokens=200_000),
            repository=repo,
            consent_provider=_EvaluationTestConsent(),
            workspace_by_group=GROUP_WORKSPACES,
            paper_bindings=paper_bindings,
            text_only_search=text_search,
            multimodal_search=multi_search,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler([]))),
            dispatch_enabled=True,
        )

    # Same budget numbers but changed configuration fingerprint rejects cleanly
    alt_config = make_synthetic_qwen_configuration(visual_tokens_per_image=99)
    with pytest.raises(PilotBudgetConflictError, match="different experiment or scope"):
        compose_multi_workspace_runtime(
            experiment_id="conflict-exp",
            benchmark=benchmark,
            provider_config=alt_config,
            pilot_budget=make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=100_000),
            repository=repo,
            consent_provider=_EvaluationTestConsent(),
            workspace_by_group=GROUP_WORKSPACES,
            paper_bindings=paper_bindings,
            text_only_search=text_search,
            multimodal_search=multi_search,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler([]))),
            dispatch_enabled=True,
        )

    # Synthetic flag mismatch fails closed
    non_synth_budget = PilotBudgetConfig(
        max_requests=10, max_reserved_tokens=100_000, synthetic=False, label="owner-approved-prod-budget-v1"
    )
    with pytest.raises(ValueError, match="synthetic classification"):
        compose_multi_workspace_runtime(
            experiment_id="synth-mismatch",
            benchmark=benchmark,
            provider_config=config,
            pilot_budget=non_synth_budget,
            repository=repo,
            consent_provider=_EvaluationTestConsent(),
            workspace_by_group=GROUP_WORKSPACES,
            paper_bindings=paper_bindings,
            text_only_search=text_search,
            multimodal_search=multi_search,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler([]))),
        )


def test_quota_windows_minute_daily_expiration_oversized_and_cumulative_non_reset(tmp_path):
    repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path)
    calls: list[dict] = []
    sleeps: list[float] = []
    clock_now = [100.0]

    async def recording_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock_now[0] += max(0.0, seconds)

    composed = compose_multi_workspace_runtime(
        experiment_id="quota-windows-test",
        benchmark=benchmark,
        provider_config=make_synthetic_qwen_configuration(),
        pilot_budget=make_synthetic_pilot_budget(max_requests=200, max_reserved_tokens=1_000_000),
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        sleep=recording_sleep,
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    persistence = ResearchPersistence(repo)

    # Seed 89 small external events across 10 previous 65s windows (all within the last ~600s < 86,400s),
    # and none within the current 60s minute window!
    composed.scheduler.recover_operations(GROUP_WORKSPACES["A"])
    current_utc = datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc)
    # Put 89 events spaced back so minute window is empty (oldest ~1600s ago, newest 70s ago)
    for i in range(89):
        at = current_utc - timedelta(seconds=70 + i * 10)
        persistence.record_external_provider_event(
            provider_id="groq",
            attempt_identity=f"seed-day-{i}",
            dispatched_at_utc=at,
            reserved_tokens=10,
        )
    # Reclaim to restore provider window events into scheduler
    composed.scheduler.release_executor()
    composed.scheduler.recover_operations(GROUP_WORKSPACES["A"])

    # 90th daily request succeeds (via Group A) -> daily count becomes 90/90!
    store = ExperimentStore(
        tmp_path / "run",
        benchmark=benchmark,
        configuration=composed.experiment_configuration,
        experiment_id="quota-windows-test",
    )
    runner = ExperimentRunner(benchmark, store, composed.boundary)
    pilot = {c["case_id"]: c for c in select_pilot_cases(benchmark)}
    r90 = asyncio.run(runner.run((pilot["TXT-01"],), ("A",)))[0]
    assert r90["state"] == "completed"

    # Advance past minute window (61s) — minute window is clear, but 24h daily request limit (90) is still full!
    clock_now[0] += 61.0
    # Wait is ~85,000s > max_quota_wait_seconds=120.0 -> fails immediately without waiting for 24h
    sleeps.clear()
    calls_before_daily_block = len(calls)
    r91_b = asyncio.run(runner.run((pilot["TXT-01"],), ("A", "B")))[-1]
    assert r91_b["state"] == "failed"
    assert "QuotaError" in json.dumps(r91_b)
    assert len(calls) == calls_before_daily_block
    assert sleeps == []
    with pytest.raises(QuotaError, match="provider_quota_unavailable_for_evaluation"):
        asyncio.run(runner.run((pilot["UNA-03"],), ("A",)))

    # Advance injected clock past 86,400s -> daily window expires -> Group B B now succeeds!
    clock_now[0] += 86_405.0
    r91 = asyncio.run(runner.run((pilot["TBL-03"],), ("B",)))[0]
    assert r91["state"] == "completed"

    # Now verify daily reserved-token ceiling (180,000 tokens/day) distinctly from request count:
    # Seed 25 events of 7,100 tokens (= 177,500 tokens) outside minute window (< 86,400s ago)
    # so only 2,500 daily tokens remain, then release/recover and verify ~4,500-token request is rejected.
    current_utc2 = datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc)
    for j in range(25):
        persistence.record_external_provider_event(
            provider_id="groq",
            attempt_identity=f"seed-tok-day-{j}",
            dispatched_at_utc=current_utc2 - timedelta(seconds=100 + j * 10),
            reserved_tokens=7_100,
        )
    composed.scheduler.release_executor()
    composed.scheduler.recover_operations(GROUP_WORKSPACES["A"])
    sleeps.clear()
    calls_before_tok_block = len(calls)
    r_tok_blocked = asyncio.run(runner.run((pilot["TBL-03"],), ("C",)))[0]
    assert r_tok_blocked["state"] == "failed"
    assert "QuotaError" in json.dumps(r_tok_blocked)
    assert len(calls) == calls_before_tok_block
    assert sleeps == []
    clock_now[0] += 86_405.0
    r_after_tok_day = asyncio.run(runner.run((pilot["UNA-03"],), ("C",)))[0]
    assert r_after_tok_day["state"] == "completed"

    # Single oversized request (>7,200 tokens/min) fails cleanly without indefinite sleep
    long_prompt = ("oversized scientific task text " * 380).strip()  # ~11,400 chars <= 12,000 limit
    oversized_req = make_evaluation_request(
        EvaluationTaskContract(
            kind="qa",
            task=long_prompt,
            paper_scope=("P01",),
            task_scope="Answer concisely.",
        ),
        composed.provider_config.to_inference_settings(),
    )
    oversized_payload = composed.registration.prepare_payload(oversized_req)
    oversized_acc = account_payload(
        request_identity=oversized_req.request_identity,
        payload=oversized_payload,
        profile=composed.registration.capability_profile,
        policy=composed.registration.accounting_policy,
    )
    assert oversized_acc.total_token_reservation > 7_200
    oversized_auth = EvaluationNoEvidenceAuthorization(
        operation_id="op-oversized",
        workspace_id=GROUP_WORKSPACES["A"],
        provider_id="groq",
        model_id=composed.provider_config.model_id,
        client_configuration_identity=composed.registration.configuration_identity,
        capability_profile_identity=composed.registration.capability_profile.identity,
        accounting_policy_identity=composed.registration.accounting_policy.identity,
        task_contract_identity=oversized_req.task_contract_identity,
        request_identity=oversized_req.request_identity,
        payload_identity=oversized_payload.payload_identity,
        accounting_identity=oversized_acc.payload_identity and __import__("scholarlens.core.accounting", fromlist=["accounting_identity"]).accounting_identity(oversized_acc),
        max_request_attempts=1,
        max_reserved_tokens=20_000,
        expires_at=1_800_000_000.0,
        experiment_id="quota-windows-test",
        budget_identity=composed.budget_binding.budget_identity,
    )
    from scholarlens.core.research_scheduler import CapacityError

    op_over = asyncio.run(
        composed.scheduler.authorize_no_evidence(authorization=oversized_auth, request=oversized_req)
    )
    sleeps.clear()
    with pytest.raises((CapacityError, QuotaError)):
        asyncio.run(composed.scheduler.dispatch_no_evidence(operation_id=op_over, request=oversized_req))
    assert sleeps == []
    asyncio.run(composed.aclose())

    # Cumulative budget exhaustion does NOT reset when clock advances > 86,400s
    repo2, _, text2, multi2, bindings2 = _build_synthetic_multi_workspace_corpus(tmp_path / "no-reset")
    clock2 = [100.0]
    calls2: list[dict] = []
    comp2 = compose_multi_workspace_runtime(
        experiment_id="no-window-reset",
        benchmark=benchmark,
        provider_config=make_synthetic_qwen_configuration(),
        pilot_budget=make_synthetic_pilot_budget(max_requests=1, max_reserved_tokens=500_000),
        repository=repo2,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=bindings2,
        text_only_search=text2,
        multimodal_search=multi2,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls2))),
        dispatch_enabled=True,
        clock=lambda: clock2[0],
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock2[0], tz=timezone.utc),
    )
    runner2 = ExperimentRunner(
        benchmark,
        ExperimentStore(tmp_path / "run-noreset", benchmark=benchmark, configuration=comp2.experiment_configuration, experiment_id="no-window-reset"),
        comp2.boundary,
    )
    assert asyncio.run(runner2.run((pilot["TXT-01"],), ("A",)))[0]["state"] == "completed"
    # Expire both minute and daily quota windows completely (2 days later)
    clock2[0] += 2 * 86_400.0
    with pytest.raises(PilotBudgetExhaustedError, match="request budget exhausted"):
        asyncio.run(runner2.run((pilot["UNA-03"],), ("A",)))
    assert len(calls2) == 1
    asyncio.run(comp2.aclose())


def test_recovery_completed_unknown_interrupted_and_restart_without_double_charge(tmp_path):
    repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path)
    clock_now = [100.0]
    calls_fail: list[dict] = []
    budget = make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=100_000)

    # First run: dispatch HTTP 500 on TXT-01 B -> fails as unknown/provider_rejected, no retry, retains reservation
    comp1 = compose_multi_workspace_runtime(
        experiment_id="recovery-test",
        benchmark=benchmark,
        provider_config=make_synthetic_qwen_configuration(),
        pilot_budget=budget,
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls_fail, status_code=500))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    store = ExperimentStore(
        tmp_path / "run",
        benchmark=benchmark,
        configuration=comp1.experiment_configuration,
        experiment_id="recovery-test",
    )
    pilot = {c["case_id"]: c for c in select_pilot_cases(benchmark)}
    out_fail = asyncio.run(ExperimentRunner(benchmark, store, comp1.boundary).run((pilot["UNA-03"],), ("B",)))[0]
    assert out_fail["state"] == "unknown"
    assert len(calls_fail) == 1
    snap1 = comp1.budget_snapshot()
    assert snap1.committed_requests == 1
    assert snap1.unknown_outcome_attempts == 1
    asyncio.run(comp1.aclose())

    # Simulate an interrupted in-flight evaluation attempt (Configuration A) before crash
    # Using comp1.evaluation_store directly via authorize + begin_attempt
    clock_now[0] += 61.0
    comp2 = compose_multi_workspace_runtime(
        experiment_id="recovery-test",
        benchmark=benchmark,
        provider_config=make_synthetic_qwen_configuration(),
        pilot_budget=budget,
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler([]))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    comp2.boundary.bind_smoke_gate(store)
    task = EvaluationTaskContract(
        kind="qa",
        task=pilot["UNA-03"]["model_facing_input"]["task"],
        paper_scope=("P04",),
        task_scope="Answer concisely.",
    )
    req = make_evaluation_request(task, comp2.provider_config.to_inference_settings())
    payload = comp2.registration.prepare_payload(req)
    acc = account_payload(
        request_identity=req.request_identity,
        payload=payload,
        profile=comp2.registration.capability_profile,
        policy=comp2.registration.accounting_policy,
    )
    from scholarlens.core.accounting import accounting_identity as acc_id_fn

    auth = EvaluationNoEvidenceAuthorization(
        operation_id="eval-interrupted-1",
        workspace_id=GROUP_WORKSPACES["B"],
        provider_id="groq",
        model_id=comp2.provider_config.model_id,
        client_configuration_identity=comp2.registration.configuration_identity,
        capability_profile_identity=comp2.registration.capability_profile.identity,
        accounting_policy_identity=comp2.registration.accounting_policy.identity,
        task_contract_identity=req.task_contract_identity,
        request_identity=req.request_identity,
        payload_identity=payload.payload_identity,
        accounting_identity=acc_id_fn(acc),
        max_request_attempts=1,
        max_reserved_tokens=acc.total_token_reservation,
        expires_at=1_800_000_000.0,
        experiment_id="recovery-test",
        budget_identity=comp2.budget_binding.budget_identity,
    )
    op_id = asyncio.run(comp2.scheduler.authorize_no_evidence(authorization=auth, request=req))
    comp2.evaluation_store.begin_attempt(
        operation_id=op_id,
        attempt_identity="att-interrupted-1",
        provider_id="groq",
        accounting_identity=acc_id_fn(acc),
        reserved_tokens=acc.total_token_reservation,
        now_utc=datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
        budget_identity=comp2.budget_binding.budget_identity,
        workspace_id=GROUP_WORKSPACES["B"],
    )
    asyncio.run(comp2.aclose())

    # Restart scheduler -> recovers both unknown attempts, retains both reservations, never doubles on repeated reconcile
    calls_ok: list[dict] = []
    comp3 = compose_multi_workspace_runtime(
        experiment_id="recovery-test",
        benchmark=benchmark,
        provider_config=make_synthetic_qwen_configuration(),
        pilot_budget=budget,
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls_ok))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    comp3.scheduler.recover_operations(GROUP_WORKSPACES["A"])
    comp3.scheduler.recover_operations(GROUP_WORKSPACES["B"])
    snap3 = comp3.budget_snapshot(reconcile=True)
    snap3_repeat = comp3.budget_snapshot(reconcile=True)
    assert snap3 == snap3_repeat
    assert snap3.committed_requests == 2
    assert snap3.unknown_outcome_attempts == 2
    assert snap3.committed_reserved_tokens == snap1.committed_reserved_tokens + acc.total_token_reservation
    assert snap3.remaining_requests == 8

    # Complete a normal run on TBL-03 B, then restart and re-run same case -> cached, 0 new calls/charges
    clock_now[0] += 61.0
    runner3 = ExperimentRunner(benchmark, store, comp3.boundary)
    una_b = asyncio.run(runner3.run((pilot["TBL-03"],), ("B",)))[0]
    assert una_b["state"] == "completed"
    calls_after_una = len(calls_ok)
    snap_after_una = comp3.budget_snapshot()
    assert snap_after_una.committed_requests == 3
    asyncio.run(comp3.aclose())

    calls_resume: list[dict] = []
    comp4 = compose_multi_workspace_runtime(
        experiment_id="recovery-test",
        benchmark=benchmark,
        provider_config=make_synthetic_qwen_configuration(),
        pilot_budget=budget,
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls_resume))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    comp4.scheduler.recover_operations(GROUP_WORKSPACES["B"])
    una_b_replay = asyncio.run(ExperimentRunner(benchmark, store, comp4.boundary).run((pilot["TBL-03"],), ("B",)))[0]
    assert una_b_replay["state"] == "completed"
    assert len(calls_resume) == 0
    assert calls_after_una == 1
    assert comp4.budget_snapshot() == snap_after_una
    asyncio.run(comp4.aclose())


def test_scheduler_ensure_executor_hardening_and_multi_workspace_recovery(tmp_path):
    repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path)
    clock_now = [100.0]
    calls: list[dict] = []
    composed = compose_multi_workspace_runtime(
        experiment_id="ensure-executor-hardening",
        benchmark=benchmark,
        provider_config=make_synthetic_qwen_configuration(),
        pilot_budget=make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=100_000),
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    ws_a = GROUP_WORKSPACES["A"]
    ws_b = GROUP_WORKSPACES["B"]
    pilot = {c["case_id"]: c for c in select_pilot_cases(benchmark)}
    # Recover only Group A first, then run TXT-01 A so quota event & budget charge exist
    composed.scheduler.recover_operations(ws_a)
    store = ExperimentStore(
        tmp_path / "run",
        benchmark=benchmark,
        configuration=composed.experiment_configuration,
        experiment_id="ensure-executor-hardening",
    )
    runner = ExperimentRunner(benchmark, store, composed.boundary)
    assert asyncio.run(runner.run((pilot["TXT-01"],), ("A",)))[0]["state"] == "completed"
    events_before_ws_b = list(composed.scheduler._events["groq"])
    snap_before_ws_b = composed.budget_snapshot()

    # 1. Task 2A.1 bug check: when executor is claimed on wsA AND a dispatch/approval is active,
    # unrecovered wsB MUST fail closed instead of silently skipping recovery.
    composed.scheduler._active_dispatches = 1
    try:
        with pytest.raises(PermissionError, match="cannot recover while a dispatch"):
            composed.scheduler._ensure_executor(ws_b)
        assert ws_b not in composed.scheduler._recovered_workspaces
    finally:
        composed.scheduler._active_dispatches = 0

    # 2. Idle recovery of second workspace preserves provider quota history and pilot budget totals
    composed.scheduler.recover_operations(ws_b)
    assert ws_b in composed.scheduler._recovered_workspaces
    assert composed.scheduler._events["groq"] == events_before_ws_b
    assert composed.budget_snapshot() == snap_before_ws_b

    # 3. Partial workspace recovery failure rolls back without leaving partial operations or claiming ws_c recovered
    ws_c = GROUP_WORKSPACES["C"]
    # Insert malformed operation authorization in ws_c so load_authorization fails mid-recovery
    with repo.database.transaction() as conn:
        conn.execute(
            "INSERT INTO research_authorizations VALUES (?,?,?,?,?,?,?,?)",
            (
                ws_c,
                "bad-auth",
                "a" * 64,
                "research-authorization-v1",
                "{}",
                "b" * 64,
                "2026-01-01T00:00:00+00:00",
                "2026-01-02T00:00:00+00:00",
            ),
        )
        conn.execute(
            "INSERT INTO research_operations VALUES (?,?,?,?,?,?,?,?)",
            (
                ws_c,
                "bad-op",
                "c" * 64,
                "research-operation-v1",
                "bad-auth",
                None,
                "{}",
                "2026-01-01T00:00:00+00:00",
            ),
        )
    ops_snapshot = set(composed.scheduler._operations)
    with pytest.raises(Exception):
        composed.scheduler.recover_operations(ws_c)
    assert ws_c not in composed.scheduler._recovered_workspaces
    assert set(composed.scheduler._operations) == ops_snapshot

    # 4. Executor release clears recovered set and reacquisition restores limits + budget cleanly
    composed.scheduler.release_executor()
    assert not composed.scheduler._executor_claimed
    assert not composed.scheduler._recovered_workspaces
    composed.scheduler.recover_operations(ws_a)
    assert len(composed.scheduler._events["groq"]) == len(events_before_ws_b)
    assert composed.budget_snapshot() == snap_before_ws_b
    asyncio.run(composed.aclose())


def test_live_dispatch_disabled_and_non_evaluation_scheduler_preserved(tmp_path):
    with pytest.raises(PermissionError, match="live dispatch cannot be enabled"):
        EvaluationProviderConfiguration(
            reasoning_effort="none",
            structured_output_mode="schema_aware",
            capability_profile=make_synthetic_qwen_configuration().capability_profile,
            accounting_policy=make_synthetic_qwen_configuration().accounting_policy,
            allow_live_dispatch=True,
        )

    repo = LocalRepository(SQLiteDatabase(tmp_path / "non_eval.sqlite3"), AssetStore(tmp_path / "non_eval_assets"))
    repo.initialize()
    cfg = make_synthetic_qwen_configuration()
    fake_http = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(500)))
    from scholarlens.phase6c5_composition import build_evaluation_registration

    client, registration = build_evaluation_registration(cfg, http_client=fake_http)
    scheduler = ResearchInferenceScheduler(
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        registrations=(registration,),
        rate_limits={"groq": ProviderRateLimit(window_seconds=60.0, max_requests=2, max_reserved_tokens=5000)},
        dispatch_enabled=False,
        clock=lambda: 0.0,
    )
    assert scheduler.pilot_budget is None
    assert scheduler.provider_rate_limits("groq") == (
        ProviderRateLimit(window_seconds=60.0, max_requests=2, max_reserved_tokens=5000),
    )
    asyncio.run(client.aclose())


def test_f01_failed_reconciliation_blocks_shared_dispatch_across_workspaces_until_recovered(tmp_path, monkeypatch):
    repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path)
    clock_now = [100.0]
    calls: list[dict] = []

    async def fast_sleep(seconds: float) -> None:
        clock_now[0] += max(0.0, seconds)

    composed = compose_multi_workspace_runtime(
        experiment_id="f01-global-readiness",
        benchmark=benchmark,
        provider_config=make_synthetic_qwen_configuration(),
        pilot_budget=make_synthetic_pilot_budget(max_requests=20, max_reserved_tokens=200_000),
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        sleep=fast_sleep,
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    ws_a = GROUP_WORKSPACES["A"]
    ws_b = GROUP_WORKSPACES["B"]
    pilot = {c["case_id"]: c for c in select_pilot_cases(benchmark)}
    store = ExperimentStore(
        tmp_path / "run",
        benchmark=benchmark,
        configuration=composed.experiment_configuration,
        experiment_id="f01-global-readiness",
    )
    runner = ExperimentRunner(benchmark, store, composed.boundary)

    # 1. Recover ws_a and run TXT-01 A & B successfully
    composed.scheduler.recover_operations(ws_a)
    assert asyncio.run(runner.run((pilot["TXT-01"],), ("A", "B")))[0]["state"] == "completed"
    calls_before_fault = len(calls)

    # Authorize another Config A op on ws_a before injecting fault so pending ops exist cleanly
    clock_now[0] += 61.0
    task_a2 = EvaluationTaskContract(
        kind="qa", task=pilot["ANA-01"]["model_facing_input"]["task"], paper_scope=("P02",), task_scope="Answer concisely."
    )
    req_a2 = make_evaluation_request(task_a2, composed.provider_config.to_inference_settings())
    payload_a2 = composed.registration.prepare_payload(req_a2)
    acc_a2 = account_payload(
        request_identity=req_a2.request_identity,
        payload=payload_a2,
        profile=composed.registration.capability_profile,
        policy=composed.registration.accounting_policy,
    )
    from scholarlens.core.accounting import accounting_identity as acc_id_fn

    auth_a2 = EvaluationNoEvidenceAuthorization(
        operation_id="op-a2-preauth",
        workspace_id=ws_a,
        provider_id="groq",
        model_id=composed.provider_config.model_id,
        client_configuration_identity=composed.registration.configuration_identity,
        capability_profile_identity=composed.registration.capability_profile.identity,
        accounting_policy_identity=composed.registration.accounting_policy.identity,
        task_contract_identity=req_a2.task_contract_identity,
        request_identity=req_a2.request_identity,
        payload_identity=payload_a2.payload_identity,
        accounting_identity=acc_id_fn(acc_a2),
        max_request_attempts=1,
        max_reserved_tokens=acc_a2.total_token_reservation,
        expires_at=1_800_000_000.0,
        experiment_id="f01-global-readiness",
        budget_identity=composed.budget_binding.budget_identity,
    )
    op_a2 = asyncio.run(composed.scheduler.authorize_no_evidence(authorization=auth_a2, request=req_a2))

    # 2. Inject failure in cumulative reconciliation during already-claimed recover_operations(ws_b)
    orig_reconcile = composed.budget_enforcer.reconcile

    def failing_reconcile(*_args, **_kwargs):
        raise RuntimeError("injected cumulative reconciliation outage")

    monkeypatch.setattr(composed.budget_enforcer, "reconcile", failing_reconcile)
    with pytest.raises(RuntimeError, match="injected cumulative reconciliation outage"):
        composed.scheduler.recover_operations(ws_b)

    # Shared readiness MUST be invalidated across ALL workspaces (even previously recovered ws_a)
    assert composed.scheduler._executor_claimed is True
    assert composed.scheduler._pilot_budget_ready is False
    assert ws_b not in composed.scheduler._recovered_workspaces
    assert ws_a not in composed.scheduler._recovered_workspaces

    # Both Config A (ws_a) and Config B (ws_a/ws_b) fail closed before transport while reconciliation stays unhealthy
    with pytest.raises(RuntimeError, match="injected cumulative reconciliation outage"):
        asyncio.run(composed.scheduler.dispatch_no_evidence(operation_id=op_a2, request=req_a2))
    out_b = asyncio.run(runner.run((pilot["UNA-03"],), ("B",)))[0]
    assert out_b["state"] == "failed"
    assert len(calls) == calls_before_fault

    # Existing/pending permit cannot bypass invalidated recovery state either
    assert composed.scheduler._consume_approval(
        __import__("scholarlens.core.research_scheduler", fromlist=["DispatchApproval"]).DispatchApproval(
            composed.scheduler._scheduler_id,
            composed.registration.configuration_identity,
            op_a2,
            req_a2.request_identity,
            req_a2.payload_identity,
            acc_id_fn(acc_a2),
            "perm-bypass-check",
            lambda _a: False,
            _seal=composed.scheduler._approval_seal,
        )
    ) is False

    # 3. Heal reconciliation fault -> recover restores readiness across both workspaces cleanly
    monkeypatch.setattr(composed.budget_enforcer, "reconcile", orig_reconcile)
    composed.scheduler.recover_operations(ws_a)
    composed.scheduler.recover_operations(ws_b)
    assert composed.scheduler._pilot_budget_ready is True
    resp_a2 = asyncio.run(composed.scheduler.dispatch_no_evidence(operation_id=op_a2, request=req_a2))
    assert resp_a2.request_identity == req_a2.request_identity
    clock_now[0] += 61.0
    assert asyncio.run(runner.run((pilot["TBL-03"],), ("B",)))[0]["state"] == "completed"
    asyncio.run(composed.aclose())


def test_f02_authoritative_experiment_ownership_rejects_foreign_and_unowned_attempts(tmp_path):
    benchmark_repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path / "base")
    config = make_synthetic_qwen_configuration()
    pilot = {c["case_id"]: c for c in select_pilot_cases(benchmark)}

    # 1. Pre-existing unrelated/unowned Configuration A attempt in sidecar rejects pilot initialization
    repo1, _, text1, multi1, bindings1 = _build_synthetic_multi_workspace_corpus(tmp_path / "foreign_a")
    sidecar_path = repo1.database.path.with_name(repo1.database.path.name + ".evaluation-inference.sqlite3")
    from scholarlens.storage.evaluation_inference import EvaluationInferenceStore

    pre_store = EvaluationInferenceStore(sidecar_path)
    task = EvaluationTaskContract(kind="qa", task="Legacy?", paper_scope=("P01",), task_scope="Scope.")
    req = make_evaluation_request(task, config.to_inference_settings())
    payload = account_payload(
        request_identity=req.request_identity,
        payload=__import__("scholarlens.adapters.groq", fromlist=["prepare_groq_payload"]).prepare_groq_payload(
            req, config.to_groq_config(api_key="synthetic-key")
        ),
        profile=config.capability_profile,
        policy=config.accounting_policy,
    )
    from scholarlens.core.accounting import accounting_identity as acc_id_fn

    legacy_auth = EvaluationNoEvidenceAuthorization(
        operation_id="legacy-op",
        workspace_id=GROUP_WORKSPACES["A"],
        provider_id="groq",
        model_id=config.model_id,
        client_configuration_identity=__import__("scholarlens.adapters.groq", fromlist=["groq_configuration_identity"]).groq_configuration_identity(config.to_groq_config(api_key="synthetic-key")),
        capability_profile_identity=config.capability_profile.identity,
        accounting_policy_identity=config.accounting_policy.identity,
        task_contract_identity=req.task_contract_identity,
        request_identity=req.request_identity,
        payload_identity=req.payload_identity,
        accounting_identity=acc_id_fn(payload),
        max_request_attempts=1,
        max_reserved_tokens=payload.total_token_reservation,
        expires_at=1_800_000_000.0,
    )
    pre_store.authorize(legacy_auth, req, payload.model_dump(mode="json"), receipt_id="legacy-receipt")
    pre_store.begin_attempt(
        operation_id="legacy-op",
        attempt_identity="legacy-att",
        provider_id="groq",
        accounting_identity=acc_id_fn(payload),
        reserved_tokens=payload.total_token_reservation,
        now_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    with pytest.raises(PilotBudgetConflictError, match="unowned|already exists|existing"):
        compose_multi_workspace_runtime(
            experiment_id="exp-new",
            benchmark=benchmark,
            provider_config=config,
            pilot_budget=make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=100_000),
            repository=repo1,
            consent_provider=_EvaluationTestConsent(),
            workspace_by_group=GROUP_WORKSPACES,
            paper_bindings=bindings1,
            text_only_search=text1,
            multimodal_search=multi1,
            evaluation_store=pre_store,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler([]))),
            dispatch_enabled=True,
        )

    # 2. Active experiment rejects authorizing foreign/unowned Config A op, and rejects unowned B/C/D row in workspace
    repo2, _, text2, multi2, bindings2 = _build_synthetic_multi_workspace_corpus(tmp_path / "foreign_b")
    calls2: list[dict] = []
    comp2 = compose_multi_workspace_runtime(
        experiment_id="exp-owner-1",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=100_000),
        repository=repo2,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=bindings2,
        text_only_search=text2,
        multimodal_search=multi2,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls2))),
        dispatch_enabled=True,
    )
    runner2 = ExperimentRunner(
        benchmark,
        ExperimentStore(tmp_path / "run2", benchmark=benchmark, configuration=comp2.experiment_configuration,
            experiment_id="exp-owner-1"),
        comp2.boundary,
    )
    # Foreign Config A op rejected at scheduler & store gate
    foreign_auth = legacy_auth.model_copy(update={"operation_id": "foreign-op", "experiment_id": "exp-other"})
    with pytest.raises(PilotBudgetConflictError, match="authoritative pilot experiment"):
        asyncio.run(comp2.scheduler.authorize_no_evidence(authorization=foreign_auth, request=req))
    with pytest.raises(PilotBudgetConflictError, match="sidecar experiment ownership"):
        comp2.evaluation_store.authorize(foreign_auth, req, payload.model_dump(mode="json"), receipt_id="foreign-rcpt")

    # Run a valid TXT-01 C attempt first, then inject a foreign ownership / unowned research_attempt in reused Group A
    assert asyncio.run(runner2.run((pilot["XQA-01"],), ("C",)))[0]["state"] == "completed"
    snap_valid = comp2.budget_snapshot()
    assert snap_valid.committed_requests == 1
    asyncio.run(comp2.aclose())

    # Inject foreign-experiment ownership tag on a synthetic attempt row in Group A workspace
    with repo2.database.transaction() as conn:
        op_id = conn.execute("SELECT operation_id FROM research_operations WHERE workspace_id=? LIMIT 1", (GROUP_WORKSPACES["A"],)).fetchone()[0]
        conn.execute("UPDATE evaluation_attempt_ownership SET experiment_id='other-exp' WHERE workspace_id=?", (GROUP_WORKSPACES["A"],))
    with pytest.raises(PilotBudgetConflictError, match="different experiment or budget"):
        compose_multi_workspace_runtime(
            experiment_id="exp-owner-1",
            benchmark=benchmark,
            provider_config=config,
            pilot_budget=make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=100_000),
            repository=repo2,
            consent_provider=_EvaluationTestConsent(),
            workspace_by_group=GROUP_WORKSPACES,
            paper_bindings=bindings2,
            text_only_search=text2,
            multimodal_search=multi2,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler([]))),
            dispatch_enabled=True,
        )

    # Restoring valid ownership tag allows reopening same experiment cleanly preserving charges
    with repo2.database.transaction() as conn:
        conn.execute("UPDATE evaluation_attempt_ownership SET experiment_id='exp-owner-1' WHERE workspace_id=?", (GROUP_WORKSPACES["A"],))
    reopened = compose_multi_workspace_runtime(
        experiment_id="exp-owner-1",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=100_000),
        repository=repo2,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=bindings2,
        text_only_search=text2,
        multimodal_search=multi2,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler([]))),
        dispatch_enabled=True,
    )
    assert reopened.budget_snapshot() == snap_valid
    asyncio.run(reopened.aclose())


def test_f05_paired_store_continuity_missing_replaced_interrupted_and_stale_backups(tmp_path):
    import shutil

    repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path / "pair")
    config = make_synthetic_qwen_configuration()
    clock_now = [100.0]
    calls: list[dict] = []
    budget = make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=100_000)

    comp = compose_multi_workspace_runtime(
        experiment_id="continuity-exp",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=budget,
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    pilot = {c["case_id"]: c for c in select_pilot_cases(benchmark)}
    runner = ExperimentRunner(
        benchmark,
        ExperimentStore(tmp_path / "run_c", benchmark=benchmark, configuration=comp.experiment_configuration, experiment_id="continuity-exp"),
        comp.boundary,
    )
    # Execute Config A #1 and back up sidecar after A#1
    assert asyncio.run(runner.run((pilot["TXT-01"],), ("A",)))[0]["state"] == "completed"
    sidecar_path = comp.evaluation_store.path
    asyncio.run(comp.aclose())
    sidecar_backup_a1 = tmp_path / "sidecar_a1.sqlite3"
    # Checkpoint WAL before copying SQLite file
    with __import__("sqlite3").connect(sidecar_path) as sdb:
        sdb.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    shutil.copy2(sidecar_path, sidecar_backup_a1)

    # Execute Config A #2 and back up App DB after A#2
    clock_now[0] += 61.0
    comp2 = compose_multi_workspace_runtime(
        experiment_id="continuity-exp",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=budget,
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    runner2 = ExperimentRunner(
        benchmark,
        ExperimentStore(tmp_path / "run_c", benchmark=benchmark, configuration=comp2.experiment_configuration, experiment_id="continuity-exp"),
        comp2.boundary,
    )
    assert asyncio.run(runner2.run((pilot["UNA-03"],), ("A",)))[0]["state"] == "completed"
    assert comp2.budget_snapshot().committed_requests == 2
    asyncio.run(comp2.aclose())

    app_backup_a2 = tmp_path / "app_a2.sqlite3"
    sidecar_backup_a2 = tmp_path / "sidecar_a2.sqlite3"
    with repo.database.connection() as adb:
        adb.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    shutil.copy2(repo.database.path, app_backup_a2)
    with __import__("sqlite3").connect(sidecar_path) as sdb:
        sdb.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    shutil.copy2(sidecar_path, sidecar_backup_a2)

    # 1. Missing sidecar (deleted) fails closed
    for p in (sidecar_path, sidecar_path.with_name(sidecar_path.name + "-wal"), sidecar_path.with_name(sidecar_path.name + "-shm")):
        if p.exists():
            p.unlink()
    with pytest.raises(PilotBudgetConflictError, match="missing or ambiguous|missing"):
        compose_multi_workspace_runtime(
            experiment_id="continuity-exp",
            benchmark=benchmark,
            provider_config=config,
            pilot_budget=budget,
            repository=repo,
            consent_provider=_EvaluationTestConsent(),
            workspace_by_group=GROUP_WORKSPACES,
            paper_bindings=paper_bindings,
            text_only_search=text_search,
            multimodal_search=multi_search,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler([]))),
            dispatch_enabled=True,
        )

    # 2. Asymmetric stale-backup restore of Sidecar (A#1 sidecar paired with A#2 App DB) fails closed!
    shutil.copy2(sidecar_backup_a1, sidecar_path)
    with pytest.raises(PilotBudgetConflictError, match="stale backup|missing mirrored"):
        compose_multi_workspace_runtime(
            experiment_id="continuity-exp",
            benchmark=benchmark,
            provider_config=config,
            pilot_budget=budget,
            repository=repo,
            consent_provider=_EvaluationTestConsent(),
            workspace_by_group=GROUP_WORKSPACES,
            paper_bindings=paper_bindings,
            text_only_search=text_search,
            multimodal_search=multi_search,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler([]))),
            dispatch_enabled=True,
        )

    # 3. Replaced sidecar (unrelated store_identity even with same experiment_id/budget_identity) fails closed!
    from scholarlens.storage.evaluation_inference import EvaluationInferenceStore

    for p in (sidecar_path, sidecar_path.with_name(sidecar_path.name + "-wal"), sidecar_path.with_name(sidecar_path.name + "-shm")):
        if p.exists():
            p.unlink()
    impostor_store = EvaluationInferenceStore(sidecar_path)
    impostor_store.initialize_pilot_ownership_and_budget(
        store_identity="9" * 64,
        binding=comp2.budget_binding,
    )
    with pytest.raises(PilotBudgetConflictError, match="conflicts with paired application store"):
        compose_multi_workspace_runtime(
            experiment_id="continuity-exp",
            benchmark=benchmark,
            provider_config=config,
            pilot_budget=budget,
            repository=repo,
            consent_provider=_EvaluationTestConsent(),
            workspace_by_group=GROUP_WORKSPACES,
            paper_bindings=paper_bindings,
            text_only_search=text_search,
            multimodal_search=multi_search,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler([]))),
            dispatch_enabled=True,
        )

    # Restore matching A#2 sidecar -> works cleanly, now test B/C/D and App DB stale-backup detection
    for p in (sidecar_path, sidecar_path.with_name(sidecar_path.name + "-wal"), sidecar_path.with_name(sidecar_path.name + "-shm")):
        if p.exists():
            p.unlink()
    shutil.copy2(sidecar_backup_a2, sidecar_path)
    clock_now[0] += 61.0
    comp3 = compose_multi_workspace_runtime(
        experiment_id="continuity-exp",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=budget,
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    runner3 = ExperimentRunner(
        benchmark,
        ExperimentStore(tmp_path / "run_c", benchmark=benchmark, configuration=comp3.experiment_configuration, experiment_id="continuity-exp"),
        comp3.boundary,
    )
    assert asyncio.run(runner3.run((pilot["UNA-03"],), ("B",)))[0]["state"] == "completed"
    asyncio.run(comp3.aclose())

    # Restore older App DB backup (from A#2 before TXT-01 B ran) paired with newer Sidecar (has TXT-01 B charge) -> FAILS CLOSED!
    for p in (repo.database.path.with_name(repo.database.path.name + "-wal"), repo.database.path.with_name(repo.database.path.name + "-shm")):
        if p.exists():
            p.unlink()
    shutil.copy2(app_backup_a2, repo.database.path)
    with pytest.raises(PilotBudgetConflictError, match="missing previously charged B/C/D attempt"):
        compose_multi_workspace_runtime(
            experiment_id="continuity-exp",
            benchmark=benchmark,
            provider_config=config,
            pilot_budget=budget,
            repository=repo,
            consent_provider=_EvaluationTestConsent(),
            workspace_by_group=GROUP_WORKSPACES,
            paper_bindings=paper_bindings,
            text_only_search=text_search,
            multimodal_search=multi_search,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler([]))),
            dispatch_enabled=True,
        )

    # 4. Interrupted initialization (pairing_state='initializing' with empty sidecar) fails closed
    repo_init, _, text_i, multi_i, bindings_i = _build_synthetic_multi_workspace_corpus(tmp_path / "interrupted_init")
    persistence_i = ResearchPersistence(repo_init)
    persistence_i.begin_paired_store_init(
        experiment_id="init-crash",
        budget_identity=comp3.budget_binding.budget_identity,
        sidecar_store_identity="7" * 64,
        pilot_workspaces=sorted(GROUP_WORKSPACES.values()),
        now_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    with pytest.raises(PilotBudgetConflictError, match="interrupted before completion"):
        compose_multi_workspace_runtime(
            experiment_id="init-crash",
            benchmark=benchmark,
            provider_config=config,
            pilot_budget=budget,
            repository=repo_init,
            consent_provider=_EvaluationTestConsent(),
            workspace_by_group=GROUP_WORKSPACES,
            paper_bindings=bindings_i,
            text_only_search=text_i,
            multimodal_search=multi_i,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler([]))),
            dispatch_enabled=True,
        )


def test_f03_split_commit_interruption_and_rollback_failures(tmp_path, monkeypatch):
    benchmark_repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path)
    config = make_synthetic_qwen_configuration()
    budget = make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=100_000)
    clock_now = [100.0]
    calls: list[dict] = []

    comp = compose_multi_workspace_runtime(
        experiment_id="f03-split",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=budget,
        repository=benchmark_repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    pilot = {c["case_id"]: c for c in select_pilot_cases(benchmark)}
    ws_a = GROUP_WORKSPACES["A"]
    ws_b = GROUP_WORKSPACES["B"]

    # Scenario A & C: Inject cumulative reservation failure AFTER checkpoint_dispatch_start
    # AND make abort_unattempted_dispatch fail so split-commit persisted attempt exists without sidecar charge or transport.
    monkeypatch.setattr(
        comp.budget_enforcer,
        "reserve_charge",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("simulated sidecar write crash")),
    )
    orig_abort = comp.scheduler._persistence.abort_unattempted_dispatch
    monkeypatch.setattr(
        comp.scheduler._persistence,
        "abort_unattempted_dispatch",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("simulated abort failure")),
    )
    store = ExperimentStore(
        tmp_path / "run_f03",
        benchmark=benchmark,
        configuration=comp.experiment_configuration,
        experiment_id="f03-split",
    )
    runner = ExperimentRunner(benchmark, store, comp.boundary)
    out_c = asyncio.run(runner.run((pilot["XQA-01"],), ("C",)))[0]
    assert out_c["state"] in {"failed", "unknown"}
    assert len(calls) == 0  # Transport NEVER invoked!
    # Shared dispatch readiness is immediately invalidated across ALL workspaces!
    assert comp.scheduler._pilot_budget_ready is False
    assert not comp.scheduler._recovered_workspaces

    # While unhealthy or unrecovered, another workspace cannot spend against incomplete accounting if recovery hasn't succeeded
    monkeypatch.setattr(comp.scheduler._persistence, "abort_unattempted_dispatch", orig_abort)
    # Also simulate split-commit state directly across scheduler restart (no sidecar charge yet, attempt in research_attempts)
    with benchmark_repo.database.connection() as conn:
        assert conn.execute("SELECT count(*) FROM research_attempts WHERE workspace_id=?", (ws_a,)).fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM research_provider_quota_events").fetchone()[0] == 1
    assert comp.budget_snapshot().committed_requests == 0  # Split state: not charged in sidecar yet!
    asyncio.run(comp.aclose())

    # Restart scheduler -> real production recovery claims executor, marks interrupted/split attempt unknown,
    # and reconciles EXACTLY ONCE into evaluation_pilot_budget_charges!
    clock_now[0] += 61.0
    comp_rec = compose_multi_workspace_runtime(
        experiment_id="f03-split",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=budget,
        repository=benchmark_repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    comp_rec.scheduler.recover_operations(ws_a)
    snap_after_split = comp_rec.budget_snapshot(reconcile=True)
    snap_repeat = comp_rec.budget_snapshot(reconcile=True)
    assert snap_after_split == snap_repeat
    assert snap_after_split.committed_requests == 1
    assert snap_after_split.unknown_outcome_attempts == 1
    assert snap_after_split.committed_reserved_tokens > 4096
    assert len(calls) == 0

    # Re-running the interrupted TXT-01 C operation stays blocked (unknown) and never retries transport
    runner_rec = ExperimentRunner(benchmark, store, comp_rec.boundary)
    # Prepare fresh handle for TXT-01 C (prior failed state wasn't completed) -> must see existing attempt or not double-charge
    # Specifically verify scheduler operation state is outcome_unknown
    with benchmark_repo.database.connection() as conn:
        op_state = conn.execute("SELECT state FROM research_operation_state WHERE workspace_id=?", (ws_a,)).fetchone()[0]
    assert op_state == "outcome_unknown"

    # Scenario D: Inject failure in record_pilot_budget_outcome AFTER checkpoint_dispatch_completion succeeds on ws_b!
    orig_record_outcome = comp_rec.budget_enforcer.record_outcome
    monkeypatch.setattr(
        comp_rec.budget_enforcer,
        "record_outcome",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("simulated split-outcome crash")),
    )
    out_b = asyncio.run(runner_rec.run((pilot["UNA-03"],), ("B",)))[0]
    assert out_b["state"] == "failed"
    assert len(calls) == 1  # Transport ran for UNA-03 B and checkpoint_dispatch_completion committed
    # Invalidate readiness was triggered cleanly when record_outcome crashed!
    assert comp_rec.scheduler._pilot_budget_ready is False
    # Charge row in sidecar still retained its committed reservation conservatively!
    assert comp_rec.budget_snapshot().committed_requests == 2

    # Restore record_outcome -> next recovery reconciles completed UNA-03 B cleanly without double charging
    monkeypatch.setattr(comp_rec.budget_enforcer, "record_outcome", orig_record_outcome)
    comp_rec.scheduler.recover_operations(ws_b)
    snap_final = comp_rec.budget_snapshot()
    assert snap_final.committed_requests == 2
    assert snap_final.completed_attempts == 1
    assert snap_final.unknown_outcome_attempts == 1
    assert snap_final.known_actual_total_tokens == 160
    asyncio.run(comp_rec.aclose())


def test_f04_unused_charge_release_api_removed():
    from scholarlens.storage.evaluation_inference import EvaluationInferenceStore

    assert not hasattr(EvaluationInferenceStore, "release_unattempted_pilot_charge")


def test_f06_aggregate_quota_and_cooldown_wait_deadline(tmp_path):
    repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path)
    config = make_synthetic_qwen_configuration()
    clock_now = [100.0]
    sleeps: list[float] = []
    calls: list[dict] = []

    async def recording_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock_now[0] += max(0.0, seconds)

    # Custom tight ceiling so 1 request fits per 90s window -> sequential waits easy to verify against 120s aggregate limit
    tight_window = ProviderRateLimit(window_seconds=90.0, max_requests=1, max_reserved_tokens=10_000)
    comp = compose_multi_workspace_runtime(
        experiment_id="f06-wait-cap",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=make_synthetic_pilot_budget(max_requests=20, max_reserved_tokens=200_000),
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        rate_limits={"groq": tight_window},
        max_quota_wait_seconds=120.0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        sleep=recording_sleep,
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    pilot = {c["case_id"]: c for c in select_pilot_cases(benchmark)}
    store = ExperimentStore(
        tmp_path / "run_f06",
        benchmark=benchmark,
        configuration=comp.experiment_configuration,
        experiment_id="f06-wait-cap",
    )
    runner = ExperimentRunner(benchmark, store, comp.boundary)

    # 1. Dispatch TXT-01 B -> records event at t=100.0 (window active until t=190.0 -> 90s wait)
    assert asyncio.run(runner.run((pilot["TBL-03"],), ("B",)))[0]["state"] == "completed"
    # Set cooldown until t=175.0 (75s wait from t=100.0). Aggregate wait (75s cooldown -> t=175.0 + remaining 15s quota -> t=190.0) = 90s <= 120s -> succeeds!
    comp.scheduler._cooldown_until["groq"] = clock_now[0] + 75.0
    sleeps.clear()
    assert asyncio.run(runner.run((pilot["UNA-03"],), ("B",)))[0]["state"] == "completed"
    assert sum(sleeps) == pytest.approx(90.0, abs=1e-6)
    assert len(sleeps) == 2

    # 2. Now at t=190.0 (latest event at t=190.0 -> quota full until t=280.0 = 90s),
    # PLUS cooldown of 70s (expires at t=260.0 -> remaining quota wait at t=260 is 20s -> WAIT: make cooldown 75s AND window wait still 90s?
    # Set cooldown = 55s -> sleeps 55s (remaining aggregate allowance = 120 - 55 = 65s).
    # Then quota wait left at t=245.0: wait = 280 - 245 = 35s <= 65s if cooldown was 55s;
    # To make cumulative cooldown + quota exceed 120s sequentially:
    # Make tight_window2? Or simply set cooldown to 50s while quota window still needs 85s -> actually cooldown sleeps 50s (now t=240), remaining allowance=70s, remaining quota wait=40s!
    # Wait: if we advance clock only during sleep or inject a second cooldown / quota window where remaining quota wait AFTER cooldown > remaining_allowance:
    # Example: latest event at t=190.0, quota window is 90s; instead bump event timestamp artificially to now+10 or use two waits totaling >120s:
    # Let cooldown = 70s when window expires in 140s? Wait: 90s window never exceeds 120s alone, EXCEPT if we extend _cooldown_until again or test 70s cooldown + 60s window after 2 waits!)
    # Let's place an event at t=260.0 (60s from now? No, at t=260 quota waits 90s -> wait until 350 = 160s > 120s).
    # First sleep cooldown 60s (<=120), then during sleep advance _events with a simulated concurrent event? Even cleaner:
    # Set _cooldown_until = t + 65.0, AND _events[-1] = (t + 60.0, ...) -> wait: cooldown sleeps 65s (now t+65), remaining allowance = 55s; remaining window wait = 85s > 55s -> MUST FAIL WITHOUT SLEEPING 85s!)
    comp.scheduler._events["groq"] = [(clock_now[0] + 60.0, 4500, "sim-other")]
    comp.scheduler._cooldown_until["groq"] = clock_now[0] + 65.0
    sleeps.clear()
    snap_before_cap = comp.budget_snapshot()
    calls_before_cap = len(calls)
    out_capped = asyncio.run(runner.run((pilot["XQA-01"],), ("B",)))[0]
    assert out_capped["state"] == "failed"
    assert "QuotaError" in json.dumps(out_capped)
    # Cooldown slept 65s, then quota check noticed 85s > remaining 55s allowance and raised immediately without sleeping 85s!
    assert sleeps == [pytest.approx(65.0)]
    assert len(calls) == calls_before_cap
    assert comp.budget_snapshot() == snap_before_cap  # Zero cumulative budget consumed!

    # 3. Configuration A preserves immediate quota deferral without waiting on quota windows
    sleeps.clear()
    comp.scheduler._events["groq"] = [(clock_now[0], 4500, "sim-a")]
    comp.scheduler._cooldown_until["groq"] = 0.0
    with pytest.raises(QuotaError, match="provider_quota_unavailable_for_evaluation"):
        asyncio.run(runner.run((pilot["TXT-01"],), ("A",)))
    assert sleeps == []
    assert comp.budget_snapshot() == snap_before_cap
    asyncio.run(comp.aclose())


def test_concurrent_reservations_cannot_overspend_cumulative_budget(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path)
    config = make_synthetic_qwen_configuration()
    comp = compose_multi_workspace_runtime(
        experiment_id="concurrent-cap",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=make_synthetic_pilot_budget(max_requests=1, max_reserved_tokens=20_000),
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler([]))),
        dispatch_enabled=True,
    )
    # 1. Competing scheduler cannot acquire executor lease while first scheduler owns it
    from scholarlens.storage.research import ResearchPersistenceConflict

    comp.scheduler.recover_operations(GROUP_WORKSPACES["A"])
    competing = compose_multi_workspace_runtime(
        experiment_id="concurrent-cap",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=make_synthetic_pilot_budget(max_requests=1, max_reserved_tokens=20_000),
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler([]))),
        dispatch_enabled=True,
    )
    with pytest.raises(ResearchPersistenceConflict, match="another live local scheduler owns this repository"):
        competing.scheduler.recover_operations(GROUP_WORKSPACES["A"])
    asyncio.run(competing.client.aclose())
    asyncio.run(comp.aclose())
    binding = comp.budget_binding
    store = comp.evaluation_store

    # Compete 8 concurrent transactional reserve_pilot_budget_charge writers for the final 1 request slot
    def attempt_reserve(idx: int) -> str:
        try:
            store.reserve_pilot_budget_charge(
                budget_identity=binding.budget_identity,
                attempt_identity=f"conc-att-{idx}",
                workspace_id=GROUP_WORKSPACES["A"],
                operation_id=f"conc-op-{idx}",
                stage_id="generation",
                reserved_tokens=4_500,
                now_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
            )
            return "reserved"
        except PilotBudgetExhaustedError:
            return "exhausted"

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(attempt_reserve, range(8)))
    assert results.count("reserved") == 1
    assert results.count("exhausted") == 7
    snap = store.pilot_budget_snapshot(binding.budget_identity)
    assert snap.committed_requests == 1
    assert snap.committed_reserved_tokens == 4_500
    assert snap.remaining_requests == 0


def test_exhausted_recovered_budget_preserves_overspend_and_blocks_dispatch(tmp_path):
    repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path)
    config = make_synthetic_qwen_configuration()
    clock_now = [100.0]
    calls: list[dict] = []

    async def fast_sleep(seconds: float) -> None:
        clock_now[0] += max(0.0, seconds)

    # Ceiling is 2 requests, run 2 legitimate attempts first
    budget = make_synthetic_pilot_budget(max_requests=2, max_reserved_tokens=50_000)
    comp = compose_multi_workspace_runtime(
        experiment_id="overspend-rec",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=budget,
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        sleep=fast_sleep,
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    pilot = {c["case_id"]: c for c in select_pilot_cases(benchmark)}
    store = ExperimentStore(
        tmp_path / "run_over",
        benchmark=benchmark,
        configuration=comp.experiment_configuration,
        experiment_id="overspend-rec",
    )
    runner = ExperimentRunner(benchmark, store, comp.boundary)
    assert asyncio.run(runner.run((pilot["TXT-01"],), ("A", "B")))[0]["state"] == "completed"
    assert comp.budget_snapshot().committed_requests == 2
    asyncio.run(comp.aclose())

    # Inject a 3rd owned attempt into Config A store/App DB (simulating crash-recovery overspend > max_requests=2)
    with repo.database.connection() as conn:
        op_id = conn.execute("SELECT operation_id FROM research_operations WHERE workspace_id=? LIMIT 1", (GROUP_WORKSPACES["A"],)).fetchone()[0]
    # Authorize a valid second Config A op directly at evaluation_store & mirror row, creating 3rd committed charge across reconcile
    task_x = EvaluationTaskContract(kind="qa", task=pilot["UNA-03"]["model_facing_input"]["task"], paper_scope=("P04",), task_scope="Scope.")
    req_x = make_evaluation_request(task_x, config.to_inference_settings())
    payload_x = comp.registration.prepare_payload(req_x)
    acc_x = account_payload(
        request_identity=req_x.request_identity,
        payload=payload_x,
        profile=config.capability_profile,
        policy=config.accounting_policy,
    )
    from scholarlens.core.accounting import accounting_identity as acc_id_fn

    auth_x = EvaluationNoEvidenceAuthorization(
        operation_id="extra-over-op",
        workspace_id=GROUP_WORKSPACES["B"],
        provider_id="groq",
        model_id=config.model_id,
        client_configuration_identity=comp.registration.configuration_identity,
        capability_profile_identity=config.capability_profile.identity,
        accounting_policy_identity=config.accounting_policy.identity,
        task_contract_identity=req_x.task_contract_identity,
        request_identity=req_x.request_identity,
        payload_identity=payload_x.payload_identity,
        accounting_identity=acc_id_fn(acc_x),
        max_request_attempts=1,
        max_reserved_tokens=acc_x.total_token_reservation,
        expires_at=1_800_000_000.0,
        experiment_id="overspend-rec",
        budget_identity=comp.budget_binding.budget_identity,
    )
    comp.evaluation_store.authorize(auth_x, req_x, acc_x.model_dump(mode="json"), receipt_id="extra-rcpt")
    # Pass budget_identity=None so raw attempt enters store without pre-check, stamping a_sequence via SQL to simulate historical overspend
    comp.evaluation_store.begin_attempt(
        operation_id="extra-over-op",
        attempt_identity="extra-over-att",
        provider_id="groq",
        accounting_identity=acc_id_fn(acc_x),
        reserved_tokens=acc_x.total_token_reservation,
        now_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    clock_now[0] += 86_405.0
    comp_rec = compose_multi_workspace_runtime(
        experiment_id="overspend-rec",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=budget,
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    snap = comp_rec.budget_snapshot()
    # Historical overspend (3 > 2) is preserved conservatively and NEVER discarded!
    assert snap.committed_requests == 3
    assert snap.remaining_requests == 0
    calls_before = len(calls)
    with pytest.raises(PilotBudgetExhaustedError, match="request budget exhausted"):
        asyncio.run(
            ExperimentRunner(benchmark, store, comp_rec.boundary).run((pilot["UNA-03"],), ("A",))
        )
    assert len(calls) == calls_before
    asyncio.run(comp_rec.aclose())


def test_f01_application_completion_checkpoint_failure_invalidates_shared_readiness(tmp_path, monkeypatch):
    repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path)
    config = make_synthetic_qwen_configuration()
    clock_now = [100.0]
    calls: list[dict] = []

    async def fast_sleep(seconds: float) -> None:
        clock_now[0] += max(0.0, seconds)

    comp = compose_multi_workspace_runtime(
        experiment_id="f01-completion-fail",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=100_000),
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        sleep=fast_sleep,
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    store = ExperimentStore(
        tmp_path / "run_f01_comp",
        benchmark=benchmark,
        configuration=comp.experiment_configuration,
        experiment_id="f01-completion-fail",
    )
    runner = ExperimentRunner(benchmark, store, comp.boundary)
    ws_a = GROUP_WORKSPACES["A"]
    ws_b = GROUP_WORKSPACES["B"]
    pilot = {c["case_id"]: c for c in select_pilot_cases(benchmark)}

    # 1. Successful initial recovery of multiple pilot workspaces
    comp.scheduler.recover_operations(ws_a)
    comp.scheduler.recover_operations(ws_b)
    assert comp.scheduler._executor_claimed is True
    assert comp.scheduler._pilot_budget_ready is True
    assert ws_a in comp.scheduler._recovered_workspaces
    assert ws_b in comp.scheduler._recovered_workspaces

    # Pre-authorize a Config A operation in ws_b so we can probe blocked A dispatch pre-recovery
    task_a = EvaluationTaskContract(
        kind="qa", task=pilot["UNA-03"]["model_facing_input"]["task"], paper_scope=("P04",), task_scope="Answer concisely."
    )
    req_a = make_evaluation_request(task_a, config.to_inference_settings())
    payload_a = comp.registration.prepare_payload(req_a)
    acc_a = account_payload(
        request_identity=req_a.request_identity,
        payload=payload_a,
        profile=config.capability_profile,
        policy=config.accounting_policy,
    )
    from scholarlens.core.accounting import accounting_identity as acc_id_fn

    auth_a = EvaluationNoEvidenceAuthorization(
        operation_id="f01-comp-fail-op-a",
        workspace_id=ws_b,
        provider_id="groq",
        model_id=config.model_id,
        client_configuration_identity=comp.registration.configuration_identity,
        capability_profile_identity=config.capability_profile.identity,
        accounting_policy_identity=config.accounting_policy.identity,
        task_contract_identity=req_a.task_contract_identity,
        request_identity=req_a.request_identity,
        payload_identity=payload_a.payload_identity,
        accounting_identity=acc_id_fn(acc_a),
        max_request_attempts=1,
        max_reserved_tokens=acc_a.total_token_reservation,
        expires_at=1_800_000_000.0,
        experiment_id="f01-completion-fail",
        budget_identity=comp.budget_binding.budget_identity,
    )
    op_a = asyncio.run(comp.scheduler.authorize_no_evidence(authorization=auth_a, request=req_a))

    # 2 & 3. Inject failure of application-side checkpoint_dispatch_completion() after transport on Config B (ws_a)
    orig_checkpoint_completion = comp.scheduler._persistence.checkpoint_dispatch_completion
    fail_once = [True]

    def failing_checkpoint_completion(*args, **kwargs):
        if fail_once[0]:
            fail_once[0] = False
            raise RuntimeError("injected application completion checkpoint failure")
        return orig_checkpoint_completion(*args, **kwargs)

    monkeypatch.setattr(comp.scheduler._persistence, "checkpoint_dispatch_completion", failing_checkpoint_completion)

    out = asyncio.run(runner.run((pilot["XQA-01"],), ("B",)))[0]
    assert fail_once[0] is False
    assert out["state"] == "unknown"

    # 2. Transport executed once and cumulative reservation is committed
    assert len(calls) == 1
    snap_after_fault = comp.budget_snapshot()
    assert snap_after_fault.committed_requests == 1
    assert snap_after_fault.committed_reserved_tokens > 0
    reserved_tokens_first = snap_after_fault.committed_reserved_tokens

    # 4. Affected operation is conservatively classified as unknown
    with repo.database.connection() as conn:
        op_rows = conn.execute(
            "SELECT operation_id, state FROM research_operation_state WHERE workspace_id=?",
            (ws_a,),
        ).fetchall()
        att_rows = conn.execute(
            "SELECT att.attempt_id, outc.outcome FROM research_attempts att "
            "LEFT JOIN research_attempt_outcomes outc ON outc.workspace_id=att.workspace_id AND outc.attempt_id=att.attempt_id "
            "WHERE att.workspace_id=?",
            (ws_a,),
        ).fetchall()
    assert len(op_rows) == 1
    b_op_id = op_rows[0][0]
    assert comp.scheduler._operations[b_op_id].state == "outcome_unknown"
    assert comp.scheduler._operations[b_op_id].remote_outcome_unknown is True
    assert len(att_rows) == 1
    assert att_rows[0][1] is None  # Completion outcome never committed to App DB

    # 5, 6 & 7. Cumulative reservation stays charged; _pilot_budget_ready is False; ALL workspaces invalidated
    assert comp.budget_snapshot().committed_requests == 1
    assert comp.budget_snapshot().committed_reserved_tokens == reserved_tokens_first
    assert comp.scheduler._pilot_budget_ready is False
    assert ws_a not in comp.scheduler._recovered_workspaces
    assert ws_b not in comp.scheduler._recovered_workspaces

    # 8. Further Config A and B/C/D dispatch cannot reach transport before successful recovery
    with pytest.raises(PermissionError, match="recovery and budget reconciliation required"):
        comp.scheduler._require_pilot_budget_ready(ws_a)
    with pytest.raises(PermissionError, match="recovery and budget reconciliation required"):
        comp.scheduler._require_pilot_budget_ready(ws_b)

    orig_recover = comp.scheduler.recover_operations
    recovery_attempts: list[str] = []

    def blocked_recovery(workspace_id: str):
        recovery_attempts.append(workspace_id)
        raise RuntimeError("recovery not yet completed")

    monkeypatch.setattr(comp.scheduler, "recover_operations", blocked_recovery)
    clock_now[0] += 61.0
    with pytest.raises(RuntimeError, match="recovery not yet completed"):
        asyncio.run(comp.scheduler.dispatch_no_evidence(operation_id=op_a, request=req_a))
    out_blocked_b = asyncio.run(runner.run((pilot["UNA-03"],), ("B",)))[0]
    assert out_blocked_b["state"] == "failed"
    assert out_blocked_b["accounting"]["request_count"] == 0
    assert recovery_attempts == [ws_b, ws_b]
    assert len(calls) == 1  # Zero additional transport calls before successful recovery!

    # 9, 10 & 11. Restore recovery -> reconciles affected attempt once without duplicating/releasing charge; idempotent
    monkeypatch.setattr(comp.scheduler, "recover_operations", orig_recover)
    comp.scheduler.recover_operations(ws_a)
    comp.scheduler.recover_operations(ws_b)
    assert comp.scheduler._pilot_budget_ready is True
    assert ws_a in comp.scheduler._recovered_workspaces
    assert ws_b in comp.scheduler._recovered_workspaces
    assert comp.scheduler._operations[b_op_id].remote_outcome_unknown is True
    assert comp.scheduler._operations[b_op_id].latest_attempt_outcome == "outcome_unknown"
    assert comp.scheduler.attempts_for_operation(b_op_id)[-1].outcome == "outcome_unknown"
    snap_reconciled = comp.budget_snapshot()
    assert snap_reconciled.committed_requests == 1
    assert snap_reconciled.committed_reserved_tokens == reserved_tokens_first

    # Repeated recovery on both workspaces remains idempotent (and after full scheduler reconstruction)
    comp.scheduler.recover_operations(ws_a)
    comp.scheduler.recover_operations(ws_b)
    snap_repeated = comp.budget_snapshot()
    assert snap_repeated.committed_requests == 1
    assert snap_repeated.committed_reserved_tokens == reserved_tokens_first
    asyncio.run(comp.aclose())

    clock_now[0] += 86_405.0
    comp_reopened = compose_multi_workspace_runtime(
        experiment_id="f01-completion-fail",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=100_000),
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls))),
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        sleep=fast_sleep,
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    comp_reopened.scheduler.recover_operations(ws_a)
    comp_reopened.scheduler.recover_operations(ws_b)
    snap_reopened = comp_reopened.budget_snapshot(reconcile=True)
    assert snap_reopened.committed_requests == 1
    assert snap_reopened.committed_reserved_tokens == reserved_tokens_first
    assert comp_reopened.scheduler._operations[b_op_id].remote_outcome_unknown is True
    assert comp_reopened.scheduler._operations[b_op_id].latest_attempt_outcome == "outcome_unknown"
    assert len(calls) == 1
    asyncio.run(comp_reopened.aclose())
