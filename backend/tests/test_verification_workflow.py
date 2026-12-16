import asyncio
import base64
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from scholarlens.adapters.groq import groq_research_registration
from scholarlens.core.accounting import AccountingPolicy, ModelCapabilityProfile
from scholarlens.core.claim_verification import (
    PreparedVerificationBatch,
    VerificationBatchPlan,
    VerificationParentRef,
    VerificationSupplementaryOutcome,
    VerificationSupplementaryPlan,
    VerificationEvidenceAssembly,
    _digest,
    candidates_from_persisted_result,
    plan_verification_batches,
    plan_verification_batches_from_parents,
    _plan_from_reopened,
    _reopen_parents_once,
)
from scholarlens.core.evidence import AssetReference
from scholarlens.core.models import EvidenceRetrievalHit, ResolvedEvidenceHit
from scholarlens.core.research_evidence import CapacityLimits, ResearchScope
from scholarlens.core.research_scheduler import ConsentConfirmation, ProviderRateLimit, ResearchInferenceScheduler
from scholarlens.core.verification_workflow import (
    ClaimVerificationWorkflow,
    VerificationConsentGrant,
    open_saved_verification_claim,
    open_supported_verification_premise,
    verification_stage_id,
    VERIFICATION_PERSISTENCE_FORMAT_VERSION,
    VERIFICATION_RESULT_CONTRACT_VERSION,
    VERIFICATION_SUPPLEMENTARY_RESULT_CONTRACT_VERSION,
    _require_persistence_format,
)
from scholarlens.storage.assets import AssetStore
from scholarlens.storage.database import SQLiteDatabase
from scholarlens.storage.repository import LocalRepository
from scholarlens.storage.research import (
    PersistenceValidationError,
    ResearchPersistence,
    ResearchResultContract,
    ResearchResultDependency,
    ResearchResultProvenance,
    _require_supported_claim_verification_format,
)
from test_claim_verification import (
    _VerificationSearchDouble,
    _add_paper_with_multimodal_evidence,
    _run_analysis_on_repo,
    _run_qa_on_repo,
)
from test_typed_research_inference import _client


class _VerificationConsent:
    """Trusted test consent boundary implementing both scheduler ConsentProvider and verification confirmation."""

    def __init__(self, *, allow: bool = True, corrupt_grant: dict | None = None):
        self.allow = allow
        self.corrupt_grant = corrupt_grant
        self.confirm_calls: list[tuple[str, str]] = []
        self._receipts: dict[str, tuple[str, str, int]] = {}

    async def obtain_consent(self, authorization):
        if not self.allow:
            return None
        key = authorization.identity
        receipt_id = "ver_receipt_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        self._receipts[receipt_id] = (authorization.purpose, key, authorization.max_reserved_tokens)
        return ConsentConfirmation(
            authorization_identity=authorization.identity,
            receipt_id=receipt_id,
        )

    async def confirm_exact_verification(self, plan: VerificationBatchPlan, authorization):
        self.confirm_calls.append((plan.plan_identity, authorization.identity))
        if not self.allow:
            return None
        receipt_id = "ver_receipt_" + hashlib.sha256(authorization.identity.encode("utf-8")).hexdigest()[:24]
        payload = {
            "plan_identity": plan.plan_identity,
            "authorization_identity": authorization.identity,
            "receipt_id": receipt_id,
            "reserved_tokens": plan.total_reserved_tokens,
            "total_requests": plan.total_requests,
        }
        if self.corrupt_grant:
            payload.update(self.corrupt_grant)
        return VerificationConsentGrant(**payload)


def test_current_verification_persistence_format_fixture_and_fail_closed_diagnostic():
    fixture = json.loads(
        (Path(__file__).parent / "fixtures" / "verification_persistence_format_v1.json").read_text()
    )
    assert fixture["persistence_format_version"] == VERIFICATION_PERSISTENCE_FORMAT_VERSION
    assert fixture["result_contracts"] == {
        "citation_only": VERIFICATION_RESULT_CONTRACT_VERSION,
        "supplementary": VERIFICATION_SUPPLEMENTARY_RESULT_CONTRACT_VERSION,
    }
    assert fixture["storage_contracts"]["result_envelope"] == ResearchResultContract.model_fields[
        "contract_version"
    ].default
    assert fixture["storage_contracts"]["result_provenance"] == ResearchResultProvenance.model_fields[
        "contract_version"
    ].default
    assert fixture["internal_contracts"]["assembly"] == VerificationEvidenceAssembly.model_fields[
        "contract_version"
    ].default
    vector = fixture["identity_fixture"]
    assert _digest(vector["value"]) == vector["sha256"]
    _require_persistence_format({"persistence_format_version": fixture["persistence_format_version"]}, "fixture")
    with pytest.raises(ValueError, match="unsupported verification persistence format.*incompatible intermediate"):
        _require_persistence_format({"contract_version": "claim-verification-verdict-v1"}, "saved verdict")
    unsupported_result = ResearchResultContract.build(
        workspace_id="w", operation_id="operation-fixture", stage_id="verification_batch_0",
        manifest_id="a" * 64, transport_outcome="succeeded", application_validation="valid",
        semantic_verification="supported", result={"contract_version": "claim-verification-verdict-v1"},
        created_at_utc=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
    )
    with pytest.raises(PersistenceValidationError, match="cannot qualify as supported premises"):
        _require_supported_claim_verification_format(unsupported_result)


def _mock_groq_registration(
    responder,
    *,
    name: str = "groq",
    model_id: str = "qwen/qwen3.8-27b",
    max_images: int = 20,
    max_image_bytes: int = 1_000_000,
    context_tokens: int = 100_000,
):
    client = _client(responder, model=model_id, max_retries=0)
    profile = ModelCapabilityProfile(
        profile_id=f"verif-{name}",
        version="v1",
        model_id=client.config.model,
        supports_images=True,
        context_tokens=context_tokens,
        max_completion_tokens=client.config.max_completion_tokens,
        max_payload_bytes=2_000_000,
        max_images=max_images,
        max_image_bytes=max_image_bytes,
        max_encoded_image_bytes=2_000_000,
    )
    policy = AccountingPolicy(
        policy_id=f"verif-{name}",
        version="v1",
        text_chars_per_token=4,
        schema_chars_per_token=4,
        visual_tokens_per_image=500,
        framing_tokens_per_message=8,
    )
    return groq_research_registration(client, profile=profile, policy=policy)


def _build_scheduler_and_workflow(
    repo: LocalRepository,
    consent: _VerificationConsent,
    registrations: tuple,
    *,
    dispatch_enabled: bool = True,
    clock=None,
    utc_now=None,
):
    mono_box = [100.0]
    mono = clock or (lambda: mono_box[0])
    now_utc = utc_now or (lambda: datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc))

    async def _advance_sleep(seconds: float) -> None:
        if clock is None:
            mono_box[0] += max(0.0, seconds)
        await asyncio.sleep(0)

    rate_limits = {
        reg.provider_id: ProviderRateLimit(max_requests=50, window_seconds=60, max_reserved_tokens=500_000)
        for reg in registrations
    }
    scheduler = ResearchInferenceScheduler(
        repository=repo,
        consent_provider=consent,
        registrations=registrations,
        rate_limits=rate_limits,
        dispatch_enabled=dispatch_enabled,
        clock=mono,
        sleep=_advance_sleep,
        utc_now=now_utc,
    )
    workflow = ClaimVerificationWorkflow(
        repository=repo,
        scheduler=scheduler,
        consent=consent,
        utc_now=now_utc,
        monotonic=mono,
    )
    return scheduler, workflow


def _groq_json_response(payload: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-ver",
            "model": "qwen/qwen3.8-27b",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": json.dumps(payload, separators=(",", ":"))}}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 40, "total_tokens": 240},
        },
    )


def _new_repo(tmp_path, name: str) -> tuple[LocalRepository, ResearchPersistence]:
    repo = LocalRepository(SQLiteDatabase(tmp_path / f"{name}.sqlite3"), AssetStore(tmp_path / f"{name}_assets"))
    repo.initialize()
    repo.create_workspace("w")
    return repo, ResearchPersistence(repo)


def _default_limits() -> CapacityLimits:
    return CapacityLimits(max_evidence_objects=20, max_representations=30, max_content_bytes=1_000_000)


def _run_simple_analysis(repo: LocalRepository, paper_id: str, *, table_mode: str = "both", empty: bool = False,
                         with_table_crop: bool = True, with_figure: bool = True, with_table_cells: bool = True):
    _doc, _snap, items, bind, cands = _add_paper_with_multimodal_evidence(
        repo, paper_id, with_table_crop=with_table_crop, with_figure=with_figure,
        with_table_cells=with_table_cells
    )
    t1 = items[0]
    table_or_t1 = items[3]
    fig_or_t1 = items[4] if len(items) > 4 else items[0]
    res, _calls = _run_analysis_on_repo(
        repo,
        paper_id=paper_id,
        binding=bind,
        hits_by_group={
            "research_framing": (cands[t1.evidence_id], cands[fig_or_t1.evidence_id]),
            "technical_approach": (cands[t1.evidence_id], cands[table_or_t1.evidence_id]),
            "evaluation_outcomes": (cands[t1.evidence_id],),
        },
        table_mode=table_mode,
        citations_by_field={
            "research_problem": (t1.evidence_id,),
            "research_question": (fig_or_t1.evidence_id,),
            "methodology": (table_or_t1.evidence_id,),
        },
        empty_fields=empty,
    )
    return res, items, bind, cands


def test_verification_workflow_rejects_forged_plan_changed_inputs_and_dispatch_disabled(tmp_path):
    repo, persistence = _new_repo(tmp_path, "exec_guard")
    limits = _default_limits()
    analysis, _items, _bind, _cands = _run_simple_analysis(repo, "p1", table_mode="cells", with_table_crop=False, with_figure=False)
    c1 = candidates_from_persisted_result(persistence, "w", analysis.groups[0].result_id, "structured_analysis")[0]

    calls = []
    reg = _mock_groq_registration(lambda req: (calls.append(req), _groq_json_response({"decisions": []}))[1])
    plan = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (c1,),
        registration=reg, limits=limits, aggregate_token_budget=100_000,
    )

    # 1) Production dispatch disabled refuses dispatch cleanly with zero provider HTTP calls.
    consent = _VerificationConsent()
    _sched_disabled, wf_disabled = _build_scheduler_and_workflow(repo, consent, (reg,), dispatch_enabled=False)
    res_disabled = asyncio.run(wf_disabled.execute(plan, authorization_expires_at=500.0))
    assert res_disabled.status == "execution_failed"
    assert res_disabled.operation_id is not None
    assert calls == []

    # 2) Forged plan with unregistered configuration fails before consent.
    reg2 = _mock_groq_registration(lambda req: (calls.append(req), _groq_json_response({"decisions": []}))[1])
    other_reg = _mock_groq_registration(lambda req: _groq_json_response({"decisions": []}), name="other", context_tokens=64_000)
    other_plan = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (c1,),
        registration=other_reg, limits=limits, aggregate_token_budget=100_000,
    )
    consent2 = _VerificationConsent()
    _sched, wf = _build_scheduler_and_workflow(repo, consent2, (reg2,), dispatch_enabled=True)
    with pytest.raises((PermissionError, ValueError)):
        asyncio.run(wf.execute(other_plan, authorization_expires_at=500.0))
    assert consent2.confirm_calls == []
    assert calls == []

    # 3) Mismatched consent grant cancels without authorizing or dispatching.
    reg3 = _mock_groq_registration(lambda req: (calls.append(req), _groq_json_response({"decisions": []}))[1])
    bad_consent = _VerificationConsent(corrupt_grant={"reserved_tokens": plan.total_reserved_tokens + 1})
    _sched_bad, wf_bad = _build_scheduler_and_workflow(repo, bad_consent, (reg3,), dispatch_enabled=True)
    res_bad = asyncio.run(wf_bad.execute(plan, authorization_expires_at=500.0))
    assert res_bad.status == "cancelled"
    assert res_bad.operation_id is None
    assert calls == []

    # 4) Expired authorization after consent refuses dispatch.
    t = [100.0]

    class _ClockConsent(_VerificationConsent):
        async def confirm_exact_verification(self, plan_arg, authorization_arg):
            grant = await super().confirm_exact_verification(plan_arg, authorization_arg)
            t[0] = 600.0
            return grant

    reg4 = _mock_groq_registration(lambda req: (calls.append(req), _groq_json_response({"decisions": []}))[1])
    exp_consent = _ClockConsent()
    _sched_exp, wf_exp = _build_scheduler_and_workflow(repo, exp_consent, (reg4,), dispatch_enabled=True, clock=lambda: t[0])
    res_exp = asyncio.run(wf_exp.execute(plan, authorization_expires_at=500.0))
    assert res_exp.status == "cancelled" and res_exp.terminal_reason == "expired"
    assert res_exp.operation_id is None
    assert calls == []


def test_verification_workflow_consent_denial_empty_and_prep_failed_plans(tmp_path):
    repo, persistence = _new_repo(tmp_path, "empty_deny")
    limits = _default_limits()

    a_empty, _, _, _ = _run_simple_analysis(repo, "p_empty", table_mode="cells", empty=True, with_table_crop=False, with_figure=False)
    a_fig, items_fig, _, _ = _run_simple_analysis(repo, "p_fig", with_table_crop=True, with_figure=True)

    calls = []
    reg = _mock_groq_registration(lambda req: (calls.append(req), _groq_json_response({"decisions": []}))[1])
    reg_tiny = _mock_groq_registration(
        lambda req: (calls.append(req), _groq_json_response({"decisions": []}))[1],
        name="tiny",
        max_image_bytes=5,
    )

    deny_consent = _VerificationConsent(allow=False)
    _sched, wf_deny = _build_scheduler_and_workflow(repo, deny_consent, (reg,))
    _sched_tiny, wf_tiny = _build_scheduler_and_workflow(repo, deny_consent, (reg_tiny,))

    # Empty plan: zero consent calls, zero HTTP calls.
    empty_plan = plan_verification_batches_from_parents(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p_empty",)),
        (VerificationParentRef(result_id=a_empty.groups[0].result_id, workflow="structured_analysis"),),
        registration=reg, limits=limits, aggregate_token_budget=50_000,
    )
    empty_res = asyncio.run(wf_deny.execute(empty_plan, authorization_expires_at=500.0))
    assert empty_res.status == "no_candidates" and deny_consent.confirm_calls == [] and calls == []

    # Preparation-failed plan (figure candidate capacity_limited): zero consent calls, zero HTTP calls.
    fig_cands = candidates_from_persisted_result(persistence, "w", a_fig.groups[0].result_id, "structured_analysis")
    c_fig = next(c for c in fig_cands if any(ref.evidence_id == items_fig[4].evidence_id for ref in c.cited_evidence))
    failed_plan = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p_fig",)), (c_fig,),
        registration=reg_tiny, limits=limits, aggregate_token_budget=50_000,
    )
    failed_res = asyncio.run(wf_tiny.execute(failed_plan, authorization_expires_at=500.0))
    assert failed_res.status == "preparation_failed"
    assert failed_res.candidate_results[0].status == "capacity_limited"
    assert failed_res.candidate_results[0].semantic_status == "unverified"
    assert deny_consent.confirm_calls == [] and calls == []

    # Denied consent on valid plan: zero HTTP calls.
    ok_plan = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p_fig",)), (c_fig,),
        registration=reg, limits=limits, aggregate_token_budget=100_000,
    )
    denied_res = asyncio.run(wf_deny.execute(ok_plan, authorization_expires_at=500.0))
    assert denied_res.status == "cancelled"
    assert denied_res.candidate_results[0].status == "cancelled"
    assert denied_res.candidate_results[0].semantic_status == "unverified"
    assert len(deny_consent.confirm_calls) == 1 and calls == []


def test_single_batch_mixed_verdicts_premise_eligibility_and_authoritative_reopening(tmp_path):
    repo, persistence = _new_repo(tmp_path, "single_batch")
    limits = _default_limits()

    analysis_p1, items1, bind1, _cands1 = _run_simple_analysis(repo, "p1", with_table_crop=True, with_figure=True)
    _d2, _s2, items2, bind2, cands2 = _add_paper_with_multimodal_evidence(repo, "p2")
    t1_p2, _cap_p2, _unrel_p2, _table_p2, fig_p2 = items2
    qa_p2, _qa_calls = _run_qa_on_repo(
        repo,
        paper_ids=("p2",),
        bindings=(bind2,),
        all_items=(t1_p2, fig_p2),
        candidates_map=cands2,
        cite_evidence_ids={"p2": (fig_p2.evidence_id,)},
        task_kind="single_paper",
    )

    c1, c2 = candidates_from_persisted_result(persistence, "w", analysis_p1.groups[0].result_id, "structured_analysis")[:2]
    c3 = candidates_from_persisted_result(persistence, "w", qa_p2.result_id, "grounded_qa")[0]

    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        return _groq_json_response(
            {
                "decisions": [
                    {
                        "claim_alias": "C3",
                        "verdict": "insufficient_evidence",
                        "justification": "Only figure trend is visible without quantitative baseline.",
                        "evidence_aliases": [],
                    },
                    {
                        "claim_alias": "C1",
                        "verdict": "supported",
                        "justification": "Directly stated in cited text evidence.",
                        "evidence_aliases": [next(iter(plan.batches[0].claim_permissions[0].evidence_aliases))],
                    },
                    {
                        "claim_alias": "C2",
                        "verdict": "unsupported",
                        "justification": "Cited figure contradicts numerical percentage claim.",
                        "evidence_aliases": [next(iter(plan.batches[0].claim_permissions[1].evidence_aliases))],
                    },
                ]
            }
        )

    reg = _mock_groq_registration(handler)
    plan = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")), (c1, c2, c3),
        registration=reg, limits=limits, aggregate_token_budget=200_000,
    )
    assert plan.total_requests == 1

    consent = _VerificationConsent()
    _sched, wf = _build_scheduler_and_workflow(repo, consent, (reg,))
    res = asyncio.run(wf.execute(plan, authorization_expires_at=500.0))

    assert len(calls) == 1
    assert res.status == "completed" and res.operation_id is not None
    assert len(res.batch_results) == 1 and res.batch_results[0].status == "completed"

    # Normalized candidate order despite reordered provider JSON decisions.
    c1_res, c2_res, c3_res = res.candidate_results
    assert (c1_res.status, c1_res.semantic_status) == ("supported", "supported")
    assert (c2_res.status, c2_res.semantic_status) == ("unsupported", "unsupported")
    assert (c3_res.status, c3_res.semantic_status) == ("insufficient_evidence", "insufficient")
    assert len({c1_res.result_id, c2_res.result_id, c3_res.result_id}) == 3
    assert c1_res.attempt_id == c2_res.attempt_id == c3_res.attempt_id

    # Compact continuation descriptor does not duplicate base64 PNG image bytes or evidence bodies.
    op_contract = persistence.load_operation_contract("w", res.operation_id)
    auth_contract = persistence.load_authorization("w", op_contract.authorization_id)
    assert auth_contract.purpose.startswith("claim_verification:v1:")
    assert "original_text" not in auth_contract.purpose and len(auth_contract.purpose) < 8000
    assert auth_contract.max_request_attempts == plan.total_requests == 1
    assert auth_contract.max_reserved_tokens == plan.total_reserved_tokens <= plan.aggregate_token_budget

    # Parent unverified results remain unchanged.
    parent_a, _ = persistence.load_result("w", analysis_p1.groups[0].result_id)
    parent_q, _ = persistence.load_result("w", qa_p2.result_id)
    assert parent_a.semantic_verification == "unverified"
    assert parent_q.semantic_verification == "unverified"

    # Authoritative saved reopening validates every claim against the persisted model response.
    current_payload, _ = persistence.load_result("w", c1_res.result_id)
    assert current_payload.result["persistence_format_version"] == VERIFICATION_PERSISTENCE_FORMAT_VERSION
    descriptor_token = auth_contract.purpose.split(":", maxsplit=2)[2]
    descriptor_data = json.loads(
        base64.urlsafe_b64decode(descriptor_token + "=" * (-len(descriptor_token) % 4)).decode("utf-8")
    )
    assert descriptor_data["persistence_format_version"] == VERIFICATION_PERSISTENCE_FORMAT_VERSION
    reopened_c1 = wf.open_saved_claim("w", c1_res.result_id)
    assert reopened_c1.semantic_verification == "supported" and reopened_c1.candidate == c1
    reopened_batch = wf.open_saved_batch("w", res.operation_id, verification_stage_id(0))
    assert len(reopened_batch.claims) == 3

    # Independently addressable premise eligibility: supported passes verified_finalization and required_premise save; unsupported/insufficient fail.
    persistence.validate_prerequisite_results("w", (c1_res.result_id,), eligibility="verified_finalization")
    for bad_id in (c2_res.result_id, c3_res.result_id):
        with pytest.raises(PersistenceValidationError):
            persistence.validate_prerequisite_results("w", (bad_id,), eligibility="verified_finalization")
    premise_ok = ResearchResultContract.build(
        workspace_id="w", operation_id=res.operation_id, stage_id=verification_stage_id(0),
        manifest_id=plan.batches[0].manifest.manifest_id, transport_outcome="succeeded",
        application_validation="valid", semantic_verification="not_requested",
        result={"downstream": "uses_supported_premise"},
        created_at_utc=datetime(2026, 6, 1, 12, 2, tzinfo=timezone.utc),
    )
    persistence.save_result_bundle(
        premise_ok,
        (ResearchResultDependency.build(workspace_id="w", result_id=premise_ok.result_id,
            dependency_number=0, dependency_kind="result", dependency_role="required_premise",
            target_result_id=c1_res.result_id),),
        provenance=ResearchResultProvenance.build(workspace_id="w", result_id=premise_ok.result_id,
            operation_id=res.operation_id, stage_id=verification_stage_id(0),
            kind="inference_attempt", attempt_id=c1_res.attempt_id),
    )
    for bad_id in (c2_res.result_id, c3_res.result_id):
        bad_premise = ResearchResultContract.build(
            workspace_id="w", operation_id=res.operation_id, stage_id=verification_stage_id(0),
            manifest_id=plan.batches[0].manifest.manifest_id, transport_outcome="succeeded",
            application_validation="valid", semantic_verification="not_requested",
            result={"downstream": "bad_premise", "bad": bad_id},
            created_at_utc=datetime(2026, 6, 1, 12, 2, tzinfo=timezone.utc),
        )
        with pytest.raises(PersistenceValidationError):
            persistence.save_result_bundle(
                bad_premise,
                (ResearchResultDependency.build(workspace_id="w", result_id=bad_premise.result_id,
                    dependency_number=0, dependency_kind="result", dependency_role="required_premise",
                    target_result_id=bad_id),),
                provenance=ResearchResultProvenance.build(workspace_id="w", result_id=bad_premise.result_id,
                    operation_id=res.operation_id, stage_id=verification_stage_id(0),
                    kind="inference_attempt", attempt_id=c1_res.attempt_id),
            )

    # Historical snapshot eligibility remains intact even if newer snapshot r2 supersedes r1 and retrieval indexes fail.
    _add_paper_with_multimodal_evidence(repo, "p1", extraction_revision="r2")
    with repo.database.transaction() as db:
        db.execute("UPDATE retrieval_indexes SET state='failed' WHERE workspace_id='w'")
    assert wf.open_saved_claim("w", c1_res.result_id).result_id == c1_res.result_id

    # Tampered persisted claim verdict (unsupported -> supported) with recomputed contract digest is rejected.
    stored_c2, prov_c2 = persistence.load_result("w", c2_res.result_id)
    tampered_dict = dict(stored_c2.result)
    tampered_decision = dict(tampered_dict["decision"])
    tampered_decision["verdict"] = "supported"
    tampered_decision["decision_id"] = hashlib.sha256(
        json.dumps({k: v for k, v in tampered_decision.items() if k != "decision_id"}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    tampered_dict["verdict"] = "supported"
    tampered_dict["decision"] = tampered_decision
    tampered_contract = ResearchResultContract.build(
        workspace_id="w", operation_id=res.operation_id, stage_id=verification_stage_id(0),
        manifest_id=stored_c2.manifest_id, transport_outcome="succeeded", application_validation="valid",
        semantic_verification="supported", result=tampered_dict,
        created_at_utc=datetime(2026, 6, 1, 12, 1, tzinfo=timezone.utc),
    )
    tampered_prov = ResearchResultProvenance.build(
        workspace_id="w", result_id=tampered_contract.result_id, operation_id=res.operation_id,
        stage_id=verification_stage_id(0), kind="inference_attempt", attempt_id=prov_c2.attempt_id,
    )
    persistence.save_result_bundle(
        tampered_contract,
        (ResearchResultDependency.build(workspace_id="w", result_id=tampered_contract.result_id,
            dependency_number=0, dependency_kind="result", dependency_role="candidate_input", target_result_id=c2.parent_result_id),),
        provenance=tampered_prov,
    )
    with pytest.raises(ValueError, match="differs from revalidated provider response"):
        open_saved_verification_claim(persistence, "w", tampered_contract.result_id)


def test_malformed_provider_response_persists_diagnostic_without_promotion(tmp_path):
    repo, persistence = _new_repo(tmp_path, "invalid_resp")
    limits = _default_limits()
    analysis, _, _, _ = _run_simple_analysis(repo, "p1", table_mode="cells", with_table_crop=False, with_figure=False)
    c1 = candidates_from_persisted_result(persistence, "w", analysis.groups[0].result_id, "structured_analysis")[0]

    calls = []
    # Uses an invented alias E99 -> must fail local validation cleanly.
    reg = _mock_groq_registration(
        lambda req: (
            calls.append(req),
            _groq_json_response({"decisions": [{"claim_alias": "C1", "verdict": "supported",
                "justification": "Invented citation.", "evidence_aliases": ["E99"]}]}),
        )[1],
    )
    plan = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (c1,),
        registration=reg, limits=limits, aggregate_token_budget=100_000,
    )
    consent = _VerificationConsent()
    _sched, wf = _build_scheduler_and_workflow(repo, consent, (reg,))
    res = asyncio.run(wf.execute(plan, authorization_expires_at=500.0))

    assert len(calls) == 1
    assert res.status == "invalid_response"
    assert res.batch_results[0].status == "invalid_response"
    diag_id = res.batch_results[0].diagnostic_result_id
    assert diag_id is not None
    assert res.candidate_results[0].status == "invalid_response"
    assert res.candidate_results[0].semantic_status == "unverified"
    assert res.candidate_results[0].result_id is None

    diag_contract, _ = persistence.load_result("w", diag_id)
    assert diag_contract.application_validation == "invalid"
    assert diag_contract.semantic_verification == "unverified"
    with pytest.raises(PersistenceValidationError):
        persistence.validate_prerequisite_results("w", (diag_id,), eligibility="verified_finalization")
    with pytest.raises((ValueError, PersistenceValidationError)):
        open_saved_verification_claim(persistence, "w", diag_id)

    # Restart recovery reproduces invalid_response idempotently with zero replay calls.
    _sched.release_executor()
    reg2 = _mock_groq_registration(lambda req: (calls.append(req), _groq_json_response({"decisions": []}))[1])
    _sched2, wf2 = _build_scheduler_and_workflow(repo, consent, (reg2,))
    rec = asyncio.run(wf2.recover_operation("w", res.operation_id, continue_pending=True))
    assert len(calls) == 1
    assert rec.status == "invalid_response" and rec.batch_results[0].diagnostic_result_id == diag_id


def test_multi_batch_partial_execution_persistence_failure_and_restart_recovery(tmp_path):
    repo, persistence = _new_repo(tmp_path, "multi_recovery")
    limits = _default_limits()

    a1, items1, _, _ = _run_simple_analysis(repo, "p1", table_mode="cells", with_table_crop=False, with_figure=False)
    a2, items2, _, _ = _run_simple_analysis(repo, "p2", table_mode="both", with_table_crop=True, with_figure=True)
    # Pick table-citing methodology findings from group 1 ("technical_approach") so table modes ("cells" vs "both") split into 2 batches.
    c1 = candidates_from_persisted_result(persistence, "w", a1.groups[1].result_id, "structured_analysis")[0]
    c2 = candidates_from_persisted_result(persistence, "w", a2.groups[1].result_id, "structured_analysis")[0]

    # Case A: Batch 0 succeeds, Batch 1 hits 429 rate limit -> Batch 0 decisions preserved independently.
    calls_a = []

    def handler_a(req: httpx.Request) -> httpx.Response:
        calls_a.append(req)
        if len(calls_a) == 1:
            return _groq_json_response({"decisions": [{"claim_alias": "C1", "verdict": "supported",
                "justification": "Confirmed from p1 table cells.", "evidence_aliases": [plan_a.batches[0].manifest.aliases[0].alias]}]})
        return httpx.Response(429, headers={"retry-after": "30"}, json={"error": "rate_limited"})

    reg_a = _mock_groq_registration(handler_a, name="rate")
    plan_a = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")), (c1, c2),
        registration=reg_a, limits=limits, aggregate_token_budget=200_000,
    )
    assert plan_a.total_requests == 2
    consent_a = _VerificationConsent()
    _sched_a, wf_a = _build_scheduler_and_workflow(repo, consent_a, (reg_a,))
    res_a = asyncio.run(wf_a.execute(plan_a, authorization_expires_at=500.0))

    assert len(calls_a) == 2
    assert res_a.status == "partial"
    assert res_a.batch_results[0].status == "completed"
    assert res_a.batch_results[1].status == "rate_limited"
    assert res_a.candidate_results[0].semantic_status == "supported"
    assert res_a.candidate_results[1].semantic_status == "unverified"
    assert wf_a.open_saved_claim("w", res_a.candidate_results[0].result_id).semantic_verification == "supported"
    _sched_a.release_executor()

    # Case B: DB persistence fails right after Batch 1 durable provider response commits -> restart recovery completes locally.
    calls_b = []

    def handler_b(req: httpx.Request) -> httpx.Response:
        calls_b.append(req)
        idx = len(calls_b) - 1
        alias = plan_b.batches[idx].manifest.aliases[0].alias
        verdict = "supported" if idx == 0 else "unsupported"
        return _groq_json_response({"decisions": [{"claim_alias": "C1", "verdict": verdict,
            "justification": f"Verdict {idx}.", "evidence_aliases": [alias]}]})

    reg_b = _mock_groq_registration(handler_b, name="persist_fail")
    plan_b = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")), (c1, c2),
        registration=reg_b, limits=limits, aggregate_token_budget=200_000,
    )
    consent_b = _VerificationConsent()
    _sched_b, wf_b = _build_scheduler_and_workflow(repo, consent_b, (reg_b,))

    orig_save = wf_b.persistence.save_result_bundles
    save_calls = [0]

    def flaky_save(bundles):
        save_calls[0] += 1
        if save_calls[0] == 2:
            raise RuntimeError("simulated disk flush error on batch 1")
        return orig_save(bundles)

    wf_b.persistence.save_result_bundles = flaky_save
    res_b = asyncio.run(wf_b.execute(plan_b, authorization_expires_at=500.0))

    assert len(calls_b) == 2
    assert res_b.status == "partial"
    assert res_b.batch_results[0].status == "completed"
    assert res_b.batch_results[1].status == "awaiting_persistence"
    assert persistence.result_ids_for_stage("w", res_b.operation_id, verification_stage_id(1)) == ()

    # Restart without original in-memory plan -> recover_operation validates and persists Batch 1 with zero HTTP calls.
    _sched_b.release_executor()
    reg_b2 = _mock_groq_registration(handler_b, name="persist_fail")
    _sched_b2, wf_b2 = _build_scheduler_and_workflow(repo, consent_b, (reg_b2,))
    recovered = asyncio.run(wf_b2.recover_operation("w", res_b.operation_id, continue_pending=False))
    assert len(calls_b) == 2
    assert recovered.execution_source == "durable_recovery"
    assert recovered.status == "completed"
    assert [b.status for b in recovered.batch_results] == ["completed", "completed"]
    assert [c.status for c in recovered.candidate_results] == ["supported", "unsupported"]
    assert len(wf_b2.open_saved_batch("w", res_b.operation_id, verification_stage_id(1)).claims) == 1


def test_recovery_terminal_states_unknown_outcome_and_explicit_continuation(tmp_path):
    repo, persistence = _new_repo(tmp_path, "term_recover")
    limits = _default_limits()

    a1, _, _, _ = _run_simple_analysis(repo, "p1", table_mode="cells", with_table_crop=False, with_figure=False)
    a2, _, _, _ = _run_simple_analysis(repo, "p2", table_mode="both", with_table_crop=True, with_figure=True)
    c1 = candidates_from_persisted_result(persistence, "w", a1.groups[1].result_id, "structured_analysis")[0]
    c2 = candidates_from_persisted_result(persistence, "w", a2.groups[1].result_id, "structured_analysis")[0]

    # 1) Terminal recovery (expired / cancelled / revoked): completed response recovers locally; pending stays cancelled.
    for term_state in ("expired", "cancelled", "revoked"):
        calls_t = []

        def handler_t(req: httpx.Request, store=calls_t) -> httpx.Response:
            store.append(req)
            if len(store) == 1:
                return _groq_json_response({"decisions": [{"claim_alias": "C1", "verdict": "supported",
                    "justification": "Valid.", "evidence_aliases": [plan_t.batches[0].manifest.aliases[0].alias]}]})
            return _groq_json_response({"decisions": [{"claim_alias": "C1", "verdict": "supported",
                "justification": "Valid.", "evidence_aliases": [plan_t.batches[1].manifest.aliases[0].alias]}]})

        reg_t = _mock_groq_registration(handler_t, name=f"term_{term_state}")
        plan_t = plan_verification_batches(
            persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")), (c1, c2),
            registration=reg_t, limits=limits, aggregate_token_budget=200_000,
        )
        consent_t = _VerificationConsent()
        sched_t, wf_t = _build_scheduler_and_workflow(repo, consent_t, (reg_t,))
        auth_t = wf_t._build_authorization(plan_t, authorization_expires_at=500.0)
        grant_t = asyncio.run(consent_t.confirm_exact_verification(plan_t, auth_t))
        op_id = asyncio.run(sched_t.authorize_operation(auth_t, expected_receipt_id=grant_t.receipt_id))
        for b in plan_t.batches:
            persistence.save_prepared_request(
                operation_id=op_id, stage_id=verification_stage_id(b.batch_index),
                manifest=b.manifest, request=b.request, payload=b.payload,
                accounting=b.accounting, created_at_utc=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
            )
        # Dispatch ONLY Batch 0, then mark terminal BEFORE persisting Batch 0 decisions.
        asyncio.run(sched_t.dispatch(operation_id=op_id, stage=verification_stage_id(0),
            manifest=plan_t.batches[0].manifest, request=plan_t.batches[0].request))
        with repo.database.transaction() as db:
            db.execute("UPDATE research_operation_state SET state=? WHERE workspace_id='w' AND operation_id=?",
                (term_state, op_id))

        sched_t.release_executor()
        reg_t2 = _mock_groq_registration(handler_t, name=f"term_{term_state}")
        _sched_t2, wf_t2 = _build_scheduler_and_workflow(repo, consent_t, (reg_t2,))
        rec_t = asyncio.run(wf_t2.recover_operation("w", op_id, continue_pending=True))
        assert len(calls_t) == 1
        assert rec_t.status == "partial"
        assert rec_t.terminal_reason == term_state
        assert rec_t.batch_results[0].status == "completed"
        assert rec_t.batch_results[1].status == "cancelled"
        assert rec_t.batch_results[1].terminal_reason == term_state
        assert len(persistence.result_ids_for_stage("w", op_id, verification_stage_id(0))) == 1
        _sched_t2.release_executor()

    # 2) Unknown remote outcome is never replayed and blocks pending Batch 1 even with continue_pending=True.
    calls_u = []

    def handler_u(req: httpx.Request) -> httpx.Response:
        calls_u.append(req)
        raise httpx.ReadTimeout("network timeout after send", request=req)

    reg_u = _mock_groq_registration(handler_u, name="unknown")
    plan_u = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")), (c1, c2),
        registration=reg_u, limits=limits, aggregate_token_budget=200_000,
    )
    consent_u = _VerificationConsent()
    _sched_u, wf_u = _build_scheduler_and_workflow(repo, consent_u, (reg_u,))
    res_u = asyncio.run(wf_u.execute(plan_u, authorization_expires_at=500.0))
    assert len(calls_u) == 1
    assert res_u.status == "outcome_unknown"
    assert res_u.batch_results[0].status == "outcome_unknown"
    assert res_u.batch_results[1].status == "not_attempted"

    _sched_u.release_executor()
    reg_u2 = _mock_groq_registration(handler_u, name="unknown")
    _sched_u2, wf_u2 = _build_scheduler_and_workflow(repo, consent_u, (reg_u2,))
    rec_u = asyncio.run(wf_u2.recover_operation("w", res_u.operation_id, continue_pending=True))
    assert len(calls_u) == 1
    assert rec_u.status == "outcome_unknown"
    assert rec_u.batch_results[0].status == "outcome_unknown"
    _sched_u2.release_executor()

    # 3) Active pending continuation: reject stale config, require continue_pending=True, execute Batch 1 once.
    calls_c = []

    def handler_c(req: httpx.Request) -> httpx.Response:
        calls_c.append(req)
        idx = len(calls_c) - 1
        alias = plan_c.batches[idx].manifest.aliases[0].alias
        return _groq_json_response({"decisions": [{"claim_alias": "C1", "verdict": "supported",
            "justification": f"Batch {idx} ok.", "evidence_aliases": [alias]}]})

    reg_c = _mock_groq_registration(handler_c, name="cont")
    reg_stale = _mock_groq_registration(handler_c, name="cont_other", context_tokens=64_000)
    plan_c = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")), (c1, c2),
        registration=reg_c, limits=limits, aggregate_token_budget=200_000,
    )
    consent_c = _VerificationConsent()
    sched_c, wf_c = _build_scheduler_and_workflow(repo, consent_c, (reg_c,))
    auth_c = wf_c._build_authorization(plan_c, authorization_expires_at=500.0)
    grant_c = asyncio.run(consent_c.confirm_exact_verification(plan_c, auth_c))
    op_c = asyncio.run(sched_c.authorize_operation(auth_c, expected_receipt_id=grant_c.receipt_id))
    for b in plan_c.batches:
        persistence.save_prepared_request(
            operation_id=op_c, stage_id=verification_stage_id(b.batch_index),
            manifest=b.manifest, request=b.request, payload=b.payload,
            accounting=b.accounting, created_at_utc=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
        )
    asyncio.run(sched_c.dispatch(operation_id=op_c, stage=verification_stage_id(0),
        manifest=plan_c.batches[0].manifest, request=plan_c.batches[0].request))
    assert len(calls_c) == 1

    # Stale/missing client configuration refuses continuation of Batch 1 without calling HTTP.
    sched_c.release_executor()
    _sched_stale, wf_stale = _build_scheduler_and_workflow(repo, consent_c, (reg_stale,))
    rec_stale = asyncio.run(wf_stale.recover_operation("w", op_c, continue_pending=True))
    assert len(calls_c) == 1
    assert rec_stale.batch_results[0].status == "completed"
    assert rec_stale.batch_results[1].status == "execution_failed"

    # Matching config with continue_pending=False recovers Batch 0 only without dispatching Batch 1.
    _sched_stale.release_executor()
    reg_c2 = _mock_groq_registration(handler_c, name="cont")
    _sched_c2, wf_c2 = _build_scheduler_and_workflow(repo, consent_c, (reg_c2,))
    rec_passive = asyncio.run(wf_c2.recover_operation("w", op_c, continue_pending=False))
    assert len(calls_c) == 1
    assert rec_passive.status == "partial"
    assert [b.status for b in rec_passive.batch_results] == ["completed", "not_attempted"]

    # Explicit continue_pending=True dispatches Batch 1 once and completes.
    rec_active = asyncio.run(wf_c2.recover_operation("w", op_c, continue_pending=True))
    assert len(calls_c) == 2
    assert rec_active.execution_source == "durable_continuation"
    assert rec_active.status == "completed"
    assert [b.status for b in rec_active.batch_results] == ["completed", "completed"]

    # Repeated recovery is idempotent with zero additional provider calls.
    rec_repeat = asyncio.run(wf_c2.recover_operation("w", op_c, continue_pending=True))
    assert len(calls_c) == 2
    assert rec_repeat.status == "completed"


def test_selected_single_paper_finding_from_cross_paper_qa_parent(tmp_path):
    """Section 1: Selecting only Paper A from a cross-paper Q&A parent executes, reopens, and recovers cleanly."""
    repo, persistence = _new_repo(tmp_path, "single_from_cross")
    limits = _default_limits()

    _d1, _s1, items1, bind1, cands1 = _add_paper_with_multimodal_evidence(repo, "p1", with_table_crop=False, with_figure=False)
    _d2, _s2, items2, bind2, cands2 = _add_paper_with_multimodal_evidence(repo, "p2", with_table_crop=False, with_figure=False)
    t1_p1 = items1[0]
    t1_p2 = items2[0]
    qa_cross, _qa_calls = _run_qa_on_repo(
        repo,
        paper_ids=("p1", "p2"),
        bindings=(bind1, bind2),
        all_items=(t1_p1, t1_p2),
        candidates_map={**cands1, **cands2},
        cite_evidence_ids={"p1": (t1_p1.evidence_id,), "p2": (t1_p2.evidence_id,)},
        task_kind="cross_paper",
    )

    p1_cand, p2_cand = candidates_from_persisted_result(persistence, "w", qa_cross.result_id, "grounded_qa")
    assert p1_cand.paper_id == "p1" and p2_cand.paper_id == "p2"

    # Whole-parent planner still rejects single-paper scope when whole multi-paper parent is selected.
    dummy_reg = _mock_groq_registration(lambda r: _groq_json_response({"decisions": []}))
    with pytest.raises(ValueError, match="outside selected paper scope"):
        plan_verification_batches_from_parents(
            persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)),
            (VerificationParentRef(result_id=qa_cross.result_id, workflow="grounded_qa"),),
            registration=dummy_reg, limits=limits, aggregate_token_budget=100_000,
        )

    # Candidate-based verification of ONLY Paper A finding within Paper A scope.
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        payload = json.loads(req.content)
        body_text = json.dumps(payload)
        assert t1_p2.original_text not in body_text
        assert p2_cand.original_text not in body_text
        return _groq_json_response(
            {
                "decisions": [
                    {
                        "claim_alias": "C1",
                        "verdict": "supported",
                        "justification": "Confirmed from p1 text.",
                        "evidence_aliases": [plan.batches[0].manifest.aliases[0].alias],
                    }
                ]
            }
        )

    reg = _mock_groq_registration(handler)
    plan = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (p1_cand,),
        registration=reg, limits=limits, aggregate_token_budget=100_000,
    )
    assert plan.paper_ids == ("p1",)
    assert plan.batches[0].manifest.sources[0].evidence.evidence_id == t1_p1.evidence_id

    consent = _VerificationConsent()
    sched, wf = _build_scheduler_and_workflow(repo, consent, (reg,))
    res = asyncio.run(wf.execute(plan, authorization_expires_at=500.0))
    assert res.status == "completed" and len(calls) == 1

    op_contract = persistence.load_operation_contract("w", res.operation_id)
    auth = persistence.load_authorization("w", op_contract.authorization_id)
    assert auth.paper_ids == ("p1",)
    assert auth.permitted_evidence_ids == (t1_p1.evidence_id,)

    saved_id = res.candidate_results[0].result_id
    reopened = wf.open_saved_claim("w", saved_id)
    assert reopened.candidate == p1_cand and reopened.decision.verdict == "supported"
    assert wf.open_supported_premise("w", saved_id).result_id == saved_id

    # Restart and recover cleanly with zero new HTTP calls.
    sched.release_executor()
    reg2 = _mock_groq_registration(handler)
    _sched2, wf2 = _build_scheduler_and_workflow(repo, consent, (reg2,))
    rec = asyncio.run(wf2.recover_operation("w", res.operation_id, continue_pending=False))
    assert len(calls) == 1
    assert rec.status == "completed"
    assert rec.candidate_results[0].result_id == saved_id


def test_stage_scoped_reopening_and_partial_recovery_when_other_batch_unavailable(tmp_path):
    """Section 2: Missing assets in Batch 1 do not break Batch 0 reopening or recovery, and block pending dispatch."""
    repo, persistence = _new_repo(tmp_path, "stage_scoped")
    limits = _default_limits()

    a1, _, _, _ = _run_simple_analysis(repo, "p1", table_mode="cells", with_table_crop=False, with_figure=False)
    a2, _, _, _ = _run_simple_analysis(repo, "p2", table_mode="both", with_table_crop=True, with_figure=True)
    c1 = candidates_from_persisted_result(persistence, "w", a1.groups[1].result_id, "structured_analysis")[0]
    c2 = candidates_from_persisted_result(persistence, "w", a2.groups[1].result_id, "structured_analysis")[0]

    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        idx = len(calls) - 1
        alias = plan.batches[idx].manifest.aliases[0].alias
        return _groq_json_response(
            {
                "decisions": [
                    {
                        "claim_alias": "C1",
                        "verdict": "supported",
                        "justification": f"Batch {idx} confirmed.",
                        "evidence_aliases": [alias],
                    }
                ]
            }
        )

    reg = _mock_groq_registration(handler)
    plan = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")), (c1, c2),
        registration=reg, limits=limits, aggregate_token_budget=200_000,
    )
    assert plan.total_requests == 2

    consent = _VerificationConsent()
    sched, wf = _build_scheduler_and_workflow(repo, consent, (reg,))
    res = asyncio.run(wf.execute(plan, authorization_expires_at=500.0))
    assert res.status == "completed" and len(calls) == 2

    c1_rid = res.candidate_results[0].result_id
    c2_rid = res.candidate_results[1].result_id

    # Delete visual image asset belonging ONLY to Batch 1 (p2).
    b1_manifest = plan.batches[1].manifest
    image_rep = next(rep for rep in b1_manifest.representations if rep.modality == "image")
    image_binding = next(
        b.candidate for b in b1_manifest.candidate_bindings if b.candidate.evidence_id == image_rep.evidence_id
    )
    asset_path = repo.resolve_snapshot_asset(
        "w",
        image_binding.snapshot_id,
        AssetReference(asset_id=image_rep.asset_id, content_sha256=image_rep.content_sha256, media_type=image_rep.media_type),
    )
    asset_path.unlink()

    # Batch 0 reopening and supported-premise reopening still succeed; Batch 1 fails closed.
    assert wf.open_saved_claim("w", c1_rid).result_id == c1_rid
    assert wf.open_supported_premise("w", c1_rid).result_id == c1_rid
    assert len(wf.open_saved_batch("w", res.operation_id, verification_stage_id(0)).claims) == 1
    with pytest.raises(Exception):
        open_saved_verification_claim(persistence, "w", c2_rid)
    with pytest.raises(Exception):
        open_supported_verification_premise(persistence, "w", c2_rid)

    # Restart recovery preserves Batch 0 completed while failing Batch 1 explicitly without dispatch.
    sched.release_executor()
    reg2 = _mock_groq_registration(handler)
    sched2, wf2 = _build_scheduler_and_workflow(repo, consent, (reg2,))
    rec = asyncio.run(wf2.recover_operation("w", res.operation_id, continue_pending=False))
    assert rec.status == "partial"
    assert rec.batch_results[0].status == "completed"
    assert rec.batch_results[1].status == "execution_failed"
    assert rec.candidate_results[0].result_id == c1_rid and rec.candidate_results[0].semantic_status == "supported"
    assert rec.candidate_results[1].status == "execution_failed" and rec.candidate_results[1].semantic_status == "unverified"
    assert rec.candidate_results[1].candidate_id == c2.candidate_id
    sched2.release_executor()

    # Pending stage refuses dispatch when another batch's source is unavailable (operation-level eligibility fails).
    p2_item_calls = []

    def handler_pend(req: httpx.Request) -> httpx.Response:
        p2_item_calls.append(req)
        return _groq_json_response(
            {
                "decisions": [
                    {
                        "claim_alias": "C1",
                        "verdict": "supported",
                        "justification": "Confirmed.",
                        "evidence_aliases": [plan_p.batches[len(p2_item_calls) - 1].manifest.aliases[0].alias],
                    }
                ]
            }
        )

    repo_p, pers_p = _new_repo(tmp_path, "pend_block")
    pa1, _, _, _ = _run_simple_analysis(repo_p, "p1", table_mode="cells", with_table_crop=False, with_figure=False)
    pa2, _, _, _ = _run_simple_analysis(repo_p, "p2", table_mode="both", with_table_crop=True, with_figure=True)
    pc1 = candidates_from_persisted_result(pers_p, "w", pa1.groups[1].result_id, "structured_analysis")[0]
    pc2 = candidates_from_persisted_result(pers_p, "w", pa2.groups[1].result_id, "structured_analysis")[0]
    reg_pend = _mock_groq_registration(handler_pend)
    plan_p = plan_verification_batches(
        pers_p, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")), (pc1, pc2),
        registration=reg_pend, limits=limits, aggregate_token_budget=200_000,
    )
    assert plan_p.total_requests == 2
    consent_p = _VerificationConsent()
    sched_p, wf_p = _build_scheduler_and_workflow(repo_p, consent_p, (reg_pend,))
    auth_p = wf_p._build_authorization(plan_p, authorization_expires_at=500.0)
    grant_p = asyncio.run(consent_p.confirm_exact_verification(plan_p, auth_p))
    op_p = asyncio.run(sched_p.authorize_operation(auth_p, expected_receipt_id=grant_p.receipt_id))
    for b in plan_p.batches:
        pers_p.save_prepared_request(
            operation_id=op_p, stage_id=verification_stage_id(b.batch_index),
            manifest=b.manifest, request=b.request, payload=b.payload,
            accounting=b.accounting, created_at_utc=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
        )
    # Delete pc2's visual crop asset on Batch 1 while Batch 0 is still unattempted -> continue_pending=True refuses to dispatch Batch 0!
    b1_rep_p = next(rep for rep in plan_p.batches[1].manifest.representations if rep.modality == "image")
    b1_bind_p = next(b.candidate for b in plan_p.batches[1].manifest.candidate_bindings if b.candidate.evidence_id == b1_rep_p.evidence_id)
    repo_p.resolve_snapshot_asset(
        "w", b1_bind_p.snapshot_id,
        AssetReference(asset_id=b1_rep_p.asset_id, content_sha256=b1_rep_p.content_sha256, media_type=b1_rep_p.media_type),
    ).unlink()
    sched_p.release_executor()
    reg_pend2 = _mock_groq_registration(handler_pend)
    _sched_p2, wf_p2 = _build_scheduler_and_workflow(repo_p, consent_p, (reg_pend2,))
    rec_p = asyncio.run(wf_p2.recover_operation("w", op_p, continue_pending=True))
    assert p2_item_calls == []
    assert [b.status for b in rec_p.batch_results] == ["execution_failed", "execution_failed"]


def test_supported_premise_boundary_rejects_non_supported_tampered_and_ineligible_claims(tmp_path):
    """Section 3: Mandatory supported-premise helper rejects non-supported, fabricated, and dependency-tampered rows."""
    repo, persistence = _new_repo(tmp_path, "premise_boundary")
    limits = _default_limits()
    analysis, _, _, _ = _run_simple_analysis(repo, "p1", table_mode="cells", with_table_crop=False, with_figure=False)
    c1, c2, c3 = candidates_from_persisted_result(persistence, "w", analysis.groups[0].result_id, "structured_analysis")[:3]

    reg = _mock_groq_registration(
        lambda _req: _groq_json_response(
            {
                "decisions": [
                    {
                        "claim_alias": "C1",
                        "verdict": "supported",
                        "justification": "Supported.",
                        "evidence_aliases": [next(iter(plan.batches[0].claim_permissions[0].evidence_aliases))],
                    },
                    {
                        "claim_alias": "C2",
                        "verdict": "unsupported",
                        "justification": "Unsupported.",
                        "evidence_aliases": [next(iter(plan.batches[0].claim_permissions[1].evidence_aliases))],
                    },
                    {
                        "claim_alias": "C3",
                        "verdict": "insufficient_evidence",
                        "justification": "Insufficient.",
                        "evidence_aliases": [],
                    },
                ]
            }
        )
    )
    plan = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (c1, c2, c3),
        registration=reg, limits=limits, aggregate_token_budget=200_000,
    )
    consent = _VerificationConsent()
    _sched, wf = _build_scheduler_and_workflow(repo, consent, (reg,))
    res = asyncio.run(wf.execute(plan, authorization_expires_at=500.0))
    assert res.status == "completed"

    c1_rid = res.candidate_results[0].result_id
    c2_rid = res.candidate_results[1].result_id
    c3_rid = res.candidate_results[2].result_id

    # Valid supported claim passes mandatory premise boundary.
    premise = open_supported_verification_premise(persistence, "w", c1_rid)
    assert premise.result_id == c1_rid and premise.semantic_verification == "supported"

    # Unsupported and insufficient_evidence claims are rejected.
    with pytest.raises(ValueError, match="not a supported premise"):
        open_supported_verification_premise(persistence, "w", c2_rid)
    with pytest.raises(ValueError, match="not a supported premise"):
        open_supported_verification_premise(persistence, "w", c3_rid)

    # Fabricated supported SQLite record sharing attempt provenance with recomputed hashes is rejected.
    stored_c2, prov_c2 = persistence.load_result("w", c2_rid)
    tampered_dict = dict(stored_c2.result)
    tampered_dec = dict(tampered_dict["decision"])
    tampered_dec["verdict"] = "supported"
    tampered_dec["decision_id"] = hashlib.sha256(
        json.dumps({k: v for k, v in tampered_dec.items() if k != "decision_id"}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    tampered_dict["verdict"] = "supported"
    tampered_dict["decision"] = tampered_dec
    fabricated_contract = ResearchResultContract.build(
        workspace_id="w", operation_id=res.operation_id, stage_id=verification_stage_id(0),
        manifest_id=stored_c2.manifest_id, transport_outcome="succeeded", application_validation="valid",
        semantic_verification="supported", result=tampered_dict,
        created_at_utc=datetime(2026, 6, 1, 12, 3, tzinfo=timezone.utc),
    )
    persistence.save_result_bundle(
        fabricated_contract,
        (ResearchResultDependency.build(workspace_id="w", result_id=fabricated_contract.result_id,
            dependency_number=0, dependency_kind="result", dependency_role="candidate_input", target_result_id=c2.parent_result_id),),
        provenance=ResearchResultProvenance.build(workspace_id="w", result_id=fabricated_contract.result_id,
            operation_id=res.operation_id, stage_id=verification_stage_id(0),
            kind="inference_attempt", attempt_id=prov_c2.attempt_id),
    )
    with pytest.raises(ValueError, match="differs from revalidated provider response"):
        open_supported_verification_premise(persistence, "w", fabricated_contract.result_id)


def test_sqlite_transaction_rollback_and_existing_result_dependency_integrity(tmp_path):
    """Sections 4 & 5: SQLite trigger aborts 2nd insert atomically; later recovery commits without replay & checks deps."""
    repo, persistence = _new_repo(tmp_path, "rollback_deps")
    limits = _default_limits()
    analysis, _, _, _ = _run_simple_analysis(repo, "p1", table_mode="cells", with_table_crop=False, with_figure=False)
    c1, c2 = candidates_from_persisted_result(persistence, "w", analysis.groups[0].result_id, "structured_analysis")[:2]

    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        return _groq_json_response(
            {
                "decisions": [
                    {
                        "claim_alias": "C1",
                        "verdict": "supported",
                        "justification": "Claim 1 supported.",
                        "evidence_aliases": [next(iter(plan.batches[0].claim_permissions[0].evidence_aliases))],
                    },
                    {
                        "claim_alias": "C2",
                        "verdict": "unsupported",
                        "justification": "Claim 2 unsupported.",
                        "evidence_aliases": [next(iter(plan.batches[0].claim_permissions[1].evidence_aliases))],
                    },
                ]
            }
        )

    reg = _mock_groq_registration(handler)
    plan = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (c1, c2),
        registration=reg, limits=limits, aggregate_token_budget=200_000,
    )

    # Inject a real SQLite trigger aborting on the 2nd verdict insert inside save_result_bundles transaction.
    with repo.database.transaction() as db:
        db.execute(
            "CREATE TRIGGER abort_second_verdict BEFORE INSERT ON research_results "
            "WHEN NEW.stage_id = 'verification_batch_0' AND NEW.application_validation = 'valid' AND "
            "(SELECT COUNT(*) FROM research_results WHERE workspace_id = NEW.workspace_id "
            "AND operation_id = NEW.operation_id AND stage_id = NEW.stage_id) >= 1 "
            "BEGIN SELECT RAISE(ABORT, 'injected mid-batch failure'); END"
        )

    consent = _VerificationConsent()
    sched, wf = _build_scheduler_and_workflow(repo, consent, (reg,))
    res = asyncio.run(wf.execute(plan, authorization_expires_at=500.0))

    assert len(calls) == 1
    assert res.status == "awaiting_persistence"
    assert res.batch_results[0].status == "awaiting_persistence"
    # Verify full transaction rollback: zero verdict, provenance, or dependency rows committed for stage 0.
    assert persistence.result_ids_for_stage("w", res.operation_id, verification_stage_id(0)) == ()
    with repo.database.connection() as db:
        assert db.execute(
            "SELECT COUNT(*) FROM research_result_provenance WHERE workspace_id='w' AND operation_id=? AND stage_id='verification_batch_0'",
            (res.operation_id,),
        ).fetchone()[0] == 0

    # Drop injected trigger, restart scheduler, and recover locally from durable response with zero provider calls.
    with repo.database.transaction() as db:
        db.execute("DROP TRIGGER abort_second_verdict")
    sched.release_executor()
    reg2 = _mock_groq_registration(handler)
    sched2, wf2 = _build_scheduler_and_workflow(repo, consent, (reg2,))
    recovered = asyncio.run(wf2.recover_operation("w", res.operation_id, continue_pending=False))

    assert len(calls) == 1
    assert recovered.status == "completed"
    assert [c.status for c in recovered.candidate_results] == ["supported", "unsupported"]
    r1_id, r2_id = recovered.batch_results[0].result_ids
    assert wf2.open_supported_premise("w", r1_id).result_id == r1_id
    assert wf2.open_saved_claim("w", r2_id).semantic_verification == "unsupported"

    # Existing-result recovery rejects altered/incomplete dependencies rather than reporting "completed".
    with repo.database.transaction() as db:
        db.execute("DELETE FROM research_result_dependencies WHERE workspace_id='w' AND result_id=? AND dependency_kind='evidence'",
            (r1_id,))
    sched2.release_executor()
    reg3 = _mock_groq_registration(handler)
    _sched3, wf3 = _build_scheduler_and_workflow(repo, consent, (reg3,))
    tampered_rec = asyncio.run(wf3.recover_operation("w", res.operation_id, continue_pending=False))
    assert len(calls) == 1
    assert tampered_rec.status == "awaiting_persistence"
    assert tampered_rec.batch_results[0].status == "awaiting_persistence"


def test_supplementary_groq_execution_consent_reopening_and_premise_without_retrieval_index(tmp_path):
    """6C.1c Section 8: Groq payload, exact consent, supplementary verdict basis, and offline recovery without search/index."""
    repo, persistence = _new_repo(tmp_path, "supp_exec")
    limits = _default_limits()
    analysis, items, bind, _cands = _run_simple_analysis(repo, "p1", table_mode="both", with_table_crop=True, with_figure=True)
    t1, t2_cap, _t3_bg, _table, fig = items
    c1, c2 = candidates_from_persisted_result(persistence, "w", analysis.groups[0].result_id, "structured_analysis")[:2]
    assert c1.finding_location == "fields.research_problem.findings[0]"
    assert c2.finding_location == "fields.research_question.findings[0]"

    search = _VerificationSearchDouble(
        {bind.index_id: (ResolvedEvidenceHit(EvidenceRetrievalHit(fig.evidence_id, 1, 0.92), fig),)},
        repository=repo,
    )
    supp_plan = VerificationSupplementaryPlan(
        workspace_id="w",
        paper_id="p1",
        target_candidate_id=c1.candidate_id,
        parent_result_id=c1.parent_result_id,
        workflow=c1.workflow,
        finding_location=c1.finding_location,
        justification="Retrieve Figure 1 crop and caption context for Claim 1.",
        index_binding=bind,
    )

    calls: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        calls.append(body)
        # Return supported for C1 citing ONLY its original alias, even though supplementary context was sent!
        c1_orig = next(iter(plan.batches[0].claim_permissions[0].evidence_aliases))
        c2_orig = next(iter(plan.batches[0].claim_permissions[1].evidence_aliases))
        return _groq_json_response(
            {
                "decisions": [
                    {
                        "claim_alias": "C1",
                        "verdict": "supported",
                        "justification": "Supported within batch context.",
                        "evidence_aliases": [c1_orig],
                    },
                    {
                        "claim_alias": "C2",
                        "verdict": "unsupported",
                        "justification": "C2 is unsupported by figure.",
                        "evidence_aliases": [c2_orig],
                    },
                ]
            }
        )

    reg = _mock_groq_registration(handler)
    plan = plan_verification_batches(
        persistence,
        ResearchScope(workspace_id="w", paper_ids=("p1",)),
        (c1, c2),
        registration=reg,
        limits=limits,
        aggregate_token_budget=200_000,
        supplementary_plan=supp_plan,
        search=search,
        allow_citation_only_fallback=False,
    )
    assert len(search.embed_calls) == 1
    assert len(search.query_calls) == 1

    batch = plan.batches[0]
    payload_text = batch.payload.body.decode("utf-8")
    assert "supplementary_evidence_aliases" in payload_text
    assert "original_evidence_aliases" in payload_text
    assert t1.evidence_id not in payload_text and fig.evidence_id not in payload_text

    consent = _VerificationConsent()
    sched, wf = _build_scheduler_and_workflow(repo, consent, (reg,))

    # Reject forged unauthorized supplementary origin before consent or dispatch.
    forged_supp = VerificationSupplementaryOutcome.build(
        **{
            **plan.supplementary_outcome.model_dump(mode="python", exclude={"provenance_identity"}),
            "justification": "Tampered justification after planning.",
        }
    )
    forged_plan = VerificationBatchPlan.model_construct(
        **{field: getattr(plan, field) for field in VerificationBatchPlan.model_fields if field != "supplementary_outcome"},
        supplementary_outcome=forged_supp,
    )
    with pytest.raises(ValueError, match="disagrees|justification|trusted retrieval preparation receipt"):
        asyncio.run(wf.execute(forged_plan, authorization_expires_at=500.0))
    assert calls == [] and consent.confirm_calls == []

    # Reconstruct every nested model and recompute the public content identities.
    # The exact same canonical evidence and provenance still cannot prove that
    # this plan object was produced by the trusted retrieval preparation pass.
    rebuilt = VerificationBatchPlan.model_validate(plan.model_dump(mode="python"))
    assert rebuilt.plan_identity == plan.plan_identity
    with pytest.raises(ValueError, match="trusted retrieval preparation receipt"):
        asyncio.run(wf.execute(rebuilt, authorization_expires_at=500.0))
    assert calls == [] and consent.confirm_calls == []

    # Build a fully self-consistent expanded plan around valid same-snapshot
    # canonical evidence that search did not return (the caption binding).
    scope = ResearchScope(workspace_id="w", paper_ids=("p1",))
    reopened, parent_refs = _reopen_parents_once(persistence, scope, (c1, c2))
    parent_manifest = reopened[(c1.parent_result_id, c1.workflow)][0]
    original_ids = {ref.evidence_id for candidate in (c1, c2) for ref in candidate.cited_evidence}
    unreturned = next(
        item.candidate for item in parent_manifest.candidate_bindings
        if item.candidate.evidence_id not in original_ids and item.candidate.evidence_id != fig.evidence_id
    )
    fabricated = VerificationSupplementaryOutcome.build(**{
        **plan.supplementary_outcome.model_dump(mode="python", exclude={"provenance_identity"}),
        "retrieved_evidence_ids": (unreturned.evidence_id,),
        "supplementary_bindings": (unreturned,),
    })
    fabricated_plan = _plan_from_reopened(
        persistence, scope, (c1, c2), parent_refs, (), reopened,
        registration=reg, limits=limits, aggregate_token_budget=200_000,
        max_requests=None, requirements=None, supplementary=fabricated,
        allow_citation_only_fallback=False,
    )
    assert fabricated_plan.plan_identity != plan.plan_identity
    with pytest.raises(ValueError, match="trusted retrieval preparation receipt"):
        asyncio.run(wf.execute(fabricated_plan, authorization_expires_at=500.0))
    assert calls == [] and consent.confirm_calls == []

    # Authorize and execute valid supplementary-expanded plan.
    res = asyncio.run(wf.execute(plan, authorization_expires_at=500.0))
    assert len(calls) == 1
    assert len(search.embed_calls) == 1 and len(search.query_calls) == 1
    assert res.status == "completed"
    assert res.supplementary_outcome is not None and res.supplementary_outcome.applied is True
    assert [c.status for c in res.candidate_results] == ["supported", "unsupported"]

    auth = persistence.load_authorization("w", persistence.load_operation_contract("w", res.operation_id).authorization_id)
    assert auth.purpose.startswith("claim_verification:v1:")

    r1_id, r2_id = res.batch_results[0].result_ids
    contract1, _prov1 = persistence.load_result("w", r1_id)
    assert contract1.result["evidence_basis"] == "expanded_with_supplementary"
    assert contract1.result["original_citation_sufficiency"] == "not_separately_assessed"
    assert res.candidate_results[0].decision.evidence_basis == "expanded_with_supplementary"
    assert res.candidate_results[0].decision.original_citation_sufficiency == "not_separately_assessed"
    # C2 had no supplementary evidence -> remains citation_only.
    assert res.candidate_results[1].decision.evidence_basis == "citation_only"
    assert res.candidate_results[1].decision.original_citation_sufficiency == "assessed_via_citation_only"
    # Canonical dependencies on C1 include original, supplementary figure, and accepted caption!
    with repo.database.connection() as db:
        dep_eids = {
            row["evidence_id"]
            for row in db.execute(
                "SELECT evidence_id FROM research_result_dependencies WHERE workspace_id='w' AND result_id=? AND dependency_kind='evidence'",
                (r1_id,),
            ).fetchall()
        }
    with repo.database.transaction() as db:
        # Remove local retrieval_indexes row to simulate unavailable retrieval infrastructure on recovery.
        db.execute("DELETE FROM retrieval_indexes WHERE workspace_id='w'")
    assert dep_eids == {t1.evidence_id, fig.evidence_id, t2_cap.evidence_id}

    # Restart scheduler/workflow with zero search boundary and deleted retrieval_indexes -> recover & reopen succeed!
    sched.release_executor()
    reg2 = _mock_groq_registration(handler)
    _sched2, wf2 = _build_scheduler_and_workflow(repo, consent, (reg2,))
    recovered = asyncio.run(wf2.recover_operation("w", res.operation_id, continue_pending=False))
    assert len(calls) == 1
    assert len(search.embed_calls) == 1 and len(search.query_calls) == 1
    assert recovered.status == "completed"
    assert recovered.supplementary_outcome == res.supplementary_outcome

    premise = open_supported_verification_premise(persistence, "w", r1_id)
    assert premise.decision.evidence_basis == "expanded_with_supplementary"
    assert premise.decision.original_citation_sufficiency == "not_separately_assessed"
    with pytest.raises(ValueError, match="not a supported premise"):
        open_supported_verification_premise(persistence, "w", r2_id)

    # Fabricated result asserting original_citation_sufficiency="assessed_via_citation_only" with recomputed ID fails closed.
    tampered_payload = dict(contract1.result)
    tampered_payload["original_citation_sufficiency"] = "assessed_via_citation_only"
    tampered_contract = ResearchResultContract.build(
        workspace_id="w",
        operation_id=res.operation_id,
        stage_id=verification_stage_id(0),
        manifest_id=contract1.manifest_id,
        transport_outcome="succeeded",
        application_validation="valid",
        semantic_verification="supported",
        result=tampered_payload,
        created_at_utc=contract1.created_at_utc,
    )
    persistence.save_result_bundle(
        tampered_contract,
        (
            ResearchResultDependency.build(
                workspace_id="w",
                result_id=tampered_contract.result_id,
                dependency_number=0,
                dependency_kind="result",
                dependency_role="candidate_input",
                target_result_id=c1.parent_result_id,
            ),
        ),
        provenance=ResearchResultProvenance.build(
            workspace_id="w",
            result_id=tampered_contract.result_id,
            operation_id=res.operation_id,
            stage_id=verification_stage_id(0),
            kind="inference_attempt",
            attempt_id=res.batch_results[0].attempt_id,
        ),
    )
    with pytest.raises(ValueError, match="differs from revalidated provider response"):
        open_supported_verification_premise(persistence, "w", tampered_contract.result_id)


def test_stage_local_attempt_load_failure_does_not_block_independent_completed_batch(tmp_path):
    """6C.1c Section 7 & 8: corrupt durable attempt/response on Stage 0 leaves Stage 1 recoverable independently."""
    repo, persistence = _new_repo(tmp_path, "stage_corrupt")
    limits = _default_limits()
    # Two incompatible table modes on technical_approach (groups[1]) -> splits cleanly into Batch 0 (cells) and Batch 1 (crop).
    a_cells, _, _, _ = _run_simple_analysis(repo, "p1", table_mode="cells", with_table_crop=False, with_figure=False)
    a_crop, _, _, _ = _run_simple_analysis(repo, "p2", table_mode="crop", with_table_crop=True, with_figure=False)
    c_cells = candidates_from_persisted_result(persistence, "w", a_cells.groups[1].result_id, "structured_analysis")[0]
    c_crop = candidates_from_persisted_result(persistence, "w", a_crop.groups[1].result_id, "structured_analysis")[0]

    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        idx = len(calls) - 1
        alias = next(iter(plan.batches[idx].claim_permissions[0].evidence_aliases))
        return _groq_json_response(
            {
                "decisions": [
                    {
                        "claim_alias": "C1",
                        "verdict": "supported",
                        "justification": f"Stage {idx} verdict.",
                        "evidence_aliases": [alias],
                    }
                ]
            }
        )

    reg = _mock_groq_registration(handler)
    plan = plan_verification_batches(
        persistence,
        ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
        (c_cells, c_crop),
        registration=reg,
        limits=limits,
        aggregate_token_budget=200_000,
    )
    assert len(plan.batches) == 2

    consent = _VerificationConsent()
    sched, wf = _build_scheduler_and_workflow(repo, consent, (reg,))
    res = asyncio.run(wf.execute(plan, authorization_expires_at=500.0))
    assert res.status == "completed"
    assert len(calls) == 2

    # Case 1: Stage-0 durable attempt response load fails inside _validate_and_persist_batch -> Stage 1 still recovers!
    stage0_attempt_id = res.batch_results[0].attempt_id
    stage1_result_id = res.batch_results[1].result_ids[0]
    sched.release_executor()
    reg2 = _mock_groq_registration(handler)
    sched2, wf2 = _build_scheduler_and_workflow(repo, consent, (reg2,))
    orig_load_resp = wf2.persistence.load_attempt_response

    def stage0_failing_load(workspace_id: str, attempt_id: str):
        if attempt_id == stage0_attempt_id:
            raise PersistenceValidationError("stage0 durable response corrupted")
        return orig_load_resp(workspace_id, attempt_id)

    wf2.persistence.load_attempt_response = stage0_failing_load
    recovered_1 = asyncio.run(wf2.recover_operation("w", res.operation_id, continue_pending=False))

    assert len(calls) == 2  # Zero extra provider calls.
    assert recovered_1.status == "partial"
    assert recovered_1.batch_results[0].status == "execution_failed"
    assert recovered_1.batch_results[0].attempt_id == stage0_attempt_id
    assert "could not be loaded" in (recovered_1.batch_results[0].reason or "")
    assert recovered_1.batch_results[1].status == "completed"
    assert recovered_1.candidate_results[0].status == "execution_failed"
    assert recovered_1.candidate_results[1].status == "supported"
    assert open_saved_verification_claim(persistence, "w", stage1_result_id).semantic_verification == "supported"

    # Case 2: Stage-0 prepared-request integrity failure in recovery reconstruction still recovers independent Stage 1!
    sched2.release_executor()
    reg3 = _mock_groq_registration(handler)
    _sched3, wf3 = _build_scheduler_and_workflow(repo, consent, (reg3,))
    orig_load_req = wf3.persistence.load_prepared_request

    def stage0_failing_req(workspace_id: str, operation_id: str, stage_id: str, manifest):
        if stage_id == "verification_batch_0":
            raise PersistenceValidationError("stage0 prepared request corrupted")
        return orig_load_req(workspace_id, operation_id, stage_id, manifest)

    wf3.persistence.load_prepared_request = stage0_failing_req
    recovered_2 = asyncio.run(wf3.recover_operation("w", res.operation_id, continue_pending=False))
    assert len(calls) == 2
    assert recovered_2.status == "partial"
    assert recovered_2.batch_results[0].status == "execution_failed"
    assert recovered_2.batch_results[1].status == "completed"
    assert recovered_2.candidate_results[1].status == "supported"
