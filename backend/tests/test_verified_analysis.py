from __future__ import annotations

import asyncio
import hashlib
import json
import re
from datetime import datetime, timezone

import httpx
import pytest

from scholarlens.adapters.groq import (
    groq_configuration_identity,
    groq_research_registration,
)
from scholarlens.core.accounting import AccountingPolicy, ModelCapabilityProfile
from scholarlens.core.analysis import EXTRACTION_GROUPS, FIELD_DEFINITIONS
from scholarlens.core.analysis_workflow import (
    AnalysisBatchPlan,
    BatchConsentGrant,
    PaperOperationReceipt,
    StructuredAnalysisWorkflow,
    open_saved_analysis_group,
)
from scholarlens.core.claim_verification import VerificationBatchPlan
from scholarlens.core.comparison import build_comparison_matrix
from scholarlens.core.research_evidence import AssemblyRequirements, CapacityLimits, ResearchScope
from scholarlens.core.research_scheduler import (
    ConsentConfirmation,
    ProviderRateLimit,
    ResearchInferenceScheduler,
)
from scholarlens.core.verification_workflow import (
    ClaimVerificationWorkflow,
    VerificationConsentGrant,
)
from scholarlens.core.verified_analysis import (
    VerifiedAnalysisWorkflow,
)
from scholarlens.core.verified_workflow import (
    ANALYSIS_FINALIZATION_CONTRACT_VERSION,
    FINALIZATION_CONTRACT_VERSION,
    QA_FINALIZATION_CONTRACT_VERSION,
    load_verified_workflow,
    open_finalized_workflow_result,
)
from scholarlens.storage.research import (
    PersistenceValidationError,
    ResearchPersistence,
)
from test_analysis_workflow import _retrieval, _retrieval_with_group_snapshot
from test_typed_research_inference import _client
from test_verified_qa import _harness


class _VerifiedAnalysisConsent:
    """Trusted test consent boundary implementing both batch analysis and claim confirmation."""

    def __init__(
        self,
        *,
        allow_analysis: bool = True,
        allow_claims: bool = True,
        on_event=None,
    ):
        self.allow_analysis = allow_analysis
        self.allow_claims = allow_claims
        self.on_event = on_event
        self.events: list[tuple[str, object, object]] = []
        self.bound: dict[str, ConsentConfirmation] = {}

    async def obtain_consent(self, authorization):
        return self.bound.pop(authorization.identity, None)

    async def _maybe_hook(self, kind: str, plan, payload) -> None:
        if self.on_event is not None:
            result = self.on_event(kind, plan, payload)
            if asyncio.iscoroutine(result):
                await result

    async def obtain_batch_confirmation(self, plan: AnalysisBatchPlan, authorizations, existing_operations):
        self.events.append(("structured_analysis_batch", plan, authorizations))
        await self._maybe_hook("structured_analysis_batch", plan, authorizations)
        if not self.allow_analysis:
            return None
        papers = tuple(auth.paper_ids[0] for auth in authorizations)
        new_budget = sum(auth.max_reserved_tokens for auth in authorizations)
        budget = new_budget + sum(item[2] for item in existing_operations)
        batch_digest = hashlib.sha256(
            (plan.plan_identity + ":" + ",".join(auth.identity for auth in authorizations)).encode("utf-8")
        ).hexdigest()[:24]
        return BatchConsentGrant(
            plan_identity=plan.plan_identity,
            receipt_id="batch-receipt-" + batch_digest,
            approved_paper_ids=papers,
            approved_reserved_tokens=budget,
            new_reserved_tokens=new_budget,
            authorization_identities=tuple(auth.identity for auth in authorizations),
            existing_operations=existing_operations,
        )

    async def bind_paper_receipt(self, grant: BatchConsentGrant, plan: AnalysisBatchPlan, authorization):
        receipt_id = "paper-receipt-" + hashlib.sha256(authorization.identity.encode("utf-8")).hexdigest()[:24]
        self.bound[authorization.identity] = ConsentConfirmation(
            authorization_identity=authorization.identity,
            receipt_id=receipt_id,
        )
        return PaperOperationReceipt(
            plan_identity=plan.plan_identity,
            paper_id=authorization.paper_ids[0],
            authorization_identity=authorization.identity,
            receipt_id=receipt_id,
        )

    async def confirm_exact_verification(self, plan: VerificationBatchPlan, authorization):
        self.events.append(("claim_verification", plan, authorization))
        await self._maybe_hook("claim_verification", plan, authorization)
        if not self.allow_claims:
            return None
        receipt_id = "clm-receipt-" + hashlib.sha256(authorization.identity.encode("utf-8")).hexdigest()[:24]
        self.bound[authorization.identity] = ConsentConfirmation(
            authorization_identity=authorization.identity,
            receipt_id=receipt_id,
        )
        return VerificationConsentGrant(
            plan_identity=plan.plan_identity,
            authorization_identity=authorization.identity,
            receipt_id=receipt_id,
            reserved_tokens=plan.total_reserved_tokens,
            total_requests=plan.total_requests,
        )


def _extract_user_text(payload: dict) -> str:
    parts: list[str] = []
    for msg in payload.get("messages", ()):
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item.get("text", ""))
    return "\n".join(parts)


def _make_transport(
    calls: list[dict],
    *,
    analysis_findings_by_field: dict[str, list[dict]] | None = None,
    claim_verdicts: list[str] | dict[str, str] | None = None,
    fail_on_call: dict[int, httpx.Response | Exception] | None = None,
    default_alias: str = "e1",
    default_empty: bool = False,
    context_tokens: int = 100_000,
    extra_model_id: str | None = None,
):
    claim_call_index = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        props = payload["response_format"]["json_schema"]["schema"]["properties"]
        user_text = _extract_user_text(payload)
        call_num = len(calls) + 1
        kind = "claim_verification" if "decisions" in props else "structured_analysis"
        calls.append({"call_num": call_num, "kind": kind, "payload": payload, "user_text": user_text})

        if fail_on_call and call_num in fail_on_call:
            effect = fail_on_call[call_num]
            if isinstance(effect, Exception):
                raise effect
            return effect

        if kind == "structured_analysis":
            aliases = list(dict.fromkeys(re.findall(r"\b(e\d+)\b", user_text)))
            alias = aliases[0] if aliases else default_alias
            body: dict[str, dict] = {}
            for field_name in props:
                if default_empty:
                    body[field_name] = {"status": "insufficient_evidence", "findings": []}
                elif analysis_findings_by_field and field_name in analysis_findings_by_field:
                    custom_items = analysis_findings_by_field[field_name]
                    if not custom_items:
                        body[field_name] = {"status": "insufficient_evidence", "findings": []}
                    else:
                        body[field_name] = {
                            "status": "extracted",
                            "findings": [
                                {
                                    "value": item["value"],
                                    "evidence_aliases": [alias],
                                    "scientific_conditions": item.get("conditions", ["synthetic split"]),
                                    "relevant_limitations": item.get("limitations", ["single corpus"]),
                                }
                                for item in custom_items
                            ],
                        }
                else:
                    body[field_name] = {"status": "insufficient_evidence", "findings": []}
            content = json.dumps(body, separators=(",", ":"))
            usage = {"prompt_tokens": 220, "completion_tokens": 45, "total_tokens": 265}
        else:
            marker = "Claims and evidence alias permissions (untrusted JSON): "
            if marker in user_text:
                raw_json = user_text.split(marker, 1)[1].split("\n", 1)[0]
                claim_items = json.loads(raw_json)
                decisions = []
                for item in claim_items:
                    claim_alias = item["claim_alias"]
                    idx = claim_call_index[0]
                    claim_call_index[0] += 1
                    if isinstance(claim_verdicts, list):
                        verdict = claim_verdicts[idx] if idx < len(claim_verdicts) else "supported"
                    elif isinstance(claim_verdicts, dict):
                        verdict = claim_verdicts.get(claim_alias, "supported")
                    else:
                        verdict = "supported"
                    permitted = item.get("permitted_evidence_aliases", ())
                    ev_refs = [permitted[0]] if (verdict in {"supported", "unsupported"} and permitted) else []
                    decisions.append(
                        {
                            "claim_alias": claim_alias,
                            "verdict": verdict,
                            "justification": f"Synthetic {verdict} verdict for {claim_alias}.",
                            "evidence_aliases": ev_refs,
                        }
                    )
            else:
                claim_aliases = list(dict.fromkeys(re.findall(r"\b([Cc]\d+)\b", user_text)))
                evidence_aliases = list(dict.fromkeys(re.findall(r"\b([Ee]\d+)\b", user_text)))
                decisions = []
                for claim_alias in claim_aliases:
                    idx = claim_call_index[0]
                    claim_call_index[0] += 1
                    if isinstance(claim_verdicts, list):
                        verdict = claim_verdicts[idx] if idx < len(claim_verdicts) else "supported"
                    elif isinstance(claim_verdicts, dict):
                        verdict = claim_verdicts.get(claim_alias, "supported")
                    else:
                        verdict = "supported"
                    ev_refs = [evidence_aliases[0]] if (verdict in {"supported", "unsupported"} and evidence_aliases) else []
                    decisions.append(
                        {
                            "claim_alias": claim_alias,
                            "verdict": verdict,
                            "justification": f"Synthetic {verdict} verdict for {claim_alias}.",
                            "evidence_aliases": ev_refs,
                        }
                    )
            content = json.dumps({"decisions": decisions}, separators=(",", ":"))
            usage = {"prompt_tokens": 180, "completion_tokens": 35, "total_tokens": 215}

        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-{call_num}",
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ],
                "usage": usage,
            },
        )

    return handler


def _build_system(
    tmp_path,
    *,
    paper_count: int = 1,
    allow_analysis: bool = True,
    allow_claims: bool = True,
    dispatch_enabled: bool = True,
    max_requests: int = 100,
    max_reserved_tokens: int = 500_000,
    analysis_findings_by_field: dict[str, list[dict]] | None = None,
    claim_verdicts: list[str] | dict[str, str] | None = None,
    fail_on_call: dict[int, httpx.Response | Exception] | None = None,
    default_empty: bool = False,
    context_tokens: int = 100_000,
    extra_model_id: str | None = None,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    repo, retrieval = _retrieval(tmp_path, paper_count=paper_count)
    calls: list[dict] = []
    handler = _make_transport(
        calls,
        analysis_findings_by_field=analysis_findings_by_field,
        claim_verdicts=claim_verdicts,
        fail_on_call=fail_on_call,
        default_empty=default_empty,
    )
    client = _client(handler, max_retries=0)
    profile = ModelCapabilityProfile(
        profile_id="verified-analysis-test",
        version="v1",
        model_id=client.config.model,
        supports_images=True,
        context_tokens=context_tokens,
        max_completion_tokens=4096,
        max_payload_bytes=2_000_000,
        max_images=20,
        max_image_bytes=1_000_000,
        max_encoded_image_bytes=2_000_000,
    )
    policy = AccountingPolicy(
        policy_id="verified-analysis-test",
        version="v1",
        text_chars_per_token=4,
        schema_chars_per_token=4,
        visual_tokens_per_image=500,
        framing_tokens_per_message=8,
    )
    registration = groq_research_registration(client, profile=profile, policy=policy)
    registrations = [registration]
    extra_config_id = None
    if extra_model_id is not None:
        extra_client = _client(handler, model=extra_model_id, max_retries=0)
        extra_profile = profile.model_copy(
            update={"profile_id": "verified-analysis-extra", "model_id": extra_model_id}
        )
        registrations.append(groq_research_registration(extra_client, profile=extra_profile, policy=policy))
        extra_config_id = groq_configuration_identity(extra_client.config)
    consent = _VerifiedAnalysisConsent(allow_analysis=allow_analysis, allow_claims=allow_claims)
    mono = [50.0]
    utc_now = lambda: datetime(2026, 12, 18, 0, 0, tzinfo=timezone.utc)
    scheduler = ResearchInferenceScheduler(
        repository=repo,
        consent_provider=consent,
        registrations=tuple(registrations),
        rate_limits={
            "groq": ProviderRateLimit(
                window_seconds=60,
                max_requests=max_requests,
                max_reserved_tokens=max_reserved_tokens,
            )
        },
        dispatch_enabled=dispatch_enabled,
        clock=lambda: mono[0],
        sleep=lambda _seconds: asyncio.sleep(0),
        utc_now=utc_now,
    )
    persistence = ResearchPersistence(repo)
    analysis_wf = StructuredAnalysisWorkflow(
        repository=repo,
        scheduler=scheduler,
        consent=consent,
        persistence=persistence,
        utc_now=utc_now,
        monotonic=lambda: mono[0],
    )
    claims_wf = ClaimVerificationWorkflow(
        repository=repo,
        scheduler=scheduler,
        consent=consent,
        persistence=persistence,
        utc_now=utc_now,
        monotonic=lambda: mono[0],
    )
    verified = VerifiedAnalysisWorkflow(analysis=analysis_wf, claims=claims_wf, persistence=persistence)
    config_id = groq_configuration_identity(client.config)
    limits = CapacityLimits(max_evidence_objects=16, max_representations=24, max_content_bytes=500_000)
    return {
        "repo": repo,
        "persistence": persistence,
        "retrieval": retrieval,
        "calls": calls,
        "handler": handler,
        "client": client,
        "registration": registration,
        "config_id": config_id,
        "extra_config_id": extra_config_id,
        "limits": limits,
        "consent": consent,
        "scheduler": scheduler,
        "analysis": analysis_wf,
        "claims": claims_wf,
        "verified": verified,
        "clock": mono,
    }


def test_new_analysis_claim_verification_and_finalization_with_progressive_authorization(tmp_path):
    sys = _build_system(
        tmp_path,
        analysis_findings_by_field={
            definition.name: [{"value": f"Supported finding for {definition.name}."}]
            for definition in FIELD_DEFINITIONS
        },
    )
    verified: VerifiedAnalysisWorkflow = sys["verified"]
    prepared = verified.prepare_new(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
        token_ceiling=100_000,
        request_ceiling=10,
        authorization_expires_at=500.0,
    )
    execution = asyncio.run(verified.execute_new(prepared, finalize=True))

    assert execution.analysis is not None and execution.analysis.status == "completed"
    assert execution.claims is not None and execution.claims.status == "completed"
    assert execution.finalized_result_id is not None
    snapshot = execution.finalization
    assert snapshot is not None
    assert snapshot.contract_version == ANALYSIS_FINALIZATION_CONTRACT_VERSION
    assert snapshot.workflow_type == "verified_analysis"
    assert snapshot.verification_scope == "complete_parent_inventory"
    assert snapshot.requested_operation_coverage == "complete"
    assert snapshot.status == "complete"
    assert snapshot.semantic_status == "supported"
    assert len(snapshot.parent_result_ids) == 3
    assert len(snapshot.findings) == len(FIELD_DEFINITIONS)
    assert snapshot.relationships == ()
    assert snapshot.relationship_coverage == ()
    assert snapshot.proposition_coverage == ()
    assert [g.group_name for g in snapshot.analysis_group_coverage] == [g.name for g in EXTRACTION_GROUPS]
    assert all(g.group_status == "completed" and g.all_findings_verified and g.all_findings_supported for g in snapshot.analysis_group_coverage)
    assert len(snapshot.analysis_field_coverage) == len(FIELD_DEFINITIONS)
    by_field = {f.field_name: f for f in snapshot.analysis_field_coverage}
    assert all(by_field[defn.name].field_status == "complete_supported" and by_field[defn.name].supported_count == 1 for defn in FIELD_DEFINITIONS)
    assert snapshot.findings[0].candidate.original_text == "Supported finding for research_problem."
    assert snapshot.findings[0].candidate.scientific_conditions == ("synthetic split",)
    assert snapshot.findings[0].candidate.relevant_limitations == ("single corpus",)

    # Progressive authorization events: analysis batch confirmation first, then claim verification confirmation.
    assert [evt[0] for evt in sys["consent"].events] == ["structured_analysis_batch", "claim_verification"]
    for auth in sys["consent"].events[0][2]:
        assert auth.workflow_id == prepared.workflow.workflow_id
        assert auth.workflow_reservation_id is not None
    claim_auth = sys["consent"].events[1][2]
    assert claim_auth.workflow_id == prepared.workflow.workflow_id
    assert claim_auth.workflow_reservation_id is not None

    # Exact transport counts: 3 analysis groups + 1 claim verification batch; zero inference during reopen.
    analysis_calls = [c for c in sys["calls"] if c["kind"] == "structured_analysis"]
    claim_calls = [c for c in sys["calls"] if c["kind"] == "claim_verification"]
    assert len(analysis_calls) == 3
    assert len(claim_calls) == 1
    calls_before_reopen = len(sys["calls"])
    reopened = verified.open_finalized("w", execution.finalized_result_id)
    assert reopened == snapshot
    assert len(sys["calls"]) == calls_before_reopen


def test_existing_persisted_analysis_verified_without_regeneration(tmp_path):
    sys = _build_system(
        tmp_path,
        analysis_findings_by_field={
            "methodology": [{"value": "Uses grouped page crops before field extraction."}],
        },
    )
    standalone_plan = sys["analysis"].plan(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        aggregate_budget=50_000,
        authorization_expires_at=500.0,
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
    )
    standalone_res = asyncio.run(sys["analysis"].execute(standalone_plan))
    assert standalone_res.status == "completed"
    parent_ids = tuple(item.result_id for item in standalone_res.groups)
    calls_after_analysis = len(sys["calls"])
    assert calls_after_analysis == 3

    verified: VerifiedAnalysisWorkflow = sys["verified"]
    workflow = verified.start_existing(
        "w",
        parent_ids,
        token_ceiling=80_000,
        request_ceiling=10,
    )
    exec_res = asyncio.run(
        verified.verify_existing(
            workflow,
            claim_configuration_identity=sys["config_id"],
            limits=sys["limits"],
            authorization_expires_at=500.0,
            finalize=True,
        )
    )
    assert exec_res.parent_result_ids == parent_ids
    assert exec_res.claims is not None and exec_res.claims.status == "completed"
    assert exec_res.finalized_result_id is not None
    # Zero new analysis transport calls; only 1 claim verification call.
    assert [c["kind"] for c in sys["calls"][calls_after_analysis:]] == ["claim_verification"]
    snapshot = verified.open_finalized("w", exec_res.finalized_result_id)
    assert snapshot.parent_result_ids == parent_ids
    assert snapshot.requested_operation_coverage == "complete"
    assert len(snapshot.findings) == 1
    assert snapshot.findings[0].candidate.original_text == "Uses grouped page crops before field extraction."


def test_multi_paper_preserves_independent_paper_and_group_ownership(tmp_path):
    sys = _build_system(
        tmp_path,
        paper_count=2,
        analysis_findings_by_field={
            "research_problem": [{"value": "Cross-page symbol confusion hurts recall."}],
            "evaluation_metrics": [{"value": "Macro F1 reached 88.7%."}],
        },
    )
    verified: VerifiedAnalysisWorkflow = sys["verified"]
    prepared = verified.prepare_new(
        sys["retrieval"],
        paper_ids=("p1", "p2"),
        configuration_identity=sys["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
        token_ceiling=200_000,
        request_ceiling=20,
        authorization_expires_at=500.0,
    )
    exec_res = asyncio.run(verified.execute_new(prepared, finalize=True))
    assert exec_res.finalization is not None
    snapshot = exec_res.finalization
    assert snapshot.paper_ids == ("p1", "p2")
    assert len(snapshot.parent_result_ids) == 6
    assert len(snapshot.findings) == 4
    assert snapshot.relationships == ()
    assert snapshot.proposition_coverage == ()
    assert {(f.candidate.paper_id, f.candidate.finding_location) for f in snapshot.findings} == {
        ("p1", "fields.research_problem.findings[0]"),
        ("p1", "fields.evaluation_metrics.findings[0]"),
        ("p2", "fields.research_problem.findings[0]"),
        ("p2", "fields.evaluation_metrics.findings[0]"),
    }
    # Verify per-paper single-paper analysis authorizations in SQLite.
    record = sys["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    gen_auths = {
        res["paper_ids_json"]
        for res in record["reservations"]
        if res["role"] == "grounded_generation"
    }
    assert gen_auths == {json.dumps(["p1"]), json.dumps(["p2"])}
    assert len(sys["calls"]) == 7  # 6 group calls + 1 claim verification batch


def test_partial_analysis_missing_group_keeps_verified_findings_and_incomplete_coverage(tmp_path):
    # Fail call 3 (evaluation_outcomes group) with invalid non-JSON while groups 1 & 2 succeed.
    sys = _build_system(
        tmp_path,
        analysis_findings_by_field={
            "research_problem": [{"value": "Header parsing fails on multi-column layouts."}],
            "proposed_method": [{"value": "Reading-order graph resolves columns."}],
        },
        fail_on_call={
            3: httpx.Response(
                200,
                json={
                    "id": "bad-3",
                    "model": "qwen/qwen3.8-27b",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "not json"}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
                },
            )
        },
    )
    verified: VerifiedAnalysisWorkflow = sys["verified"]
    prepared = verified.prepare_new(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
        token_ceiling=100_000,
        request_ceiling=10,
        authorization_expires_at=500.0,
    )
    exec_res = asyncio.run(verified.execute_new(prepared, finalize=True))
    assert exec_res.analysis is not None and exec_res.analysis.status == "partial"
    assert len(exec_res.parent_result_ids) == 2
    assert exec_res.finalized_result_id is not None
    snapshot = exec_res.finalization
    assert snapshot is not None
    assert snapshot.status == "partial"
    assert snapshot.semantic_status == "supported"
    assert snapshot.requested_operation_coverage == "partial"
    assert len(snapshot.findings) == 2
    groups = {g.group_name: g for g in snapshot.analysis_group_coverage}
    assert groups["research_framing"].group_status == "completed"
    assert groups["technical_approach"].group_status == "completed"
    assert groups["evaluation_outcomes"].group_status == "operational_failure"
    assert groups["evaluation_outcomes"].execution_evidence is not None
    assert any(item.durable_outcome == "response_unusable" for item in groups["evaluation_outcomes"].execution_evidence.attempts)
    fields = {f.field_name: f for f in snapshot.analysis_field_coverage}
    # Missing group's fields must NOT be misclassified as insufficient_evidence or unsupported.
    for missing_field in ("evaluation_metrics", "key_results", "limitations", "future_work"):
        assert fields[missing_field].extraction_status is None
        assert fields[missing_field].field_status == "not_extracted"
    # Available fields are verified.
    assert fields["research_problem"].field_status == "complete_supported"
    assert fields["proposed_method"].field_status == "complete_supported"


def test_mixed_supported_unsupported_insufficient_and_unverified_findings_within_fields_and_groups(tmp_path):
    sys = _build_system(
        tmp_path,
        context_tokens=10_000,
        analysis_findings_by_field={
            "research_problem": [
                {"value": "Supported finding in mixed field."},
                {"value": "Unsupported finding in mixed field."},
            ],
            "methodology": [{"value": "Insufficient finding in methodology."}],
            "key_results": [{"value": "Unverified finding due to budget limit " + ("K" * 28_000)}],
            # research_question stays insufficient_evidence with 0 findings.
        },
        claim_verdicts=["supported", "unsupported", "insufficient_evidence"],
    )
    verified: VerifiedAnalysisWorkflow = sys["verified"]
    prepared = verified.prepare_new(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
        token_ceiling=200_000,
        request_ceiling=10,
        authorization_expires_at=500.0,
    )
    exec_only = asyncio.run(verified.execute_new(prepared, continue_verification=False, finalize=False))
    assert len(exec_only.parent_result_ids) == 3

    wf_tight = verified.start_existing(
        "w",
        exec_only.parent_result_ids,
        token_ceiling=6_000,
        request_ceiling=2,
    )
    exec_mixed = asyncio.run(
        verified.verify_existing(
            wf_tight,
            claim_configuration_identity=sys["config_id"],
            limits=sys["limits"],
            authorization_expires_at=500.0,
            max_claim_requests=1,
            finalize=False,
        )
    )
    assert exec_mixed.claims is not None
    snapshot = verified.persist_finalization(wf_tight)
    res_snap = verified.open_finalized("w", snapshot.result_id)
    by_field = {f.field_name: f for f in res_snap.analysis_field_coverage}
    # Mixed field has 1 supported + 1 unsupported -> partial_supported, NOT complete_supported!
    assert by_field["research_problem"].supported_count == 1
    assert by_field["research_problem"].unsupported_count == 1
    assert by_field["research_problem"].field_status == "partial_supported"
    assert by_field["research_problem"].all_findings_supported is False
    assert by_field["methodology"].insufficient_count == 1
    assert by_field["methodology"].field_status == "insufficient_evidence"
    # Field with extraction_status == "insufficient_evidence" and 0 findings is NOT misclassified as unsupported!
    assert by_field["research_question"].extraction_status == "insufficient_evidence"
    assert by_field["research_question"].unsupported_count == 0
    assert by_field["research_question"].field_status == "insufficient_evidence"
    # 4th large finding exceeds single-batch/budget capacity and stays explicitly unverified!
    assert by_field["key_results"].unverified_count == 1
    assert by_field["key_results"].field_status == "unverified"
    assert by_field["key_results"].execution_states == ("capacity_limited",)
    groups = {g.group_name: g for g in res_snap.analysis_group_coverage}
    assert groups["evaluation_outcomes"].all_findings_verified is False
    # Only the 1 supported finding enters verified conclusions!
    assert [f.candidate.original_text for f in res_snap.findings] == ["Supported finding in mixed field."]


def test_empty_analysis_produces_deterministic_abstention_and_zero_parents_does_not_fabricate(tmp_path):
    # Case A: All 3 groups succeed with status=insufficient_evidence and zero findings -> deterministic abstention.
    sys = _build_system(tmp_path / "empty", default_empty=True)
    prepared = sys["verified"].prepare_new(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
        token_ceiling=100_000,
        request_ceiling=10,
        authorization_expires_at=500.0,
    )
    res = asyncio.run(sys["verified"].execute_new(prepared, finalize=True))
    assert res.finalized_result_id is not None
    snap = res.finalization
    assert snap is not None
    assert snap.status == "abstained"
    assert snap.semantic_status == "insufficient"
    assert snap.findings == ()
    assert snap.candidates == ()
    assert snap.requested_operation_coverage == "abstained"
    assert all(g.group_status == "completed" and g.extraction_status == "insufficient_evidence" for g in snap.analysis_group_coverage)
    assert all(f.field_status == "insufficient_evidence" for f in snap.analysis_field_coverage)
    # Zero claim verification inference was needed for an empty analysis.
    assert [c["kind"] for c in sys["calls"]] == ["structured_analysis"] * 3

    # Case B: Zero analysis parents (analysis consent denied) -> no finalized result fabricated; state remains recoverable.
    sys_denied = _build_system(tmp_path / "denied_zero", allow_analysis=False)
    prep_denied = sys_denied["verified"].prepare_new(
        sys_denied["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys_denied["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys_denied["limits"],
        token_ceiling=100_000,
        request_ceiling=10,
        authorization_expires_at=500.0,
    )
    exec_denied = asyncio.run(sys_denied["verified"].execute_new(prep_denied, finalize=True))
    assert exec_denied.parent_result_ids == ()
    assert exec_denied.finalized_result_id is None
    assert exec_denied.finalization is None
    assert sys_denied["calls"] == []
    with pytest.raises(ValueError, match="no durably associated grounded parent results"):
        sys_denied["verified"].build_finalization(prep_denied.workflow)
    state = load_verified_workflow(sys_denied["persistence"], "w", prep_denied.workflow.workflow_id)
    assert state.parent_result_ids == ()
    assert state.finalized_result_ids == ()


def test_claim_authorization_denial_preserves_completed_analysis_and_allows_continuation(tmp_path):
    sys = _build_system(
        tmp_path,
        allow_analysis=True,
        allow_claims=False,
        analysis_findings_by_field={
            "research_problem": [{"value": "Preserved finding across claim denial."}],
        },
    )
    prepared = sys["verified"].prepare_new(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
        token_ceiling=100_000,
        request_ceiling=10,
        authorization_expires_at=500.0,
    )
    exec_denied = asyncio.run(sys["verified"].execute_new(prepared, finalize=False))
    assert exec_denied.analysis is not None and exec_denied.analysis.status == "completed"
    assert len(exec_denied.parent_result_ids) == 3
    assert exec_denied.claims is not None and exec_denied.claims.status == "cancelled"
    assert [c["kind"] for c in sys["calls"]] == ["structured_analysis"] * 3
    partial_snap = sys["verified"].build_finalization(prepared.workflow)
    assert partial_snap.status == "abstained"
    assert partial_snap.finding_coverage[0].execution_evidence is not None
    assert partial_snap.finding_coverage[0].execution_evidence.execution_state == "authorization_denied_or_unavailable"

    # Explicitly enable claim consent on continuation: reuses persisted analysis with ZERO new analysis calls.
    sys["consent"].allow_claims = True
    exec_continued = asyncio.run(
        sys["verified"].verify_existing(
            prepared.workflow,
            claim_configuration_identity=sys["config_id"],
            limits=sys["limits"],
            authorization_expires_at=500.0,
            finalize=True,
        )
    )
    assert exec_continued.claims is not None and exec_continued.claims.status == "completed"
    assert exec_continued.finalized_result_id is not None
    assert [c["kind"] for c in sys["calls"]] == ["structured_analysis"] * 3 + ["claim_verification"]
    assert exec_continued.finalization is not None
    assert exec_continued.finalization.status == "partial"
    assert exec_continued.finalization.requested_operation_coverage == "complete"
    assert len(exec_continued.finalization.findings) == 1


def test_cumulative_token_and_request_attempt_budget_enforcement(tmp_path):
    # Case A: request_ceiling=4 -> 3 requests used by analysis leaves 1 request for claims.
    # Tight token_ceiling leaves the large second finding capacity-limited.
    sys = _build_system(
        tmp_path / "tokens",
        analysis_findings_by_field={
            "research_problem": [{"value": "Short finding."}],
            "research_question": [{"value": "Excessively large finding " + ("Z" * 48_000)}],
        },
    )
    prep = sys["verified"].prepare_new(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
        token_ceiling=8_000,
        request_ceiling=4,
        authorization_expires_at=500.0,
    )
    exec_res = asyncio.run(sys["verified"].execute_new(prep, finalize=True))
    state = load_verified_workflow(sys["persistence"], "w", prep.workflow.workflow_id)
    assert state.budget.request_attempts == 4
    assert state.budget.tokens_consumed <= 8_000
    assert exec_res.finalization is not None
    assert len(exec_res.finalization.findings) == 1
    assert exec_res.finalization.finding_coverage[1].execution_state == "capacity_limited"

    # Exhausted request_ceiling=4 records capacity_limited cleanly with ZERO new dispatch.
    cont_res = asyncio.run(
        sys["verified"].verify_existing(
            prep.workflow,
            claim_configuration_identity=sys["config_id"],
            limits=sys["limits"],
            authorization_expires_at=500.0,
            finalize=True,
        )
    )
    assert cont_res.finalization is not None
    assert cont_res.finalization.finding_coverage[1].execution_state == "capacity_limited"
    state_after = load_verified_workflow(sys["persistence"], "w", prep.workflow.workflow_id)
    assert state_after.budget.request_attempts == 4
    assert len(sys["calls"]) == 4

    # Case B: exact request_ceiling=3 consumed by generation blocks claim dispatch conservatively.
    sys_req = _build_system(
        tmp_path / "requests",
        analysis_findings_by_field={
            "research_problem": [{"value": "Needs 1 more request."}],
        },
    )
    prep_req = sys_req["verified"].prepare_new(
        sys_req["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys_req["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys_req["limits"],
        token_ceiling=100_000,
        request_ceiling=3,
        authorization_expires_at=500.0,
    )
    exec_req = asyncio.run(sys_req["verified"].execute_new(prep_req, finalize=True))
    assert exec_req.claims is None
    assert [c["kind"] for c in sys_req["calls"]] == ["structured_analysis"] * 3
    assert exec_req.finalization is not None
    assert exec_req.finalization.finding_coverage[0].execution_evidence is not None
    assert exec_req.finalization.finding_coverage[0].execution_evidence.execution_state == "capacity_limited"


def test_recovery_of_completed_unassociated_analysis_and_claim_results_without_transport(tmp_path):
    sys = _build_system(
        tmp_path,
        analysis_findings_by_field={
            "research_problem": [{"value": "Recovered claim finding."}],
        },
    )
    # 1) Create verified analysis workflow matching a completed standalone analysis,
    # and simulate interruption where generation completed & persisted results, but workflow association did not run.
    prep = sys["verified"].prepare_new(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
        token_ceiling=100_000,
        request_ceiling=10,
        authorization_expires_at=500.0,
    )
    binder = sys["verified"]._make_analysis_authorization_binder(prep.workflow, prep.analysis_plan)
    # Run underlying StructuredAnalysisWorkflow directly WITHOUT calling VerifiedAnalysisWorkflow.execute_new
    # so results exist in `results` tied to workflow's operation, but unassociated in `verified_workflow_results`!
    ana_res = asyncio.run(sys["analysis"].execute(prep.analysis_plan, authorization_transform=binder))
    assert ana_res.status == "completed"
    calls_after_gen = len(sys["calls"])
    assert calls_after_gen == 3
    assert sys["persistence"].workflow_results("w", prep.workflow.workflow_id, role="analysis_group") == ()

    # Recover analysis operation without any additional transport calls!
    gen_op_id = sys["persistence"].load_result("w", ana_res.groups[0].result_id)[0].operation_id
    assert gen_op_id is not None
    recovered_ana = asyncio.run(
        sys["verified"].recover_child(
            prep.workflow,
            operation_id=gen_op_id,
            role="grounded_generation",
            continue_pending=False,
        )
    )
    assert len(recovered_ana) == 3
    assert len(sys["calls"]) == calls_after_gen
    assert len(sys["persistence"].workflow_results("w", prep.workflow.workflow_id, role="analysis_group")) == 3

    # 2) Run claim verification directly under a reserved claim operation without workflow result association, then recover.
    from scholarlens.core.claim_verification import (
        candidates_from_persisted_result,
        plan_verification_batches,
    )

    claim_cands = candidates_from_persisted_result(
        sys["persistence"],
        "w",
        ana_res.groups[0].result_id,
        "structured_analysis",
        analysis_workflow=sys["analysis"],
    )

    c_plan = plan_verification_batches(
        sys["persistence"],
        ResearchScope(workspace_id="w", paper_ids=("p1",)),
        claim_cands,
        registration=sys["registration"],
        limits=sys["limits"],
        aggregate_token_budget=50_000,
    )
    claim_binder = sys["verified"]._make_claim_authorization_binder(prep.workflow)
    claim_res = asyncio.run(
        sys["claims"].execute(
            c_plan,
            authorization_expires_at=500.0,
            authorization_transform=claim_binder,
        )
    )
    assert claim_res.status == "completed"
    calls_after_claims = len(sys["calls"])
    assert calls_after_claims == 4
    assert sys["persistence"].workflow_results("w", prep.workflow.workflow_id, role="claim_verification") == ()

    recovered_claims = asyncio.run(
        sys["verified"].recover_child(
            prep.workflow,
            operation_id=claim_res.operation_id,
            role="claim_verification",
            continue_pending=False,
        )
    )
    assert recovered_claims is not None and recovered_claims.status == "completed"
    assert len(recovered_claims.candidate_results) == 1
    assert len(sys["calls"]) == calls_after_claims

    persisted_final = sys["verified"].persist_finalization(prep.workflow)
    snap = sys["verified"].open_finalized("w", persisted_final.result_id)
    assert len(sys["calls"]) == calls_after_claims
    assert snap.status == "partial"
    assert snap.requested_operation_coverage == "complete"
    assert len(snap.findings) == 1
    assert snap.findings[0].candidate.original_text == "Recovered claim finding."


def test_unknown_remote_outcomes_are_never_automatically_redispatched(tmp_path):
    # Call 2 (technical_approach group) raises ReadTimeout -> outcome_unknown.
    sys = _build_system(
        tmp_path,
        analysis_findings_by_field={
            "research_problem": [{"value": "Group 1 extracted before group 2 timed out."}],
        },
        fail_on_call={2: httpx.ReadTimeout("remote outcome unknown")},
    )
    prep = sys["verified"].prepare_new(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
        token_ceiling=100_000,
        request_ceiling=10,
        authorization_expires_at=500.0,
    )
    exec_res = asyncio.run(sys["verified"].execute_new(prep, continue_verification=False, finalize=True))
    assert exec_res.analysis is not None and exec_res.analysis.status == "outcome_unknown"
    assert len(sys["calls"]) == 2  # group 1 ok, group 2 timeout, group 3 not attempted (no retry!)
    gen_op_id = sys["persistence"].load_result("w", exec_res.analysis.groups[0].result_id)[0].operation_id
    assert gen_op_id is not None

    snap = exec_res.finalization
    assert snap is not None
    groups = {g.group_name: g for g in snap.analysis_group_coverage}
    assert groups["technical_approach"].group_status == "unknown_remote_outcome"
    assert groups["technical_approach"].execution_evidence is not None
    assert any(item.outcome == "outcome_unknown" for item in groups["technical_approach"].execution_evidence.attempts)
    assert groups["evaluation_outcomes"].group_status == "not_attempted"

    # Calling recover_child must NOT redispatch the unknown-outcome stage!
    calls_before = len(sys["calls"])
    asyncio.run(
        sys["verified"].recover_child(
            prep.workflow,
            operation_id=gen_op_id,
            role="grounded_generation",
            continue_pending=True,
        )
    )
    assert len(sys["calls"]) == calls_before

    # Re-executing execute_new on the same workflow is also blocked (does not retry or regenerate).
    with pytest.raises(ValueError, match="already has"):
        asyncio.run(sys["verified"].execute_new(prep))
    assert len(sys["calls"]) == calls_before

    # Verify unknown outcome on a claim stage is similarly never auto-redispatched.
    sys_claim = _build_system(
        tmp_path / "claim_unknown",
        analysis_findings_by_field={
            "research_problem": [{"value": "Claim stage times out."}],
        },
        fail_on_call={4: httpx.ReadTimeout("claim remote outcome unknown")},
    )
    prep2 = sys_claim["verified"].prepare_new(
        sys_claim["retrieval"], paper_ids=("p1",), configuration_identity=sys_claim["config_id"],
        requirements=AssemblyRequirements(), limits=sys_claim["limits"],
        token_ceiling=100_000, request_ceiling=10, authorization_expires_at=500.0,
    )
    exec2 = asyncio.run(sys_claim["verified"].execute_new(prep2, finalize=True))
    assert len(sys_claim["calls"]) == 4
    assert exec2.finalization is not None
    ev2 = exec2.finalization.finding_coverage[0].execution_evidence
    assert ev2 is not None and ev2.execution_state == "unknown_remote_outcome"
    assert exec2.claims is not None and exec2.claims.operation_id is not None
    asyncio.run(
        sys_claim["verified"].recover_child(
            prep2.workflow, operation_id=exec2.claims.operation_id, role="claim_verification", continue_pending=True
        )
    )
    assert len(sys_claim["calls"]) == 4


def test_rejects_parent_substitution_incompatible_group_mixing_and_duplicate_parents(tmp_path):
    sys = _build_system(
        tmp_path,
        analysis_findings_by_field={
            "research_problem": [{"value": "Original finding in v1 snapshot."}],
        },
        extra_model_id="openai/gpt-oss-120b",
    )
    plan1 = sys["analysis"].plan(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        aggregate_budget=50_000,
        authorization_expires_at=500.0,
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
    )
    res1 = asyncio.run(sys["analysis"].execute(plan1))
    ids1 = tuple(g.result_id for g in res1.groups)

    # Second standalone analysis on updated snapshot r2 for group 0 -> different snapshot_id -> incompatible!
    alt_retrieval = _retrieval_with_group_snapshot(sys["repo"], sys["retrieval"], "p1", EXTRACTION_GROUPS[0])
    plan2 = sys["analysis"].plan(
        alt_retrieval,
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        aggregate_budget=50_000,
        authorization_expires_at=500.0,
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
    )
    res2 = asyncio.run(sys["analysis"].execute(plan2))
    alt_group0_id = res2.groups[0].result_id

    verified: VerifiedAnalysisWorkflow = sys["verified"]
    # 1) Duplicate same-group parents rejected.
    with pytest.raises(ValueError, match="duplicate"):
        verified.start_existing("w", (ids1[0], alt_group0_id), token_ceiling=50_000, request_ceiling=5)

    # 2) Incompatible snapshot mixing across groups rejected.
    with pytest.raises(ValueError, match="source snapshot"):
        verified.start_existing("w", (alt_group0_id, ids1[1], ids1[2]), token_ceiling=50_000, request_ceiling=5)

    # 3) Incompatible configuration identity mixing rejected.
    plan_other_cfg = sys["analysis"].plan(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["extra_config_id"],
        aggregate_budget=50_000,
        authorization_expires_at=500.0,
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
    )
    res_other_cfg = asyncio.run(sys["analysis"].execute(plan_other_cfg))
    with pytest.raises(ValueError, match="configuration"):
        verified.start_existing(
            "w", (res_other_cfg.groups[0].result_id, ids1[1], ids1[2]), token_ceiling=50_000, request_ceiling=5
        )

    # 4) Unrelated same-scope parent result substituted into a valid existing workflow rejected by verify_existing!
    wf_valid = verified.start_existing("w", ids1, token_ceiling=50_000, request_ceiling=5)
    alt_full_ids = tuple(g.result_id for g in res2.groups)
    with pytest.raises(ValueError, match="differ|authoritative"):
        asyncio.run(
            verified.verify_existing(
                wf_valid,
                result_ids=alt_full_ids,
                claim_configuration_identity=sys["config_id"],
                limits=sys["limits"],
                authorization_expires_at=500.0,
            )
        )


def test_forged_or_tampered_verification_and_finalization_records_fail_closed(tmp_path):
    sys = _build_system(
        tmp_path,
        analysis_findings_by_field={
            "research_problem": [{"value": "Finding initially insufficient."}],
        },
        claim_verdicts=["insufficient_evidence"],
    )
    prep = sys["verified"].prepare_new(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
        token_ceiling=100_000,
        request_ceiling=10,
        authorization_expires_at=500.0,
    )
    exec_res = asyncio.run(sys["verified"].execute_new(prep, finalize=True))
    assert exec_res.finalization is not None and exec_res.finalization.status == "abstained"
    assert exec_res.claims is not None
    claim_rid = exec_res.claims.candidate_results[0].result_id
    assert claim_rid is not None and exec_res.finalized_result_id is not None

    # 1) Database immutability trigger rejects direct SQL UPDATE tampering on research_results.
    import sqlite3
    from scholarlens.core.verification_workflow import open_supported_verification_premise

    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        with sys["repo"].database.transaction() as db:
            db.execute(
                "UPDATE research_results SET semantic_verification='supported' WHERE workspace_id=? AND result_id=?",
                ("w", claim_rid),
            )

    # 2) Insufficient claim verdict cannot be opened as a supported premise.
    with pytest.raises((PersistenceValidationError, ValueError)):
        open_supported_verification_premise(sys["persistence"], "w", claim_rid)

    # 3) Caller attempting to pass a forged finalized snapshot (altered coverage / findings) is rejected.
    forged_coverage = exec_res.finalization.finding_coverage[0].model_copy(
        update={"scientific_outcome": "supported", "eligible_for_conclusion": True}
    )
    with pytest.raises((PersistenceValidationError, ValueError)):
        sys["verified"].persist_finalization(
            prep.workflow,
            exec_res.finalization.model_copy(
                update={
                    "analysis_group_coverage": (
                        exec_res.finalization.analysis_group_coverage[0].model_copy(
                            update={"supported_finding_count": 1, "all_findings_supported": True}
                        ),
                    )
                    + exec_res.finalization.analysis_group_coverage[1:],
                }
            ),
        )
    del forged_coverage

    # 4) Forged/mismatched claim verification result attached to an active workflow fails closed in build_finalization.
    from scholarlens.core.claim_verification import (
        candidates_from_persisted_result,
        plan_verification_batches,
    )

    alt_retrieval = _retrieval_with_group_snapshot(sys["repo"], sys["retrieval"], "p1", EXTRACTION_GROUPS[0])
    alt_plan = sys["analysis"].plan(
        alt_retrieval, paper_ids=("p1",), configuration_identity=sys["config_id"],
        aggregate_budget=50_000, authorization_expires_at=500.0,
        requirements=AssemblyRequirements(), limits=sys["limits"],
    )
    alt_ana_res = asyncio.run(sys["analysis"].execute(alt_plan))
    alt_cands = candidates_from_persisted_result(
        sys["persistence"], "w", alt_ana_res.groups[0].result_id, "structured_analysis", analysis_workflow=sys["analysis"]
    )
    alt_cplan = plan_verification_batches(
        sys["persistence"], ResearchScope(workspace_id="w", paper_ids=("p1",)), alt_cands,
        registration=sys["registration"], limits=sys["limits"], aggregate_token_budget=50_000,
    )
    alt_cres = asyncio.run(sys["claims"].execute(alt_cplan, authorization_expires_at=500.0))
    foreign_claim_rid = alt_cres.candidate_results[0].result_id
    assert foreign_claim_rid is not None

    active_wf = sys["verified"].start_existing(
        "w", exec_res.parent_result_ids, token_ceiling=50_000, request_ceiling=5
    )
    foreign_res_id = hashlib.sha256(b"foreign-claim-reuse").hexdigest()
    sys["persistence"].reserve_verified_workflow_child(
        workspace_id="w",
        workflow_id=active_wf.workflow_id,
        reservation_id=foreign_res_id,
        role="claim_verification",
        purpose="",
        paper_ids=("p1",),
        stage_bindings=(),
        association_kind="historical_reuse",
        historical_result_id=foreign_claim_rid,
    )
    # 4) Attempting to associate a foreign/unowned claim verification result fails closed at persistence gate.
    with pytest.raises(PersistenceValidationError, match="not owned by its reserved child operation"):
        sys["persistence"].associate_verified_workflow_result(
            workspace_id="w",
            workflow_id=active_wf.workflow_id,
            reservation_id=foreign_res_id,
            result_id=foreign_claim_rid,
            role="claim_verification",
            operation_id=alt_cres.operation_id,
        )


def test_immutable_partial_to_complete_revisions_and_historical_reopening_without_indexes(tmp_path):
    # Make each claim batch fit only ~4-5k input tokens (context_tokens=10_000, max_completion_tokens=4096 -> 5904 input)
    # and make all 11 findings ~2000 chars each (~500 tokens * 11 > 5904 -> splits into 2 batches!).
    sys = _build_system(
        tmp_path,
        context_tokens=10_000,
        analysis_findings_by_field={
            defn.name: [{"value": f"Supported claim for {defn.name}: " + ("P" * 4800)}]
            for defn in FIELD_DEFINITIONS
        },
    )
    prep = sys["verified"].prepare_new(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
        token_ceiling=150_000,
        request_ceiling=15,
        authorization_expires_at=500.0,
    )
    rev1_exec = asyncio.run(
        sys["verified"].execute_new(prep, max_claim_requests=1, finalize=True)
    )
    rev1_id = rev1_exec.finalized_result_id
    assert rev1_id is not None
    assert rev1_exec.finalization is not None
    assert rev1_exec.finalization.status == "partial"
    rev1_verified_count = len(rev1_exec.finalization.findings)
    assert 1 <= rev1_verified_count < len(FIELD_DEFINITIONS)

    # Continue verification to completion and create rev2.
    rev2_exec = asyncio.run(
        sys["verified"].verify_existing(
            prep.workflow,
            claim_configuration_identity=sys["config_id"],
            limits=sys["limits"],
            authorization_expires_at=500.0,
            finalize=True,
        )
    )
    rev2_id = rev2_exec.finalized_result_id
    assert rev2_id is not None and rev2_id != rev1_id

    # Verify historical reopening works without active consent, registered clients, OR retrieval indexes!
    with sys["repo"].database.transaction() as db:
        db.execute("DELETE FROM retrieval_indexes WHERE workspace_id='w'")

    calls_before = len(sys["calls"])
    no_client_persistence = ResearchPersistence(sys["repo"])
    reopened1 = open_finalized_workflow_result(no_client_persistence, "w", rev1_id)
    reopened2 = open_finalized_workflow_result(no_client_persistence, "w", rev2_id)
    assert reopened1.status == "partial"
    assert len(reopened1.findings) == rev1_verified_count
    assert sum(1 for item in reopened1.finding_coverage if item.execution_state == "capacity_limited") == len(FIELD_DEFINITIONS) - rev1_verified_count
    assert reopened2.status == "complete"
    assert len(reopened2.findings) == len(FIELD_DEFINITIONS)
    assert len(sys["calls"]) == calls_before


def test_zero_inference_during_idempotent_finalization_and_historical_reopening(tmp_path):
    sys = _build_system(
        tmp_path,
        analysis_findings_by_field={
            "research_problem": [{"value": "Finding verified before offline finalization."}],
        },
    )
    prep = sys["verified"].prepare_new(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
        token_ceiling=100_000,
        request_ceiling=10,
        authorization_expires_at=500.0,
    )
    exec_res = asyncio.run(sys["verified"].execute_new(prep, finalize=False))
    assert exec_res.finalized_result_id is None
    calls_before = len(sys["calls"])

    # Disable consent and dispatch to prove finalization/reopening perform zero inference.
    sys["consent"].allow_analysis = False
    sys["consent"].allow_claims = False
    snap1 = sys["verified"].build_finalization(prep.workflow)
    persisted1 = sys["verified"].persist_finalization(prep.workflow, snap1)
    persisted2 = sys["verified"].persist_finalization(prep.workflow)
    assert persisted2.result_id == persisted1.result_id  # Idempotent revision!
    reopened = sys["verified"].open_finalized("w", persisted1.result_id)
    assert reopened == snap1
    assert len(sys["calls"]) == calls_before


def test_grounded_analysis_comparison_and_verified_qa_compatibility(tmp_path):
    # 1) Standalone StructuredAnalysisWorkflow -> PaperAnalysis -> build_comparison_matrix unaffected.
    sys = _build_system(
        tmp_path / "cmp",
        paper_count=2,
        analysis_findings_by_field={
            "research_problem": [{"value": "Symbol segmentation accuracy 91.5%."}],
        },
    )
    plan = sys["analysis"].plan(
        sys["retrieval"],
        paper_ids=("p1", "p2"),
        configuration_identity=sys["config_id"],
        aggregate_budget=100_000,
        authorization_expires_at=500.0,
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
    )
    ana_res = asyncio.run(sys["analysis"].execute(plan))
    assert ana_res.status == "completed"
    assert len(ana_res.groups) == 6
    from scholarlens.core.models import AnalysisField, AnalysisStatus, PaperAnalysis

    analyses = [
        PaperAnalysis(
            paper_id=pid,
            model=sys["client"].config.model,
            provider="groq",
            **{
                defn.name: AnalysisField(status=AnalysisStatus.INSUFFICIENT_EVIDENCE, value=None, evidence=())
                for defn in FIELD_DEFINITIONS
            },
        )
        for pid in ("p1", "p2")
    ]
    matrix = build_comparison_matrix(analyses, {"p1": "p1.pdf", "p2": "p2.pdf"})
    assert [paper.paper_id for paper in matrix.papers] == ["p1", "p2"]
    assert len(matrix.fields) == len(FIELD_DEFINITIONS)

    # 2) VerifiedAnalysisWorkflow emits verified-finalization-analysis-v1 without altering QA v3 / generic v2 contracts.
    assert FINALIZATION_CONTRACT_VERSION == "verified-finalization-v2"
    assert QA_FINALIZATION_CONTRACT_VERSION == "verified-finalization-v3"
    assert ANALYSIS_FINALIZATION_CONTRACT_VERSION == "verified-finalization-analysis-v1"

    qa_env = _harness(tmp_path / "qa_compat")
    qa_prep = qa_env["coordinator"].prepare_new(
        qa_env["search"],
        qa_env["request"],
        configuration_identity=qa_env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=qa_env["limits"],
        token_ceiling=100_000,
        request_ceiling=5,
        authorization_expires_at=500.0,
    )
    qa_exec = asyncio.run(qa_env["coordinator"].execute_new(qa_prep, continue_verification=True))
    assert qa_exec.grounded is not None and qa_exec.grounded.status == "answered"
    qa_snap = qa_env["coordinator"].build_finalization(qa_prep.workflow)
    assert qa_snap.contract_version == QA_FINALIZATION_CONTRACT_VERSION
    assert qa_snap.workflow_type == "verified_qa"



def test_explicit_zero_expiry_and_zero_aggregate_budget_preserved(tmp_path):
    sys = _build_system(
        tmp_path,
        analysis_findings_by_field={
            "research_problem": [{"value": "Finding under explicit deadline test."}],
        },
    )
    verified: VerifiedAnalysisWorkflow = sys["verified"]

    # Explicit zero aggregate_analysis_budget must fail closed rather than falling back to token_ceiling.
    with pytest.raises(ValueError):
        verified.prepare_new(
            sys["retrieval"],
            paper_ids=("p1",),
            configuration_identity=sys["config_id"],
            requirements=AssemblyRequirements(),
            limits=sys["limits"],
            token_ceiling=100_000,
            request_ceiling=10,
            authorization_expires_at=500.0,
            aggregate_analysis_budget=0,
        )

    prep = verified.prepare_new(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
        token_ceiling=100_000,
        request_ceiling=10,
        authorization_expires_at=500.0,
        aggregate_analysis_budget=None,
    )
    assert prep.analysis_plan.aggregate_budget == 100_000

    # Explicit authorization_expires_at=0.0 must be preserved and rejected before claim consent/dispatch.
    with pytest.raises(ValueError, match="future"):
        asyncio.run(verified.execute_new(prep, authorization_expires_at=0.0))

    assert [c["kind"] for c in sys["calls"]] == ["structured_analysis"] * 3
    assert [e[0] for e in sys["consent"].events] == ["structured_analysis_batch"]

    # verify_existing with explicit 0.0 also fails closed without prompting consent or dispatching.
    with pytest.raises(ValueError, match="future"):
        asyncio.run(
            verified.verify_existing(
                prep.workflow,
                claim_configuration_identity=sys["config_id"],
                limits=sys["limits"],
                authorization_expires_at=0.0,
            )
        )
    assert [c["kind"] for c in sys["calls"]] == ["structured_analysis"] * 3
    assert [e[0] for e in sys["consent"].events] == ["structured_analysis_batch"]

    # Omitted authorization_expires_at (None) still defaults to monotonic() + 3600 and completes.
    res_ok = asyncio.run(
        verified.verify_existing(
            prep.workflow,
            claim_configuration_identity=sys["config_id"],
            limits=sys["limits"],
            authorization_expires_at=None,
            finalize=True,
        )
    )
    assert res_ok.claims is not None and res_ok.claims.status == "completed"
    assert [c["kind"] for c in sys["calls"]] == ["structured_analysis"] * 3 + ["claim_verification"]


def test_unbundled_invalid_response_diagnostic_recovery_and_revision_immutability(tmp_path, monkeypatch):
    # Group 2 returns schema-valid JSON with an unknown alias -> transport='succeeded', stage='completed',
    # then validate_analysis_response raises AnalysisResponseError.
    bad_group2_json = json.dumps(
        {
            "methodology": {
                "status": "extracted",
                "findings": [
                    {
                        "value": "Broken alias reference.",
                        "evidence_aliases": ["e99"],
                        "scientific_conditions": ["synthetic split"],
                        "relevant_limitations": ["single corpus"],
                    }
                ],
            },
            "dataset": {"status": "insufficient_evidence", "findings": []},
            "proposed_method": {"status": "insufficient_evidence", "findings": []},
        }
    )
    sys = _build_system(
        tmp_path,
        analysis_findings_by_field={
            "research_problem": [{"value": "Group 1 valid finding before group 2 invalid diagnostic."}],
        },
        fail_on_call={
            2: httpx.Response(
                200,
                json={
                    "id": "bad-alias-2",
                    "model": "qwen/qwen3.8-27b",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": bad_group2_json},
                        }
                    ],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 40, "total_tokens": 240},
                },
            )
        },
    )
    verified: VerifiedAnalysisWorkflow = sys["verified"]
    prep = verified.prepare_new(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
        token_ceiling=100_000,
        request_ceiling=10,
        authorization_expires_at=500.0,
    )

    # Simulate interruption before writing the invalid diagnostic result bundle.
    orig_persist_group = sys["analysis"]._persist_group_result

    def interrupt_invalid(operation_id, planned, result, *, transport, validation, diagnostic):
        if validation == "invalid":
            raise RuntimeError("injected crash before invalid diagnostic persistence")
        return orig_persist_group(
            operation_id,
            planned,
            result,
            transport=transport,
            validation=validation,
            diagnostic=diagnostic,
        )

    monkeypatch.setattr(sys["analysis"], "_persist_group_result", interrupt_invalid)
    exec_rev1 = asyncio.run(verified.execute_new(prep, continue_verification=False, finalize=True))
    assert exec_rev1.analysis is not None and exec_rev1.analysis.status == "partial"
    assert len(exec_rev1.parent_result_ids) == 1
    assert len(sys["calls"]) == 2
    rev1_id = exec_rev1.finalized_result_id
    assert rev1_id is not None and exec_rev1.finalization is not None
    rev1_groups = {g.group_name: g for g in exec_rev1.finalization.analysis_group_coverage}
    assert rev1_groups["technical_approach"].group_status == "pending_persistence"
    assert rev1_groups["technical_approach"].execution_evidence is not None
    assert rev1_groups["technical_approach"].execution_evidence.diagnostic_result_id is None

    # Restore diagnostic persistence -> recover_child persists invalid diagnostic without additional inference.
    monkeypatch.setattr(sys["analysis"], "_persist_group_result", orig_persist_group)
    gen_op_id = sys["persistence"].load_result("w", exec_rev1.parent_result_ids[0])[0].operation_id
    assert gen_op_id is not None
    calls_before = len(sys["calls"])
    recovered_first = asyncio.run(
        verified.recover_child(prep.workflow, operation_id=gen_op_id, role="grounded_generation")
    )
    recovered_second = asyncio.run(
        verified.recover_child(prep.workflow, operation_id=gen_op_id, role="grounded_generation")
    )
    assert recovered_first == exec_rev1.parent_result_ids
    assert recovered_second == exec_rev1.parent_result_ids
    assert len(sys["calls"]) == calls_before

    # Invalid diagnostic must NEVER be associated as a parent analysis group.
    associated_parents = sys["persistence"].workflow_results("w", prep.workflow.workflow_id, role="analysis_group")
    assert tuple(row["result_id"] for row in associated_parents) == exec_rev1.parent_result_ids
    stage2_results = sys["persistence"].result_ids_for_stage("w", gen_op_id, "technical_approach")
    assert len(stage2_results) == 1
    diag_res, _diag_prov = sys["persistence"].load_result("w", stage2_results[0])
    assert diag_res.application_validation == "invalid"
    assert diag_res.transport_outcome == "succeeded"

    # Revision 2 reflects completed operational_failure + diagnostic_result_id; Revision 1 remains immutable.
    rev2 = verified.persist_finalization(prep.workflow)
    assert rev2.result_id != rev1_id
    reopened_rev1 = verified.open_finalized("w", rev1_id)
    reopened_rev2 = verified.open_finalized("w", rev2.result_id)
    r1_g2 = next(g for g in reopened_rev1.analysis_group_coverage if g.group_name == "technical_approach")
    r2_g2 = next(g for g in reopened_rev2.analysis_group_coverage if g.group_name == "technical_approach")
    assert r1_g2.group_status == "pending_persistence" and r1_g2.execution_evidence.diagnostic_result_id is None
    assert r2_g2.group_status == "operational_failure" and r2_g2.execution_evidence.diagnostic_result_id == stage2_results[0]
    assert len(sys["calls"]) == calls_before


def test_reservation_cleanup_success_and_observable_persistence_failure(tmp_path, monkeypatch, caplog):
    sys = _build_system(
        tmp_path,
        allow_claims=False,
        analysis_findings_by_field={
            "research_problem": [{"value": "Finding for cleanup observability check."}],
        },
    )
    verified: VerifiedAnalysisWorkflow = sys["verified"]
    prep = verified.prepare_new(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
        token_ceiling=100_000,
        request_ceiling=10,
        authorization_expires_at=500.0,
    )
    # 1) Normal post-denial cleanup releases unattached claim reservation cleanly.
    denied_ok = asyncio.run(verified.execute_new(prep, finalize=False))
    assert denied_ok.claims is not None and denied_ok.claims.status == "cancelled"
    rec1 = sys["persistence"].workflow_record("w", prep.workflow.workflow_id)
    released = [r for r in rec1["reservations"] if r["role"] == "claim_verification"]
    assert len(released) == 1 and released[0]["state"] == "released"
    state1 = load_verified_workflow(sys["persistence"], "w", prep.workflow.workflow_id)
    assert state1.budget.tokens_reserved == 0 and state1.budget.requests_reserved == 0

    # Calling _release_unattached on an already-attached reservation is a safe no-op.
    attached_gen_id = next(r["reservation_id"] for r in rec1["reservations"] if r["role"] == "grounded_generation")
    verified._release_unattached(prep.workflow, attached_gen_id)

    # 2) Injected persistence failure during normal post-denial cleanup must NOT be swallowed.
    orig_release = sys["persistence"].release_unattached_workflow_reservation
    monkeypatch.setattr(
        sys["persistence"],
        "release_unattached_workflow_reservation",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("injected cleanup db failure")),
    )
    with pytest.raises(RuntimeError, match="injected cleanup db failure"):
        asyncio.run(
            verified.verify_existing(
                prep.workflow,
                claim_configuration_identity=sys["config_id"],
                limits=sys["limits"],
                authorization_expires_at=500.0,
            )
        )
    # Clean up the stranded reservation before testing primary-exception unwinding on a fresh pass.
    monkeypatch.setattr(sys["persistence"], "release_unattached_workflow_reservation", orig_release)
    stranded = [
        r for r in sys["persistence"].workflow_record("w", prep.workflow.workflow_id)["reservations"]
        if r["role"] == "claim_verification" and r["state"] == "reserved" and r["operation_id"] is None
    ]
    for res in stranded:
        orig_release("w", prep.workflow.workflow_id, res["reservation_id"])

    # 3) During primary-exception unwinding, primary error is preserved and cleanup failure is noted + logged.
    monkeypatch.setattr(
        sys["persistence"],
        "release_unattached_workflow_reservation",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("unwinding release db error")),
    )

    async def crash_after_transform(plan, *, authorization_expires_at, authorization_transform=None):
        auth = sys["claims"]._build_authorization(plan, authorization_expires_at=authorization_expires_at)
        authorization_transform(auth, plan)
        raise RuntimeError("primary child failure")

    monkeypatch.setattr(sys["claims"], "execute", crash_after_transform)
    with caplog.at_level("WARNING"):
        with pytest.raises(RuntimeError, match="primary child failure") as exc_info:
            asyncio.run(
                verified.verify_existing(
                    prep.workflow,
                    claim_configuration_identity=sys["config_id"],
                    limits=sys["limits"],
                    authorization_expires_at=500.0,
                )
            )
    assert any("Failed to release unattached reservation" in note for note in getattr(exc_info.value, "__notes__", []))
    assert any("Failed to release unattached workflow reservation" in r.message for r in caplog.records)


def test_can_record_dispatched_outcome_requires_exact_workflow_and_operation_ownership(tmp_path):
    # Workflow A produces a real outcome_unknown on stage verification_batch_0.
    sys = _build_system(
        tmp_path,
        analysis_findings_by_field={
            "research_problem": [{"value": "Finding shared across workflows."}],
        },
        fail_on_call={4: httpx.ReadTimeout("workflow A remote timeout")},
    )
    verified: VerifiedAnalysisWorkflow = sys["verified"]
    prep_a = verified.prepare_new(
        sys["retrieval"],
        paper_ids=("p1",),
        configuration_identity=sys["config_id"],
        requirements=AssemblyRequirements(),
        limits=sys["limits"],
        token_ceiling=100_000,
        request_ceiling=10,
        authorization_expires_at=500.0,
    )
    exec_a = asyncio.run(verified.execute_new(prep_a, finalize=False))
    assert exec_a.claims is not None and exec_a.claims.operation_id is not None
    op_a = exec_a.claims.operation_id
    assert verified._can_record_dispatched_outcome(
        "w", prep_a.workflow.workflow_id, op_a, "verification_batch_0", "unknown_remote_outcome"
    )

    # Workflow B has its own authorized claim operation op_b in stage 'outcome_unknown', WITHOUT its own
    # unknown workflow attempt; Workflow A's attempt for verification_batch_0 must NOT satisfy Workflow B.
    wf_b = verified.start_existing(
        "w", exec_a.parent_result_ids, token_ceiling=50_000, request_ceiling=5
    )
    cands = candidates_from_persisted_result_helper = sys["verified"].analysis
    del cands
    from scholarlens.core.claim_verification import candidates_from_persisted_result, plan_verification_batches

    parent_cands = candidates_from_persisted_result(
        sys["persistence"], "w", exec_a.parent_result_ids[0], "structured_analysis",
        analysis_workflow=sys["analysis"],
    )
    plan_b = plan_verification_batches(
        sys["persistence"], ResearchScope(workspace_id="w", paper_ids=("p1",)), parent_cands,
        registration=sys["registration"], limits=sys["limits"], aggregate_token_budget=50_000,
    )
    bind_b = verified._make_claim_authorization_binder(wf_b)
    auth_b = bind_b(sys["claims"]._build_authorization(plan_b, authorization_expires_at=500.0), plan_b)
    grant_b = asyncio.run(sys["consent"].confirm_exact_verification(plan_b, auth_b))
    op_b = asyncio.run(sys["scheduler"].authorize_operation(auth_b, expected_receipt_id=grant_b.receipt_id))

    with sys["repo"].database.transaction() as db:
        db.execute(
            "UPDATE research_stage_state SET state='outcome_unknown' WHERE workspace_id=? AND operation_id=? AND stage_id=?",
            ("w", op_b, "verification_batch_0"),
        )

    assert not verified._can_record_dispatched_outcome(
        "w", wf_b.workflow_id, op_b, "verification_batch_0", "unknown_remote_outcome"
    )
    assert not verified._can_record_dispatched_outcome(
        "w", wf_b.workflow_id, op_a, "verification_batch_0", "unknown_remote_outcome"
    )
