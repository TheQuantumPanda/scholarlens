"""Concrete, injected runtime composition for the Phase 6C.5b runner.

This adapter calls the existing inference scheduler and research workflows. It
does not create provider clients, authorize live inference, or build indexes.
The caller supplies synthetic stores/transports for offline integration tests.
"""
from __future__ import annotations

import hashlib
import base64
import json
import time
from dataclasses import dataclass
from typing import Any, Callable

from scholarlens.core.accounting import account_payload, accounting_identity
from scholarlens.core.evaluation_inference import (EvaluationAnalysisResponse,
    EvaluationNoEvidenceAuthorization, EvaluationSynthesisResponse,
    EvaluationQAResponse, evaluation_response_schema, make_evaluation_request)
from scholarlens.core.research_evidence import AssemblyRequirements, CapacityLimits
from scholarlens.core.research_retrieval import ResearchIndexBinding, ResearchRetrievalRequest
from scholarlens.phase6c5_runner import (DurableExecutionHandle, ExecutionOutcome, Prerequisite,
    TaskProjection)


def _identity(*parts: object) -> str:
    body = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(body.encode()).hexdigest()


@dataclass(frozen=True)
class RuntimeLimits:
    reservation_tokens: int = 100_000
    request_ceiling: int = 64
    verification_requests: int = 64
    authorization_seconds: int = 900
    top_k_per_paper: int = 5


class ScholarLensRuntimeBoundary:
    """Concrete adapter over A's evaluation scheduler and B/C/D workflows.

    ``bindings`` returns the exact persisted snapshot/index bindings for the
    selected papers and configuration. All workflow instances share the
    production scheduler and persistence supplied by their composition root.
    """

    def __init__(self, *, workspace_id: str, experiment_id: str,
                 repository, scheduler, evaluation_scheduler=None,
                 evaluation_registration_identity: str | None = None,
                 generation_configuration_identity: str | None = None,
                 verification_configuration_identity: str | None = None,
                 evaluation_store=None, searches: dict[str, Any] | None = None,
                 bindings: Callable[[tuple[str, ...], str], tuple[ResearchIndexBinding, ...]] | None = None,
                 expected_source_fingerprints: dict[str, str] | None = None,
                 qa_workflow=None, verified_qa=None, analysis_workflow=None,
                 verified_analysis=None, synthesis_workflow=None, verified_synthesis=None,
                 requirements: AssemblyRequirements | None = None,
                 limits: CapacityLimits | None = None, runtime_limits: RuntimeLimits = RuntimeLimits(),
                 supplementary_plan_factory: Callable[[str, TaskProjection], Any | None] | None = None,
                 multimodal_representation_policy: str = "canonical-multimodal-v1",
                 benchmark_version: str | None = None, benchmark_fingerprint: str | None = None,
                 configuration_fingerprint: str | None = None,
                 clock=time.monotonic):
        if multimodal_representation_policy not in {"canonical-multimodal-v1", "canonical-v1"}:
            raise ValueError("multimodal representation policy must be canonical-multimodal-v1 or canonical-v1")
        self.workspace_id, self.experiment_id = workspace_id, experiment_id
        self.repository, self.scheduler = repository, scheduler
        self.evaluation_scheduler, self.evaluation_store = evaluation_scheduler, evaluation_store
        self.evaluation_registration_identity = evaluation_registration_identity
        self.generation_configuration_identity = generation_configuration_identity
        self.verification_configuration_identity = verification_configuration_identity or generation_configuration_identity
        self.searches, self.bindings = searches or {}, bindings
        self.expected_source_fingerprints = expected_source_fingerprints or {}
        self.qa_workflow, self.verified_qa = qa_workflow, verified_qa
        self.analysis_workflow, self.verified_analysis = analysis_workflow, verified_analysis
        self.synthesis_workflow, self.verified_synthesis = synthesis_workflow, verified_synthesis
        self.requirements = requirements or AssemblyRequirements(table_mode="cells", require_figure_crop=False)
        self.limits = limits or CapacityLimits(max_evidence_objects=32,
            max_representations=64, max_content_bytes=2_000_000)
        self.runtime_limits, self.clock = runtime_limits, clock
        self.supplementary_plan_factory = supplementary_plan_factory
        self.multimodal_representation_policy = multimodal_representation_policy
        self.benchmark_version = benchmark_version
        self.benchmark_fingerprint = benchmark_fingerprint
        self.configuration_fingerprint = configuration_fingerprint
        self._prepared: dict[str, tuple[TaskProjection, str, Any]] = {}
        self._smoke_eligibility_check = None

    def bind_smoke_eligibility(self, check) -> None:
        self._smoke_eligibility_check = check

    def _key(self, case_id: str, configuration: str) -> str:
        return f"{case_id}:{configuration}"

    def _expiry(self) -> float:
        return self.clock() + self.runtime_limits.authorization_seconds

    def _scope_bindings(self, projection: TaskProjection, configuration: str):
        if self.bindings is None:
            return ()
        return tuple(self.bindings(projection.paper_scope, configuration))

    def preflight(self, case_id: str, projection: TaskProjection, configuration: str,
                  parent_result_identity: str | None = None):
        result: list[Prerequisite] = []
        if configuration == "A":
            ready = self.evaluation_scheduler is not None and self.evaluation_store is not None
            result.append(Prerequisite("evaluation-authorized-transport", "ready" if ready else "missing",
                self.evaluation_registration_identity, None if ready else "evaluation scheduler/store/registration required"))
            return tuple(result)
        search_key = "B" if configuration == "B" else "C/D"
        search = self.searches.get(search_key)
        result.append(Prerequisite("search-service", "ready" if search is not None else "missing",
            getattr(search, "configuration_identity", None)))
        try:
            selected = self._scope_bindings(projection, configuration)
            if not selected:
                result.append(Prerequisite("source-snapshots-and-indexes", "missing", detail="no exact index bindings configured"))
            else:
                if tuple(item.paper_id for item in selected) != projection.paper_scope:
                    raise ValueError("binding paper scope differs from task scope")
                for binding in selected:
                    if binding.workspace_id != self.workspace_id:
                        result.append(Prerequisite(f"workspace:{binding.paper_id}", "incompatible",
                            binding.workspace_id, "binding workspace differs from runtime boundary workspace"))
                        continue
                    expected_sha = self.expected_source_fingerprints.get(binding.paper_id)
                    if expected_sha is None:
                        result.append(Prerequisite(f"benchmark-source:{binding.paper_id}", "unknown",
                            binding.pdf_sha256, "frozen corpus fingerprint was not supplied to runtime composition"))
                    elif expected_sha != binding.pdf_sha256:
                        result.append(Prerequisite(f"benchmark-source:{binding.paper_id}", "stale",
                            binding.pdf_sha256, "source binding differs from frozen corpus fingerprint"))
                        continue
                    try:
                        self.repository.get_document(binding.workspace_id, binding.document_id)
                        source_bytes = self.repository.read_source_pdf(binding.workspace_id, binding.document_id)
                    except Exception as exc:
                        state = "missing" if type(exc).__name__ in {"NotFoundError", "FileNotFoundError"} else "incompatible"
                        result.append(Prerequisite(f"source:{binding.paper_id}", state, binding.document_id,
                            type(exc).__name__))
                        continue
                    if hashlib.sha256(source_bytes).hexdigest() != binding.pdf_sha256:
                        result.append(Prerequisite(f"source:{binding.paper_id}", "stale", binding.pdf_sha256,
                            "source asset fingerprint differs from the index binding"))
                        continue
                    try:
                        snapshot = self.repository.latest_completed(binding.workspace_id, binding.document_id)
                    except Exception as exc:
                        state = "missing" if type(exc).__name__ in {"NotFoundError", "FileNotFoundError"} else "incompatible"
                        result.append(Prerequisite(f"snapshot:{binding.paper_id}", state, binding.snapshot_id,
                            type(exc).__name__))
                        continue
                    snapshot_identity = snapshot.snapshot.snapshot_id
                    if snapshot_identity != binding.snapshot_id or snapshot.snapshot.pdf_sha256 != binding.pdf_sha256:
                        result.append(Prerequisite(f"snapshot:{binding.paper_id}", "stale", binding.snapshot_id,
                            "binding does not match latest completed source snapshot"))
                        continue
                    if search is None:
                        result.append(Prerequisite(f"index:{binding.paper_id}", "missing", binding.index_id))
                        continue
                    try:
                        search.validate_index_binding(binding)
                    except Exception as exc:
                        state = "missing" if type(exc).__name__ in {"NotFoundError", "FileNotFoundError"} else "incompatible"
                        result.append(Prerequisite(f"index:{binding.paper_id}", state, binding.index_id,
                            type(exc).__name__))
                        continue
                    expected_policy = "canonical-text-only-v1" if configuration == "B" else self.multimodal_representation_policy
                    actual_policy = getattr(getattr(search, "configuration", None), "evidence_representation", None)
                    if actual_policy != expected_policy:
                        result.append(Prerequisite(f"index:{binding.paper_id}", "incompatible", binding.index_id,
                            f"expected {expected_policy}; authoritative search configuration did not prove policy"))
                    else:
                        result.append(Prerequisite(f"index:{binding.paper_id}", "ready", binding.index_id))
        except Exception as exc:
            state = "missing" if type(exc).__name__ in {"NotFoundError", "FileNotFoundError"} else "incompatible"
            result.append(Prerequisite("source-snapshots-and-indexes", state, detail=type(exc).__name__))
        if configuration == "D":
            result.append(Prerequisite("persisted-C-parent", "ready" if self._parent_exists(
                projection, parent_result_identity) else "missing", parent_result_identity))
        return tuple(result)

    def _parent_exists(self, projection, parent_result_identity):
        if not parent_result_identity:
            return False
        try:
            if projection.task_kind == "qa":
                from scholarlens.core.grounded_qa import open_saved_answer
                open_saved_answer(self.qa_workflow.persistence, self.workspace_id, parent_result_identity)
            elif projection.task_kind == "structured_analysis":
                for result_id in json.loads(parent_result_identity):
                    self.analysis_workflow.open_saved_group(self.workspace_id, result_id)
            else:
                from scholarlens.core.grounded_synthesis import open_saved_synthesis
                open_saved_synthesis(self.synthesis_workflow.persistence, self.workspace_id, parent_result_identity)
            return True
        except Exception:
            return False

    def prepare(self, case_id: str, projection: TaskProjection, configuration: str,
                parent_result_identity: str | None):
        metadata = (("case_id", case_id), ("task_kind", projection.task_kind),
                    ("configuration", configuration), ("experiment_id", self.experiment_id),
                    ("task_text", projection.task_text), ("task_scope", projection.task_scope),
                    ("paper_scope", json.dumps(projection.paper_scope)),
                    ("execution_binding", _identity(self.experiment_id, case_id, configuration,
                        projection.task_kind, projection.paper_scope, parent_result_identity)),
                    ("authorization_expires_at", str(self._expiry())))
        if configuration == "D" and not parent_result_identity:
            raise ValueError("verified continuation requires a persisted C result identity")
        handle = DurableExecutionHandle(operation_identities=(), workflow_identity=None,
            parent_result_identity=parent_result_identity, metadata=metadata)
        self._prepared[self._key(case_id, configuration)] = (projection, configuration, handle)
        return handle

    async def dispatch(self, handle: DurableExecutionHandle, *, configuration: str) -> ExecutionOutcome:
        return await self._execute(handle, configuration=configuration, reconcile=False)

    async def reconcile(self, handle: DurableExecutionHandle, *, configuration: str) -> ExecutionOutcome:
        return await self._execute(handle, configuration=configuration, reconcile=True)

    def _projection(self, handle):
        metadata = dict(handle.metadata)
        return metadata["case_id"], TaskProjection(task_kind=metadata["task_kind"],
            task_text=metadata["task_text"], paper_scope=tuple(json.loads(metadata["paper_scope"])),
            task_scope=metadata["task_scope"])

    async def _execute(self, handle, *, configuration, reconcile):
        meta = dict(handle.metadata)
        case_id = meta["case_id"]
        if meta.get("configuration") != configuration or meta.get("experiment_id") != self.experiment_id:
            raise PermissionError("case-scoped authorization does not match the prepared configuration and experiment")
        expected_binding = _identity(self.experiment_id, case_id, configuration, meta["task_kind"],
            tuple(json.loads(meta["paper_scope"])), handle.parent_result_identity)
        if meta.get("execution_binding") != expected_binding:
            raise PermissionError("case-scoped execution binding is inconsistent")
        paper_scope = tuple(json.loads(meta["paper_scope"]))
        check = self._smoke_eligibility_check
        parent_result_identity = handle.parent_result_identity
        if check is not None and not check(case_id, configuration, self.workspace_id, paper_scope,
                                           parent_result_identity, None):
            raise PermissionError("evaluation request is not eligible under the persisted TXT-01 smoke gate")
        elif self.benchmark_version is not None and check is None:
            raise PermissionError("persisted TXT-01 smoke eligibility is unavailable")
        projection = self._prepared.get(self._key(case_id, configuration), (None, None, None))[0]
        if projection is None:
            projection = TaskProjection(task_kind=meta["task_kind"], task_text=meta["task_text"],
                paper_scope=tuple(json.loads(meta["paper_scope"])), task_scope=meta["task_scope"])
        started = time.monotonic()
        scheduler = self.evaluation_scheduler if configuration == "A" else self.scheduler
        scope = (scheduler.evaluation_scope(case_id=case_id, configuration=configuration,
            workspace_id=self.workspace_id, paper_ids=paper_scope,
            parent_result_identity=parent_result_identity) if hasattr(scheduler, "evaluation_scope") else None)
        if scope is None:
            if self.benchmark_version is not None:
                raise PermissionError("scheduler evaluation eligibility boundary is unavailable")
            if configuration == "A":
                result = await self._run_a(handle, case_id, projection)
            elif configuration in {"B", "C"}:
                result = await self._run_grounded(handle, case_id, projection, configuration, reconcile)
            else:
                result = await self._run_verified(handle, case_id, projection, reconcile)
        else:
            with scope:
                if configuration == "A":
                    result = await self._run_a(handle, case_id, projection)
                elif configuration in {"B", "C"}:
                    result = await self._run_grounded(handle, case_id, projection, configuration, reconcile)
                else:
                    result = await self._run_verified(handle, case_id, projection, reconcile)
        elapsed = max(0.0, time.monotonic() - started)
        state, result_id, operation_ids, payload, stages, limits = result
        updated = DurableExecutionHandle(operation_identities=tuple(operation_ids),
            workflow_identity=handle.workflow_identity or stages.get("workflow_identity"),
            result_identity=result_id, parent_result_identity=handle.parent_result_identity,
            metadata=handle.metadata)
        return ExecutionOutcome(state=state, handle=updated, response=payload,
            accounting=self._accounting(configuration, operation_ids),
            stage_outcomes=stages, limitations=tuple(limits), active_latency_seconds=None,
            quota_wait_seconds=None, end_to_end_seconds=elapsed)

    def validate_persisted_smoke_result(self, checkpoint: dict[str, Any]) -> bool:
        """Reopen the durable operation and result behind a TXT-01 checkpoint."""
        try:
            if (checkpoint.get("experiment_id") != self.experiment_id or checkpoint.get("case_id") != "TXT-01" or
                    checkpoint.get("state") != "completed"):
                return False
            configuration = checkpoint["configuration"]
            if configuration not in {"A", "B", "C", "D"}:
                return False
            handle = DurableExecutionHandle.from_json(checkpoint["handle"])
            if (not checkpoint.get("result_identity") or
                    (configuration != "D" and not handle.operation_identities)):
                return False
            if configuration == "A":
                if self.evaluation_store is None or len(handle.operation_identities) != 1:
                    return False
                operation_id = handle.operation_identities[0]
                operation = self.evaluation_store.get_operation(operation_id)
                attempts = self.evaluation_store.attempts_for_operation(operation_id)
                if operation is None or operation["operation_state"] != "completed" or len(attempts) != 1 or attempts[0]["attempt_state"] != "completed":
                    return False
                authorization = json.loads(operation["authorization_json"])["authorization"]
                inventory = self.evaluation_store.inspect_store_continuity()
                charge = next((item for item in inventory["charges"]
                    if item["attempt_identity"] == attempts[0]["attempt_identity"]), None)
                if (authorization.get("experiment_id") != self.experiment_id or
                        authorization.get("workspace_id") != self.workspace_id or
                        authorization.get("evaluation_case_id") != "TXT-01" or
                        authorization.get("evaluation_configuration") != "A" or
                        authorization.get("benchmark_version") != self.benchmark_version or
                        authorization.get("benchmark_fingerprint") != self.benchmark_fingerprint or
                        authorization.get("configuration_fingerprint") != self.configuration_fingerprint or
                        operation["experiment_id"] != self.experiment_id or
                        operation["budget_identity"] != authorization.get("budget_identity") or
                        charge is None or charge["budget_identity"] != authorization.get("budget_identity") or
                        charge["workspace_id"] != self.workspace_id or charge["operation_id"] != operation_id or
                        charge["charge_state"] != "completed" or
                        operation_id != "phase6c5-" + _identity(self.experiment_id, "TXT-01", "A",
                            authorization.get("request_identity"))[:40]):
                    return False
                task_kind = {"text_qa": "qa", "structured_analysis": "structured_analysis",
                    "research_synthesis": "research_synthesis"}[checkpoint["category"]]
                model = {"qa": EvaluationQAResponse, "structured_analysis": EvaluationAnalysisResponse,
                    "research_synthesis": EvaluationSynthesisResponse}[task_kind]
                saved = self.evaluation_store.load_response(operation_id)
                if saved is None:
                    return False
                validated = model.model_validate_json(saved["content"]).model_dump(mode="json")
                return validated == checkpoint["response"]

            scope = tuple(json.loads(dict(handle.metadata)["paper_scope"]))
            seen_attempts = 0
            for operation_id in handle.operation_identities:
                operation = self.scheduler._persistence.load_operation_contract(self.workspace_id, operation_id)
                authorization = self.scheduler._persistence.load_authorization(self.workspace_id, operation.authorization_id)
                state = self.scheduler._persistence.load_operation_state(self.workspace_id, operation_id)
                attempts = self.scheduler._persistence.list_operation_attempts(self.workspace_id, operation_id)
                if (authorization.workspace_id != self.workspace_id or authorization.paper_ids != scope or
                        state.state not in {"authorized", "completed"} or
                        any(outcome is None or outcome.outcome != "succeeded" for _attempt, outcome in attempts)):
                    return False
                if configuration in {"B", "C"} and checkpoint["category"] == "text_qa":
                    prefix, token = authorization.purpose.rsplit(":", 1)
                    if prefix != "grounded_qa:v1":
                        return False
                    descriptor = json.loads(base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)))
                    if descriptor.get("execution_binding") != dict(handle.metadata).get("execution_binding"):
                        return False
                seen_attempts += len(attempts)
            if seen_attempts == 0 and configuration != "D":
                return False

            category = checkpoint["category"]
            if configuration == "D":
                if handle.parent_result_identity is None:
                    return False
                if category == "text_qa":
                    snapshot = self.verified_qa.open_finalized(self.workspace_id, checkpoint["result_identity"])
                elif category == "structured_analysis":
                    ids = json.loads(checkpoint["result_identity"])
                    if len(ids) != 1:
                        return False
                    snapshot = self.verified_analysis.open_finalized(self.workspace_id, ids[0])
                else:
                    snapshot = self.verified_synthesis.open_finalized(self.workspace_id, checkpoint["result_identity"])
                return snapshot.status == "complete"
            if category == "text_qa":
                from scholarlens.core.grounded_qa import open_saved_answer
                saved = open_saved_answer(self.qa_workflow.persistence, self.workspace_id, checkpoint["result_identity"])
                return saved.result_id == checkpoint["result_identity"]
            if category == "structured_analysis":
                ids = json.loads(checkpoint["result_identity"])
                return bool(ids) and all(self.analysis_workflow.open_saved_group(self.workspace_id, rid).result_id == rid for rid in ids)
            from scholarlens.core.grounded_synthesis import open_saved_synthesis
            saved = open_saved_synthesis(self.synthesis_workflow.persistence, self.workspace_id, checkpoint["result_identity"])
            return saved.result_id == checkpoint["result_identity"]
        except Exception:
            return False

    def _accounting(self, configuration, operation_ids):
        attempts, events = [], []
        for operation_id in operation_ids:
            if configuration == "A":
                rows = self.evaluation_store.attempts_for_operation(operation_id)
                for row in rows:
                    usage = json.loads(row["provider_usage_json"]) if row.get("provider_usage_json") else None
                    attempts.append({"attempt_identity": row["attempt_identity"], "state": row["attempt_state"],
                        "reserved_tokens": row["reserved_tokens"], "usage_status": row["usage_status"],
                        "provider_usage": usage})
                    events.append(self._accounting_event(row["attempt_identity"], usage,
                        reported=row.get("usage_status") == "provider_reported"))
            else:
                try:
                    rows = self.scheduler.attempts_for_operation(operation_id)
                except Exception:
                    continue
                for row in rows:
                    usage = None if row.provider_usage is None else row.provider_usage.model_dump(mode="json")
                    attempts.append({"attempt_identity": row.attempt_identity, "state": row.outcome,
                        "reserved_tokens": row.estimated_reserved_tokens,
                        "usage_status": "provider_reported" if row.usage_reliable and usage is not None else
                            "estimated" if usage is not None else "unknown",
                        "provider_usage": usage})
                    events.append(self._accounting_event(row.attempt_identity, usage,
                        reported=row.usage_reliable and usage is not None))
        return {"request_count": len(attempts), "attempts": attempts, "events": events,
            "usage_state": "provider_reported" if any(item["usage_status"] == "reported" for item in events)
                else "unknown_or_unavailable",
            "reserved_tokens": sum(item["reserved_tokens"] for item in attempts)}

    @staticmethod
    def _accounting_event(attempt_identity, usage, *, reported):
        complete = usage is not None and usage.get("prompt_tokens") is not None and usage.get("completion_tokens") is not None
        status = "reported" if reported and complete else "unavailable"
        return {"event_identity": attempt_identity, "request_count": 1, "usage_status": status,
            "input_tokens": int(usage["prompt_tokens"]) if status == "reported" else 0,
            "output_tokens": int(usage["completion_tokens"]) if status == "reported" else 0}

    async def _run_a(self, handle, case_id, projection):
        from scholarlens.core.accounting import accounting_identity
        registration = self.evaluation_scheduler.registered_client(self.evaluation_registration_identity)
        settings = registration.inference_settings
        task = projection.no_evidence_contract()
        request = make_evaluation_request(task, settings, evaluation_response_schema(projection.task_kind))
        payload = registration.prepare_payload(request)
        accounting = registration.verify_request_accounting(request, payload,
            account_payload(request_identity=request.request_identity, payload=payload,
                profile=registration.capability_profile, policy=registration.accounting_policy))
        operation_id = "phase6c5-" + _identity(self.experiment_id, case_id, "A", request.request_identity)[:40]
        pilot_budget = getattr(self.evaluation_scheduler, "pilot_budget", None)
        authorization = EvaluationNoEvidenceAuthorization(workspace_id=self.workspace_id, operation_id=operation_id,
            task_contract_identity=request.task_contract_identity, request_identity=request.request_identity,
            payload_identity=request.payload_identity, provider_id=registration.provider_id, model_id=request.settings.model_id,
            client_configuration_identity=registration.configuration_identity,
            accounting_policy_identity=registration.accounting_policy.identity,
            accounting_identity=accounting_identity(accounting), capability_profile_identity=registration.capability_profile.identity,
            max_request_attempts=1, max_reserved_tokens=accounting.total_token_reservation,
            expires_at=time.time() + self.runtime_limits.authorization_seconds,
            experiment_id=self.experiment_id,
            budget_identity=None if pilot_budget is None else pilot_budget.budget_identity,
            evaluation_case_id=case_id if self.benchmark_version is not None else None,
            evaluation_configuration="A" if self.benchmark_version is not None else None,
            benchmark_version=self.benchmark_version,
            benchmark_fingerprint=self.benchmark_fingerprint,
            configuration_fingerprint=self.configuration_fingerprint)
        if self.evaluation_store.get_operation(operation_id) is None:
            await self.evaluation_scheduler.authorize_no_evidence(authorization=authorization, request=request)
        try:
            response = await self.evaluation_scheduler.dispatch_no_evidence(operation_id=operation_id, request=request)
        except Exception as exc:
            durable = self.evaluation_store.get_operation(operation_id)
            if durable and durable.get("operation_state") in {"in_flight", "unknown", "outcome_unknown"}:
                return ("unknown", operation_id, (operation_id,), None,
                    {"generation": "unknown_remote_outcome"}, (type(exc).__name__,))
            raise
        model = {"qa": EvaluationQAResponse, "structured_analysis": EvaluationAnalysisResponse,
            "research_synthesis": EvaluationSynthesisResponse}[projection.task_kind]
        checked = model.model_validate_json(response.content)
        return "completed", operation_id, (operation_id,), checked.model_dump(mode="json"), {"generation": "completed"}, ()

    def _request(self, projection, configuration, task_kind):
        search = self.searches["B" if configuration == "B" else "C/D"]
        bindings = self._scope_bindings(projection, configuration)
        from scholarlens.core.research_evidence import ResearchScope
        scope = ResearchScope(workspace_id=self.workspace_id, paper_ids=projection.paper_scope)
        return search, bindings, ResearchRetrievalRequest(scope=scope, query_text=projection.task_text,
            index_bindings=bindings, top_k_per_paper=self.runtime_limits.top_k_per_paper,
            task_kind=task_kind)

    async def _run_grounded(self, handle, case_id, projection, configuration, reconcile):
        meta = dict(handle.metadata)
        from scholarlens.core.grounded_synthesis import (ASPECT_IDS, SynthesisRequest, prepare_grounded_synthesis)
        search, bindings, request = self._request(projection, configuration,
            "cross_paper" if projection.task_kind == "qa" and len(projection.paper_scope) > 1 else
            "single_paper" if projection.task_kind == "qa" else "structured_analysis")
        requirements = (AssemblyRequirements(table_mode="cells", require_figure_crop=False)
            if configuration == "B" else self.requirements)
        if projection.task_kind == "qa":
            execution_binding = meta["execution_binding"]
            auth_expiry = float(meta["authorization_expires_at"])
            prepare_qa = self.qa_workflow.prepare_for_recovery if reconcile else self.qa_workflow.prepare
            plan = prepare_qa(search, request, configuration_identity=self._generation_config,
                requirements=requirements, limits=self.limits,
                reservation_limit=self.runtime_limits.reservation_tokens, response_version="grounded-qa-v2",
                authorization_expires_at=auth_expiry, text_only=configuration == "B",
                execution_binding=execution_binding)
            if reconcile:
                operation_id = self._recoverable_operation(handle, self.qa_workflow.persistence, plan.manifest,
                    plan.request.request_identity, plan.payload.payload_identity, "grounded_qa",
                    self.qa_workflow._authorization(plan).purpose)
                if operation_id is None:
                    return "unknown", None, (), None, {"generation": "unbound_interrupted_operation"}, (
                        "no unique durable operation binding; automatic dispatch is blocked",)
                result = await self.qa_workflow.recover_operation(self.workspace_id, operation_id,
                    continue_pending=False)
                state = "completed" if result.status in {"answered", "abstained"} else \
                    "unknown" if result.status == "outcome_unknown" else "partial" if result.status in {
                        "partial", "capacity_limited", "not_attempted"} else "failed"
                return state, result.result_id, (operation_id,), result.model_dump(mode="json"), {
                    "generation": result.status, "recovered": True}, (() if result.reason is None else (result.reason,))
            result = await self.qa_workflow.execute(plan)
            result_id = result.result_id
            ops = tuple(item.operation_id for item in result.attempts if item.operation_id) if hasattr(result, "attempts") else ((result.operation_id,) if result.operation_id else ())
            state = "completed" if result.status in {"answered", "abstained"} else "partial" if result.status in {"partial", "capacity_limited"} else "unknown" if result.status == "outcome_unknown" else "failed"
            return state, result_id, ops, result.model_dump(mode="json"), {"generation": result.status}, (() if result.reason is None else (result.reason,))
        if projection.task_kind == "structured_analysis":
            from scholarlens.core.research_retrieval import orchestrate_research_retrieval
            retrieval = orchestrate_research_retrieval(self.repository, search,
                request.model_copy(update={"task_kind": "structured_analysis"}))
            plan_analysis = self.analysis_workflow.plan_for_recovery if reconcile else self.analysis_workflow.plan
            plan = plan_analysis(retrieval, paper_ids=projection.paper_scope,
                configuration_identity=self._generation_config, aggregate_budget=self.runtime_limits.reservation_tokens,
                authorization_expires_at=float(meta["authorization_expires_at"]), requirements=requirements,
                limits=self.limits, text_only=configuration == "B", execution_binding=meta["execution_binding"])
            if reconcile:
                result = await self.analysis_workflow.recover(plan)
            else:
                result = await self.analysis_workflow.execute(plan)
            ids = tuple(group.result_id for group in result.groups if group.result_id)
            state = "completed" if result.status == "completed" else "partial" if result.status == "partial" else "unknown" if result.status == "outcome_unknown" else "failed"
            operation_ids = []
            for rid in ids:
                try:
                    _, provenance = self.analysis_workflow.persistence.load_result(self.workspace_id, rid)
                    operation_ids.append(provenance.operation_id)
                except Exception:
                    pass
            return state, json.dumps(ids), tuple(operation_ids), result.model_dump(mode="json"), {"generation": result.status}, ()
        registration = self.scheduler.registered_client(self._generation_config)
        prep = prepare_grounded_synthesis(self.repository, search,
            SynthesisRequest(workspace_id=self.workspace_id, paper_ids=projection.paper_scope,
                topic=projection.task_text, aspect_ids=ASPECT_IDS), index_bindings=bindings, registration=registration,
            requirements=requirements, limits=self.limits,
            reservation_limit=self.runtime_limits.reservation_tokens,
            top_k_per_paper=self.runtime_limits.top_k_per_paper, text_only=configuration == "B")
        plan = self.synthesis_workflow.execution_plan(prep,
            reservation_limit=self.runtime_limits.reservation_tokens,
            authorization_expires_at=float(meta["authorization_expires_at"]),
            execution_binding=meta["execution_binding"])
        if reconcile:
            operation_id = self._recoverable_operation(handle, self.synthesis_workflow.persistence, prep.manifest,
                prep.inference_request.request_identity, prep.payload.payload_identity, "grounded_synthesis",
                self.synthesis_workflow._authorization(plan).purpose)
            if operation_id is None:
                return "unknown", None, (), None, {"generation": "unbound_interrupted_operation"}, (
                    "no unique durable operation binding; automatic dispatch is blocked",)
            result = self.synthesis_workflow.recover_operation(self.workspace_id, operation_id)
            state = "completed" if result.status == "synthesized" else "unknown" if result.status == "outcome_unknown" else \
                "partial" if result.status == "not_attempted" else "failed"
            return state, result.result_id, (operation_id,), result.model_dump(mode="json"), {
                "generation": result.status, "recovered": True}, (() if result.reason is None else (result.reason,))
        result = await self.synthesis_workflow.execute(plan)
        state = "completed" if result.status == "synthesized" else "unknown" if result.status == "outcome_unknown" else "failed"
        return state, result.result_id, (result.operation_id,) if result.operation_id else (), result.model_dump(mode="json"), {"generation": result.status}, (() if result.reason is None else (result.reason,))

    def _recoverable_operation(self, handle, persistence, manifest, request_identity, payload_identity,
                               workflow_kind, expected_purpose):
        """Resolve only an exact durable request; ambiguity and absence fail closed."""
        stage = "grounded_qa" if workflow_kind == "grounded_qa" else "grounded_synthesis"
        candidates = []
        self.scheduler.recover_operations(self.workspace_id)
        operation_ids = handle.operation_identities or tuple(self.scheduler._persistence.list_operation_ids(self.workspace_id))
        for operation_id in operation_ids:
            try:
                request, payload, _accounting = persistence.load_prepared_request(
                    self.workspace_id, operation_id, stage, manifest)
                authorization = self.scheduler.operation_authorization(operation_id)
                if (request.request_identity == request_identity and payload.payload_identity == payload_identity and
                        authorization.purpose == expected_purpose):
                    candidates.append(operation_id)
            except Exception:
                continue
        if len(candidates) > 1:
            raise ValueError("multiple durable operations match the exact grounded request")
        return candidates[0] if candidates else None

    async def _run_verified(self, handle, case_id, projection, reconcile):
        from scholarlens.core.verified_workflow import load_verified_workflow
        parent = handle.parent_result_identity
        if not parent:
            return "authorization_blocked", None, (), None, {"verification": "missing_parent"}, ("verified continuation requires C parent",)
        if projection.task_kind == "qa":
            workflow = self.verified_qa.start_existing(self.workspace_id, parent,
                token_ceiling=self.runtime_limits.reservation_tokens,
                request_ceiling=self.runtime_limits.request_ceiling,
                execution_binding=_identity(self.experiment_id, case_id, "D", parent))
            if handle.workflow_identity is not None and handle.workflow_identity != workflow.workflow_id:
                raise ValueError("D Q&A workflow identity differs from the checkpoint binding")
            durable_state = load_verified_workflow(self.verified_qa.persistence, self.workspace_id, workflow.workflow_id)
            if durable_state.finalized_result_ids:
                final_id = durable_state.finalized_result_ids[-1]
                snapshot = self.verified_qa.open_finalized(self.workspace_id, final_id)
                return ("completed" if snapshot.status == "complete" else "partial", final_id,
                    durable_state.operation_ids, {"finalized": snapshot.model_dump(mode="json"),
                        "finalized_result_identity": final_id}, {"verification": snapshot.status,
                        "workflow_identity": workflow.workflow_id, "recovered": True}, ())
            execution = await self.verified_qa.verify_existing(workflow,
                claim_configuration_identity=self._verification_config,
                relationship_configuration_identity=self._verification_config,
                limits=self.limits, authorization_expires_at=self._expiry(),
                max_claim_requests=self.runtime_limits.verification_requests,
                max_relationship_requests=self.runtime_limits.verification_requests, finalize=True)
            result_id = execution.finalized_result_id or parent
            operations = self._workflow_operations(self.verified_qa.persistence, workflow.workflow_id)
            return "completed" if execution.finalized_result_id else "partial", result_id, operations, execution.model_dump(mode="json"), {"verification": "finalized" if execution.finalized_result_id else "partial", "workflow_identity": workflow.workflow_id}, ()
        if projection.task_kind == "structured_analysis":
            parent_ids = tuple(json.loads(parent))
            workflow = self.verified_analysis.start_existing(self.workspace_id, parent_ids,
                paper_ids=projection.paper_scope, token_ceiling=self.runtime_limits.reservation_tokens,
                request_ceiling=self.runtime_limits.request_ceiling,
                execution_binding=_identity(self.experiment_id, case_id, "D", parent))
            if handle.workflow_identity is not None and handle.workflow_identity != workflow.workflow_id:
                raise ValueError("D analysis workflow identity differs from the checkpoint binding")
            durable_state = load_verified_workflow(self.verified_analysis.persistence, self.workspace_id, workflow.workflow_id)
            if durable_state.finalized_result_ids:
                final_id = durable_state.finalized_result_ids[-1]
                snapshot = self.verified_analysis.open_finalized(self.workspace_id, final_id)
                return ("completed" if snapshot.status == "complete" else "partial", json.dumps((final_id,)),
                    durable_state.operation_ids, {"finalized": snapshot.model_dump(mode="json"),
                        "finalized_result_identity": final_id}, {"verification": snapshot.status,
                        "workflow_identity": workflow.workflow_id, "recovered": True}, ())
            execution = await self.verified_analysis.verify_existing(workflow,
                claim_configuration_identity=self._verification_config, limits=self.limits,
                authorization_expires_at=self._expiry(), max_claim_requests=self.runtime_limits.verification_requests,
                finalize=True)
            final_id = execution.finalized_result_id
            operations = self._workflow_operations(self.verified_analysis.persistence, workflow.workflow_id)
            return "completed" if final_id else "partial", json.dumps((final_id,) if final_id else parent_ids), operations, execution.model_dump(mode="json"), {"verification": "complete" if final_id else "partial", "workflow_identity": workflow.workflow_id}, ()
        workflow = self.verified_synthesis.start_existing(self.workspace_id, parent,
            token_ceiling=self.runtime_limits.reservation_tokens, request_ceiling=self.runtime_limits.request_ceiling,
            execution_binding=_identity(self.experiment_id, case_id, "D", parent))
        if handle.workflow_identity is not None and handle.workflow_identity != workflow.workflow_id:
            raise ValueError("D synthesis workflow identity differs from the checkpoint binding")
        durable_state = load_verified_workflow(self.verified_synthesis.persistence, self.workspace_id, workflow.workflow_id)
        if durable_state.finalized_result_ids:
            final_id = durable_state.finalized_result_ids[-1]
            snapshot = self.verified_synthesis.open_finalized(self.workspace_id, final_id)
            return ("completed" if snapshot.status == "complete" else "partial", final_id,
                durable_state.operation_ids, {"finalized": snapshot.model_dump(mode="json"),
                    "finalized_result_identity": final_id}, {"verification": snapshot.status,
                    "workflow_identity": workflow.workflow_id, "recovered": True}, ())
        supplementary_plan = (self.supplementary_plan_factory(case_id, projection)
            if self.supplementary_plan_factory is not None else None)
        execution = await self.verified_synthesis.verify_existing(workflow,
            claim_configuration_identity=self._verification_config, limits=self.limits,
            authorization_expires_at=self._expiry(), max_claim_requests=self.runtime_limits.verification_requests,
            supplementary_plan=supplementary_plan,
            supplementary_search=self.searches.get("C/D") if supplementary_plan is not None else None)
        if self.verified_synthesis.relationships is not None:
            execution = await self.verified_synthesis.verify_relationships(workflow,
                relationship_configuration_identity=self._verification_config, limits=self.limits,
                authorization_expires_at=self._expiry(),
                max_relationship_requests=self.runtime_limits.verification_requests)
        # Finalization records supported, unsupported, insufficient, withheld and
        # unverified states. Persist it even when a verification stage is partial.
        snapshot = self.verified_synthesis.build_finalization(workflow)
        finalized = self.verified_synthesis.persist_finalization(workflow, snapshot)
        final_id = finalized.result_id if finalized is not None else None
        operations = self._workflow_operations(self.verified_synthesis.persistence, workflow.workflow_id)
        payload = {"execution": execution.model_dump(mode="json"),
            "finalized": None if snapshot is None else snapshot.model_dump(mode="json"),
            "finalized_result_identity": final_id}
        final_state = "completed" if snapshot.status == "complete" else "partial"
        return final_state, final_id, operations, payload, {"verification": snapshot.status,
            "workflow_identity": workflow.workflow_id}, ()

    def _workflow_operations(self, persistence, workflow_id):
        record = persistence.workflow_record(self.workspace_id, workflow_id)
        return tuple(dict.fromkeys(item["operation_id"] for item in record.get("reservations", ())
            if item.get("operation_id")))

    @property
    def _generation_config(self):
        if not self.generation_configuration_identity:
            raise ValueError("generation client registration identity must be composed explicitly")
        return self.generation_configuration_identity

    @property
    def _verification_config(self):
        if not self.verification_configuration_identity:
            raise ValueError("verification client registration identity must be composed explicitly")
        return self.verification_configuration_identity
