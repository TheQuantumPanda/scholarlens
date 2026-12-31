"""Verified structured multimodal analysis coordinator over schema-v9 workflow ledger."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from datetime import datetime, timezone
from typing import Literal

from pydantic import Field

from scholarlens.core.accounting import accounting_identity
from scholarlens.core.analysis import EXTRACTION_GROUPS
from scholarlens.core.analysis_workflow import (
    AnalysisBatchPlan,
    AnalysisWorkflowResult,
    SavedAnalysisGroup,
    StructuredAnalysisWorkflow,
    open_saved_analysis_group,
)
from scholarlens.core.claim_verification import (
    VerificationCandidate,
    candidates_from_persisted_result,
    plan_verification_batches,
)
from scholarlens.core.evidence import StrictRecord
from scholarlens.core.research_evidence import AssemblyRequirements, CapacityLimits, ResearchScope
from scholarlens.core.research_retrieval import ResearchOrchestrationResult
from scholarlens.core.research_scheduler import OperationAuthorization
from scholarlens.core.structured_analysis import (
    ANALYSIS_CONTRACT_VERSION,
    AnalysisResponseError,
    validate_analysis_response,
)
from scholarlens.core.verification_workflow import (
    ClaimVerificationWorkflow,
    VerificationWorkflowResult,
    open_saved_verification_claim,
    verification_stage_id,
)
from scholarlens.core.verified_workflow import (
    AnalysisFieldFinalizationCoverage,
    AnalysisGroupFinalizationCoverage,
    ContractVersionBinding,
    VerifiedFinalizationSnapshot,
    VerifiedWorkflowContract,
    WorkflowStageBinding,
    build_verified_finalization,
    create_verified_workflow,
    load_verified_workflow,
    open_finalized_workflow_result,
    persist_verified_finalization,
    record_candidate_execution_outcome,
    reserve_workflow_operation,
    reuse_historical_result,
)
from scholarlens.storage.research import (
    PersistenceValidationError,
    ResearchPersistence,
    ResearchResultContract,
    ResearchResultDependency,
    ResearchResultProvenance,
)
from scholarlens.storage.repository import NotFoundError

logger = logging.getLogger(__name__)

_CHECKPOINT_ORDER = {
    name: index
    for index, name in enumerate(
        (
            "created",
            "grounded_parent_available",
            "claim_verification_prepared",
            "claim_verification_complete",
            "relationship_verification_prepared",
            "relationship_verification_complete",
            "finalization_complete",
        )
    )
}


def _digest(value: object) -> str:
    body = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=lambda item: item.model_dump(mode="json") if hasattr(item, "model_dump") else str(item),
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class VerifiedAnalysisPreparation(StrictRecord):
    workflow: VerifiedWorkflowContract
    analysis_plan: AnalysisBatchPlan
    configuration_identity: str
    limits: CapacityLimits


class VerifiedAnalysisExecution(StrictRecord):
    workflow_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    parent_result_ids: tuple[str, ...] = ()
    analysis: AnalysisWorkflowResult | None = None
    claims: VerificationWorkflowResult | None = None
    group_coverage: tuple[AnalysisGroupFinalizationCoverage, ...] = ()
    field_coverage: tuple[AnalysisFieldFinalizationCoverage, ...] = ()
    verification_scope: Literal["complete_parent_inventory"] = "complete_parent_inventory"
    requested_operation_coverage: Literal["not_assessed", "complete", "partial", "abstained", "unverified"] = "unverified"
    finalized_result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    finalization: VerifiedFinalizationSnapshot | None = None


class VerifiedAnalysisWorkflow:
    """Coordinate grouped structured analysis, claim verification, recovery, and deterministic finalization."""

    def __init__(
        self,
        *,
        analysis: StructuredAnalysisWorkflow,
        claims: ClaimVerificationWorkflow,
        persistence: ResearchPersistence | None = None,
    ):
        self.analysis = analysis
        self.claims = claims
        self.persistence = persistence or analysis.persistence
        if (
            claims.repository is not analysis.repository
            or claims.scheduler is not analysis.scheduler
            or claims.persistence.database is not self.persistence.database
        ):
            raise ValueError("verified analysis child workflows must share repository, scheduler, and persistence")

    def prepare_new(
        self,
        retrieval: ResearchOrchestrationResult,
        *,
        paper_ids: tuple[str, ...],
        configuration_identity: str,
        requirements: AssemblyRequirements,
        limits: CapacityLimits,
        token_ceiling: int,
        request_ceiling: int,
        authorization_expires_at: float,
        aggregate_analysis_budget: int | None = None,
    ) -> VerifiedAnalysisPreparation:
        plan = self.analysis.plan(
            retrieval,
            paper_ids=paper_ids,
            configuration_identity=configuration_identity,
            aggregate_budget=min(
                token_ceiling,
                aggregate_analysis_budget if aggregate_analysis_budget is not None else token_ceiling,
            ),
            authorization_expires_at=authorization_expires_at,
            requirements=requirements,
            limits=limits,
        )
        expected_groups = [
            {
                "paper_id": paper.paper_id,
                "group_name": group.group_name,
                "planned_status": group.status,
                "group_identity": group.group_identity,
                "manifest_id": None if group.manifest is None else group.manifest.manifest_id,
                "request_identity": None if group.request is None else group.request.request_identity,
                "cache_result_id": group.cache_result_id,
                "configuration_identity": group.configuration_identity,
                "source_snapshot_ids": list(group.source_snapshot_ids),
                "reason": group.reason,
            }
            for paper in plan.papers
            for group in paper.groups
        ]
        workflow = self._contract(
            plan.workspace_id,
            plan.paper_ids,
            {
                "kind": "new_structured_analysis",
                "paper_ids": list(plan.paper_ids),
                "group_names": [item.name for item in EXTRACTION_GROUPS],
                "plan_identity": plan.plan_identity,
                "expected_groups": expected_groups,
            },
            token_ceiling,
            request_ceiling,
        )
        create_verified_workflow(self.persistence, workflow)
        return VerifiedAnalysisPreparation(
            workflow=workflow,
            analysis_plan=plan,
            configuration_identity=configuration_identity,
            limits=limits,
        )

    def start_existing(
        self,
        workspace_id: str,
        result_ids: tuple[str, ...],
        *,
        paper_ids: tuple[str, ...] | None = None,
        group_names: tuple[str, ...] | None = None,
        token_ceiling: int,
        request_ceiling: int,
        execution_binding: str | None = None,
    ) -> VerifiedWorkflowContract:
        if not result_ids or len(set(result_ids)) != len(result_ids):
            raise ValueError("existing verified analysis requires unique persisted parent group identities")
        saved_groups = [self.analysis.open_saved_group(workspace_id, rid) for rid in result_ids]
        seen_slots: set[tuple[str, str]] = set()
        for saved in saved_groups:
            slot = (saved.paper_id, saved.group_name)
            if slot in seen_slots:
                raise ValueError("existing verified analysis cannot bind duplicate paper/group parents")
            seen_slots.add(slot)
        resolved_papers = (
            tuple(paper_ids)
            if paper_ids is not None
            else tuple(dict.fromkeys(saved.paper_id for saved in saved_groups))
        )
        if not (1 <= len(resolved_papers) <= 5) or len(set(resolved_papers)) != len(resolved_papers):
            raise ValueError("verified analysis requires one to five unique papers")
        resolved_groups = (
            tuple(group_names)
            if group_names is not None
            else tuple(group.name for group in EXTRACTION_GROUPS)
        )
        valid_group_names = {group.name for group in EXTRACTION_GROUPS}
        if (
            not resolved_groups
            or len(set(resolved_groups)) != len(resolved_groups)
            or any(name not in valid_group_names for name in resolved_groups)
        ):
            raise ValueError("verified analysis group scope is invalid")
        for saved in saved_groups:
            if saved.paper_id not in resolved_papers or saved.group_name not in resolved_groups:
                raise ValueError("existing analysis group parent is outside requested paper or group scope")

        self._check_existing_group_compatibility(workspace_id, saved_groups)

        paper_order = {paper_id: index for index, paper_id in enumerate(resolved_papers)}
        group_order = {group_name: index for index, group_name in enumerate(resolved_groups)}
        ordered_saved = sorted(
            saved_groups,
            key=lambda item: (paper_order[item.paper_id], group_order[item.group_name]),
        )
        ordered_result_ids = tuple(item.result_id for item in ordered_saved)
        workflow = self._contract(
            workspace_id,
            resolved_papers,
            {
                "kind": "existing_structured_analysis",
                "paper_ids": list(resolved_papers),
                "group_names": list(resolved_groups),
                "result_ids": list(ordered_result_ids),
                **({"execution_binding": execution_binding} if execution_binding is not None else {}),
            },
            token_ceiling,
            request_ceiling,
        )
        try:
            existing = self.persistence.workflow_record(workspace_id, workflow.workflow_id)
        except NotFoundError:
            existing = None
        if existing is not None:
            durable = VerifiedWorkflowContract.model_validate_json(json.dumps(existing["workflow_json"]))
            if durable != workflow:
                raise ValueError("existing analysis workflow identity is bound to a different contract")
            return durable
        create_verified_workflow(self.persistence, workflow)
        for saved in ordered_saved:
            reuse_id = _digest(
                {
                    "workflow": workflow.workflow_id,
                    "result": saved.result_id,
                    "role": "analysis_group",
                }
            )
            reuse_historical_result(
                self.persistence,
                workflow,
                result_id=saved.result_id,
                workflow_kind="structured_analysis",
                role="analysis_group",
                reservation_id=reuse_id,
                reopen=self.analysis.open_saved_group,
            )
        self._advance_checkpoint(workflow, "grounded_parent_available")
        return workflow

    async def execute_new(
        self,
        prepared: VerifiedAnalysisPreparation,
        *,
        continue_verification: bool = True,
        claim_configuration_identity: str | None = None,
        limits: CapacityLimits | None = None,
        authorization_expires_at: float | None = None,
        max_claim_requests: int | None = None,
        finalize: bool = False,
    ) -> VerifiedAnalysisExecution:
        workflow, record = self._validate_workflow(prepared.workflow)
        self._validate_new_plan(workflow, prepared.analysis_plan)
        existing_parents = self.persistence.workflow_results(
            workflow.workspace_id, workflow.workflow_id, role="analysis_group"
        )
        if existing_parents:
            raise ValueError("verified analysis workflow already has associated analysis group parents")
        active_gen = [
            item
            for item in record["reservations"]
            if item["role"] == "grounded_generation" and item["state"] != "released"
        ]
        if active_gen:
            raise ValueError("verified analysis workflow already has a generation operation or reservation")

        binder = self._make_analysis_authorization_binder(workflow, prepared.analysis_plan)
        try:
            analysis_result = await self.analysis.execute(
                prepared.analysis_plan,
                authorization_transform=binder,
            )
        except BaseException as exc:
            for reservation_id in binder.reservations.values():
                self._release_unattached(workflow, reservation_id, primary_exception=exc)
            raise

        for reservation_id in binder.reservations.values():
            latest = next(
                (
                    item
                    for item in self.persistence.workflow_record(
                        workflow.workspace_id, workflow.workflow_id
                    )["reservations"]
                    if item["reservation_id"] == reservation_id
                ),
                None,
            )
            if latest is not None and latest["operation_id"] is None and latest["state"] == "reserved":
                self._release_unattached(workflow, reservation_id)

        expected_by_slot = {
            (item["paper_id"], item["group_name"]): item
            for item in workflow.original_input["expected_groups"]
        }
        latest_reservations = {
            item["reservation_id"]: item
            for item in self.persistence.workflow_record(
                workflow.workspace_id, workflow.workflow_id
            )["reservations"]
        }
        associated_ids: list[str] = []
        for group_res in analysis_result.groups:
            if group_res.result_id is None or group_res.status not in {
                "extracted",
                "partial_evidence",
                "insufficient_evidence",
                "cached",
            }:
                continue
            saved_rec, _prov = self.persistence.load_result(workflow.workspace_id, group_res.result_id)
            if saved_rec.application_validation != "valid" or saved_rec.transport_outcome != "succeeded":
                continue
            paper_res_id = binder.reservations.get(group_res.paper_id)
            res_row = latest_reservations.get(paper_res_id) if paper_res_id else None
            if (
                res_row is not None
                and res_row["operation_id"] is not None
                and saved_rec.operation_id == res_row["operation_id"]
            ):
                self.persistence.associate_verified_workflow_result(
                    workspace_id=workflow.workspace_id,
                    workflow_id=workflow.workflow_id,
                    reservation_id=paper_res_id,
                    result_id=group_res.result_id,
                    role="analysis_group",
                    operation_id=saved_rec.operation_id,
                )
            else:
                expected = expected_by_slot[(group_res.paper_id, group_res.group_name)]
                if expected["planned_status"] == "cached" and group_res.result_id != expected["cache_result_id"]:
                    raise ValueError("cached analysis group disagrees with planned cache identity")
                reuse_id = _digest(
                    {
                        "workflow": workflow.workflow_id,
                        "result": group_res.result_id,
                        "role": "analysis_group",
                    }
                )
                reuse_historical_result(
                    self.persistence,
                    workflow,
                    result_id=group_res.result_id,
                    workflow_kind="structured_analysis",
                    role="analysis_group",
                    reservation_id=reuse_id,
                    reopen=self.analysis.open_saved_group,
                )
            associated_ids.append(group_res.result_id)

        if associated_ids:
            self._advance_checkpoint(workflow, "grounded_parent_available")

        if not associated_ids:
            return VerifiedAnalysisExecution(
                workflow_id=workflow.workflow_id,
                parent_result_ids=(),
                analysis=analysis_result,
                requested_operation_coverage="unverified",
            )

        if not continue_verification:
            snapshot = self.build_finalization(workflow)
            finalized_result_id = None
            persisted_snapshot = None
            if finalize:
                persisted = self.persist_finalization(workflow)
                finalized_result_id = persisted.result_id
                persisted_snapshot = VerifiedFinalizationSnapshot.model_validate_json(
                    json.dumps(persisted.result["snapshot"])
                )
            return VerifiedAnalysisExecution(
                workflow_id=workflow.workflow_id,
                parent_result_ids=snapshot.parent_result_ids,
                analysis=analysis_result,
                group_coverage=snapshot.analysis_group_coverage,
                field_coverage=snapshot.analysis_field_coverage,
                requested_operation_coverage=snapshot.requested_operation_coverage,
                finalized_result_id=finalized_result_id,
                finalization=persisted_snapshot,
            )

        return await self.verify_existing(
            workflow,
            claim_configuration_identity=(
                claim_configuration_identity
                if claim_configuration_identity is not None
                else prepared.configuration_identity
            ),
            limits=limits if limits is not None else prepared.limits,
            authorization_expires_at=(
                authorization_expires_at
                if authorization_expires_at is not None
                else prepared.analysis_plan.authorization_expires_at
            ),
            max_claim_requests=max_claim_requests,
            analysis_result=analysis_result,
            finalize=finalize,
        )

    async def verify_existing(
        self,
        workflow: VerifiedWorkflowContract | str,
        result_ids: tuple[str, ...] | None = None,
        *,
        workspace_id: str | None = None,
        claim_configuration_identity: str | None,
        limits: CapacityLimits | None,
        authorization_expires_at: float | None,
        max_claim_requests: int | None = None,
        analysis_result: AnalysisWorkflowResult | None = None,
        finalize: bool = False,
    ) -> VerifiedAnalysisExecution:
        if isinstance(workflow, str):
            if workspace_id is None:
                raise ValueError("workspace ID is required to reopen a verified analysis workflow")
            workflow = self._load_contract(workspace_id, workflow)
        workflow, record = self._validate_workflow(workflow)
        parent_ids, saved_groups = await self._resolve_and_validate_parents(workflow, record, result_ids)

        candidates_list: list[VerificationCandidate] = []
        for saved in saved_groups:
            if not any(field.findings for field in saved.result.fields.values()):
                continue
            candidates_list.extend(
                candidates_from_persisted_result(
                    self.persistence,
                    workflow.workspace_id,
                    saved.result_id,
                    "structured_analysis",
                    analysis_workflow=self.analysis,
                )
            )
        candidates = tuple(candidates_list)
        claim_result: VerificationWorkflowResult | None = None
        if candidates:
            claim_results_by_candidate, blocked_claims, recovered_claim_result = await self._reconstruct_claims(
                workflow, record, candidates
            )
            remaining_candidates = tuple(
                c
                for c in candidates
                if c.candidate_id not in claim_results_by_candidate and c.candidate_id not in blocked_claims
            )
            claim_results_by_candidate.update(blocked_claims)
            claim_result = recovered_claim_result

            existing_outcomes = {
                item["candidate_id"]: item
                for item in self.persistence.workflow_candidate_outcomes(workflow.workspace_id, workflow.workflow_id)
            }
            if remaining_candidates:
                state = load_verified_workflow(self.persistence, workflow.workspace_id, workflow.workflow_id)
                remaining_tokens = max(
                    0, state.budget.token_ceiling - state.budget.tokens_reserved - state.budget.tokens_consumed
                )
                remaining_requests = max(
                    0, state.budget.request_ceiling - state.budget.requests_reserved - state.budget.request_attempts
                )
                request_cap = (
                    remaining_requests
                    if max_claim_requests is None
                    else min(remaining_requests, max_claim_requests)
                )
                if not claim_configuration_identity or limits is None:
                    for candidate in remaining_candidates:
                        self._record_outcome_if_absent(
                            workflow,
                            existing_outcomes,
                            candidate.candidate_id,
                            "authorization_denied_or_unavailable",
                            reason="claim verification configuration or limits unavailable",
                        )
                elif not remaining_tokens or request_cap <= 0:
                    cap_reason = (
                        "claim verification per-invocation request limit reached"
                        if (
                            remaining_tokens > 0
                            and remaining_requests > 0
                            and max_claim_requests is not None
                            and max_claim_requests <= 0
                        )
                        else "claim verification workflow budget exhausted"
                    )
                    for candidate in remaining_candidates:
                        self._record_outcome_if_absent(
                            workflow,
                            existing_outcomes,
                            candidate.candidate_id,
                            "capacity_limited",
                            reason=cap_reason,
                        )
                else:
                    claim_plan = plan_verification_batches(
                        self.persistence,
                        ResearchScope(workspace_id=workflow.workspace_id, paper_ids=workflow.paper_ids),
                        remaining_candidates,
                        registration=self.claims.scheduler.registered_client(claim_configuration_identity),
                        limits=limits,
                        aggregate_token_budget=remaining_tokens,
                        max_requests=request_cap,
                    )
                    resolved_expires_at = (
                        authorization_expires_at
                        if authorization_expires_at is not None
                        else (self.claims.monotonic() + 3600)
                    )
                    if not claim_plan.batches or claim_plan.status == "failed":
                        claim_result = await self.claims.execute(
                            claim_plan,
                            authorization_expires_at=resolved_expires_at,
                        )
                    else:
                        claim_bind = self._make_claim_authorization_binder(workflow)
                        try:
                            claim_result = await self.claims.execute(
                                claim_plan,
                                authorization_expires_at=resolved_expires_at,
                                authorization_transform=claim_bind,
                            )
                        except BaseException as exc:
                            self._release_unattached(workflow, claim_bind.reservation, primary_exception=exc)
                            raise
                        if not claim_result.operation_id:
                            self._release_unattached(workflow, claim_bind.reservation)
                        else:
                            self._associate_claim_results(workflow, claim_result, claim_bind.reservation)
                    self._record_claim_execution_outcomes(
                        workflow, remaining_candidates, claim_plan, claim_result, existing_outcomes
                    )
                    self._advance_checkpoint(workflow, "claim_verification_complete")

        snapshot = self.build_finalization(workflow)
        finalized_result_id = None
        finalization = None
        if finalize:
            persisted = self.persist_finalization(workflow, snapshot)
            finalized_result_id = persisted.result_id
            finalization = VerifiedFinalizationSnapshot.model_validate_json(
                json.dumps(persisted.result["snapshot"])
            )
        return VerifiedAnalysisExecution(
            workflow_id=workflow.workflow_id,
            parent_result_ids=snapshot.parent_result_ids,
            analysis=analysis_result,
            claims=claim_result,
            group_coverage=snapshot.analysis_group_coverage,
            field_coverage=snapshot.analysis_field_coverage,
            requested_operation_coverage=snapshot.requested_operation_coverage,
            finalized_result_id=finalized_result_id,
            finalization=finalization,
        )

    def build_finalization(
        self, workflow: VerifiedWorkflowContract | str, *, workspace_id: str | None = None
    ) -> VerifiedFinalizationSnapshot:
        if isinstance(workflow, str):
            if workspace_id is None:
                raise ValueError("workspace ID is required to build verified analysis finalization")
            workflow = self._load_contract(workspace_id, workflow)
        workflow, _record = self._validate_workflow(workflow)
        return build_verified_finalization(self.persistence, workflow, analysis_workflow=self.analysis)

    def persist_finalization(
        self,
        workflow: VerifiedWorkflowContract | str,
        snapshot: VerifiedFinalizationSnapshot | None = None,
        *,
        workspace_id: str | None = None,
    ) -> ResearchResultContract:
        if isinstance(workflow, str):
            if workspace_id is None:
                raise ValueError("workspace ID is required to persist verified analysis finalization")
            workflow = self._load_contract(workspace_id, workflow)
        workflow, _record = self._validate_workflow(workflow)
        return persist_verified_finalization(
            self.persistence, workflow, snapshot, analysis_workflow=self.analysis
        )

    def open_finalized(self, workspace_id: str, result_id: str) -> VerifiedFinalizationSnapshot:
        return open_finalized_workflow_result(
            self.persistence, workspace_id, result_id, analysis_workflow=self.analysis
        )

    async def recover_child(
        self,
        workflow: VerifiedWorkflowContract | str,
        *,
        workspace_id: str | None = None,
        operation_id: str,
        role: Literal["grounded_generation", "claim_verification"],
        continue_pending: bool = False,
    ):
        if isinstance(workflow, str):
            if workspace_id is None:
                raise ValueError("workspace ID is required to recover a verified analysis child")
            workflow = self._load_contract(workspace_id, workflow)
        workflow, record = self._validate_workflow(workflow)
        reservation = next(
            (
                item
                for item in record["reservations"]
                if item["operation_id"] == operation_id and item["role"] == role
            ),
            None,
        )
        if reservation is None:
            raise ValueError("operation is not owned by this verified analysis workflow and role")
        if role == "grounded_generation":
            recovered = self._recover_analysis_operation(workflow, reservation)
            if recovered:
                self._advance_checkpoint(workflow, "grounded_parent_available")
            return recovered
        result = await self.claims.recover_operation(
            workflow.workspace_id, operation_id, continue_pending=continue_pending
        )
        for item in result.candidate_results:
            if item.result_id:
                self.persistence.associate_verified_workflow_result(
                    workspace_id=workflow.workspace_id,
                    workflow_id=workflow.workflow_id,
                    reservation_id=reservation["reservation_id"],
                    result_id=item.result_id,
                    role="claim_verification",
                    operation_id=operation_id,
                )
        return result

    def _recover_analysis_operation(self, workflow: VerifiedWorkflowContract, reservation: dict) -> tuple[str, ...]:
        workspace_id = workflow.workspace_id
        operation_id = reservation["operation_id"]
        paper_ids = tuple(json.loads(reservation["paper_ids_json"]))
        if len(paper_ids) != 1:
            raise ValueError("analysis generation reservation must target one paper")
        paper_id = paper_ids[0]
        bindings = json.loads(reservation["stage_bindings_json"])
        existing_parents = self.persistence.workflow_results(
            workspace_id, workflow.workflow_id, role="analysis_group"
        )
        already_associated = {item["result_id"] for item in existing_parents}
        self.analysis.scheduler.recover_operations(workspace_id)
        recovered_ids: list[str] = []
        for binding in bindings:
            group_name = binding["stage_id"]
            group = next((item for item in EXTRACTION_GROUPS if item.name == group_name), None)
            if group is None:
                continue
            saved_result_id = None
            invalid_by_attempt: dict[str, ResearchResultContract] = {}
            for rid in self.persistence.result_ids_for_stage(workspace_id, operation_id, group_name):
                rec, prov = self.persistence.load_result(workspace_id, rid)
                if rec.application_validation == "valid" and rec.transport_outcome == "succeeded":
                    saved_result_id = rid
                    break
                if (
                    rec.application_validation == "invalid"
                    and rec.transport_outcome == "succeeded"
                    and prov.kind == "inference_attempt"
                    and prov.attempt_id is not None
                ):
                    invalid_by_attempt[prov.attempt_id] = rec
            if saved_result_id is None:
                response = self.analysis.scheduler.completed_response(operation_id, group_name)
                attempts = [
                    item
                    for item in self.analysis.scheduler.attempts_for_operation(operation_id)
                    if item.stage == group_name
                ]
                if response is None or not attempts or attempts[-1].outcome != "succeeded":
                    continue
                attempt_id = attempts[-1].attempt_identity
                attempt = self.persistence.load_attempt(workspace_id, attempt_id)
                outcome = self.persistence.load_attempt_outcome(workspace_id, attempt_id)
                manifest = self.persistence.load_prepared_manifest(workspace_id, operation_id, group_name)
                req, payload, accounting = self.persistence.load_prepared_request(
                    workspace_id, operation_id, group_name, manifest
                )
                persisted_resp = self.persistence.load_attempt_response(workspace_id, attempt_id)
                if (
                    response != persisted_resp
                    or response.request_identity != req.request_identity
                    or (attempt.operation_id, attempt.stage_id, attempt.request_identity,
                        attempt.payload_identity, attempt.accounting_identity, outcome.outcome) != (
                        operation_id, group_name, req.request_identity, payload.payload_identity,
                        accounting_identity(accounting), "succeeded"
                    )
                ):
                    continue
                try:
                    checked = validate_analysis_response(response.content, manifest, group)
                except AnalysisResponseError:
                    diag_body = {
                        "contract_version": ANALYSIS_CONTRACT_VERSION,
                        "diagnostic": "invalid_structured_analysis_response",
                        "group_name": group_name,
                        "paper_id": paper_id,
                    }
                    existing_diag = invalid_by_attempt.get(attempt_id)
                    if existing_diag is not None:
                        if (
                            existing_diag.manifest_id != manifest.manifest_id
                            or _digest(existing_diag.result) != _digest(diag_body)
                        ):
                            raise RuntimeError("persisted stage diagnostic conflicts with the recovered response")
                        continue
                    self._save_recovered_group_bundle(
                        workspace_id=workspace_id,
                        operation_id=operation_id,
                        group_name=group_name,
                        manifest=manifest,
                        attempt_id=attempt_id,
                        application_validation="invalid",
                        result_body=diag_body,
                    )
                    continue
                saved_result_id = self._save_recovered_group_bundle(
                    workspace_id=workspace_id,
                    operation_id=operation_id,
                    group_name=group_name,
                    manifest=manifest,
                    attempt_id=attempt_id,
                    application_validation="valid",
                    result_body=checked.model_dump(mode="python"),
                )
            opened = self.analysis.open_saved_group(workspace_id, saved_result_id)
            if opened.paper_id != paper_id or opened.group_name != group_name:
                raise ValueError("recovered analysis group disagrees with its reservation scope")
            if saved_result_id not in already_associated:
                self.persistence.associate_verified_workflow_result(
                    workspace_id=workspace_id,
                    workflow_id=workflow.workflow_id,
                    reservation_id=reservation["reservation_id"],
                    result_id=saved_result_id,
                    role="analysis_group",
                    operation_id=operation_id,
                )
            recovered_ids.append(saved_result_id)
        return tuple(recovered_ids)

    def _save_recovered_group_bundle(
        self,
        *,
        workspace_id: str,
        operation_id: str,
        group_name: str,
        manifest,
        attempt_id: str,
        application_validation: Literal["valid", "invalid"],
        result_body: dict,
    ) -> str:
        result_contract = ResearchResultContract.build(
            workspace_id=workspace_id,
            operation_id=operation_id,
            stage_id=group_name,
            manifest_id=manifest.manifest_id,
            transport_outcome="succeeded",
            application_validation=application_validation,
            semantic_verification="unverified",
            result=result_body,
            created_at_utc=self.analysis.utc_now().astimezone(timezone.utc),
        )
        provenance = ResearchResultProvenance.build(
            workspace_id=workspace_id,
            result_id=result_contract.result_id,
            operation_id=operation_id,
            stage_id=group_name,
            kind="inference_attempt",
            attempt_id=attempt_id,
        )
        deps = [
            ResearchResultDependency.build(
                workspace_id=workspace_id,
                result_id=result_contract.result_id,
                dependency_number=0,
                dependency_kind="manifest",
                manifest_id=manifest.manifest_id,
            )
        ]
        for idx, src in enumerate(manifest.sources, start=1):
            cb = next(
                b.candidate
                for b in manifest.candidate_bindings
                if b.candidate.evidence_id == src.evidence.evidence_id
            )
            deps.append(
                ResearchResultDependency.build(
                    workspace_id=workspace_id,
                    result_id=result_contract.result_id,
                    dependency_number=idx,
                    dependency_kind="evidence",
                    snapshot_id=cb.snapshot_id,
                    evidence_id=src.evidence.evidence_id,
                )
            )
        self.persistence.save_result_bundle(result_contract, tuple(deps), provenance=provenance)
        return result_contract.result_id

    async def _resolve_and_validate_parents(
        self, workflow: VerifiedWorkflowContract, record: dict, result_ids: tuple[str, ...] | None
    ) -> tuple[tuple[str, ...], list[SavedAnalysisGroup]]:
        original = workflow.original_input
        if original.get("kind") == "new_structured_analysis":
            attached_gen = [
                item
                for item in record["reservations"]
                if item["role"] == "grounded_generation"
                and item["association_kind"] == "new_execution"
                and item["state"] != "released"
                and item["operation_id"] is not None
            ]
            for gen_res in attached_gen:
                if self._recover_analysis_operation(workflow, gen_res):
                    self._advance_checkpoint(workflow, "grounded_parent_available")
        parent_rows = self.persistence.workflow_results(
            workflow.workspace_id, workflow.workflow_id, role="analysis_group"
        )
        if not parent_rows:
            raise ValueError("verified analysis workflow has no completed analysis group parents")
        parent_ids = tuple(item["result_id"] for item in parent_rows)
        if result_ids is not None:
            if len(set(result_ids)) != len(result_ids) or set(result_ids) != set(parent_ids):
                raise ValueError("caller-supplied analysis result IDs differ from authoritative workflow parents")
        if original.get("kind") == "existing_structured_analysis":
            expected_rids = tuple(original.get("result_ids", ()))
            if set(parent_ids) != set(expected_rids):
                raise ValueError("analysis parents differ from workflow original result inventory")
        saved_groups = [self.analysis.open_saved_group(workflow.workspace_id, pid) for pid in parent_ids]
        group_order = {name: idx for idx, name in enumerate(original["group_names"])}
        paper_order = {pid: idx for idx, pid in enumerate(workflow.paper_ids)}
        saved_groups.sort(key=lambda item: (paper_order[item.paper_id], group_order[item.group_name]))
        return tuple(item.result_id for item in saved_groups), saved_groups

    async def _reconstruct_claims(
        self,
        workflow: VerifiedWorkflowContract,
        record: dict,
        candidates: tuple[VerificationCandidate, ...],
    ) -> tuple[
        dict[str, tuple[str | None, str, str | None, str | None, str | None]],
        dict[str, tuple[str | None, str, str | None, str | None, str | None]],
        VerificationWorkflowResult | None,
    ]:
        candidate_by_id = {item.candidate_id: item for item in candidates}
        completed: dict[str, tuple[str | None, str, str | None, str | None, str | None]] = {}
        for row in self.persistence.workflow_results(
            workflow.workspace_id, workflow.workflow_id, role="claim_verification"
        ):
            claim = open_saved_verification_claim(self.persistence, workflow.workspace_id, row["result_id"])
            expected = candidate_by_id.get(claim.candidate.candidate_id)
            if expected is None or claim.candidate != expected:
                raise ValueError("persisted claim verification does not match parent candidate inventory")
            if claim.candidate.candidate_id in completed:
                raise ValueError("duplicate persisted claim verification for candidate")
            completed[claim.candidate.candidate_id] = (
                row["result_id"],
                claim.decision.verdict,
                claim.operation_id,
                None,
                None,
            )
        blocked: dict[str, tuple[str | None, str, str | None, str | None, str | None]] = {}
        last_recovered: VerificationWorkflowResult | None = None
        claim_reservations = [
            item
            for item in record["reservations"]
            if item["role"] == "claim_verification"
            and item["association_kind"] == "new_execution"
            and item["state"] != "released"
        ]
        for res in claim_reservations:
            bindings = json.loads(res["stage_bindings_json"])
            bound_cids = {cid for binding in bindings for cid in binding.get("candidate_ids", ())}
            unresolved_cids = [cid for cid in bound_cids if cid not in completed]
            if not unresolved_cids:
                continue
            if res["operation_id"] is None:
                for cid in unresolved_cids:
                    blocked[cid] = (
                        None,
                        "not_attempted",
                        None,
                        None,
                        "existing pending claim verification reservation exists",
                    )
                continue
            recovered = await self.claims.recover_operation(
                workflow.workspace_id, res["operation_id"], continue_pending=False
            )
            for item in recovered.candidate_results:
                if item.result_id:
                    self.persistence.associate_verified_workflow_result(
                        workspace_id=workflow.workspace_id,
                        workflow_id=workflow.workflow_id,
                        reservation_id=res["reservation_id"],
                        result_id=item.result_id,
                        role="claim_verification",
                        operation_id=res["operation_id"],
                    )
                    last_recovered = recovered
                    if item.candidate_id not in completed:
                        claim = open_saved_verification_claim(
                            self.persistence, workflow.workspace_id, item.result_id
                        )
                        completed[item.candidate_id] = (
                            item.result_id,
                            claim.decision.verdict,
                            claim.operation_id,
                            None,
                            None,
                        )
                elif item.batch_index is not None and item.candidate_id not in completed:
                    op_state = self.claims.scheduler.operation_state(res["operation_id"])
                    if item.status != "not_attempted" or op_state.state in {"authorized", "in_flight"}:
                        blocked[item.candidate_id] = (
                            None,
                            item.status,
                            res["operation_id"],
                            recovered.terminal_reason,
                            "; ".join(item.reasons) if item.reasons else None,
                        )
        for outcome in self.persistence.workflow_candidate_outcomes(workflow.workspace_id, workflow.workflow_id):
            cid = outcome["candidate_id"]
            if cid in completed or cid in blocked or cid not in candidate_by_id:
                continue
            state = outcome["execution_state"]
            if state in {"unknown_remote_outcome", "operational_failure", "cancelled"}:
                blocked[cid] = (
                    None,
                    "outcome_unknown"
                    if state == "unknown_remote_outcome"
                    else ("cancelled" if state == "cancelled" else "execution_failed"),
                    outcome["operation_id"],
                    "cancelled" if state == "cancelled" else None,
                    outcome["reason"],
                )
        return completed, blocked, last_recovered

    def _make_analysis_authorization_binder(self, workflow: VerifiedWorkflowContract, plan: AnalysisBatchPlan):
        reservations: dict[str, str] = {}
        group_lookup = {
            (paper.paper_id, group.group_name): group
            for paper in plan.papers
            for group in paper.groups
        }

        def invoke(ordered_authorizations: tuple[OperationAuthorization, ...], _plan: AnalysisBatchPlan):
            existing_ids = {
                item["reservation_id"]
                for item in self.persistence.workflow_record(
                    workflow.workspace_id, workflow.workflow_id
                )["reservations"]
            }
            bound_authorizations = []
            try:
                for authorization in ordered_authorizations:
                    paper_id = authorization.paper_ids[0]
                    bindings = []
                    for permission in authorization.stages:
                        group_plan = group_lookup[(paper_id, permission.stage)]
                        if (
                            group_plan.request is None
                            or group_plan.payload is None
                            or group_plan.accounting is None
                        ):
                            raise ValueError("planned analysis stage lacks request, payload, or accounting")
                        bindings.append(
                            WorkflowStageBinding(
                                stage_id=permission.stage,
                                request_identity=group_plan.request.request_identity,
                                payload_identity=group_plan.payload.payload_identity,
                                accounting_identity=accounting_identity(group_plan.accounting),
                                reserved_tokens=group_plan.accounting.total_token_reservation,
                                candidate_ids=(),
                            )
                        )
                    seq = 0
                    while True:
                        reservation_id = _digest(
                            {
                                "workflow_id": workflow.workflow_id,
                                "role": "grounded_generation",
                                "paper_id": paper_id,
                                "authorization": authorization.identity,
                                "attempt": seq,
                            }
                        )
                        if reservation_id not in existing_ids:
                            break
                        seq += 1
                    existing_ids.add(reservation_id)
                    bound = reserve_workflow_operation(
                        self.persistence,
                        authorization,
                        workflow_id=workflow.workflow_id,
                        role="grounded_generation",
                        reservation_id=reservation_id,
                        stages=tuple(bindings),
                    )
                    reservations[paper_id] = reservation_id
                    bound_authorizations.append(bound)
            except BaseException as exc:
                for res_id in list(reservations.values()):
                    self._release_unattached(workflow, res_id, primary_exception=exc)
                reservations.clear()
                raise
            return tuple(bound_authorizations)

        invoke.reservations = reservations
        return invoke

    def _make_claim_authorization_binder(self, workflow: VerifiedWorkflowContract):
        def invoke(authorization: OperationAuthorization, prepared_plan):
            candidate_by_batch: dict[int, list[str]] = {}
            for outcome in prepared_plan.candidate_outcomes:
                if outcome.status == "batched":
                    candidate_by_batch.setdefault(outcome.batch_index, []).append(
                        outcome.candidate.candidate_id
                    )
            bindings = []
            for batch in prepared_plan.batches:
                stage_id = verification_stage_id(batch.batch_index)
                permission = next(item for item in authorization.stages if item.stage == stage_id)
                if (permission.initial_request_identity, permission.initial_payload_identity) != (
                    batch.request.request_identity,
                    batch.payload.payload_identity,
                ):
                    raise ValueError("claim authorization stage differs from prepared request")
                bindings.append(
                    WorkflowStageBinding(
                        stage_id=stage_id,
                        request_identity=batch.request.request_identity,
                        payload_identity=batch.payload.payload_identity,
                        accounting_identity=accounting_identity(batch.accounting),
                        reserved_tokens=batch.accounting.total_token_reservation,
                        candidate_ids=tuple(candidate_by_batch.get(batch.batch_index, ())),
                    )
                )
            existing_ids = {
                item["reservation_id"]
                for item in self.persistence.workflow_record(
                    workflow.workspace_id, workflow.workflow_id
                )["reservations"]
            }
            seq = 0
            while True:
                reservation_id = _digest(
                    {
                        "workflow_id": workflow.workflow_id,
                        "role": "claim_verification",
                        "authorization": authorization.identity,
                        "attempt": seq,
                    }
                )
                if reservation_id not in existing_ids:
                    break
                seq += 1
            bound = reserve_workflow_operation(
                self.persistence,
                authorization,
                workflow_id=workflow.workflow_id,
                role="claim_verification",
                reservation_id=reservation_id,
                stages=tuple(bindings),
            )
            invoke.reservation = reservation_id
            return bound

        invoke.reservation = None
        return invoke

    def _associate_claim_results(self, workflow, result, reservation_id: str | None) -> None:
        if not result.operation_id or not reservation_id:
            return
        for item in result.candidate_results:
            if item.result_id:
                self.persistence.associate_verified_workflow_result(
                    workspace_id=workflow.workspace_id,
                    workflow_id=workflow.workflow_id,
                    reservation_id=reservation_id,
                    result_id=item.result_id,
                    role="claim_verification",
                    operation_id=result.operation_id,
                )

    def _record_claim_execution_outcomes(
        self, workflow, candidates, plan, result, existing_outcomes: dict[str, dict]
    ) -> None:
        by_candidate = {item.candidate_id: item for item in result.candidate_results}
        stage_by_batch = {batch.batch_index: verification_stage_id(batch.batch_index) for batch in plan.batches}
        batch_by_candidate = {
            outcome.candidate.candidate_id: outcome.batch_index
            for outcome in plan.candidate_outcomes
            if outcome.status == "batched"
        }
        for candidate in candidates:
            item = by_candidate.get(candidate.candidate_id)
            if item and item.result_id:
                continue
            has_op = bool(result.operation_id and item and item.batch_index is not None)
            op_id = result.operation_id if has_op else None
            idx = batch_by_candidate.get(candidate.candidate_id)
            stage_id = stage_by_batch.get(idx) if has_op and idx is not None else None
            raw_status = "not_attempted" if item is None else item.status
            state = self._execution_state(
                raw_status,
                operation_id=op_id,
                terminal_reason=result.terminal_reason,
            )
            reason = None if item is None else "; ".join(item.reasons) or None
            if op_id is not None and stage_id is not None:
                if not self._can_record_dispatched_outcome(
                    workflow.workspace_id, workflow.workflow_id, op_id, stage_id, state
                ):
                    continue
            self._record_outcome_if_absent(
                workflow,
                existing_outcomes,
                candidate.candidate_id,
                state,
                operation_id=op_id,
                stage_id=stage_id,
                reason=reason,
            )

    @staticmethod
    def _execution_state(status: str, *, operation_id: str | None, terminal_reason: str | None) -> str:
        if status in {"capacity_limited", "budget_limited", "request_limit", "representation_limited"}:
            return "capacity_limited"
        if status in {"configuration_unavailable", "incompatible_table_policies", "authorization_denied_or_unavailable"}:
            return "authorization_denied_or_unavailable"
        if status == "cancelled":
            if operation_id is None or terminal_reason == "expired":
                return "authorization_denied_or_unavailable"
            return "cancelled"
        if status in {"outcome_unknown", "unknown_remote_outcome"}:
            return "unknown_remote_outcome"
        if status == "not_attempted" or operation_id is None:
            return "not_attempted"
        return "operational_failure"

    def _can_record_dispatched_outcome(
        self, workspace_id: str, workflow_id: str, operation_id: str, stage_id: str, execution_state: str
    ) -> bool:
        with self.persistence.database.connection() as connection:
            reservation = connection.execute(
                "SELECT reservation_id,stage_bindings_json FROM research_workflow_reservations "
                "WHERE workspace_id=? AND workflow_id=? AND operation_id=? AND association_kind='new_execution'",
                (workspace_id, workflow_id, operation_id),
            ).fetchone()
            if reservation is None:
                return False
            bindings = json.loads(reservation["stage_bindings_json"])
            if not any(item.get("stage_id") == stage_id for item in bindings):
                return False
            reservation_id = reservation["reservation_id"]
            if execution_state in {"not_attempted", "capacity_limited", "authorization_denied_or_unavailable"}:
                stage = connection.execute(
                    "SELECT state FROM research_stage_state WHERE workspace_id=? AND operation_id=? AND stage_id=?",
                    (workspace_id, operation_id, stage_id),
                ).fetchone()
                attempts = connection.execute(
                    "SELECT 1 FROM research_attempts WHERE workspace_id=? AND operation_id=? AND stage_id=?",
                    (workspace_id, operation_id, stage_id),
                ).fetchone()
                return stage is not None and stage["state"] == "pending" and attempts is None
            if execution_state == "unknown_remote_outcome":
                stage = connection.execute(
                    "SELECT state FROM research_stage_state WHERE workspace_id=? AND operation_id=? AND stage_id=?",
                    (workspace_id, operation_id, stage_id),
                ).fetchone()
                attempt = connection.execute(
                    "SELECT 1 FROM research_workflow_attempts wa "
                    "JOIN research_attempts ra USING(workspace_id,attempt_id) "
                    "WHERE wa.workspace_id=? AND wa.workflow_id=? AND wa.reservation_id=? "
                    "AND wa.stage_id=? AND wa.outcome='outcome_unknown' "
                    "AND ra.operation_id=? AND ra.stage_id=?",
                    (workspace_id, workflow_id, reservation_id, stage_id, operation_id, stage_id),
                ).fetchone()
                return stage is not None and stage["state"] == "outcome_unknown" and attempt is not None
            if execution_state == "cancelled":
                op = connection.execute(
                    "SELECT state FROM research_operation_state WHERE workspace_id=? AND operation_id=?",
                    (workspace_id, operation_id),
                ).fetchone()
                return op is not None and op["state"] in {"cancelled", "revoked"}
            if execution_state == "operational_failure":
                stage = connection.execute(
                    "SELECT state FROM research_stage_state WHERE workspace_id=? AND operation_id=? AND stage_id=?",
                    (workspace_id, operation_id, stage_id),
                ).fetchone()
                attempt = connection.execute(
                    "SELECT 1 FROM research_attempts a JOIN research_attempt_outcomes o USING(workspace_id,attempt_id) "
                    "WHERE a.workspace_id=? AND a.operation_id=? AND a.stage_id=? AND o.outcome IN ('provider_rejected','response_unusable')",
                    (workspace_id, operation_id, stage_id),
                ).fetchone()
                return stage is not None and stage["state"] == "failed" and attempt is not None
        return False

    def _record_outcome_if_absent(
        self,
        workflow: VerifiedWorkflowContract,
        existing_outcomes: dict[str, dict],
        candidate_id: str,
        execution_state: str,
        *,
        operation_id: str | None = None,
        stage_id: str | None = None,
        reason: str | None = None,
    ) -> None:
        if candidate_id in existing_outcomes:
            return
        record_candidate_execution_outcome(
            self.persistence,
            workflow,
            candidate_id,
            execution_state,
            operation_id=operation_id,
            stage_id=stage_id,
            reason=reason,
        )
        existing_outcomes[candidate_id] = {
            "candidate_id": candidate_id,
            "execution_state": execution_state,
            "operation_id": operation_id,
            "stage_id": stage_id,
            "reason": reason,
        }

    def _check_existing_group_compatibility(
        self, workspace_id: str, saved_groups: list[SavedAnalysisGroup]
    ) -> None:
        config_keys: set[str] = set()
        snapshots_by_paper: dict[str, tuple[str, ...]] = {}
        for saved in saved_groups:
            result, _prov = self.persistence.load_result(workspace_id, saved.result_id)
            stage, _stage_state = self.persistence.load_stage(workspace_id, result.operation_id, saved.group_name)
            manifest = self.persistence.load_manifest(workspace_id, result.manifest_id)
            req, _payload, _acc = self.persistence.load_prepared_request(
                workspace_id, result.operation_id, saved.group_name, manifest
            )
            cfg_digest = _digest(
                {
                    "configuration": stage.configuration_identity,
                    "capability": stage.capability_profile_identity,
                    "accounting": stage.accounting_policy_identity,
                    "settings": req.settings,
                }
            )
            config_keys.add(cfg_digest)
            if len(config_keys) > 1:
                raise ValueError("verified analysis cannot combine groups from incompatible configurations")
            snaps = tuple(
                sorted(
                    {
                        b.candidate.snapshot_id
                        for b in manifest.candidate_bindings
                        if b.candidate.paper_id == saved.paper_id
                    }
                )
            )
            prior = snapshots_by_paper.get(saved.paper_id)
            if prior is not None and prior != snaps:
                raise ValueError("verified analysis cannot combine groups from different source snapshots for a paper")
            snapshots_by_paper[saved.paper_id] = snaps

    def _release_unattached(
        self,
        workflow: VerifiedWorkflowContract,
        reservation_id: str | None,
        *,
        primary_exception: BaseException | None = None,
    ) -> None:
        if not reservation_id:
            return
        if primary_exception is None:
            record = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
            row = next(
                (item for item in record["reservations"] if item["reservation_id"] == reservation_id),
                None,
            )
            if row is None or row["operation_id"] is not None or row["state"] != "reserved":
                return
            self.persistence.release_unattached_workflow_reservation(
                workflow.workspace_id, workflow.workflow_id, reservation_id
            )
            return
        try:
            record = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
            row = next(
                (item for item in record["reservations"] if item["reservation_id"] == reservation_id),
                None,
            )
            if row is None or row["operation_id"] is not None or row["state"] != "reserved":
                return
            self.persistence.release_unattached_workflow_reservation(
                workflow.workspace_id, workflow.workflow_id, reservation_id
            )
        except Exception as cleanup_exc:
            logger.warning(
                "Failed to release unattached workflow reservation %s for workflow %s during unwinding",
                reservation_id,
                workflow.workflow_id,
                exc_info=cleanup_exc,
            )
            primary_exception.add_note(
                f"Failed to release unattached reservation {reservation_id}: "
                f"{type(cleanup_exc).__name__}: {cleanup_exc}"
            )

    def _advance_checkpoint(self, workflow: VerifiedWorkflowContract, checkpoint: str) -> None:
        record = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
        if _CHECKPOINT_ORDER[checkpoint] > _CHECKPOINT_ORDER[record["checkpoint"]]:
            self.persistence.advance_verified_workflow_checkpoint(
                workflow.workspace_id, workflow.workflow_id, checkpoint=checkpoint
            )

    def _contract(
        self,
        workspace_id: str,
        paper_ids: tuple[str, ...],
        original_input: dict,
        token_ceiling: int,
        request_ceiling: int,
    ) -> VerifiedWorkflowContract:
        versions = (
            ContractVersionBinding(name="structured_analysis", version=ANALYSIS_CONTRACT_VERSION),
            ContractVersionBinding(name="claim_verification", version="multimodal-claim-verification-v1"),
        )
        return VerifiedWorkflowContract.build(
            workflow_type="verified_analysis",
            workspace_id=workspace_id,
            paper_ids=tuple(paper_ids),
            original_input=original_input,
            contract_versions=versions,
            token_ceiling=token_ceiling,
            request_ceiling=request_ceiling,
        )

    def _validate_workflow(self, workflow: VerifiedWorkflowContract) -> tuple[VerifiedWorkflowContract, dict]:
        record = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
        durable = VerifiedWorkflowContract.model_validate_json(json.dumps(record["workflow_json"]))
        if durable != workflow or durable.workflow_type != "verified_analysis":
            raise ValueError("verified analysis workflow differs from its authoritative durable contract")
        if not isinstance(durable.original_input, dict):
            raise ValueError("verified analysis workflow lacks structured original input")
        versions = {item.name: item.version for item in durable.contract_versions}
        if (
            versions.get("structured_analysis") != ANALYSIS_CONTRACT_VERSION
            or versions.get("claim_verification") != "multimodal-claim-verification-v1"
        ):
            raise ValueError("verified analysis workflow contract versions are incompatible")
        if durable.original_input.get("kind") not in {
            "new_structured_analysis",
            "existing_structured_analysis",
        }:
            raise ValueError("verified analysis workflow input kind is unsupported")
        return durable, record

    @staticmethod
    def _validate_new_plan(workflow: VerifiedWorkflowContract, plan: AnalysisBatchPlan) -> None:
        original = workflow.original_input
        if (
            original.get("kind") != "new_structured_analysis"
            or plan.workspace_id != workflow.workspace_id
            or plan.paper_ids != workflow.paper_ids
            or original.get("plan_identity") != plan.plan_identity
        ):
            raise ValueError("prepared analysis plan differs from its verified analysis workflow identity")

    def _load_contract(self, workspace_id: str, workflow_id: str) -> VerifiedWorkflowContract:
        record = self.persistence.workflow_record(workspace_id, workflow_id)
        return VerifiedWorkflowContract.model_validate_json(json.dumps(record["workflow_json"]))


__all__ = [
    "VerifiedAnalysisPreparation",
    "VerifiedAnalysisExecution",
    "VerifiedAnalysisWorkflow",
]
