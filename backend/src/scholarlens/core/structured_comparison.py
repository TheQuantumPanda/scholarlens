"""Deterministic comparison matrix over revalidated persisted analysis groups."""
from __future__ import annotations

from typing import Literal

from scholarlens.core.analysis import EXTRACTION_GROUPS, FIELD_DEFINITIONS
from scholarlens.core.analysis_workflow import (AnalysisBatchPlan, AnalysisWorkflowResult,
    AnalysisGroupResult, PlannedGroup, StructuredAnalysisWorkflow)
from scholarlens.core.evidence import StrictRecord
from scholarlens.core.structured_analysis import ResolvedAnalysisFinding


CellStatus = Literal["extracted", "partial_findings", "insufficient_evidence", "missing_analysis",
    "capacity_limited", "preparation_failure", "execution_failure", "ineligible_historical"]


class StructuredComparisonCell(StrictRecord):
    paper_id: str
    field_name: str
    status: CellStatus
    findings: tuple[ResolvedAnalysisFinding, ...] = ()
    semantic_status: Literal["unverified"] | None = None
    reason: str | None = None


class StructuredComparisonMatrix(StrictRecord):
    workspace_id: str
    paper_ids: tuple[str, ...]
    fields: tuple[str, ...]
    cells: tuple[StructuredComparisonCell, ...]

    def get_cell(self, paper_id: str, field_name: str) -> StructuredComparisonCell:
        return next(cell for cell in self.cells
            if cell.paper_id == paper_id and cell.field_name == field_name)


class ComparisonValidationError(ValueError):
    """Comparison inputs or persisted provenance are inconsistent."""


def build_structured_comparison_matrix(workflow: StructuredAnalysisWorkflow,
        plan: AnalysisBatchPlan, results: AnalysisWorkflowResult) -> StructuredComparisonMatrix:
    """Build an ordered matrix without retrieval, inference, or implicit analysis execution.

    Caller status and eligibility flags are advisory only. A result reference is accepted
    only after workflow persistence revalidates its source, request, response, provenance,
    and current cache/configuration eligibility.
    """
    plan = AnalysisBatchPlan.model_validate(plan.model_dump(mode="python"))
    results = AnalysisWorkflowResult.model_validate(results.model_dump(mode="python"))
    if not 2 <= len(plan.paper_ids) <= 5:
        raise ComparisonValidationError("comparison requires between two and five selected papers")
    if results.plan_identity != plan.plan_identity:
        raise ComparisonValidationError("analysis result does not belong to the supplied plan")
    fields = tuple(item.name for item in FIELD_DEFINITIONS)
    if len(fields) != 11 or len(set(fields)) != 11:
        raise ComparisonValidationError("established analysis field order is invalid")
    selected = set(plan.paper_ids)
    groups: dict[tuple[str, str], AnalysisGroupResult] = {}
    for item in results.groups:
        key = (item.paper_id, item.group_name)
        if item.paper_id not in selected or key in groups:
            raise ComparisonValidationError("analysis results contain duplicate or cross-scope paper groups")
        groups[key] = item
    planned_groups = {(paper.paper_id, group.group_name): group
        for paper in plan.papers for group in paper.groups}
    expected_groups = {(paper, group) for paper in plan.paper_ids
        for group in ("research_framing", "technical_approach", "evaluation_outcomes")}
    if set(planned_groups) != expected_groups:
        raise ComparisonValidationError("analysis plan does not contain the exact established group set")
    if not set(groups).issubset(expected_groups):
        raise ComparisonValidationError("analysis results contain an unexpected paper group")

    cells = []
    validated_groups = {}
    for paper_id in plan.paper_ids:
        for definition in FIELD_DEFINITIONS:
            group_name = next(group.name for group in EXTRACTION_GROUPS
                if any(field.name == definition.name for field in group.fields))
            planned: PlannedGroup = planned_groups[(paper_id, group_name)]
            outcome = groups.get((paper_id, group_name))
            if outcome is None:
                missing_status = "insufficient_evidence" if planned.status == "insufficient_evidence" else (
                    "capacity_limited" if planned.status == "capacity_limited" else
                    "preparation_failure" if planned.status == "preparation_failed" else "missing_analysis")
                cells.append(StructuredComparisonCell(paper_id=paper_id, field_name=definition.name,
                    status=missing_status, reason=planned.reason or "no result was supplied for this group"))
                continue
            if outcome.status == "capacity_limited":
                status: CellStatus = "capacity_limited"
                reason = outcome.reason
            elif outcome.status == "preparation_failed":
                status = "preparation_failure"
                reason = outcome.reason
            elif outcome.status in {"invalid_response", "execution_failed", "rate_limited", "cancelled",
                                    "outcome_unknown", "not_attempted"}:
                status = "missing_analysis" if outcome.status == "not_attempted" else "execution_failure"
                reason = outcome.reason or outcome.status
            elif planned.status == "insufficient_evidence" and outcome.status == "insufficient_evidence" and outcome.result_id is None:
                status, reason = "insufficient_evidence", outcome.reason
            elif outcome.result_id is None:
                status, reason = "missing_analysis", "workflow outcome has no persisted result reference"
            else:
                # Never trust outcome.result or current_configuration_eligible from the caller.
                result_key = (paper_id, group_name)
                if result_key not in validated_groups:
                    validated_groups[result_key] = workflow.revalidate_result_for_comparison(
                        plan, planned, outcome.result_id)
                checked, eligible = validated_groups[result_key]
                if checked.paper_id != paper_id or checked.group_name != group_name:
                    raise ComparisonValidationError("persisted result has cross-paper or cross-group ownership")
                if not eligible:
                    status, reason = "ineligible_historical", "persisted result is not eligible under current configuration"
                else:
                    field = checked.fields[definition.name]
                    status = {"extracted": "extracted", "partial_evidence": "partial_findings",
                        "insufficient_evidence": "insufficient_evidence"}[field.status]
                    cells.append(StructuredComparisonCell(paper_id=paper_id, field_name=definition.name,
                        status=status, findings=field.findings, semantic_status=checked.semantic_status))
                    continue
            cells.append(StructuredComparisonCell(paper_id=paper_id, field_name=definition.name,
                status=status, reason=reason))
    return StructuredComparisonMatrix(workspace_id=plan.workspace_id, paper_ids=plan.paper_ids,
        fields=fields, cells=tuple(cells))
