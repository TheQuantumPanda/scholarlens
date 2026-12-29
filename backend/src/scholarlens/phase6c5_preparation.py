"""Narrow routing contracts for local Phase 6C.5 corpus preparation."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

PAPER_GROUP = {
    "P01": "A", "P02": "A", "P03": "B", "P04": "B", "P05": "C",
    "P06": "D", "P07": "D", "P08": "D",
}


class PreparationRoutingError(ValueError):
    """A benchmark case cannot be bound to exactly one evaluation workspace."""


def route_case(case: Mapping[str, object], workspace_by_group: Mapping[str, str]) -> tuple[str, tuple[str, ...]]:
    if (set(workspace_by_group) != set("ABCD") or
            any(not isinstance(value, str) or not value for value in workspace_by_group.values()) or
            len(set(workspace_by_group.values())) != 4):
        raise PreparationRoutingError("workspace mapping is missing or ambiguous")
    case_id = case.get("case_id")
    paper_scope = case.get("paper_scope")
    if not isinstance(case_id, str) or not case_id:
        raise PreparationRoutingError("case identity is missing")
    if not isinstance(paper_scope, Sequence) or isinstance(paper_scope, (str, bytes)) or not paper_scope:
        raise PreparationRoutingError(f"{case_id}: paper scope is missing")
    if any(not isinstance(paper, str) or paper not in PAPER_GROUP for paper in paper_scope):
        raise PreparationRoutingError(f"{case_id}: paper scope contains an unknown paper")
    if len(set(paper_scope)) != len(paper_scope):
        raise PreparationRoutingError(f"{case_id}: paper scope contains duplicate papers")
    groups = {PAPER_GROUP[paper] for paper in paper_scope}
    if len(groups) != 1:
        raise PreparationRoutingError(f"{case_id}: paper scope crosses workspace groups")
    group = next(iter(groups))
    assigned_group = case.get("group_assignment")
    if assigned_group is not None and assigned_group != group:
        raise PreparationRoutingError(f"{case_id}: benchmark group assignment disagrees with paper scope")
    workspace = workspace_by_group.get(group)
    if not isinstance(workspace, str) or not workspace:
        raise PreparationRoutingError(f"{case_id}: workspace mapping is missing or ambiguous")
    return workspace, tuple(paper_scope)
