from __future__ import annotations

import pytest

from scholarlens.phase6c5_preparation import PreparationRoutingError, route_case


WORKSPACES = {group: f"workspace-{group}" for group in "ABCD"}


def test_routes_case_exact_scope_to_one_group_workspace():
    assert route_case({"case_id": "x", "paper_scope": ["P06", "P08"]}, WORKSPACES) == (
        "workspace-D", ("P06", "P08")
    )


@pytest.mark.parametrize("scope", ([], ["P01", "P01"], ["P01", "P03"], ["unknown"]))
def test_rejects_invalid_or_cross_workspace_paper_scope(scope):
    with pytest.raises(PreparationRoutingError):
        route_case({"case_id": "x", "paper_scope": scope}, WORKSPACES)


def test_rejects_missing_workspace_mapping():
    with pytest.raises(PreparationRoutingError, match="mapping"):
        route_case({"case_id": "x", "paper_scope": ["P02"]}, {})


def test_rejects_ambiguous_workspace_mapping_and_group_disagreement():
    ambiguous = {**WORKSPACES, "B": WORKSPACES["A"]}
    with pytest.raises(PreparationRoutingError, match="mapping"):
        route_case({"case_id": "x", "paper_scope": ["P02"]}, ambiguous)
    with pytest.raises(PreparationRoutingError, match="group assignment"):
        route_case({"case_id": "x", "group_assignment": "B", "paper_scope": ["P02"]}, WORKSPACES)
