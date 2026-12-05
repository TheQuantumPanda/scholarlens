import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from scholarlens.core.analysis import AnalysisConfig
from scholarlens.core.comparison import (
    analyze_selected_papers, build_comparison_matrix, make_analysis_cache_key,
)
from test_comparison import make_analysis


def setup_keys():
    client = SimpleNamespace(provider_id="fixture-provider", model_id="fixture-model")
    config = AnalysisConfig()
    signature = ((("paper-a.pdf", "content-hash"),), 250, 30)
    keys = {paper: make_analysis_cache_key(
        "workspace", paper, signature, "embedding-a", client, config,
    ) for paper in ("paper-a", "paper-b", "paper-c", "paper-d")}
    return client, config, signature, keys


def fixture_analysis(paper):
    return replace(make_analysis(paper), provider="fixture-provider", model="fixture-model")


def test_completed_analysis_reused_without_analyzer_call():
    _, _, _, keys = setup_keys()
    cache = {keys["paper-a"]: fixture_analysis("paper-a")}
    calls = []

    async def analyzer(paper):
        calls.append(paper)
        return fixture_analysis(paper)

    run = asyncio.run(analyze_selected_papers(["paper-a", "paper-b"], cache, keys, analyzer))
    assert calls == ["paper-b"]
    assert run.reused_paper_ids == ("paper-a",)
    assert run.analyzed_paper_ids == ("paper-b",)
    assert [a.paper_id for a in run.analyses] == ["paper-a", "paper-b"]
    assert cache[keys["paper-b"]].paper_id == "paper-b"


def test_changed_index_model_budget_workspace_and_embedding_invalidate_key():
    client, config, signature, keys = setup_keys()
    alternatives = (
        make_analysis_cache_key("workspace", "paper-a", (*signature[:-1], 300),
                                "embedding-a", client, config),
        make_analysis_cache_key("workspace", "paper-a", signature, "embedding-a",
                                SimpleNamespace(provider_id="fixture-provider", model_id="other"), config),
        make_analysis_cache_key("workspace", "paper-a", signature, "embedding-a",
                                client, replace(config, safe_prompt_tokens=1900)),
        make_analysis_cache_key("workspace-other", "paper-a", signature,
                                "embedding-a", client, config),
        make_analysis_cache_key("workspace", "paper-a", signature,
                                "embedding-other", client, config),
        make_analysis_cache_key("workspace", "paper-a", signature, "embedding-a",
                                SimpleNamespace(provider_id="other", model_id="fixture-model"), config),
    )
    assert all(key != keys["paper-a"] for key in alternatives)


def test_stale_cache_entry_triggers_new_analysis():
    client, config, signature, keys = setup_keys()
    stale = make_analysis_cache_key("workspace", "paper-a", (*signature[:-1], 300),
                                    "embedding-a", client, config)
    calls = []

    async def analyzer(paper):
        calls.append(paper)
        return fixture_analysis(paper)

    run = asyncio.run(analyze_selected_papers(
        ["paper-a", "paper-b"], {stale: fixture_analysis("paper-a")}, keys, analyzer,
    ))
    assert calls == ["paper-a", "paper-b"]
    assert run.reused_paper_ids == ()


def test_partial_failure_preserves_successes_and_matrix():
    _, _, _, keys = setup_keys()
    cache = {}

    async def analyzer(paper):
        if paper == "paper-b":
            raise RuntimeError("synthetic provider failure")
        return fixture_analysis(paper)

    run = asyncio.run(analyze_selected_papers(
        ["paper-a", "paper-b", "paper-c", "paper-d"], cache, keys, analyzer,
    ))
    assert run.analyzed_paper_ids == ("paper-a", "paper-c", "paper-d")
    assert [failure.paper_id for failure in run.failures] == ["paper-b"]
    assert {key.paper_id for key in cache} == {"paper-a", "paper-c", "paper-d"}
    matrix = build_comparison_matrix(
        run.analyses, {a.paper_id: f"{a.paper_id}.pdf" for a in run.analyses},
    )
    assert len(matrix.papers) == 3 and len(matrix.cells) == 33


def test_fewer_than_two_successes_cannot_build_matrix():
    _, _, _, keys = setup_keys()

    async def analyzer(paper):
        if paper == "paper-b":
            raise RuntimeError("failed")
        return fixture_analysis(paper)

    run = asyncio.run(analyze_selected_papers(
        ["paper-a", "paper-b"], {}, keys, analyzer,
    ))
    assert len(run.analyses) == 1
    with pytest.raises(ValueError, match="between 2 and 5"):
        build_comparison_matrix(run.analyses, {"paper-a": "paper-a.pdf"})


def test_matrix_building_is_pure_without_provider_calls():
    matrix = build_comparison_matrix(
        [fixture_analysis("paper-a"), fixture_analysis("paper-b")],
        {"paper-a": "paper-a.pdf", "paper-b": "paper-b.pdf"},
    )
    assert len(matrix.cells) == 22
