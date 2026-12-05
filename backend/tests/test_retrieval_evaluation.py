"""Pure historical Phase 5B scoring requires only judged offline observations."""

from types import SimpleNamespace
from pathlib import Path

import pytest

from scholarlens.retrieval_evaluation import Candidate, _calculate_metrics, load_retrieval_fixture


def test_retrieval_fixture_loads_original_judged_questions_and_rejects_schema(tmp_path):
    fixture_path = Path(__file__).resolve().parents[2] / "evaluation/fixtures/phase5b_rag_retrieval_devset.json"
    fixture = load_retrieval_fixture(fixture_path)
    assert fixture["schema_version"] == 1
    assert len(fixture["questions"]) == 6
    wrong = tmp_path / "wrong.json"
    wrong.write_text('{"schema_version":2}', encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported development fixture schema"):
        load_retrieval_fixture(wrong)


def test_historical_retrieval_metrics_preserve_judged_denominators():
    question = {
        "labels": {
            "a": {"a1": {"label": "USEFUL"}, "a2": {"label": "PARTIAL"}, "a3": {"label": "IRRELEVANT"}},
            "b": {"b1": {"label": "USEFUL"}, "b2": {"label": "IRRELEVANT"}, "b3": {"label": "IRRELEVANT"}},
        },
        "judged_runs": [{"by_paper": {"a": ["a1", "a2", "a3"], "b": ["b1", "b2", "b3"]}}],
    }

    def candidate(paper, chunk, rank):
        return Candidate(paper, SimpleNamespace(chunk_id=f"{paper}:{chunk}"), rank,
                         rank / 10, (), None, None, None)

    a = [candidate("a", f"a{i}", i) for i in range(1, 4)]
    b = [candidate("b", f"b{i}", i) for i in range(1, 4)]
    metrics = _calculate_metrics(question, {"a": a, "b": b}, [a[0], b[0]], 120)
    assert metrics["precision_at_3"]["a"] == {
        "useful": 1 / 3, "partial": 1 / 3, "irrelevant": 1 / 3,
    }
    assert metrics["pool_counts"] == {"USEFUL": 2, "PARTIAL": 0, "IRRELEVANT": 0}
    assert metrics["mrr_first_useful"] == 1.0
    assert metrics["all_useful_papers_covered_usefully"] is True
    assert metrics["estimate"] == 120
    assert [item["chunk"] for item in metrics["selected"]] == ["a1", "b1"]
