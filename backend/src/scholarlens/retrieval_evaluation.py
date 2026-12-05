"""Pure Phase 5B retrieval metrics from V1 commit a93efa2.

Historical candidate scoring only; no PDF loading, local models, or search backend.
The caller supplies ranked/selected observations from an independently tested adapter.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def load_retrieval_fixture(path: Path) -> dict[str, Any]:
    """Load V1's judged-window fixture with its original schema gate."""
    fixture = json.loads(path.read_text(encoding="utf-8"))
    if fixture.get("schema_version") != 1:
        raise ValueError("Unsupported development fixture schema")
    return fixture

@dataclass(frozen=True)
class Candidate:
    paper_key: str
    result: Any
    rank: int
    distance: float
    sources: tuple[tuple[str, int, float], ...]
    cross_score: float | None = None
    cross_rank: int | None = None
    fusion_score: float | None = None

    @property
    def chunk_key(self) -> tuple[str, str]:
        return self.paper_key, self.result.chunk_id.split(":", 1)[1]


def _calculate_metrics(
    fixture_question: dict[str, Any],
    ranked: dict[str, list[Candidate]],
    selected: list[Candidate],
    estimate: int,
) -> dict[str, Any]:
    paper_keys = list(fixture_question["labels"])
    labels = fixture_question["labels"]
    judged: dict[str, set[str]] = {key: set() for key in paper_keys}
    for key in paper_keys:
        for run in fixture_question["judged_runs"]:
            judged[key].update(run["by_paper"].get(key, []))

    precision: dict[str, dict[str, float]] = {}
    useful_recall, partial_recall, any_recall, mrr = [], [], [], []
    for key in paper_keys:
        top = ranked[key][:3]
        judgments = [labels[key][c.chunk_key[1]]["label"] for c in top]
        precision[key] = {
            "useful": sum(j == "USEFUL" for j in judgments) / 3,
            "partial": sum(j == "PARTIAL" for j in judgments) / 3,
            "irrelevant": sum(j == "IRRELEVANT" for j in judgments) / 3,
        }
        all_judgments = [labels[key][chunk]["label"] for chunk in judged[key]]
        useful_total = sum(j == "USEFUL" for j in all_judgments)
        partial_total = sum(j == "PARTIAL" for j in all_judgments)
        up_total = useful_total + partial_total
        useful_n = sum(j == "USEFUL" for j in judgments)
        partial_n = sum(j == "PARTIAL" for j in judgments)
        if useful_total:
            useful_recall.append(useful_n / useful_total)
        if partial_total:
            partial_recall.append(partial_n / partial_total)
        if up_total:
            any_recall.append((useful_n + partial_n) / up_total)
        first_useful = next((i for i, value in enumerate(judgments, 1) if value == "USEFUL"), None)
        mrr.append(1 / first_useful if first_useful else 0.0)

    pool_labels = [labels[c.paper_key][c.chunk_key[1]]["label"] for c in selected]
    useful_papers = {
        c.paper_key
        for c in selected
        if labels[c.paper_key][c.chunk_key[1]]["label"] == "USEFUL"
    }
    represented_relevant = {
        key for key in paper_keys
        if any(labels[key][chunk]["label"] in {"USEFUL", "PARTIAL"} for chunk in judged[key])
    }
    represented_up = {
        c.paper_key for c in selected
        if labels[c.paper_key][c.chunk_key[1]]["label"] in {"USEFUL", "PARTIAL"}
    }
    all_useful_papers = {
        key for key in paper_keys
        if any(labels[key][chunk]["label"] == "USEFUL" for chunk in judged[key])
    }
    pool_precision = sum(value == "USEFUL" for value in pool_labels) / len(pool_labels) if pool_labels else 0.0
    pool_partial = sum(value == "PARTIAL" for value in pool_labels) / len(pool_labels) if pool_labels else 0.0
    return {
        "precision_at_3": precision,
        "recall_useful_at_3": statistics.mean(useful_recall) if useful_recall else None,
        "recall_partial_at_3": statistics.mean(partial_recall) if partial_recall else None,
        "recall_useful_partial_at_3": statistics.mean(any_recall) if any_recall else None,
        "mrr_first_useful": statistics.mean(mrr),
        "pool_useful_precision": pool_precision,
        "pool_partial_share": pool_partial,
        "pool_counts": {name: pool_labels.count(name) for name in ("USEFUL", "PARTIAL", "IRRELEVANT")},
        "useful_papers": len(useful_papers),
        "useful_paper_ids": sorted(useful_papers),
        "at_least_two_useful_papers": len(useful_papers) >= 2,
        "all_relevant_papers_up_covered": represented_relevant <= represented_up,
        "all_useful_papers_covered_usefully": all_useful_papers <= useful_papers,
        "estimate": estimate,
        "selected": [
            {
                "paper": c.paper_key,
                "chunk": c.chunk_key[1],
                "label": labels[c.paper_key][c.chunk_key[1]]["label"],
                "rank": c.rank,
            }
            for c in selected
        ],
    }