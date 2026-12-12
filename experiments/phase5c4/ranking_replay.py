"""Scoped ranking replay over saved Phase 5C.3 Policy C rankings."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/phase5c3"))

from experiments.phase5c3.metrics import (  # noqa: E402
    RankedCandidate,
    _with_ranks,
    detect_mentioned_papers,
    detect_query_modalities,
    rank_r1,
    rank_r2,
    rank_r3,
    score_question,
)
from experiments.phase5c4.protocol import (  # noqa: E402
    PROTOCOL_ID,
    R3_MODALITY_BOOST,
    RANKING_REPLAY_POLICIES,
    SCOPED_ROUNDS,
)

DEFAULT_FULL_RANKINGS = ROOT / "artifacts/phase5c3/run-001/full_rankings.json"
DEFAULT_QUESTIONS = ROOT / "experiments/phase5c3/questions.json"
DEFAULT_JUDGMENTS = ROOT / "experiments/phase5c3/retrospective_judgments.json"
DEFAULT_OUT = ROOT / "artifacts/phase5c4/ranking-replay-001/ranking_replay_results.json"


def _effective_score(candidate: RankedCandidate, boosted_modalities: set[str], use_r3_boost: bool) -> float:
    if use_r3_boost and candidate.modality in boosted_modalities:
        return candidate.cosine_similarity + R3_MODALITY_BOOST
    return candidate.cosine_similarity


def _sort_key(candidate: RankedCandidate, boosted_modalities: set[str], use_r3_boost: bool) -> tuple[float, str, str, str]:
    return (
        -_effective_score(candidate, boosted_modalities, use_r3_boost),
        candidate.paper_id,
        candidate.evidence_id,
        candidate.representation_id,
    )


def rank_scoped(
    candidates: Sequence[RankedCandidate],
    *,
    question: str,
    top_k: int,
    selected_papers: Sequence[str],
    filter_to_selected: bool,
    use_r3_boost: bool,
    rounds: int = SCOPED_ROUNDS,
) -> tuple[RankedCandidate, ...]:
    """Deterministic strictly paper-scoped ranking with optional R3 modality boost.

    - Triggers multi-paper round-robin allocation ONLY when len(selected_papers) >= 2.
    - Never triggers diversification merely on 'compare'/'versus' keywords.
    - Uses one global top_k budget with deterministic deduplication and backfill.
    """
    boosted_modalities = set(detect_query_modalities(question)) if use_r3_boost else set()
    selected_set = set(selected_papers)

    if filter_to_selected and selected_set:
        pool = [c for c in candidates if c.paper_id in selected_set]
    else:
        pool = list(candidates)

    ordered_pool = sorted(pool, key=lambda c: _sort_key(c, boosted_modalities, use_r3_boost))

    if len(selected_set) < 2:
        # Deduplicate by evidence_id deterministically
        chosen: list[RankedCandidate] = []
        seen_eids: set[str] = set()
        for item in ordered_pool:
            if item.evidence_id in seen_eids:
                continue
            chosen.append(item)
            seen_eids.add(item.evidence_id)
            if len(chosen) >= top_k:
                break
        return _with_ranks(chosen)

    # Multi-paper scoped allocation
    by_paper: dict[str, list[RankedCandidate]] = defaultdict(list)
    for item in ordered_pool:
        if item.paper_id in selected_set:
            by_paper[item.paper_id].append(item)

    active_papers = sorted(
        (pid for pid in selected_set if by_paper.get(pid)),
        key=lambda pid: _sort_key(by_paper[pid][0], boosted_modalities, use_r3_boost),
    )

    chosen = []
    seen_eids = set()
    for _ in range(rounds):
        for pid in active_papers:
            if len(chosen) >= top_k:
                break
            for item in by_paper[pid]:
                if item.evidence_id not in seen_eids:
                    chosen.append(item)
                    seen_eids.add(item.evidence_id)
                    break

    # Deterministic backfill from scoped pool
    scoped_candidates = [c for c in ordered_pool if c.paper_id in selected_set]
    for item in scoped_candidates:
        if len(chosen) >= top_k:
            break
        if item.evidence_id not in seen_eids:
            chosen.append(item)
            seen_eids.add(item.evidence_id)

    # If not filtering to selected (e.g., surface_explicit) and still under top_k, backfill globally
    if not filter_to_selected and len(chosen) < top_k:
        for item in ordered_pool:
            if len(chosen) >= top_k:
                break
            if item.evidence_id not in seen_eids:
                chosen.append(item)
                seen_eids.add(item.evidence_id)

    return _with_ranks(chosen[:top_k])


def apply_replay_policy(
    policy: str,
    candidates: Sequence[RankedCandidate],
    *,
    question: str,
    scope_papers: Sequence[str],
    top_k: int,
) -> tuple[RankedCandidate, ...]:
    if policy == "A_C_R1":
        return rank_r1(candidates, top_k=top_k)
    if policy == "B_C_R3":
        return rank_r3(candidates, question=question, top_k=top_k)
    if policy == "C_C_R2":
        return rank_r2(candidates, top_k=top_k)
    if policy == "D_SCOPED_SURFACE":
        surface = detect_mentioned_papers(question)
        return rank_scoped(
            candidates,
            question=question,
            top_k=top_k,
            selected_papers=surface,
            filter_to_selected=False,
            use_r3_boost=False,
        )
    if policy == "D_SCOPED_WORKFLOW":
        return rank_scoped(
            candidates,
            question=question,
            top_k=top_k,
            selected_papers=scope_papers,
            filter_to_selected=True,
            use_r3_boost=False,
        )
    if policy == "E_SCOPED_R3_SURFACE":
        surface = detect_mentioned_papers(question)
        return rank_scoped(
            candidates,
            question=question,
            top_k=top_k,
            selected_papers=surface,
            filter_to_selected=False,
            use_r3_boost=True,
        )
    if policy == "E_SCOPED_R3_WORKFLOW":
        return rank_scoped(
            candidates,
            question=question,
            top_k=top_k,
            selected_papers=scope_papers,
            filter_to_selected=True,
            use_r3_boost=True,
        )
    raise ValueError(f"unsupported replay policy: {policy}")


def run_replay(
    *,
    full_rankings_path: Path = DEFAULT_FULL_RANKINGS,
    questions_path: Path = DEFAULT_QUESTIONS,
    judgments_path: Path = DEFAULT_JUDGMENTS,
    out_path: Path = DEFAULT_OUT,
) -> dict[str, Any]:
    raw_rankings = json.loads(full_rankings_path.read_text(encoding="utf-8"))["C"]
    questions = json.loads(questions_path.read_text(encoding="utf-8"))["questions"]
    judgments_by_id = {
        q["id"]: q for q in json.loads(judgments_path.read_text(encoding="utf-8"))["questions"]
    }

    summary: dict[str, Any] = {
        "protocol_id": PROTOCOL_ID,
        "independent_or_held_out": False,
        "source_rankings": str(full_rankings_path.relative_to(ROOT)),
        "source_judgments": str(judgments_path.relative_to(ROOT)),
        "policies": {},
    }

    for policy in RANKING_REPLAY_POLICIES:
        per_question: dict[str, Any] = {}
        answerable_scores: list[dict[str, Any]] = []
        by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for q in questions:
            qid = q["id"]
            if not q.get("answerable", False):
                continue
            candidates = [
                RankedCandidate(
                    evidence_id=row["evidence_id"],
                    paper_id=row["paper_id"],
                    modality=row["modality"],
                    cosine_similarity=float(row["cosine_similarity"]),
                    representation_id=row["representation_id"],
                    rank=int(row["rank"]),
                )
                for row in raw_rankings[qid]
            ]
            required_groups = [g["alternatives"] for g in judgments_by_id[qid]["groups"]]
            scope_papers = q.get("scope_papers", [])
            top5 = apply_replay_policy(
                policy, candidates, question=q["question"], scope_papers=scope_papers, top_k=5
            )
            top10 = apply_replay_policy(
                policy, candidates, question=q["question"], scope_papers=scope_papers, top_k=10
            )
            full_ranked = apply_replay_policy(
                policy, candidates, question=q["question"], scope_papers=scope_papers, top_k=len(candidates)
            )
            scored = score_question(full_ranked, required_groups, top5=top5, top10=top10)
            scored["category"] = q["category"]
            scored["surface_papers"] = list(detect_mentioned_papers(q["question"]))
            scored["scope_papers"] = list(scope_papers)
            per_question[qid] = scored
            answerable_scores.append(scored)
            by_category[q["category"]].append(scored)

        n_q = len(answerable_scores)
        total_groups = sum(s["total_groups"] for s in answerable_scores)
        sat_5 = sum(s["satisfied_groups_5"] for s in answerable_scores)
        sat_10 = sum(s["satisfied_groups_10"] for s in answerable_scores)

        cat_summary = {}
        for cat, items in sorted(by_category.items()):
            cn = len(items)
            c_groups = sum(s["total_groups"] for s in items)
            c_sat5 = sum(s["satisfied_groups_5"] for s in items)
            c_sat10 = sum(s["satisfied_groups_10"] for s in items)
            cat_summary[cat] = {
                "n": cn,
                "complete_at_5": sum(s["complete_success_at_5"] for s in items) / cn,
                "complete_at_10": sum(s["complete_success_at_10"] for s in items) / cn,
                "micro_group_recall_at_5": c_sat5 / c_groups,
                "micro_group_recall_at_10": c_sat10 / c_groups,
                "mrr_at_10": sum(s["mrr_at_10"] for s in items) / cn,
            }

        summary["policies"][policy] = {
            "paper_selection_mode": (
                "workflow_explicit" if "WORKFLOW" in policy else ("surface_explicit" if "SURFACE" in policy else "none")
            ),
            "n_answerable": n_q,
            "total_groups": total_groups,
            "macro_group_recall_at_5": sum(s["group_recall_at_5"] for s in answerable_scores) / n_q,
            "micro_group_recall_at_5": sat_5 / total_groups,
            "micro_group_recall_at_10": sat_10 / total_groups,
            "satisfied_groups_5": sat_5,
            "satisfied_groups_10": sat_10,
            "complete_at_5": sum(s["complete_success_at_5"] for s in answerable_scores) / n_q,
            "complete_at_10": sum(s["complete_success_at_10"] for s in answerable_scores) / n_q,
            "complete_count_5": int(sum(s["complete_success_at_5"] for s in answerable_scores)),
            "complete_count_10": int(sum(s["complete_success_at_10"] for s in answerable_scores)),
            "mrr_at_10": sum(s["mrr_at_10"] for s in answerable_scores) / n_q,
            "by_category": cat_summary,
            "per_question": per_question,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_replay()
    for pol, data in res["policies"].items():
        cp = data["by_category"]["cross-paper"]
        tb = data["by_category"]["table"]
        fg = data["by_category"]["figure"]
        print(
            f"{pol:20s} | MicroR@5={data['satisfied_groups_5']}/{data['total_groups']} ({data['micro_group_recall_at_5']:.4f}) "
            f"| Comp@5={data['complete_count_5']}/21 ({data['complete_at_5']:.4f}) "
            f"| Comp@10={data['complete_count_10']}/21 ({data['complete_at_10']:.4f}) "
            f"| MRR@10={data['mrr_at_10']:.4f} "
            f"| TB@5={tb['complete_at_5']:.2f} FG@5={fg['complete_at_5']:.2f} CP@5={cp['complete_at_5']:.2f} CP@10={cp['complete_at_10']:.2f}"
        )
