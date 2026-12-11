"""Predetermined ranking policies (R1-R4) and evaluation metrics for Phase 5C.3."""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

_TABLE_CUE_RE = re.compile(
    r"\b(?:table|tables|row|rows|column|columns|metric|metrics|bleu|iou|throughput|error rates?|comparison table|runtime characteristics)\b",
    re.IGNORECASE,
)
_FIGURE_CUE_RE = re.compile(
    r"\b(?:figure|figures|diagram|diagrams|chart|charts|schematic|flowchart|visual|visuals|illustration|plot|network diagram)\b",
    re.IGNORECASE,
)
_COMPARATIVE_CUE_RE = re.compile(r"\b(?:compare|contrast|versus|vs\.?|across|both)\b", re.IGNORECASE)
_PAPER_MENTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("attention-v7", re.compile(r"\b(?:attention is all you need|transformer|wmt\s*2014)\b", re.IGNORECASE)),
    ("resnet-cvpr2016", re.compile(r"\b(?:resnet|residual network|deep residual learning)\b", re.IGNORECASE)),
    ("unet-v1", re.compile(r"\b(?:u-?net|isbi|biomedical image segmentation|microscopy)\b", re.IGNORECASE)),
    ("control-synthetic", re.compile(r"\b(?:synthetic control|control chart|control passage)\b", re.IGNORECASE)),
    ("docling-techreport-v5", re.compile(r"\b(?:docling|doclaynet|tableformer|pypdfium)\b", re.IGNORECASE)),
)

RANKING_POLICIES = ("R1", "R2", "R3", "R4")
R3_MODALITY_BOOST = 0.05


@dataclass(frozen=True)
class RankedCandidate:
    evidence_id: str
    paper_id: str
    modality: str
    cosine_similarity: float
    representation_id: str
    rank: int


def _r1_key(c: RankedCandidate) -> tuple[float, str, str, str]:
    return (-c.cosine_similarity, c.paper_id, c.evidence_id, c.representation_id)


def _with_ranks(items: Sequence[RankedCandidate]) -> tuple[RankedCandidate, ...]:
    return tuple(
        RankedCandidate(
            evidence_id=c.evidence_id,
            paper_id=c.paper_id,
            modality=c.modality,
            cosine_similarity=c.cosine_similarity,
            representation_id=c.representation_id,
            rank=idx,
        )
        for idx, c in enumerate(items, 1)
    )


def detect_query_modalities(question: str) -> tuple[str, ...]:
    """Infer target modalities strictly from surface query text (no oracle labels)."""
    boosted: list[str] = []
    if _TABLE_CUE_RE.search(question):
        boosted.append("table")
    if _FIGURE_CUE_RE.search(question):
        boosted.append("figure")
    return tuple(boosted)


def detect_mentioned_papers(question: str) -> tuple[str, ...]:
    """Detect explicit paper mentions strictly from surface query text."""
    return tuple(pid for pid, pat in _PAPER_MENTION_PATTERNS if pat.search(question))


def is_comparative_query(question: str) -> bool:
    return bool(_COMPARATIVE_CUE_RE.search(question)) or len(detect_mentioned_papers(question)) >= 2


def rank_r1(candidates: Sequence[RankedCandidate], *, top_k: int) -> tuple[RankedCandidate, ...]:
    """R1: Raw global cosine similarity ranking."""
    ordered = sorted(candidates, key=_r1_key)[:top_k]
    return _with_ranks(ordered)


def rank_r2(candidates: Sequence[RankedCandidate], *, top_k: int) -> tuple[RankedCandidate, ...]:
    """R2: Balanced ranking reserving up to 2 visual slots (table/figure) at top_k."""
    ordered = sorted(candidates, key=_r1_key)
    visual_cap = min(2, top_k)
    text_cap = max(0, top_k - visual_cap)
    texts = [c for c in ordered if c.modality == "text"]
    visuals = [c for c in ordered if c.modality in ("table", "figure")]

    selected_text = texts[:text_cap]
    selected_visual = visuals[:visual_cap]

    # Deterministic backfill if one pool is short.
    remaining_text = texts[text_cap:]
    remaining_visual = visuals[visual_cap:]
    while len(selected_text) + len(selected_visual) < top_k:
        if remaining_visual and len(selected_text) < text_cap:
            selected_visual.append(remaining_visual.pop(0))
        elif remaining_text and len(selected_visual) < visual_cap:
            selected_text.append(remaining_text.pop(0))
        else:
            break

    return _with_ranks(selected_text + selected_visual)


def rank_r3(candidates: Sequence[RankedCandidate], *, question: str, top_k: int) -> tuple[RankedCandidate, ...]:
    """R3: Query-aware deterministic modality boost (+0.05) from surface query cues."""
    boosted_modalities = set(detect_query_modalities(question))
    if not boosted_modalities:
        return rank_r1(candidates, top_k=top_k)

    def _r3_key(c: RankedCandidate) -> tuple[float, str, str, str]:
        bonus = R3_MODALITY_BOOST if c.modality in boosted_modalities else 0.0
        return (-(c.cosine_similarity + bonus), c.paper_id, c.evidence_id, c.representation_id)

    ordered = sorted(candidates, key=_r3_key)[:top_k]
    return _with_ranks(ordered)


def rank_r4(candidates: Sequence[RankedCandidate], *, question: str, top_k: int) -> tuple[RankedCandidate, ...]:
    """R4: Paper-aware candidate allocation for surface-comparative queries."""
    if not is_comparative_query(question):
        return rank_r1(candidates, top_k=top_k)

    ordered = sorted(candidates, key=_r1_key)
    by_paper: dict[str, list[RankedCandidate]] = {}
    for item in ordered:
        by_paper.setdefault(item.paper_id, []).append(item)

    mentioned = [pid for pid in detect_mentioned_papers(question) if pid in by_paper]
    if len(mentioned) >= 2:
        paper_order = sorted(mentioned, key=lambda pid: _r1_key(by_paper[pid][0]))
        rounds = 2
    else:
        paper_order = sorted(by_paper.keys(), key=lambda pid: _r1_key(by_paper[pid][0]))
        rounds = 1

    chosen: list[RankedCandidate] = []
    chosen_ids: set[tuple[str, str]] = set()
    for _ in range(rounds):
        for pid in paper_order:
            if len(chosen) >= top_k:
                break
            for item in by_paper[pid]:
                key = (item.evidence_id, item.representation_id)
                if key not in chosen_ids:
                    chosen.append(item)
                    chosen_ids.add(key)
                    break

    for item in ordered:
        if len(chosen) >= top_k:
            break
        key = (item.evidence_id, item.representation_id)
        if key not in chosen_ids:
            chosen.append(item)
            chosen_ids.add(key)

    return _with_ranks(chosen[:top_k])


def apply_ranking_policy(
    policy: str,
    candidates: Sequence[RankedCandidate],
    *,
    question: str,
    top_k: int,
) -> tuple[RankedCandidate, ...]:
    if policy == "R1":
        return rank_r1(candidates, top_k=top_k)
    if policy == "R2":
        return rank_r2(candidates, top_k=top_k)
    if policy == "R3":
        return rank_r3(candidates, question=question, top_k=top_k)
    if policy == "R4":
        return rank_r4(candidates, question=question, top_k=top_k)
    raise ValueError(f"unsupported ranking policy: {policy}")


def score_question(
    ranked_full: Sequence[RankedCandidate],
    required_groups: Sequence[Sequence[str]],
    *,
    top5: Sequence[RankedCandidate] | None = None,
    top10: Sequence[RankedCandidate] | None = None,
) -> dict:
    """Compute Hit@1/5/10, MRR, group Recall@5/10 and complete-group success@5/10."""
    all_relevant = {eid for group in required_groups for eid in group}
    r5 = list(top5 if top5 is not None else ranked_full[:5])
    r10 = list(top10 if top10 is not None else ranked_full[:10])
    r1 = r5[:1]

    ids_1 = {c.evidence_id for c in r1}
    ids_5 = {c.evidence_id for c in r5}
    ids_10 = {c.evidence_id for c in r10}

    first_rank_full = next((c.rank for c in ranked_full if c.evidence_id in all_relevant), None)
    first_rank_10 = next((c.rank for c in r10 if c.evidence_id in all_relevant), None)

    num_groups = len(required_groups)
    sat_5 = sum(1 for g in required_groups if any(eid in ids_5 for eid in g))
    sat_10 = sum(1 for g in required_groups if any(eid in ids_10 for eid in g))

    return {
        "hit_at_1": 1.0 if (all_relevant & ids_1) else 0.0,
        "hit_at_5": 1.0 if (all_relevant & ids_5) else 0.0,
        "hit_at_10": 1.0 if (all_relevant & ids_10) else 0.0,
        "mrr_full": (1.0 / first_rank_full) if first_rank_full is not None else 0.0,
        "mrr_at_10": (1.0 / first_rank_10) if first_rank_10 is not None else 0.0,
        "first_relevant_rank": first_rank_full,
        "group_recall_at_5": (sat_5 / num_groups) if num_groups else 0.0,
        "group_recall_at_10": (sat_10 / num_groups) if num_groups else 0.0,
        "complete_success_at_5": 1.0 if (num_groups and sat_5 == num_groups) else 0.0,
        "complete_success_at_10": 1.0 if (num_groups and sat_10 == num_groups) else 0.0,
        "satisfied_groups_5": sat_5,
        "satisfied_groups_10": sat_10,
        "total_groups": num_groups,
    }
