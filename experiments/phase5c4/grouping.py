"""Source-preserving contextual passage grouping prototype for Phase 5C.4A."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend/src"))

from experiments.phase5c4.protocol import GroupingPolicyConfig  # noqa: E402
from scholarlens.core.evidence import CanonicalEvidence, TextEvidence  # noqa: E402
from scholarlens.storage.repository import CompletedExtraction  # noqa: E402

_CAPTION_PREFIX_RE = re.compile(r"^\s*(?:Figure|Fig\.|Table|Algorithm)\s+\d+(?:\.\d+)?[:.\s]", re.IGNORECASE)
_HEADING_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{1,80}|(?:Abstract|Introduction|Related Work|Background|Conclusion|Conclusions|References|Acknowledgements?|Appendix)\s*)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GroupedPassage:
    """Isolated experimental derived passage retaining full source provenance."""

    group_id: str
    input_sha256: str
    policy_id: str
    policy_version: str
    paper_id: str
    document_id: str
    workspace_id: str
    snapshot_id: str
    page_number: int
    child_evidence_ids: tuple[str, ...]
    child_texts: tuple[str, ...]
    combined_text: str
    word_count: int
    char_count: int
    pages: tuple[int, ...]
    regions: tuple[dict[str, Any], ...]
    sections: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _word_count(text: str) -> int:
    return len(text.split())


def _is_heading(item: TextEvidence) -> bool:
    if item.section is not None and item.section.strip():
        return True
    stripped = item.original_text.strip()
    if len(stripped.split()) <= 12 and _HEADING_RE.match(stripped):
        return True
    return False


def _is_caption(item: TextEvidence, relationship_sources: set[str]) -> bool:
    if item.evidence_id in relationship_sources:
        return True
    return bool(_CAPTION_PREFIX_RE.match(item.original_text))


def _is_page_number_footer(item: TextEvidence) -> bool:
    stripped = item.original_text.strip()
    if stripped.isdigit() and len(stripped) <= 4 and item.regions:
        bbox = item.regions[0].bbox
        geom = item.regions[0].geometry
        if bbox.y0 > 0.88 * geom.height_points:
            return True
    return False


def _spatial_break(prev: TextEvidence, curr: TextEvidence) -> bool:
    """Detect column jumps, upward y-jumps, or large vertical gaps between consecutive items."""
    if not prev.regions or not curr.regions:
        return False
    pb = prev.regions[0].bbox
    cb = curr.regions[0].bbox
    # Upward jump -> new column or layout jump
    if cb.y0 < pb.y0 - 20.0:
        return True
    # Large horizontal shift -> different column or scattered diagram/table fragment
    if abs(cb.x0 - pb.x0) > 100.0:
        return True
    # Large vertical gap (> 45 pt) -> likely separated by figure/table/whitespace
    if cb.y0 - pb.y1 > 45.0:
        return True
    return False


def _make_group(
    children: list[TextEvidence],
    *,
    paper_id: str,
    snapshot_id: str,
    policy: GroupingPolicyConfig,
) -> GroupedPassage:
    first = children[0]
    child_ids = tuple(c.evidence_id for c in children)
    child_texts = tuple(c.original_text for c in children)
    combined_text = "\n".join(t.strip() for t in child_texts if t.strip())
    pages = tuple(sorted({c.page_number for c in children if c.page_number is not None}))
    sections = tuple(dict.fromkeys(c.section for c in children if c.section))
    regions = tuple(
        r.model_dump(mode="json")
        for c in children
        for r in c.regions
    )
    payload = {
        "policy_id": policy.policy_id,
        "policy_version": policy.policy_version,
        "workspace_id": first.ownership.workspace_id,
        "document_id": first.ownership.document_id,
        "paper_id": paper_id,
        "snapshot_id": snapshot_id,
        "child_evidence_ids": list(child_ids),
        "child_texts": list(child_texts),
    }
    input_sha256 = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    group_id = f"grp_{policy.policy_id}_{input_sha256[:24]}"
    return GroupedPassage(
        group_id=group_id,
        input_sha256=input_sha256,
        policy_id=policy.policy_id,
        policy_version=policy.policy_version,
        paper_id=paper_id,
        document_id=first.ownership.document_id,
        workspace_id=first.ownership.workspace_id,
        snapshot_id=snapshot_id,
        page_number=first.page_number or 0,
        child_evidence_ids=child_ids,
        child_texts=child_texts,
        combined_text=combined_text,
        word_count=_word_count(combined_text),
        char_count=len(combined_text),
        pages=pages,
        regions=regions,
        sections=sections,
    )


def group_completed_extraction(
    completed: CompletedExtraction,
    *,
    paper_id: str,
    policy: GroupingPolicyConfig,
) -> tuple[GroupedPassage, ...]:
    """Deterministically group TextEvidence within a single completed snapshot.

    Preserves all canonical evidence records unchanged and never drops short items.
    """
    snapshot = completed.snapshot
    rel_sources = {
        r.source_evidence_id
        for r in completed.collection.relationships
        if policy.exclude_relationship_sources
    }

    groups: list[GroupedPassage] = []
    buffer: list[TextEvidence] = []
    buffer_words = 0
    buffer_chars = 0

    def flush() -> None:
        nonlocal buffer, buffer_words, buffer_chars
        if not buffer:
            return
        gp = _make_group(buffer, paper_id=paper_id, snapshot_id=snapshot.snapshot_id, policy=policy)
        groups.append(gp)
        buffer = []
        buffer_words = 0
        buffer_chars = 0

    for item in completed.collection.evidence:
        if not isinstance(item, TextEvidence):
            # Non-text evidence (table/figure) breaks any open text group
            flush()
            continue
        if item.extraction.status == "failed" or not item.original_text.strip():
            flush()
            continue

        words = _word_count(item.original_text)
        chars = len(item.original_text.strip())

        # Standalone items: captions and page-number footers
        if _is_caption(item, rel_sources) or _is_page_number_footer(item):
            flush()
            buffer = [item]
            flush()
            continue

        # Oversized single item (> max_target_words or > max_chars): keep as 1-child group
        if words > policy.max_target_words or chars > policy.max_chars:
            flush()
            buffer = [item]
            flush()
            continue

        # Check boundaries against current buffer
        if buffer:
            prev = buffer[-1]
            page_changed = policy.page_local and (item.page_number != prev.page_number)
            heading_starts_new = policy.respect_section_boundaries and _is_heading(item)
            spatial_jump = _spatial_break(prev, item)
            would_exceed_words = (buffer_words + words) > policy.max_target_words
            would_exceed_chars = (buffer_chars + chars + 1) > policy.max_chars

            if page_changed or heading_starts_new or spatial_jump or would_exceed_words or would_exceed_chars:
                flush()

        buffer.append(item)
        buffer_words += words
        buffer_chars += chars + (1 if buffer_chars else 0)

        # If buffer reached target range, flush cleanly at paragraph boundary
        if buffer_words >= policy.min_target_words and not _is_heading(item):
            flush()

    flush()
    return tuple(groups)
