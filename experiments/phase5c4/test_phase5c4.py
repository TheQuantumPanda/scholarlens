"""Deterministic offline tests for Phase 5C.4A experimental modules."""
from __future__ import annotations

import array
import json
import math
import operator
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend/src"))
sys.path.insert(0, str(ROOT / "experiments/phase5c3"))

from experiments.phase5c3.metrics import RankedCandidate  # noqa: E402
from experiments.phase5c4.grouping import group_completed_extraction  # noqa: E402
from experiments.phase5c4.protocol import (  # noqa: E402
    GROUPING_POLICY_PRIMARY,
    GROUPING_POLICY_VARIANT,
    PROTOCOL_ID,
    freeze_protocol,
)
from experiments.phase5c4.ranking_replay import apply_replay_policy, rank_scoped  # noqa: E402
from scholarlens.core.evidence import (  # noqa: E402
    BoundingBox,
    EvidenceCollection,
    ExtractionState,
    Ownership,
    PageGeometry,
    SourceRegion,
    TableCell,
    TableEvidence,
    TextEvidence,
    canonical_evidence_id,
)
from scholarlens.storage.repository import CompletedExtraction, ExtractionSnapshot  # noqa: E402


def _make_text(
    eid: str,
    text: str,
    *,
    page: int = 1,
    ro: int = 0,
    x0: float = 50.0,
    y0: float = 100.0,
    y1: float = 120.0,
    section: str | None = None,
) -> TextEvidence:
    geom = PageGeometry(
        page_number=page,
        width_points=612.0,
        height_points=792.0,
        rotation_degrees=0,
        coordinate_convention="pdf_points_top_left_unrotated_crop_local",
    )
    payload = {
        "ownership": Ownership(workspace_id="ws1", document_id="doc1", paper_id="p1"),
        "pdf_sha256": "a" * 64,
        "extraction_revision": "rev1",
        "schema_version": "1.0.0",
        "pipeline_version": "p1",
        "page_number": page,
        "modality": "text",
        "regions": (
            SourceRegion(
                geometry=geom,
                bbox=BoundingBox(x0=x0, y0=y0, x1=x0 + 200.0, y1=y1),
                geometry_state="valid",
                boundary_accuracy="validated",
            ),
        ),
        "extraction": ExtractionState(status="complete"),
        "original_text": text,
        "normalized_text": text,
        "section": section,
        "reading_order": ro,
        "extraction_origin": "pymupdf_native",
    }
    return TextEvidence(
        evidence_id=canonical_evidence_id("doc1", "a" * 64, "rev1", payload),
        **payload,
    )


def _make_completed(evidence: list) -> CompletedExtraction:
    snap = ExtractionSnapshot(
        snapshot_id="snap1",
        workspace_id="ws1",
        document_id="doc1",
        pdf_sha256="a" * 64,
        extraction_revision="rev1",
        pipeline_version="p1",
        schema_version="1.0.0",
        status="completed",
        created_at="2026-01-01T00:00:00Z",
        completed_at="2026-01-01T00:00:01Z",
    )
    col = EvidenceCollection(
        evidence=tuple(evidence),
        relationships=(),
    )
    return CompletedExtraction(snapshot=snap, collection=col)


def test_protocol_lock_is_deterministic_and_discloses_dev_set(tmp_path: Path) -> None:
    p1 = freeze_protocol(tmp_path / "a")
    p2 = freeze_protocol(tmp_path / "b")
    assert p1["protocol_id"] == PROTOCOL_ID
    assert p1["protocol_sha256"] == p2["protocol_sha256"]
    assert p1["independent_or_held_out"] is False
    assert p1["development_set_optimization"] is True


def test_scoped_ranking_does_not_diversify_single_paper_versus_query() -> None:
    cands = [
        RankedCandidate("e1", "resnet-cvpr2016", "text", 0.80, "r1", 1),
        RankedCandidate("e2", "resnet-cvpr2016", "table", 0.78, "r2", 2),
        RankedCandidate("e3", "attention-v7", "text", 0.77, "r3", 3),
        RankedCandidate("e4", "unet-v1", "text", 0.76, "r4", 4),
    ]
    q = "In the 18-layer versus 34-layer ImageNet table, what top-1 error rates are reported for ResNet?"
    ranked = apply_replay_policy("E_SCOPED_R3_SURFACE", cands, question=q, scope_papers=["resnet-cvpr2016"], top_k=3)
    # Table e2 gets +0.05 -> 0.83 > 0.80, and attention-v7/unet-v1 are NOT forced into top-3 ahead of resnet
    assert [c.evidence_id for c in ranked] == ["e2", "e1", "e3"]


def test_scoped_ranking_allocates_across_multiple_selected_papers() -> None:
    cands = [
        RankedCandidate("a1", "attention-v7", "text", 0.90, "r1", 1),
        RankedCandidate("a2", "attention-v7", "text", 0.89, "r2", 2),
        RankedCandidate("a3", "attention-v7", "text", 0.88, "r3", 3),
        RankedCandidate("b1", "resnet-cvpr2016", "text", 0.70, "r4", 4),
        RankedCandidate("b2", "resnet-cvpr2016", "table", 0.69, "r5", 5),
    ]
    q = "Compare Transformer and ResNet residual connections."
    ranked = rank_scoped(
        cands,
        question=q,
        top_k=4,
        selected_papers=["attention-v7", "resnet-cvpr2016"],
        filter_to_selected=True,
        use_r3_boost=False,
        rounds=2,
    )
    assert [c.evidence_id for c in ranked] == ["a1", "b1", "a2", "b2"]


def test_grouping_preserves_provenance_and_all_short_children() -> None:
    items = [
        _make_text("ev_short_1", "Short fragment.", page=1, ro=0, x0=50, y0=100, y1=115),
        _make_text("ev_short_2", "Another short fragment.", page=1, ro=1, x0=50, y0=120, y1=135),
        # Column jump to x0=310, y0=70
        _make_text("ev_col2", "Right column text.", page=1, ro=2, x0=310, y0=70, y1=90),
        # Page 2 oversized (>250 words)
        _make_text("ev_big", " ".join(["word"] * 260), page=2, ro=0, x0=50, y0=100, y1=300),
    ]
    comp = _make_completed(items)
    groups = group_completed_extraction(comp, paper_id="p1", policy=GROUPING_POLICY_PRIMARY)
    assert len(groups) == 3
    assert groups[0].child_evidence_ids == (items[0].evidence_id, items[1].evidence_id)
    assert groups[0].group_id != items[0].evidence_id
    assert groups[0].snapshot_id == "snap1"
    assert groups[1].child_evidence_ids == (items[2].evidence_id,)
    assert groups[2].child_evidence_ids == (items[3].evidence_id,)
    assert groups[2].word_count == 260
    # 100% child coverage
    all_children = [cid for g in groups for cid in g.child_evidence_ids]
    assert all_children == [i.evidence_id for i in items]


def test_grouping_breaks_on_non_text_and_captions() -> None:
    geom = PageGeometry(
        page_number=1,
        width_points=612.0,
        height_points=792.0,
        rotation_degrees=0,
        coordinate_convention="pdf_points_top_left_unrotated_crop_local",
    )
    tbl_payload = {
        "ownership": Ownership(workspace_id="ws1", document_id="doc1", paper_id="p1"),
        "pdf_sha256": "a" * 64,
        "extraction_revision": "rev1",
        "schema_version": "1.0.0",
        "pipeline_version": "p1",
        "page_number": 1,
        "modality": "table",
        "regions": (SourceRegion(geometry=geom, bbox=BoundingBox(x0=50, y0=130, x1=250, y1=200), geometry_state="valid", boundary_accuracy="validated"),),
        "extraction": ExtractionState(status="complete"),
        "cells": (TableCell(row=0, column=0, text="A"),),
        "structure_state": "complete",
    }
    tbl = TableEvidence(
        evidence_id=canonical_evidence_id("doc1", "a" * 64, "rev1", tbl_payload),
        **tbl_payload,
    )
    t1 = _make_text("ev_t1", "Before table.", page=1, ro=0, x0=50, y0=100, y1=115)
    cap = _make_text("ev_cap", "Table 1: Results.", page=1, ro=1, x0=50, y0=205, y1=220)
    t2 = _make_text("ev_t2", "After caption.", page=1, ro=2, x0=50, y0=225, y1=240)
    items = [t1, tbl, cap, t2]
    groups = group_completed_extraction(_make_completed(items), paper_id="p1", policy=GROUPING_POLICY_VARIANT)
    assert [g.child_evidence_ids for g in groups] == [(t1.evidence_id,), (cap.evidence_id,), (t2.evidence_id,)]


def test_packed_f32_cosine_parity() -> None:
    q = [1.0 / math.sqrt(4.0)] * 4
    v = [0.5, 0.5, -0.5, 0.5]
    blob = struct.pack("<4f", *v)
    arr = array.array("f")
    arr.frombytes(blob)
    q_arr = array.array("f", q)
    cos_packed = sum(map(operator.mul, q_arr, arr)) / (
        math.sqrt(sum(map(operator.mul, q_arr, q_arr))) * math.sqrt(sum(map(operator.mul, arr, arr)))
    )
    cos_py = sum(a * b for a, b in zip(q, v)) / (
        math.sqrt(sum(a * a for a in q)) * math.sqrt(sum(b * b for b in v))
    )
    assert abs(cos_packed - cos_py) < 1e-6
