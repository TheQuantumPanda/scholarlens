"""Deterministic unit tests for Phase 5C.3 protocol, ranking policies and metrics."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics import (  # noqa: E402
    RankedCandidate,
    apply_ranking_policy,
    detect_mentioned_papers,
    detect_query_modalities,
    is_comparative_query,
    score_question,
)
from build_mapping import figure_matches_object, table_has_cells  # noqa: E402
from run_integrity import ProtocolMismatchError, sha256_file, validate_declared_parameters, validate_protocol_files  # noqa: E402


def _cand(eid: str, pid: str, mod: str, score: float, rep: str = "rep") -> RankedCandidate:
    return RankedCandidate(evidence_id=eid, paper_id=pid, modality=mod, cosine_similarity=score, representation_id=rep, rank=0)


def test_frozen_protocol_manifest_matches_files():
    base = Path(__file__).resolve().parent
    protocol = json.loads((base / "protocol_manifest.json").read_text(encoding="utf-8"))
    assert protocol["question_counts"] == {"text": 6, "table": 5, "figure": 5, "cross-paper": 5, "unanswerable": 3}
    questions = json.loads((base / "questions.json").read_text(encoding="utf-8"))
    assert len(questions["questions"]) == 24


def test_r1_tie_breaking_is_deterministic():
    cands = [
        _cand("ev_b", "p2", "text", 0.8, "r1"),
        _cand("ev_a", "p1", "text", 0.8, "r1"),
        _cand("ev_c", "p1", "table", 0.9, "r1"),
    ]
    ranked = apply_ranking_policy("R1", cands, question="plain", top_k=3)
    assert [c.evidence_id for c in ranked] == ["ev_c", "ev_a", "ev_b"]
    assert [c.rank for c in ranked] == [1, 2, 3]


def test_r2_balanced_reserves_two_visual_slots_and_backfills():
    cands = [
        _cand("t1", "p1", "text", 0.95),
        _cand("t2", "p1", "text", 0.90),
        _cand("t3", "p1", "text", 0.85),
        _cand("t4", "p1", "text", 0.80),
        _cand("f1", "p1", "figure", 0.50),
        _cand("tb1", "p1", "table", 0.40),
    ]
    ranked = apply_ranking_policy("R2", cands, question="plain", top_k=5)
    assert [c.evidence_id for c in ranked] == ["t1", "t2", "t3", "f1", "tb1"]

    # Backfills from text when fewer than 2 visual candidates exist.
    short_vis = cands[:5]
    ranked_short = apply_ranking_policy("R2", short_vis, question="plain", top_k=5)
    assert [c.evidence_id for c in ranked_short] == ["t1", "t2", "t3", "t4", "f1"]

    # Budget-dependent R2 ordering must be replayed separately at each depth.
    ranked10 = apply_ranking_policy("R2", cands, question="plain", top_k=10)
    assert [c.evidence_id for c in ranked10] == ["t1", "t2", "t3", "t4", "f1", "tb1"]
    assert [c.evidence_id for c in ranked] != [c.evidence_id for c in ranked10[:5]]


def test_r3_surface_modality_cues_without_oracle_labels():
    assert detect_query_modalities("What BLEU score is in the translation table?") == ("table",)
    assert detect_query_modalities("Which diagram illustrates the residual block?") == ("figure",)
    assert detect_query_modalities("How many layers are in the encoder?") == ()

    cands = [
        _cand("t1", "p1", "text", 0.78),
        _cand("f1", "p1", "figure", 0.75),
    ]
    r1 = apply_ranking_policy("R1", cands, question="Which diagram shows residual connections?", top_k=2)
    r3 = apply_ranking_policy("R3", cands, question="Which diagram shows residual connections?", top_k=2)
    assert [c.evidence_id for c in r1] == ["t1", "f1"]
    assert [c.evidence_id for c in r3] == ["f1", "t1"]


def test_r4_comparative_paper_allocation_and_fallback():
    assert not is_comparative_query("What is the Transformer d_model?")
    assert is_comparative_query("Compare Transformer and ResNet residual connections.")
    assert detect_mentioned_papers("Compare Transformer and ResNet") == ("attention-v7", "resnet-cvpr2016")

    cands = [
        _cand("a1", "attention-v7", "text", 0.90),
        _cand("a2", "attention-v7", "text", 0.88),
        _cand("a3", "attention-v7", "text", 0.86),
        _cand("a4", "attention-v7", "text", 0.84),
        _cand("r1", "resnet-cvpr2016", "text", 0.70),
        _cand("r2", "resnet-cvpr2016", "text", 0.65),
    ]
    r4 = apply_ranking_policy("R4", cands, question="Compare Transformer and ResNet residual connections", top_k=5)
    assert [c.evidence_id for c in r4] == ["a1", "r1", "a2", "r2", "a3"]


def test_metrics_separate_any_relevant_from_complete_group_success():
    ranked = [
        _cand("a1", "attention-v7", "text", 0.9, "r"),
        _cand("d1", "docling", "text", 0.8, "r"),
        _cand("d2", "docling", "text", 0.7, "r"),
        _cand("d3", "docling", "text", 0.6, "r"),
        _cand("d4", "docling", "text", 0.5, "r"),
        _cand("r1", "resnet-cvpr2016", "text", 0.4, "r"),
    ]
    ranked = [RankedCandidate(**{**c.__dict__, "rank": i}) for i, c in enumerate(ranked, 1)]
    m = score_question(ranked, [["a1"], ["r1"]], top5=ranked[:5], top10=ranked[:10])
    assert m["hit_at_1"] == 1.0
    assert m["hit_at_5"] == 1.0
    assert m["group_recall_at_5"] == 0.5
    assert m["complete_success_at_5"] == 0.0
    assert m["group_recall_at_10"] == 1.0
    assert m["complete_success_at_10"] == 1.0
    assert m["mrr_full"] == 1.0


def test_required_groups_are_conjunctive_and_ids_inside_a_group_are_alternatives():
    ranked = [
        _cand("encoder", "p", "text", 0.9),
        _cand("decoder", "p", "text", 0.8),
        _cand("optional-figure", "p", "figure", 0.7),
    ]
    ranked = [replace(candidate, rank=rank) for rank, candidate in enumerate(ranked, 1)]
    complete = score_question(
        ranked,
        [["encoder"], ["decoder"], ["optional-figure", "second-valid-figure"]],
        top5=ranked,
        top10=ranked,
    )
    assert complete["total_groups"] == 3
    assert complete["satisfied_groups_5"] == 3
    assert complete["complete_success_at_5"] == 1.0

    missing_decoder = score_question(
        [ranked[0], ranked[2]],
        [["encoder"], ["decoder"], ["optional-figure", "second-valid-figure"]],
    )
    assert missing_decoder["total_groups"] == 3
    assert missing_decoder["satisfied_groups_5"] == 2
    assert missing_decoder["complete_success_at_5"] == 0.0


def test_figure_mapping_rejects_wrong_object_on_correct_page():
    expected = (10.0, 20.0, 30.0, 40.0)
    wrong_object = SimpleNamespace(
        page_number=4,
        crop=object(),
        regions=(SimpleNamespace(
            geometry_state="valid",
            geometry=SimpleNamespace(page_number=4),
            bbox=SimpleNamespace(x0=50.0, y0=20.0, x1=70.0, y1=40.0),
        ),),
    )
    assert not figure_matches_object(wrong_object, page=4, bbox=expected)
    exact_object = SimpleNamespace(
        page_number=4,
        crop=object(),
        regions=(SimpleNamespace(
            geometry_state="valid",
            geometry=SimpleNamespace(page_number=4),
            bbox=SimpleNamespace(x0=10.0, y0=20.0, x1=30.0, y1=40.0),
        ),),
    )
    assert figure_matches_object(exact_object, page=4, bbox=expected)


def test_table_mapping_requires_correct_row_column_associations():
    correct = SimpleNamespace(cells=(
        SimpleNamespace(row=1, column=0, text="Transformer (big)"),
        SimpleNamespace(row=1, column=1, text="28.4"),
        SimpleNamespace(row=1, column=2, text="41.8"),
    ))
    assert table_has_cells(correct, {(1, 0): "Transformer (big)", (1, 1): "28.4", (1, 2): "41.8"})

    wrong_association_same_values = SimpleNamespace(cells=(
        SimpleNamespace(row=1, column=0, text="Transformer (big)"),
        SimpleNamespace(row=1, column=1, text="41.8"),
        SimpleNamespace(row=1, column=2, text="28.4"),
    ))
    assert not table_has_cells(wrong_association_same_values, {(1, 0): "Transformer (big)", (1, 1): "28.4", (1, 2): "41.8"})


def test_missing_required_evidence_stays_in_group_denominator():
    ranked = [replace(_cand("known", "p", "text", 0.9), rank=1)]
    result = score_question(ranked, [["known"], []])
    assert result["total_groups"] == 2
    assert result["satisfied_groups_5"] == 1
    assert result["group_recall_at_5"] == 0.5
    assert result["complete_success_at_5"] == 0.0


def test_protocol_file_hashes_are_checked_before_execution(tmp_path: Path):
    config_path = tmp_path / "run_config.json"
    input_path = tmp_path / "metrics.py"
    config = {"batch_size": 4, "device": "cuda"}
    config_path.write_text(json.dumps(config), encoding="utf-8")
    input_path.write_text("stable implementation\n", encoding="utf-8")
    lock = {
        "input_sha256": {
            "run_config.json": sha256_file(config_path),
            "metrics.py": sha256_file(input_path),
        },
        "configuration_path": "run_config.json",
        "configuration": config,
    }
    validate_protocol_files(tmp_path, lock)

    input_path.write_text("changed implementation\n", encoding="utf-8")
    try:
        validate_protocol_files(tmp_path, lock)
    except ProtocolMismatchError as exc:
        assert "fingerprint mismatch: metrics.py" in str(exc)
    else:
        raise AssertionError("changed ranking implementation hash was accepted")


def test_protocol_rejects_configuration_and_parameter_mismatches(tmp_path: Path):
    config_path = tmp_path / "run_config.json"
    config = {"batch_size": 4, "device": "cuda"}
    config_path.write_text(json.dumps(config), encoding="utf-8")
    lock = {
        "input_sha256": {"run_config.json": sha256_file(config_path)},
        "configuration_path": "run_config.json",
        "configuration": {"batch_size": 8, "device": "cuda"},
    }
    try:
        validate_protocol_files(tmp_path, lock)
    except ProtocolMismatchError as exc:
        assert "configuration differs" in str(exc)
    else:
        raise AssertionError("configuration mismatch was accepted")

    try:
        validate_declared_parameters(config, batch_size=2, device="cuda")
    except ProtocolMismatchError as exc:
        assert "batch-size" in str(exc)
    else:
        raise AssertionError("batch-size mismatch was accepted")
