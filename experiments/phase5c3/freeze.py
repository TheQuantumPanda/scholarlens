"""Freeze and fingerprint the Phase 5C.3 corpus, question set, policies and thresholds."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend/src"))

from scholarlens.ingestion.config import ExtractionConfig  # noqa: E402

DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze_protocol() -> dict:
    corpus_path = DIR / "corpus_manifest.json"
    questions_path = DIR / "questions.json"
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    questions = json.loads(questions_path.read_text(encoding="utf-8"))

    assert len(corpus["documents"]) == 5
    for doc_entry in corpus["documents"]:
        raw_path = Path(doc_entry["source_path"])
        resolved = raw_path if raw_path.is_absolute() else ROOT / raw_path
        assert resolved.is_file(), f"missing PDF: {resolved}"
        actual_sha = sha256_file(resolved)
        assert actual_sha == doc_entry["sha256"], f"SHA mismatch for {doc_entry['paper_id']}"
        pdf = pymupdf.open(resolved)
        try:
            assert pdf.page_count == doc_entry["pages"], f"page count mismatch for {doc_entry['paper_id']}"
            for q in questions["questions"]:
                for group in q["required_groups"]:
                    for anchor in group:
                        if anchor["paper_id"] != doc_entry["paper_id"]:
                            continue
                        page_text = " ".join(pdf[anchor["page"] - 1].get_text("text").split())
                        if "expected_substrings" in anchor:
                            if anchor.get("expected_any_substring"):
                                assert any(s in page_text for s in anchor["expected_substrings"]), (
                                    f"{q['id']} missing any substring {anchor['expected_substrings']} on {anchor['paper_id']} p{anchor['page']}"
                                )
                            else:
                                for sub in anchor["expected_substrings"]:
                                    assert sub in page_text, (
                                        f"{q['id']} missing '{sub}' on {anchor['paper_id']} p{anchor['page']}"
                                    )
                        if "expected_cell_substrings" in anchor:
                            for sub in anchor["expected_cell_substrings"]:
                                assert sub in page_text, (
                                    f"{q['id']} missing table text '{sub}' on {anchor['paper_id']} p{anchor['page']}"
                                )
                        if "figure_label" in anchor:
                            assert anchor["figure_label"] in page_text, (
                                f"{q['id']} missing figure label '{anchor['figure_label']}' on {anchor['paper_id']} p{anchor['page']}"
                            )
        finally:
            pdf.close()

    qlist = questions["questions"]
    assert len(qlist) == 24
    counts = {}
    for q in qlist:
        counts[q["category"]] = counts.get(q["category"], 0) + 1
    assert counts == {"text": 6, "table": 5, "figure": 5, "cross-paper": 5, "unanswerable": 3}

    ext_cfg = ExtractionConfig(model_root=ROOT / "artifacts/phase4b/run-001/models")
    protocol = {
        "protocol_id": "phase5c3-frozen-protocol-v1",
        "corpus_manifest_sha256": sha256_file(corpus_path),
        "questions_sha256": sha256_file(questions_path),
        "metrics_py_sha256": sha256_file(DIR / "metrics.py"),
        "extraction_config": {
            "pipeline_identity": ext_cfg.pipeline_identity,
            "configuration_fingerprint": ext_cfg.fingerprint,
            "runtime_fingerprint": ext_cfg.runtime_fingerprint,
            "ocr_enabled": ext_cfg.ocr_enabled,
            "render_dpi": ext_cfg.render_dpi,
            "threads": ext_cfg.threads,
        },
        "representation_policies": {
            "T": "textual: text passages + serialized table cells/accepted captions + accepted figure captions; exclude unavailable textual representations",
            "V": "visual: text passages + verified table/figure crops; exclude missing crops",
            "C": "combined (production Phase 5C.2): text passages + serialized table cells+crops + figure crops+accepted captions",
        },
        "ranking_policies": {
            "R1": "raw global cosine ranking (exact SQLiteEvidenceRetriever output)",
            "R2": "balanced ranking with up to 2 reserved visual (table/figure) slots at top_k, text slots first, deterministic backfill",
            "R3": "query-aware deterministic modality boost (+0.05) from surface query keywords only",
            "R4": "paper-aware round-robin allocation for surface-comparative queries (2 rounds if >=2 papers mentioned, else 1 round across all papers), backfill by R1",
        },
        "provisional_gates": {
            "known_answer_group_recall_at_5_min": 0.80,
            "table_success_at_5_min": "4/5",
            "figure_success_at_5_min": "4/5",
            "cross_paper_complete_success_at_10_min": "4/5",
            "provenance_integrity": 1.0,
            "cross_workspace_leakage": 0,
        },
        "question_counts": counts,
    }
    out_path = DIR / "protocol_manifest.json"
    out_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    return protocol


if __name__ == "__main__":
    print(json.dumps(freeze_protocol(), indent=2))
