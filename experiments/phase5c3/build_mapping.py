"""Deterministically map frozen source anchors to extracted canonical evidence IDs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend/src"))

from scholarlens.storage import AssetStore, LocalRepository, SQLiteDatabase  # noqa: E402


def build_mapping() -> dict:
    ws_dir = ROOT / "artifacts/phase5c3/run-001/workspace"
    repo = LocalRepository(SQLiteDatabase(ws_dir / "state.sqlite3"), AssetStore(ws_dir / "assets"))
    questions = json.loads((Path(__file__).resolve().parent / "questions.json").read_text(encoding="utf-8"))["questions"]
    docs = {d.paper_id: d for d in repo.list_documents("eval-5paper")}
    collections = {pid: repo.latest_completed("eval-5paper", d.document_id).collection for pid, d in docs.items()}

    # Verify ResNet Table 2 / Figure 4 quarantine explicitly.
    resnet_col = collections["resnet-cvpr2016"]
    resnet_rels = [
        {"source_evidence_id": r.source_evidence_id, "target_evidence_id": r.target_evidence_id,
         "validation": r.validation, "application_confirmed": r.application_confirmed, "caption_label": r.caption_label}
        for r in resnet_col.relationships
    ]
    assert all(r["validation"] != "accepted" and not r["application_confirmed"] for r in resnet_rels)

    mapped_questions = []
    for q in questions:
        if not q["answerable"]:
            mapped_questions.append({
                "id": q["id"],
                "category": q["category"],
                "answerable": False,
                "required_groups": [],
                "mapping_status": "unanswerable",
            })
            continue

        mapped_groups = []
        group_statuses = []
        for group in q["required_groups"]:
            group_ids = []
            anchor_records = []
            for anchor in group:
                pid = anchor["paper_id"]
                page = anchor["page"]
                mod = anchor["modality"]
                cands = [e for e in collections[pid].evidence if e.page_number == page and e.modality == mod]
                matched_ids = []
                notes = []
                if mod == "text":
                    subs = anchor["expected_substrings"]
                    any_sub = anchor.get("expected_any_substring", False)
                    for e in cands:
                        norm_txt = " ".join(e.original_text.split())
                        if any_sub:
                            # Require specific core anchor rather than incidental mention.
                            if "F(x)+x" in norm_txt or "F(x) + x" in norm_txt:
                                matched_ids.append(e.evidence_id)
                        elif all(s in norm_txt for s in subs):
                            matched_ids.append(e.evidence_id)
                elif mod == "table":
                    subs = anchor["expected_cell_substrings"]
                    for e in cands:
                        cell_txt = " ".join(c.text for c in e.cells)
                        if all(s in cell_txt for s in subs):
                            matched_ids.append(e.evidence_id)
                elif mod == "figure":
                    # All extracted figures on the verified page with crops; note FG02 split into 2 panels.
                    for e in cands:
                        if e.crop is not None:
                            matched_ids.append(e.evidence_id)
                    if len(matched_ids) > 1 and pid == "attention-v7" and page == 4:
                        notes.append("Figure 2 split by Docling into two panel crops on p4; both represent Figure 2 panels.")
                group_ids.extend(matched_ids)
                anchor_records.append({
                    "source_anchor": anchor["source_anchor"],
                    "paper_id": pid,
                    "page": page,
                    "modality": mod,
                    "matched_evidence_ids": matched_ids,
                    "status": "extracted_correct" if matched_ids else "not_extracted",
                    "notes": notes,
                })
            dedup_ids = list(dict.fromkeys(group_ids))
            mapped_groups.append(dedup_ids)
            group_statuses.append({
                "evidence_ids": dedup_ids,
                "status": "extracted_correct" if dedup_ids else "not_extracted",
                "anchors": anchor_records,
            })

        overall = "extracted_correct" if all(g["status"] == "extracted_correct" for g in group_statuses) else "missing_or_partial"
        mapped_questions.append({
            "id": q["id"],
            "category": q["category"],
            "answerable": True,
            "required_groups": mapped_groups,
            "group_details": group_statuses,
            "mapping_status": overall,
        })

    out = {
        "mapping_version": "phase5c3-mapping-v1",
        "resnet_relationships_verified_unresolved": resnet_rels,
        "questions": mapped_questions,
    }
    out_path = ROOT / "artifacts/phase5c3/run-001/evidence_mapping.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    mapping = build_mapping()
    for q in mapping["questions"]:
        print(q["id"], q["category"], q["mapping_status"], [len(g) for g in q["required_groups"]])
