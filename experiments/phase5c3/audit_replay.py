"""Replay Phase 5C.3 judgments from saved rankings without embeddings or parsing."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_mapping import DEFAULT_JUDGMENTS, DEFAULT_WORKSPACE, _selectors, build_mapping  # noqa: E402
from metrics import RankedCandidate, RANKING_POLICIES, apply_ranking_policy  # noqa: E402

RUN001 = ROOT / "artifacts/phase5c3/run-001"
DEFAULT_AUDIT = ROOT / "artifacts/phase5c3/retrospective-audit-001"


class AuditIntegrityError(RuntimeError):
    """Saved run or source evidence does not match its declared identity."""


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def historical_hashes(run_dir: Path) -> dict[str, str]:
    return {
        path.relative_to(run_dir).as_posix(): sha256_file(path)
        for path in sorted(run_dir.rglob("*"))
        if path.is_file()
    }


def verify_source_identity() -> dict[str, Any]:
    corpus = json.loads((ROOT / "experiments/phase5c3/corpus_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((RUN001 / "extraction_summary.json").read_text(encoding="utf-8"))
    summary_docs = {item["paper_id"]: item for item in summary["documents"]}
    verified = []
    source_paths: dict[str, Path] = {}
    for entry in corpus["documents"]:
        source = Path(entry["source_path"])
        source = source if source.is_absolute() else ROOT / source
        if not source.is_file():
            raise AuditIntegrityError(f"missing source PDF for {entry['paper_id']}: {entry['source_path']}")
        digest = sha256_file(source)
        if digest != entry["sha256"]:
            raise AuditIntegrityError(f"source PDF fingerprint mismatch for {entry['paper_id']}")
        with pymupdf.open(source) as pdf:
            if pdf.page_count != entry["pages"]:
                raise AuditIntegrityError(f"source PDF page-count mismatch for {entry['paper_id']}")
        source_paths[entry["paper_id"]] = source
        recorded = summary_docs.get(entry["paper_id"])
        if recorded is None or recorded["pdf_sha256"] != digest:
            raise AuditIntegrityError(f"snapshot source fingerprint mismatch for {entry['paper_id']}")
        verified.append({
            "paper_id": entry["paper_id"],
            "pdf_sha256": digest,
            "pages": entry["pages"],
            "document_id": recorded["document_id"],
            "snapshot_id": recorded["snapshot_id"],
        })

    db_path = RUN001 / "workspace/state.sqlite3"
    connection = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        actual_docs = {
            row["paper_id"]: row
            for row in connection.execute(
                "SELECT document_id,paper_id,pdf_sha256 FROM documents WHERE workspace_id=?",
                (summary["workspace_id"],),
            )
        }
        for item in verified:
            doc = actual_docs.get(item["paper_id"])
            if doc is None or doc["document_id"] != item["document_id"] or doc["pdf_sha256"] != item["pdf_sha256"]:
                raise AuditIntegrityError(f"database document identity mismatch for {item['paper_id']}")
            snap = connection.execute(
                "SELECT snapshot_id,pdf_sha256,status FROM snapshots WHERE workspace_id=? AND document_id=? AND snapshot_id=?",
                (summary["workspace_id"], item["document_id"], item["snapshot_id"]),
            ).fetchone()
            if snap is None or snap["pdf_sha256"] != item["pdf_sha256"] or snap["status"] != "completed":
                raise AuditIntegrityError(f"canonical snapshot identity mismatch for {item['paper_id']}")
    finally:
        connection.close()
    question_data = json.loads((ROOT / "experiments/phase5c3/questions.json").read_text(encoding="utf-8"))
    pdf_anchor_checks = []
    for question in question_data["questions"]:
        for group in question["required_groups"]:
            for anchor in group:
                source = source_paths[anchor["paper_id"]]
                with pymupdf.open(source) as pdf:
                    if anchor["page"] < 1 or anchor["page"] > pdf.page_count:
                        raise AuditIntegrityError(f"source page out of range for {question['id']}:{anchor['source_anchor']}")
                    page_text = " ".join(pdf[anchor["page"] - 1].get_text("text").split())
                if "expected_substrings" in anchor:
                    terms = anchor["expected_substrings"]
                    passed = any(term in page_text for term in terms) if anchor.get("expected_any_substring") else all(term in page_text for term in terms)
                elif "expected_cell_substrings" in anchor:
                    passed = all(term in page_text for term in anchor["expected_cell_substrings"])
                elif "figure_label" in anchor:
                    passed = anchor["figure_label"] in page_text
                else:
                    passed = False
                pdf_anchor_checks.append({
                    "question_id": question["id"],
                    "source_anchor": anchor["source_anchor"],
                    "paper_id": anchor["paper_id"],
                    "page": anchor["page"],
                    "native_pdf_text_check": "passed" if passed else "unverified_mapping",
                })
    failures = [item for item in pdf_anchor_checks if item["native_pdf_text_check"] != "passed"]
    if failures:
        raise AuditIntegrityError(f"source PDF text anchor check failed: {failures}")
    return {
        "workspace_id": summary["workspace_id"],
        "documents": verified,
        "original_question_count": len(question_data["questions"]),
        "source_anchor_count": len(pdf_anchor_checks),
        "source_anchor_checks": pdf_anchor_checks,
    }


def audit_source_anchors(mapping: dict[str, Any]) -> dict[str, Any]:
    questions = json.loads((ROOT / "experiments/phase5c3/questions.json").read_text(encoding="utf-8"))["questions"]
    old_mapping = json.loads((RUN001 / "evidence_mapping.json").read_text(encoding="utf-8"))
    new_by_id = {item["id"]: item for item in mapping["questions"]}
    old_by_id = {item["id"]: item for item in old_mapping["questions"]}
    selectors = _selectors()
    catalog = _canonical_catalog()
    question_rows = []
    anchor_count = 0

    for question in questions:
        qid = question["id"]
        new_question = new_by_id[qid]
        selected_ids = {
            eid
            for group in new_question["groups"]
            for eid in group["evidence_ids"]
        }
        anchor_rows = []
        for old_group in old_by_id[qid].get("group_details", []):
            for old_anchor in old_group.get("anchors", []):
                anchor_count += 1
                candidates = []
                for eid in old_anchor["matched_evidence_ids"]:
                    evidence = catalog.get(eid)
                    if evidence is None:
                        candidates.append({"evidence_id": eid, "status": "missing_evidence"})
                        continue
                    if eid in selected_ids and eid in selectors:
                        result = _verify_in_catalog(evidence, selectors[eid])
                        candidates.append({"evidence_id": eid, **result})
                    elif evidence["page"] == old_anchor["page"] and evidence["modality"] == old_anchor["modality"]:
                        candidates.append({
                            "evidence_id": eid,
                            "status": "candidate_page_object_match",
                            "reason": "page and modality match, but the object or answer-bearing check did not pass the corrected judgment",
                        })
                    else:
                        candidates.append({"evidence_id": eid, "status": "unverified_mapping"})
                if not candidates:
                    status = "missing_evidence"
                elif any(c["status"] == "extracted_correct" for c in candidates):
                    status = "extracted_correct"
                elif any(c["status"] == "verified_source_object" for c in candidates):
                    status = "verified_source_object_extraction_incomplete"
                elif any(c["status"] == "candidate_page_object_match" for c in candidates):
                    status = "candidate_page_object_match"
                else:
                    status = "unverified_mapping"
                anchor_rows.append({
                    "source_anchor": old_anchor["source_anchor"],
                    "paper_id": old_anchor["paper_id"],
                    "page": old_anchor["page"],
                    "modality": old_anchor["modality"],
                    "candidate_status": status,
                    "candidates": candidates,
                })

        question_rows.append({
            "id": qid,
            "category": question["category"],
            "source_anchor_count": len(anchor_rows),
            "anchors": anchor_rows,
        })

    counts = Counter(a["candidate_status"] for q in question_rows for a in q["anchors"])
    return {
        "question_count": len(question_rows),
        "source_anchor_count": anchor_count,
        "status_counts": dict(counts),
        "questions": question_rows,
    }


def _canonical_catalog() -> dict[str, dict[str, Any]]:
    """Read-only catalog from the original completed snapshots and DB rows."""
    sys.path.insert(0, str(ROOT / "backend/src"))
    from scholarlens.storage import AssetStore, LocalRepository, SQLiteDatabase

    repo = LocalRepository(SQLiteDatabase(DEFAULT_WORKSPACE / "state.sqlite3"), AssetStore(DEFAULT_WORKSPACE / "assets"))
    docs = {doc.paper_id: doc for doc in repo.list_documents("eval-5paper")}
    output = {}
    for paper_id, doc in docs.items():
        comp = repo.latest_completed("eval-5paper", doc.document_id)
        for item in comp.collection.evidence:
            output[item.evidence_id] = {
                "paper_id": paper_id,
                "page": item.page_number,
                "modality": item.modality,
                "evidence": item,
            }
    return output


def _verify_in_catalog(record: dict[str, Any], selector: dict[str, Any]) -> dict[str, Any]:
    from build_mapping import verify_candidate
    return verify_candidate(record["evidence"], workspace_dir=DEFAULT_WORKSPACE, selector=selector)


def replay_metrics(mapping: dict[str, Any], source_identity: dict[str, Any]) -> dict[str, Any]:
    results = json.loads((RUN001 / "evaluation_results.json").read_text(encoding="utf-8"))
    rankings = json.loads((RUN001 / "full_rankings.json").read_text(encoding="utf-8"))
    query_vectors = json.loads((RUN001 / "query_vectors.json").read_text(encoding="utf-8"))
    questions = json.loads((ROOT / "experiments/phase5c3/questions.json").read_text(encoding="utf-8"))["questions"]
    mapped = {item["id"]: item for item in mapping["questions"]}
    # The config identities are recorded alongside representation timings.
    config_ids = {rep: results["representation_performance"][rep]["config_identity"] for rep in ("T", "V", "C")}
    for q in questions:
        vector = query_vectors.get(q["id"])
        if not isinstance(vector, list) or len(vector) != 2048 or not all(math.isfinite(float(x)) for x in vector):
            raise AuditIntegrityError(f"saved query vector missing or invalid for {q['id']}")
        if any(q["id"] not in rankings[rep] for rep in ("T", "V", "C")):
            raise AuditIntegrityError(f"saved full ranking missing for {q['id']}")

    connection = sqlite3.connect(f"file:{(RUN001 / 'workspace/state.sqlite3').resolve()}?mode=ro", uri=True)
    try:
        indexed = {rep: set() for rep in ("T", "V", "C")}
        for rep, config_id in config_ids.items():
            rows = connection.execute(
                "SELECT DISTINCT v.evidence_id FROM retrieval_vectors v "
                "JOIN retrieval_indexes i USING(workspace_id,index_id) "
                "WHERE i.workspace_id=? AND i.config_id=? AND i.state='ready'",
                (source_identity["workspace_id"], config_id),
            )
            indexed[rep] = {row[0] for row in rows}
    finally:
        connection.close()

    corrected: dict[str, Any] = {
        "audit_id": mapping["audit_id"],
        "source_identity": source_identity,
        "query_vectors_reused": len(query_vectors),
        "new_embeddings": 0,
        "representations": {},
    }
    per_question_changes = []
    for rep in ("T", "V", "C"):
        rep_result = {"ranking_policies": {}, "indexed_evidence_count": len(indexed[rep])}
        per_q = {}
        for rank_policy in RANKING_POLICIES:
            question_rows = []
            answerable_rows = []
            fully_indexed_rows = []
            total_required_groups = 0
            indexed_groups_count = 0
            satisfied_5_micro = 0
            satisfied_10_micro = 0
            for q in questions:
                groups = mapped[q["id"]]["groups_by_representation"][rep]
                if not q["answerable"]:
                    question_rows.append({"id": q["id"], "category": q["category"], "answerable": False, "total_groups": 0})
                    continue
                candidates = [RankedCandidate(**item) for item in rankings[rep][q["id"]]]
                rank5 = apply_ranking_policy(rank_policy, candidates, question=q["question"], top_k=5)
                rank10 = apply_ranking_policy(rank_policy, candidates, question=q["question"], top_k=10)
                full = apply_ranking_policy(rank_policy, candidates, question=q["question"], top_k=len(candidates))
                ids5 = {item.evidence_id for item in rank5}
                ids10 = {item.evidence_id for item in rank10}
                group_is_indexed = [bool(g["evidence_ids"]) and any(eid in indexed[rep] for eid in g["evidence_ids"]) for g in groups]
                sat5 = [available and any(eid in ids5 for eid in group["evidence_ids"]) for available, group in zip(group_is_indexed, groups, strict=True)]
                sat10 = [available and any(eid in ids10 for eid in group["evidence_ids"]) for available, group in zip(group_is_indexed, groups, strict=True)]
                measured_n = sum(group_is_indexed)
                sat5_measured = sum(1 for available, hit in zip(group_is_indexed, sat5, strict=True) if available and hit)
                sat10_measured = sum(1 for available, hit in zip(group_is_indexed, sat10, strict=True) if available and hit)
                fully_indexed = measured_n == len(groups) and bool(groups)
                relevant = {eid for group in groups for eid in group["evidence_ids"]}
                first10 = next((item.rank for item in rank10 if item.evidence_id in relevant), None)
                row = {
                    "id": q["id"], "category": q["category"], "answerable": True,
                    "required_group_count": len(groups), "indexed_group_count": measured_n,
                    "missing_index_group_count": len(groups) - measured_n,
                    "fully_indexed": fully_indexed,
                    "satisfied_group_count_at_5": sat5_measured,
                    "satisfied_group_count_at_10": sat10_measured,
                    "group_recall_at_5": sat5_measured / measured_n if measured_n else None,
                    "group_recall_at_10": sat10_measured / measured_n if measured_n else None,
                    "end_to_end_satisfied_groups_at_5": sum(sat5),
                    "end_to_end_satisfied_groups_at_10": sum(sat10),
                    "end_to_end_group_recall_at_5": sum(sat5) / len(groups) if groups else None,
                    "end_to_end_group_recall_at_10": sum(sat10) / len(groups) if groups else None,
                    "complete_success_at_5": bool(groups) and all(sat5),
                    "complete_success_at_10": bool(groups) and all(sat10),
                    "mrr_at_10": (1.0 / first10) if first10 else (0.0 if fully_indexed else None),
                    "top5_evidence_ids": [item.evidence_id for item in rank5],
                }
                question_rows.append(row)
                answerable_rows.append(row)
                if fully_indexed:
                    fully_indexed_rows.append(row)
                total_required_groups += len(groups)
                indexed_groups_count += measured_n
                satisfied_5_micro += sat5_measured
                satisfied_10_micro += sat10_measured

            categories = {}
            for category in ("text", "table", "figure", "cross-paper"):
                rows = [row for row in answerable_rows if row["category"] == category]
                frows = [row for row in rows if row["fully_indexed"]]
                groups_total = sum(row["required_group_count"] for row in rows)
                groups_available = sum(row["indexed_group_count"] for row in rows)
                groups_satisfied5 = sum(row["satisfied_group_count_at_5"] for row in rows)
                categories[category] = {
                    "answerable_questions": len(rows),
                    "fully_indexed_questions": len(frows),
                    "missing_index_questions": len(rows) - len(frows),
                    "required_groups": groups_total,
                    "indexed_groups": groups_available,
                    "micro_group_recall_at_5_over_indexed_groups": groups_satisfied5 / groups_available if groups_available else None,
                    "end_to_end_group_recall_at_5_over_all_required_groups": groups_satisfied5 / groups_total if groups_total else None,
                    "macro_group_recall_at_5_fully_indexed_questions": _mean([r["group_recall_at_5"] for r in frows]),
                    "complete_success_at_5_fully_indexed": _mean([float(r["complete_success_at_5"]) for r in frows]),
                }

            totals = {
                "answerable_questions": len(answerable_rows),
                "fully_indexed_questions": len(fully_indexed_rows),
                "missing_index_questions": len(answerable_rows) - len(fully_indexed_rows),
                "required_groups": total_required_groups,
                "indexed_groups": indexed_groups_count,
                "missing_index_groups": total_required_groups - indexed_groups_count,
                "micro_group_recall_at_5_over_indexed_groups": satisfied_5_micro / indexed_groups_count if indexed_groups_count else None,
                "micro_group_recall_at_10_over_indexed_groups": satisfied_10_micro / indexed_groups_count if indexed_groups_count else None,
                "end_to_end_group_recall_at_5_over_all_required_groups": satisfied_5_micro / total_required_groups if total_required_groups else None,
                "end_to_end_group_recall_at_10_over_all_required_groups": satisfied_10_micro / total_required_groups if total_required_groups else None,
                "macro_group_recall_at_5_fully_indexed_questions": _mean([r["group_recall_at_5"] for r in fully_indexed_rows]),
                "macro_group_recall_at_10_fully_indexed_questions": _mean([r["group_recall_at_10"] for r in fully_indexed_rows]),
                "complete_success_at_5_end_to_end": _mean([float(r["complete_success_at_5"]) for r in answerable_rows]),
                "complete_success_at_10_end_to_end": _mean([float(r["complete_success_at_10"]) for r in answerable_rows]),
                "complete_success_at_5_fully_indexed": _mean([float(r["complete_success_at_5"]) for r in fully_indexed_rows]),
                "complete_success_at_10_fully_indexed": _mean([float(r["complete_success_at_10"]) for r in fully_indexed_rows]),
                "mrr_at_10_fully_indexed": _mean([r["mrr_at_10"] for r in fully_indexed_rows]),
                "mrr_full_fully_indexed": None if rank_policy == "R2" else _mean([
                    _mrr_full(rank_policy, rep, q, rankings, mapped[q["id"]]["groups_by_representation"][rep])
                    for q in questions if q["answerable"] and mapped[q["id"]]["groups_by_representation"][rep]
                    and all(bool(g["evidence_ids"]) and any(eid in indexed[rep] for eid in g["evidence_ids"]) for g in mapped[q["id"]]["groups_by_representation"][rep])
                ]),
                "mrr_full_note": "R2 changes order by requested top-k; full-depth MRR is omitted because it is not comparable with consistent ranking policies." if rank_policy == "R2" else None,
                "by_category": categories,
                "per_question": question_rows,
            }
            rep_result["ranking_policies"][rank_policy] = totals
            per_q_by_id = {r["id"]: r for r in question_rows if r["answerable"]}
            per_q[rank_policy] = per_q_by_id
        rep_result["per_question_by_ranking_policy"] = per_q
        corrected["representations"][rep] = rep_result

    # Compare legacy and retrospective metrics per answerable question and config.
    for rep in ("T", "V", "C"):
        old_rep = results["evaluation"][rep]["ranking_policies"]
        for rank_policy in RANKING_POLICIES:
            old_questions = {row["id"]: row for row in old_rep[rank_policy]["per_question"]}
            new_questions = corrected["representations"][rep]["per_question_by_ranking_policy"][rank_policy]
            for q in questions:
                if not q["answerable"]:
                    continue
                old = old_questions[q["id"]]
                new = new_questions[q["id"]]
                per_question_changes.append({
                    "representation": rep,
                    "ranking_policy": rank_policy,
                    "id": q["id"],
                    "original_group_recall_at_5": old.get("group_recall_at_5"),
                    "corrected_group_recall_at_5": new.get("group_recall_at_5"),
                    "corrected_end_to_end_group_recall_at_5": new.get("end_to_end_group_recall_at_5"),
                    "original_complete_success_at_5": old.get("complete_success_at_5"),
                    "corrected_complete_success_at_5": new.get("complete_success_at_5"),
                    "original_total_groups": old.get("total_groups"),
                    "corrected_total_groups": new.get("required_group_count"),
                    "indexed_group_count": new.get("indexed_group_count"),
                    "missing_index_group_count": new.get("missing_index_group_count"),
                })
    corrected["per_question_changes"] = per_question_changes
    corrected["original_aggregate_results"] = results["evaluation"]
    return corrected


def _mrr_full(policy: str, rep: str, question: dict[str, Any], rankings: dict[str, Any], groups: list[dict[str, Any]]) -> float:
    cands = [RankedCandidate(**item) for item in rankings[rep][question["id"]]]
    ranked = apply_ranking_policy(policy, cands, question=question["question"], top_k=len(cands))
    relevant = {eid for group in groups for eid in group["evidence_ids"]}
    first = next((item.rank for item in ranked if item.evidence_id in relevant), None)
    return 1 / first if first else 0.0


def _mean(values: list[float | None]) -> float | None:
    filtered = [float(value) for value in values if value is not None]
    return round(sum(filtered) / len(filtered), 4) if filtered else None


def run_audit(output_dir: Path) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise AuditIntegrityError(f"refusing to overwrite existing retrospective audit: {output_dir}")
    if RUN001.resolve() in output_dir.parents or output_dir == RUN001.resolve():
        raise AuditIntegrityError("retrospective output must be separate from immutable run-001")

    original_hashes = historical_hashes(RUN001)
    source_identity = verify_source_identity()
    mapping = build_mapping(DEFAULT_WORKSPACE, DEFAULT_JUDGMENTS)
    if len(mapping["questions"]) != 24:
        raise AuditIntegrityError("retrospective mapping does not cover all 24 questions")
    source_audit = audit_source_anchors(mapping)
    if source_audit["question_count"] != 24:
        raise AuditIntegrityError("source audit did not cover all 24 original questions")
    replay = replay_metrics(mapping, source_identity)
    output_dir.mkdir(parents=True)
    (output_dir / "original_artifact_hashes.json").write_text(json.dumps({
        "source_run": "artifacts/phase5c3/run-001",
        "hashes_sha256": hashlib.sha256(json.dumps(original_hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "file_count": len(original_hashes),
        "files": original_hashes,
        "note": "Hashes recorded before retrospective outputs were written. run-001 files were not changed.",
    }, indent=2) + "\n", encoding="utf-8")
    (output_dir / "source_identity_audit.json").write_text(json.dumps(source_identity, indent=2) + "\n", encoding="utf-8")
    (output_dir / "corrected_mapping.json").write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    (output_dir / "mapping_audit.json").write_text(json.dumps(source_audit, indent=2) + "\n", encoding="utf-8")
    (output_dir / "corrected_evaluation.json").write_text(json.dumps(replay, indent=2) + "\n", encoding="utf-8")
    (output_dir / "per_question_delta.json").write_text(json.dumps(replay["per_question_changes"], indent=2) + "\n", encoding="utf-8")
    after_hashes = historical_hashes(RUN001)
    if after_hashes != original_hashes:
        raise AuditIntegrityError("historical run-001 changed during the audit")
    retrospective_paths = (
        "original_artifact_hashes.json", "source_identity_audit.json", "corrected_mapping.json",
        "mapping_audit.json", "corrected_evaluation.json", "per_question_delta.json",
    )
    manifest = {
        "audit_id": "phase5c3-retrospective-audit-v1",
        "created_after_original_rankings_were_inspected": True,
        "independent_or_held_out": False,
        "run001_immutable_check": "passed",
        "original_run001_hash_count": len(original_hashes),
        "original_run001_hash_manifest_sha256": hashlib.sha256(json.dumps(original_hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "retrospective_protocol_identity": "phase5c3-retrospective-audit-v1",
        "retrospective_judgments_sha256": sha256_file(ROOT / "experiments/phase5c3/retrospective_judgments.json"),
        "source_mapping_sha256": sha256_file(output_dir / "corrected_mapping.json"),
        "corrected_evaluation_sha256": sha256_file(output_dir / "corrected_evaluation.json"),
        "retrospective_files_sha256": {name: sha256_file(output_dir / name) for name in retrospective_paths},
        "source_questions_audited": source_audit["question_count"],
        "source_anchors_audited": source_audit["source_anchor_count"],
        "ranking_replay": "saved full_rankings.json; no inference or extraction",
        "query_vectors_checked": replay["query_vectors_reused"],
        "new_embeddings": 0,
        "protocol_manifest_sha256_at_audit": sha256_file(ROOT / "experiments/phase5c3/protocol_manifest.json"),
    }
    (output_dir / "audit_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"output_dir": str(output_dir), **manifest}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_AUDIT)
    args = parser.parse_args()
    print(json.dumps(run_audit(args.output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
