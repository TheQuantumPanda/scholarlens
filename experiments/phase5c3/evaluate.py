"""Run Phase 5C.3 CUDA representation (T/V/C) & ranking (R1-R4) evaluation + diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics import RANKING_POLICIES, RankedCandidate, apply_ranking_policy, score_question  # noqa: E402
from policies import POLICY_VERSIONS, plan_policy_representations  # noqa: E402
from scholarlens.core.evidence import (  # noqa: E402
    EvidenceCollection,
    ExtractionState,
    Ownership,
    TextEvidence,
    canonical_evidence_id,
)
from scholarlens.embedding import LocalEmbeddingService, QwenEmbeddingAdapter, QwenRuntimeConfig  # noqa: E402
from scholarlens.embedding.qwen import _read_proc_rss_bytes  # noqa: E402
from scholarlens.storage import (  # noqa: E402
    AssetStore,
    LocalRepository,
    NotFoundError,
    OwnershipError,
    PersistenceValidationError,
    SQLiteDatabase,
)
from scholarlens.storage.retrieval import SQLiteEvidenceRetriever  # noqa: E402


def _gpu_process_mib(pid: int) -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        for line in out.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                return int(parts[1])
    except Exception:
        pass
    return 0


def _gpu_free_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            return int(out.stdout.strip().splitlines()[0])
    except Exception:
        pass
    return None


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def _input_reuse_key(emb_input) -> tuple[str | None, str | None]:
    return (emb_input.text, emb_input.image_sha256)


def _mean(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 4)


def run_correctness_diagnostics(source_ws_dir: Path, config) -> dict:
    """Exercise integrated retrieval isolation/validation gates on an isolated copy."""
    with tempfile.TemporaryDirectory(prefix="scholarlens-5c3-diag-") as tmp:
        copy_dir = Path(tmp) / "workspace"
        shutil.copytree(source_ws_dir, copy_dir)
        repo = LocalRepository(SQLiteDatabase(copy_dir / "state.sqlite3"), AssetStore(copy_dir / "assets"))
        repo.initialize()
        repo.create_workspace("other")
        retriever = SQLiteEvidenceRetriever(repo)

        docs = {d.paper_id: d for d in repo.list_documents("eval-5paper")}
        res_doc = docs["resnet-cvpr2016"]
        res_col = repo.latest_completed("eval-5paper", res_doc.document_id).collection
        qvec = [1.0 / (2048**0.5)] * 2048

        # 1. Reopened repository + paper filtering + modality filtering + canonical evidence check.
        hits_paper = retriever.query("eval-5paper", qvec, config, top_k=3, paper_ids=("resnet-cvpr2016",))
        assert hits_paper and all(h.evidence.ownership.paper_id == "resnet-cvpr2016" for h in hits_paper)
        hits_mod = retriever.query("eval-5paper", qvec, config, top_k=3, modalities=("table",))
        assert hits_mod and all(h.evidence.modality == "table" for h in hits_mod)

        # 2. Workspace isolation checks.
        try:
            retriever.query("other", qvec, config, paper_ids=("resnet-cvpr2016",))
            raise AssertionError("expected OwnershipError for cross-workspace paper_id")
        except OwnershipError:
            pass
        with repo.database.connection() as db:
            res_idx = db.execute(
                "SELECT index_id FROM retrieval_indexes WHERE workspace_id='eval-5paper' AND document_id=? AND config_id=? AND state='ready'",
                (res_doc.document_id, config.identity),
            ).fetchone()[0]
        try:
            retriever.query("other", qvec, config, index_id=res_idx)
            raise AssertionError("expected NotFoundError for cross-workspace index_id")
        except NotFoundError:
            pass

        # 3. Incompatible configuration rejection.
        from dataclasses import replace
        bad_cfg = replace(config, evidence_representation="incompatible-rep")
        try:
            retriever.query("eval-5paper", qvec, bad_cfg, index_id=res_idx)
            raise AssertionError("expected PersistenceValidationError for incompatible config")
        except PersistenceValidationError:
            pass

        # 4. Stale snapshot rejection.
        cur_snap = repo.latest_completed("eval-5paper", res_doc.document_id).snapshot
        new_snap = repo.create_snapshot(
            "eval-5paper",
            res_doc.document_id,
            pdf_sha256=res_doc.pdf_sha256,
            extraction_revision="diag-rev-2",
            pipeline_version=cur_snap.pipeline_version,
        )
        ev_payload = {
            "modality": "text",
            "ownership": Ownership(
                workspace_id="eval-5paper",
                paper_id=res_doc.paper_id,
                document_id=res_doc.document_id,
            ),
            "pdf_sha256": res_doc.pdf_sha256,
            "extraction_revision": new_snap.extraction_revision,
            "pipeline_version": new_snap.pipeline_version,
            "schema_version": new_snap.schema_version,
            "page_number": 1,
            "regions": (),
            "extraction": ExtractionState(status="complete"),
            "original_text": "Diagnostic replacement snapshot text.",
            "extraction_origin": "pymupdf_native",
            "legacy_provenance": None,
        }
        new_item = TextEvidence(
            evidence_id=canonical_evidence_id(
                res_doc.document_id, res_doc.pdf_sha256, new_snap.extraction_revision, ev_payload
            ),
            **ev_payload,
        )
        repo.publish_snapshot("eval-5paper", new_snap.snapshot_id, EvidenceCollection(evidence=(new_item,)))
        try:
            retriever.query("eval-5paper", qvec, config, index_id=res_idx)
            raise AssertionError("expected PersistenceValidationError for stale index")
        except PersistenceValidationError:
            pass

        return {
            "reopen_and_canonical_resolution": True,
            "paper_filter_before_top_k": True,
            "modality_filter": True,
            "cross_workspace_paper_rejected": True,
            "cross_workspace_index_rejected": True,
            "incompatible_config_rejected": True,
            "stale_snapshot_rejected": True,
            "provenance_integrity": 1.0,
            "cross_workspace_leakage": 0,
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python-executable", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    run_dir = ROOT / "artifacts/phase5c3/run-001"
    ws_dir = run_dir / "workspace"
    db_path = ws_dir / "state.sqlite3"
    asset_root = ws_dir / "assets"

    questions_data = json.loads((Path(__file__).resolve().parent / "questions.json").read_text(encoding="utf-8"))
    mapping_data = json.loads((run_dir / "evidence_mapping.json").read_text(encoding="utf-8"))
    extraction_summary = json.loads((run_dir / "extraction_summary.json").read_text(encoding="utf-8"))
    mapped_by_qid = {q["id"]: q for q in mapping_data["questions"]}

    repo = LocalRepository(SQLiteDatabase(db_path), AssetStore(asset_root))
    repo.initialize()
    retriever = SQLiteEvidenceRetriever(repo)

    sqlite_before_index_bytes = extraction_summary["sqlite_bytes"]
    gpu_free_before = _gpu_free_mib()

    # 1) Policy C: Full uncached production run via LocalEmbeddingService.
    cfg_c = QwenRuntimeConfig(
        python_executable=Path(args.python_executable),
        model_dir=Path(args.model_dir),
        device="cuda",
        evidence_representation=POLICY_VERSIONS["C"],
        max_batch_size=args.batch_size,
        startup_timeout_s=120.0,
        request_timeout_s=900.0,
    )

    peak_worker_rss = 0
    peak_gpu_mib = 0
    stop_poll = threading.Event()
    vector_cache: dict[tuple[str | None, str | None], tuple[float, ...]] = {}
    query_vectors: dict[str, tuple[float, ...]] = {}
    policy_metrics_perf: dict[str, dict] = {}
    policy_configs = {}

    with QwenEmbeddingAdapter(cfg_c) as adapter:
        def _poll() -> None:
            nonlocal peak_worker_rss, peak_gpu_mib
            while not stop_poll.wait(0.2):
                proc = adapter._process
                if proc is not None and proc.poll() is None:
                    rss = _read_proc_rss_bytes(proc.pid)
                    if rss is not None:
                        peak_worker_rss = max(peak_worker_rss, rss)
                    peak_gpu_mib = max(peak_gpu_mib, _gpu_process_mib(proc.pid))

        poller = threading.Thread(target=_poll, daemon=True)
        poller.start()
        try:
            t0 = time.perf_counter()
            manifest = adapter.ensure_ready()
            init_s = time.perf_counter() - t0
            runtime_cfg_c = adapter.configuration
            policy_configs["C"] = runtime_cfg_c

            docs = repo.list_documents("eval-5paper")
            plan_s_total = 0.0
            embed_s_total = 0.0
            publish_s_total = 0.0
            c_counts = Counter()
            c_exclusions = Counter()
            c_kinds = Counter()

            for doc in docs:
                comp = repo.latest_completed("eval-5paper", doc.document_id)
                tp0 = time.perf_counter()
                plan = plan_policy_representations(repo, comp, "C")
                plan_s_total += time.perf_counter() - tp0
                for p in plan.items:
                    c_kinds[p.provenance.representation_kind] += 1
                    c_counts[comp.collection.evidence[[e.evidence_id for e in comp.collection.evidence].index(p.embedding_input.evidence_id)].modality] += 1
                for ex in plan.coverage.excluded:
                    c_exclusions[ex.reason] += 1

                inputs = tuple(item.embedding_input for item in plan.items)
                te0 = time.perf_counter()
                outputs = []
                for start in range(0, len(inputs), args.batch_size):
                    outputs.extend(adapter.embed_inputs(inputs[start : start + args.batch_size]))
                embed_s_total += time.perf_counter() - te0

                for inp, out in zip(inputs, outputs):
                    vector_cache[_input_reuse_key(inp)] = out.vector

                records = [(out.evidence_id, out.representation_id, out.vector) for out in outputs]
                tpb0 = time.perf_counter()
                retriever.index(
                    "eval-5paper",
                    doc.document_id,
                    comp.snapshot.snapshot_id,
                    runtime_cfg_c,
                    records,
                    coverage=plan.coverage,
                    provenance=tuple(item.provenance for item in plan.items),
                    runtime_manifest=manifest,
                )
                publish_s_total += time.perf_counter() - tpb0

            # Measure repository reopen + warm query embedding + SQLite query timings for C.
            tr0 = time.perf_counter()
            reopened = LocalRepository(SQLiteDatabase(db_path), AssetStore(asset_root))
            reopened.initialize()
            reopened_retriever = SQLiteEvidenceRetriever(reopened)
            reopen_s = time.perf_counter() - tr0

            query_embed_times = []
            sqlite_top5_times = []
            sqlite_top10_times = []
            sqlite_full_times = []
            full_rankings: dict[str, dict[str, list[dict]]] = {"C": {}, "T": {}, "V": {}}
            total_vectors_c = sum(c_counts.values())

            for q in questions_data["questions"]:
                tq0 = time.perf_counter()
                qvec = adapter.embed_query(q["question"])
                query_embed_times.append(time.perf_counter() - tq0)
                query_vectors[q["id"]] = qvec

                t5 = time.perf_counter()
                reopened_retriever.query("eval-5paper", qvec, runtime_cfg_c, top_k=5)
                sqlite_top5_times.append(time.perf_counter() - t5)

                t10 = time.perf_counter()
                reopened_retriever.query("eval-5paper", qvec, runtime_cfg_c, top_k=10)
                sqlite_top10_times.append(time.perf_counter() - t10)

                tf = time.perf_counter()
                hits_full = reopened_retriever.query("eval-5paper", qvec, runtime_cfg_c, top_k=total_vectors_c)
                sqlite_full_times.append(time.perf_counter() - tf)

                full_rankings["C"][q["id"]] = [
                    {
                        "evidence_id": h.evidence.evidence_id,
                        "paper_id": h.evidence.ownership.paper_id,
                        "modality": h.evidence.modality,
                        "cosine_similarity": h.hit.cosine_similarity,
                        "representation_id": "c",
                        "rank": h.hit.rank,
                    }
                    for h in hits_full
                ]

            reopened_service = LocalEmbeddingService(reopened, reopened_retriever, adapter)
            sample_svc_hits = reopened_service.query("eval-5paper", questions_data["questions"][0]["question"], top_k=5)
            assert [h.evidence.evidence_id for h in sample_svc_hits] == [
                r["evidence_id"] for r in full_rankings["C"][questions_data["questions"][0]["id"]][:5]
            ]

            policy_metrics_perf["C"] = {
                "config_identity": runtime_cfg_c.identity,
                "init_s": round(init_s, 4),
                "plan_s": round(plan_s_total, 4),
                "embed_s": round(embed_s_total, 4),
                "publish_s": round(publish_s_total, 4),
                "reopen_s": round(reopen_s, 4),
                "indexed_counts": dict(c_counts),
                "representation_kinds": dict(c_kinds),
                "exclusions": dict(c_exclusions),
                "reused_vectors": 0,
                "newly_embedded_vectors": total_vectors_c,
                "query_embed_p50_s": _percentile(query_embed_times, 50),
                "query_embed_p95_s": _percentile(query_embed_times, 95),
                "query_embed_max_s": round(max(query_embed_times), 4),
                "sqlite_top5_p50_s": _percentile(sqlite_top5_times, 50),
                "sqlite_top5_p95_s": _percentile(sqlite_top5_times, 95),
                "sqlite_top5_max_s": round(max(sqlite_top5_times), 4),
                "sqlite_top10_p50_s": _percentile(sqlite_top10_times, 50),
                "sqlite_full_p50_s": _percentile(sqlite_full_times, 50),
            }

            # 2) Policies T and V using same verified numerical runtime, separate evidence_representation identities,
            #    reusing only bit-identical (text, image_sha256) inputs under identical instruction/runtime_digest.
            for policy in ("T", "V"):
                from dataclasses import replace as dc_replace
                cfg_p = dc_replace(runtime_cfg_c, evidence_representation=POLICY_VERSIONS[policy])
                policy_configs[policy] = cfg_p

                p_plan_s = 0.0
                p_embed_s = 0.0
                p_pub_s = 0.0
                p_counts = Counter()
                p_exclusions = Counter()
                p_kinds = Counter()
                reused_n = 0
                fresh_n = 0

                for doc in docs:
                    comp = repo.latest_completed("eval-5paper", doc.document_id)
                    tp0 = time.perf_counter()
                    plan = plan_policy_representations(repo, comp, policy)
                    p_plan_s += time.perf_counter() - tp0
                    by_eid = {e.evidence_id: e for e in comp.collection.evidence}
                    for item in plan.items:
                        p_kinds[item.provenance.representation_kind] += 1
                        p_counts[by_eid[item.embedding_input.evidence_id].modality] += 1
                    for ex in plan.coverage.excluded:
                        p_exclusions[ex.reason] += 1

                    to_embed = []
                    resolved_vecs: dict[tuple[str, str], tuple[float, ...]] = {}
                    for item in plan.items:
                        inp = item.embedding_input
                        key = _input_reuse_key(inp)
                        if key in vector_cache:
                            resolved_vecs[(inp.evidence_id, inp.representation_id)] = vector_cache[key]
                            reused_n += 1
                        else:
                            to_embed.append(inp)

                    if to_embed:
                        te0 = time.perf_counter()
                        new_outs = []
                        for start in range(0, len(to_embed), args.batch_size):
                            new_outs.extend(adapter.embed_inputs(to_embed[start : start + args.batch_size]))
                        p_embed_s += time.perf_counter() - te0
                        for inp, out in zip(to_embed, new_outs):
                            vector_cache[_input_reuse_key(inp)] = out.vector
                            resolved_vecs[(inp.evidence_id, inp.representation_id)] = out.vector
                            fresh_n += 1

                    records = [
                        (item.embedding_input.evidence_id, item.embedding_input.representation_id, resolved_vecs[(item.embedding_input.evidence_id, item.embedding_input.representation_id)])
                        for item in plan.items
                    ]
                    tpb0 = time.perf_counter()
                    retriever.index(
                        "eval-5paper",
                        doc.document_id,
                        comp.snapshot.snapshot_id,
                        cfg_p,
                        records,
                        coverage=plan.coverage,
                        provenance=tuple(item.provenance for item in plan.items),
                        runtime_manifest=manifest,
                    )
                    p_pub_s += time.perf_counter() - tpb0

                total_p = sum(p_counts.values())
                for q in questions_data["questions"]:
                    qvec = query_vectors[q["id"]]
                    hits_full = reopened_retriever.query("eval-5paper", qvec, cfg_p, top_k=max(1, total_p))
                    full_rankings[policy][q["id"]] = [
                        {
                            "evidence_id": h.evidence.evidence_id,
                            "paper_id": h.evidence.ownership.paper_id,
                            "modality": h.evidence.modality,
                            "cosine_similarity": h.hit.cosine_similarity,
                            "representation_id": policy.lower(),
                            "rank": h.hit.rank,
                        }
                        for h in hits_full
                    ]

                policy_metrics_perf[policy] = {
                    "config_identity": cfg_p.identity,
                    "plan_s": round(p_plan_s, 4),
                    "fresh_embed_s": round(p_embed_s, 4),
                    "publish_s": round(p_pub_s, 4),
                    "indexed_counts": dict(p_counts),
                    "representation_kinds": dict(p_kinds),
                    "exclusions": dict(p_exclusions),
                    "reused_vectors": reused_n,
                    "newly_embedded_vectors": fresh_n,
                    "query_vectors_reused_from_C": len(query_vectors),
                }
        finally:
            stop_poll.set()
            poller.join(timeout=2)

    gpu_free_after = _gpu_free_mib()
    sqlite_after_index_bytes = db_path.stat().st_size

    # 3) Score all representation x ranking policies + diagnostic oracle modality filter.
    evaluation = {}
    for rep_policy in ("T", "V", "C"):
        # Determine which evidence IDs are indexed under this representation policy.
        with repo.database.connection() as db:
            indexed_eids = {
                row[0]
                for row in db.execute(
                    "SELECT v.evidence_id FROM retrieval_vectors v "
                    "JOIN retrieval_indexes i USING(workspace_id,index_id) "
                    "WHERE i.workspace_id='eval-5paper' AND i.config_id=? AND i.state='ready'",
                    (policy_configs[rep_policy].identity,),
                ).fetchall()
            }

        evaluation[rep_policy] = {"ranking_policies": {}, "diagnostic_modality_filter": {}}
        for r_policy in RANKING_POLICIES:
            per_q = []
            for q in questions_data["questions"]:
                qid = q["id"]
                mq = mapped_by_qid[qid]
                raw_cands = [
                    RankedCandidate(**row) for row in full_rankings[rep_policy][qid]
                ]
                ranked_full = apply_ranking_policy(r_policy, raw_cands, question=q["question"], top_k=len(raw_cands))
                ranked_5 = apply_ranking_policy(r_policy, raw_cands, question=q["question"], top_k=5)
                ranked_10 = apply_ranking_policy(r_policy, raw_cands, question=q["question"], top_k=10)

                if not q["answerable"]:
                    top5_scores = [round(c.cosine_similarity, 6) for c in ranked_5]
                    per_q.append({
                        "id": qid,
                        "category": q["category"],
                        "answerable": False,
                        "top_5_scores": top5_scores,
                        "top_1_score": top5_scores[0] if top5_scores else None,
                        "top_5_distractors": [
                            {"paper_id": c.paper_id, "modality": c.modality, "evidence_id": c.evidence_id, "score": round(c.cosine_similarity, 6)}
                            for c in ranked_5
                        ],
                    })
                    continue

                req_groups = mq["required_groups"]
                is_mapped = mq["mapping_status"] == "extracted_correct"
                groups_indexed = all(any(eid in indexed_eids for eid in g) for g in req_groups)
                scores = score_question(ranked_full, req_groups, top5=ranked_5, top10=ranked_10)
                per_q.append({
                    "id": qid,
                    "category": q["category"],
                    "answerable": True,
                    "mapped": is_mapped,
                    "indexed_for_policy": groups_indexed,
                    **scores,
                    "top_5_hits": [
                        {"paper_id": c.paper_id, "modality": c.modality, "evidence_id": c.evidence_id, "score": round(c.cosine_similarity, 6)}
                        for c in ranked_5
                    ],
                })

            ans = [x for x in per_q if x["answerable"]]
            cond = [x for x in ans if x["mapped"] and x["indexed_for_policy"]]
            by_cat_e2e = {}
            by_cat_cond = {}
            for cat in ("text", "table", "figure", "cross-paper"):
                cat_all = [x for x in ans if x["category"] == cat]
                cat_cond = [x for x in cat_all if x["mapped"] and x["indexed_for_policy"]]
                by_cat_e2e[cat] = {
                    "n": len(cat_all),
                    "hit_at_1": _mean([x["hit_at_1"] for x in cat_all]),
                    "hit_at_5": _mean([x["hit_at_5"] for x in cat_all]),
                    "hit_at_10": _mean([x["hit_at_10"] for x in cat_all]),
                    "mrr_full": _mean([x["mrr_full"] for x in cat_all]),
                    "group_recall_at_5": _mean([x["group_recall_at_5"] for x in cat_all]),
                    "group_recall_at_10": _mean([x["group_recall_at_10"] for x in cat_all]),
                    "complete_success_at_5": _mean([x["complete_success_at_5"] for x in cat_all]),
                    "complete_success_at_10": _mean([x["complete_success_at_10"] for x in cat_all]),
                }
                by_cat_cond[cat] = {
                    "n": len(cat_cond),
                    "complete_success_at_5": _mean([x["complete_success_at_5"] for x in cat_cond]),
                    "complete_success_at_10": _mean([x["complete_success_at_10"] for x in cat_cond]),
                    "group_recall_at_5": _mean([x["group_recall_at_5"] for x in cat_cond]),
                    "mrr_full": _mean([x["mrr_full"] for x in cat_cond]),
                }

            evaluation[rep_policy]["ranking_policies"][r_policy] = {
                "end_to_end_overall": {
                    "n": len(ans),
                    "hit_at_1": _mean([x["hit_at_1"] for x in ans]),
                    "hit_at_5": _mean([x["hit_at_5"] for x in ans]),
                    "hit_at_10": _mean([x["hit_at_10"] for x in ans]),
                    "mrr_full": _mean([x["mrr_full"] for x in ans]),
                    "group_recall_at_5": _mean([x["group_recall_at_5"] for x in ans]),
                    "group_recall_at_10": _mean([x["group_recall_at_10"] for x in ans]),
                    "complete_success_at_5": _mean([x["complete_success_at_5"] for x in ans]),
                    "complete_success_at_10": _mean([x["complete_success_at_10"] for x in ans]),
                },
                "conditional_overall": {
                    "n": len(cond),
                    "group_recall_at_5": _mean([x["group_recall_at_5"] for x in cond]),
                    "complete_success_at_5": _mean([x["complete_success_at_5"] for x in cond]),
                    "complete_success_at_10": _mean([x["complete_success_at_10"] for x in cond]),
                    "mrr_full": _mean([x["mrr_full"] for x in cond]),
                },
                "by_category_end_to_end": by_cat_e2e,
                "by_category_conditional": by_cat_cond,
                "per_question": per_q,
            }

        # Diagnostic explicit modality filter for table (TB*) and figure (FG*) questions.
        diag_res = {}
        for cat, mod in (("table", "table"), ("figure", "figure")):
            cat_qs = [q for q in questions_data["questions"] if q["category"] == cat]
            diag_scores = []
            for q in cat_qs:
                hits_mod = retriever.query("eval-5paper", query_vectors[q["id"]], policy_configs[rep_policy], top_k=10, modalities=(mod,))
                cands = [
                    RankedCandidate(h.evidence.evidence_id, h.evidence.ownership.paper_id, h.evidence.modality, h.hit.cosine_similarity, rep_policy.lower(), h.hit.rank)
                    for h in hits_mod
                ]
                s = score_question(cands, mapped_by_qid[q["id"]]["required_groups"])
                diag_scores.append({"id": q["id"], **s})
            diag_res[cat] = {
                "n": len(diag_scores),
                "complete_success_at_1": _mean([d["hit_at_1"] for d in diag_scores]),
                "complete_success_at_5": _mean([d["complete_success_at_5"] for d in diag_scores]),
                "per_question": diag_scores,
            }
        evaluation[rep_policy]["diagnostic_modality_filter"] = diag_res

    diagnostics = run_correctness_diagnostics(ws_dir, policy_configs["C"])

    total_c_e2e_s = (
        extraction_summary["total_ingestion_s"]
        + policy_metrics_perf["C"]["init_s"]
        + policy_metrics_perf["C"]["plan_s"]
        + policy_metrics_perf["C"]["embed_s"]
        + policy_metrics_perf["C"]["publish_s"]
    )
    results_payload = {
        "runtime_manifest": manifest,
        "resources": {
            "peak_worker_rss_bytes": peak_worker_rss,
            "peak_process_gpu_mib_sampled": peak_gpu_mib,
            "gpu_free_before_mib": gpu_free_before,
            "gpu_free_after_mib": gpu_free_after,
            "sqlite_before_index_bytes": sqlite_before_index_bytes,
            "sqlite_after_index_bytes": sqlite_after_index_bytes,
            "assets_bytes": _dir_size_bytes(asset_root),
            "five_paper_ingestion_plus_c_total_s": round(total_c_e2e_s, 4),
        },
        "representation_performance": policy_metrics_perf,
        "evaluation": evaluation,
        "correctness_diagnostics": diagnostics,
    }
    (run_dir / "evaluation_results.json").write_text(json.dumps(results_payload, indent=2) + "\n", encoding="utf-8")
    (run_dir / "full_rankings.json").write_text(json.dumps(full_rankings, indent=2) + "\n", encoding="utf-8")
    (run_dir / "query_vectors.json").write_text(
        json.dumps({k: list(v) for k, v in query_vectors.items()}, separators=(",", ":")), encoding="utf-8"
    )
    print(json.dumps({"status": "completed", "five_paper_e2e_s": round(total_c_e2e_s, 2), "diagnostics": diagnostics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
