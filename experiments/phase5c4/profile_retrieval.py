"""Reproducible retrieval performance profiling for Policy C SQLite index."""
from __future__ import annotations

import array
import hashlib
import json
import math
import operator
import statistics
import struct
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend/src"))

from experiments.phase5c4.protocol import (  # noqa: E402
    PROFILING_REPEATS,
    PROFILING_WARMUP_QUERIES,
    PROTOCOL_ID,
    SCORE_TOLERANCE,
)
from scholarlens.core.retrieval import EmbeddingConfiguration  # noqa: E402
from scholarlens.storage import AssetStore, LocalRepository, SQLiteDatabase  # noqa: E402
from scholarlens.storage.repository import CompletedExtraction  # noqa: E402
from scholarlens.storage.retrieval import SQLiteEvidenceRetriever, _digest, _vector  # noqa: E402

DEFAULT_WORKSPACE = ROOT / "artifacts/phase5c3/run-001/workspace"
DEFAULT_RUN_CONFIG = ROOT / "experiments/phase5c3/run_config.json"
DEFAULT_EXTRACTION_SUMMARY = ROOT / "artifacts/phase5c3/run-001/extraction_summary.json"
DEFAULT_QUERY_VECTORS = ROOT / "artifacts/phase5c3/run-001/query_vectors.json"
DEFAULT_OUT = ROOT / "artifacts/phase5c4/profiling-001/profiling_results.json"


def _load_policy_c_config(
    repo: LocalRepository,
    run_config_path: Path = DEFAULT_RUN_CONFIG,
) -> EmbeddingConfiguration:
    cfg = json.loads(run_config_path.read_text(encoding="utf-8"))
    rt = cfg["runtime"]
    expected_cid = "385c198b9820943d87fd3de3b289e0451cca44a60b1f9021b5b3ffc1034a4713"
    with repo.database.transaction(immediate=False) as db:
        row = db.execute(
            "SELECT runtime_manifest_json FROM retrieval_indexes WHERE config_id=? LIMIT 1",
            (expected_cid,),
        ).fetchone()
    if row is None or row[0] is None:
        raise RuntimeError("Policy C runtime manifest not found in workspace DB")
    manifest = json.loads(row[0])
    identity_data = {
        "packages": manifest["packages"],
        "assets": manifest["asset_sha256"],
        "recipe_id": manifest["recipe_id"],
        "pooling": manifest["pooling"],
    }
    digest = hashlib.sha256(
        json.dumps(identity_data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    preprocessing = (
        f"min_pixels={rt['min_pixels']},"
        f"max_pixels={rt['max_pixels']},"
        f"max_length={rt['max_length']},"
        "patch=16,truncation=False,padding=right"
    )
    instruction = json.dumps(
        {"document": rt["document_instruction"], "query": rt["query_instruction"]},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    config = EmbeddingConfiguration(
        model_id=rt["model_id"],
        revision=rt["revision"],
        runtime=f"qwen-worker|{rt['attention']}|verified={digest}",
        implementation_version=rt["implementation_version"],
        device=cfg["device"],
        quantization=rt["quantization"],
        compute_dtype=rt["compute_dtype"],
        dimension=int(rt["dimension"]),
        normalized=bool(rt["normalized"]),
        preprocessing=preprocessing,
        instruction=instruction,
        pooling=rt["pooling"],
        evidence_representation="canonical-multimodal-v1",
    )
    if config.identity != expected_cid:
        raise RuntimeError(f"Policy C config identity mismatch: {config.identity} != {expected_cid}")
    return config


def _percentiles(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    n = len(ordered)
    if n == 0:
        return {"p50": 0.0, "p95": 0.0, "max": 0.0, "min": 0.0, "mean": 0.0}
    p95_idx = min(n - 1, int(0.95 * (n - 1)))
    return {
        "p50": statistics.median(ordered),
        "p95": ordered[p95_idx],
        "max": ordered[-1],
        "min": ordered[0],
        "mean": statistics.mean(ordered),
    }


def _instrumented_baseline_query(
    repo: LocalRepository,
    workspace_id: str,
    query_vector: list[float],
    config: EmbeddingConfiguration,
    *,
    top_k: int = 5,
) -> tuple[list[tuple[str, float]], dict[str, float]]:
    timings = {
        "sql_row_fetch": 0.0,
        "asset_integrity_validation": 0.0,
        "canonical_collection_restoration": 0.0,
        "evidence_lookup_and_digest": 0.0,
        "vector_decode_and_validate": 0.0,
        "cosine_computation": 0.0,
        "result_sort_and_resolution": 0.0,
    }
    query, query_norm = _vector(query_vector, config)
    sql = (
        "SELECT v.*,i.document_id,i.snapshot_id,d.paper_id "
        "FROM retrieval_vectors v "
        "JOIN retrieval_indexes i USING(workspace_id,index_id) "
        "JOIN documents d ON d.workspace_id=i.workspace_id AND d.document_id=i.document_id "
        "WHERE i.workspace_id=? AND i.config_id=? AND i.dimension=? AND i.state='ready'"
    )
    args = [workspace_id, config.identity, config.dimension]

    completed_by_document: dict[str, CompletedExtraction] = {}
    best: dict[tuple[str, str], tuple[float, str, Any]] = {}

    with repo.database.transaction(immediate=False) as db:
        t0 = time.perf_counter()
        rows = db.execute(sql, args).fetchall()
        timings["sql_row_fetch"] += time.perf_counter() - t0

        for row in rows:
            document_id = row["document_id"]
            if document_id not in completed_by_document:
                t_a = time.perf_counter()
                doc_row = db.execute(
                    "SELECT * FROM documents WHERE workspace_id=? AND document_id=?",
                    (workspace_id, document_id),
                ).fetchone()
                doc = repo._source_document(doc_row)
                repo._verify_source_asset(db, doc)
                timings["asset_integrity_validation"] += time.perf_counter() - t_a

                t_c = time.perf_counter()
                snap_row = db.execute(
                    "SELECT * FROM snapshots WHERE workspace_id=? AND document_id=? AND status='completed' "
                    "ORDER BY completed_at DESC, created_at DESC, snapshot_id DESC LIMIT 1",
                    (workspace_id, document_id),
                ).fetchone()
                snap = repo._snapshot(snap_row)
                completed_by_document[document_id] = CompletedExtraction(snap, repo._load_collection(db, snap))
                timings["canonical_collection_restoration"] += time.perf_counter() - t_c

            completed = completed_by_document[document_id]
            t_l = time.perf_counter()
            item = next((e for e in completed.collection.evidence if e.evidence_id == row["evidence_id"]), None)
            _ = _digest(item)
            timings["evidence_lookup_and_digest"] += time.perf_counter() - t_l

            t_v = time.perf_counter()
            vector, norm = _vector(json.loads(row["vector_json"]), config)
            timings["vector_decode_and_validate"] += time.perf_counter() - t_v

            t_cos = time.perf_counter()
            score = sum(a * b for a, b in zip(query, vector)) / (query_norm * norm)
            timings["cosine_computation"] += time.perf_counter() - t_cos

            key = (document_id, item.evidence_id)
            candidate = (score, row["representation_id"], item)
            previous = best.get(key)
            if previous is None or (-score, candidate[1]) < (-previous[0], previous[1]):
                best[key] = candidate

    t_s = time.perf_counter()
    ordered = sorted(
        best.values(),
        key=lambda value: (-value[0], value[2].ownership.paper_id, value[2].evidence_id, value[1]),
    )[:top_k]
    hits = [(value[2].evidence_id, value[0]) for value in ordered]
    timings["result_sort_and_resolution"] += time.perf_counter() - t_s
    return hits, timings


def _run_opt_dict_lookup(
    repo: LocalRepository,
    workspace_id: str,
    query_vector: list[float],
    config: EmbeddingConfiguration,
    *,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    query, query_norm = _vector(query_vector, config)
    sql = (
        "SELECT v.*,i.document_id,i.snapshot_id,d.paper_id "
        "FROM retrieval_vectors v "
        "JOIN retrieval_indexes i USING(workspace_id,index_id) "
        "JOIN documents d ON d.workspace_id=i.workspace_id AND d.document_id=i.document_id "
        "WHERE i.workspace_id=? AND i.config_id=? AND i.dimension=? AND i.state='ready'"
    )
    evidence_maps: dict[str, dict[str, Any]] = {}
    best: dict[tuple[str, str], tuple[float, str, Any]] = {}
    with repo.database.transaction(immediate=False) as db:
        rows = db.execute(sql, (workspace_id, config.identity, config.dimension)).fetchall()
        for row in rows:
            doc_id = row["document_id"]
            if doc_id not in evidence_maps:
                comp = repo.latest_completed_on(db, workspace_id, doc_id)
                evidence_maps[doc_id] = {e.evidence_id: e for e in comp.collection.evidence}
            item = evidence_maps[doc_id][row["evidence_id"]]
            _ = _digest(item)
            vector, norm = _vector(json.loads(row["vector_json"]), config)
            score = sum(a * b for a, b in zip(query, vector)) / (query_norm * norm)
            key = (doc_id, item.evidence_id)
            cand = (score, row["representation_id"], item)
            prev = best.get(key)
            if prev is None or (-score, cand[1]) < (-prev[0], prev[1]):
                best[key] = cand
    ordered = sorted(
        best.values(),
        key=lambda v: (-v[0], v[2].ownership.paper_id, v[2].evidence_id, v[1]),
    )[:top_k]
    return [(v[2].evidence_id, v[0]) for v in ordered]


def _decode_packed_f32(blob: bytes, dimension: int, normalized: bool) -> tuple[array.array, float]:
    arr = array.array("f")
    arr.frombytes(blob)
    if len(arr) != dimension:
        raise ValueError("vector dimension mismatch")
    norm = math.sqrt(sum(map(operator.mul, arr, arr)))
    if norm == 0 or not math.isfinite(norm):
        raise ValueError("vector must be finite and nonzero")
    if normalized and abs(norm - 1.0) > 1e-5:
        raise ValueError("vector must have unit norm")
    return arr, norm


def run_profiling(
    *,
    workspace_dir: Path = DEFAULT_WORKSPACE,
    run_config_path: Path = DEFAULT_RUN_CONFIG,
    summary_path: Path = DEFAULT_EXTRACTION_SUMMARY,
    query_vectors_path: Path = DEFAULT_QUERY_VECTORS,
    out_path: Path = DEFAULT_OUT,
) -> dict[str, Any]:
    repo = LocalRepository(
        SQLiteDatabase(workspace_dir / "state.sqlite3"),
        AssetStore(workspace_dir / "assets"),
    )
    retriever = SQLiteEvidenceRetriever(repo)
    config = _load_policy_c_config(repo, run_config_path)
    workspace_id = json.loads(summary_path.read_text(encoding="utf-8"))["workspace_id"]
    query_vectors = json.loads(query_vectors_path.read_text(encoding="utf-8"))
    qids = sorted(query_vectors.keys())

    # Warmup
    for qid in qids[:PROFILING_WARMUP_QUERIES]:
        retriever.query(workspace_id, query_vectors[qid], config, top_k=5)

    # 1. Production SQLiteEvidenceRetriever.query baseline
    prod_latencies: list[float] = []
    prod_hits: dict[str, list[tuple[str, float]]] = {}
    for _ in range(PROFILING_REPEATS):
        for qid in qids:
            t0 = time.perf_counter()
            hits = retriever.query(workspace_id, query_vectors[qid], config, top_k=5)
            prod_latencies.append(time.perf_counter() - t0)
            prod_hits[qid] = [(h.hit.evidence_id, h.hit.cosine_similarity) for h in hits]

    # 2. Instrumented 7-stage breakdown (1 full pass over 24 queries)
    stage_samples: dict[str, list[float]] = {
        "sql_row_fetch": [],
        "asset_integrity_validation": [],
        "canonical_collection_restoration": [],
        "evidence_lookup_and_digest": [],
        "vector_decode_and_validate": [],
        "cosine_computation": [],
        "result_sort_and_resolution": [],
        "total_instrumented": [],
    }
    for qid in qids:
        t0 = time.perf_counter()
        _, st = _instrumented_baseline_query(repo, workspace_id, query_vectors[qid], config, top_k=5)
        total = time.perf_counter() - t0
        for k, v in st.items():
            stage_samples[k].append(v)
        stage_samples["total_instrumented"].append(total)

    # 3. Isolated Opt 1: Dict-based canonical evidence lookup (full validation)
    dict_latencies: list[float] = []
    dict_max_diff = 0.0
    dict_parity = True
    for _ in range(PROFILING_REPEATS):
        for qid in qids:
            t0 = time.perf_counter()
            hits = _run_opt_dict_lookup(repo, workspace_id, query_vectors[qid], config, top_k=5)
            dict_latencies.append(time.perf_counter() - t0)
            if [h[0] for h in hits] != [h[0] for h in prod_hits[qid]]:
                dict_parity = False
            for (_, s1), (_, s2) in zip(hits, prod_hits[qid]):
                dict_max_diff = max(dict_max_diff, abs(s1 - s2))

    # Prepare in-memory packed float32 blobs for Opt 2, Opt 3, Opt 4
    with repo.database.transaction(immediate=False) as db:
        raw_rows = db.execute(
            "SELECT v.evidence_id, v.representation_id, v.modality, v.source_content_sha256, "
            "v.vector_json, i.document_id, i.snapshot_id, d.paper_id "
            "FROM retrieval_vectors v "
            "JOIN retrieval_indexes i USING(workspace_id,index_id) "
            "JOIN documents d ON d.workspace_id=i.workspace_id AND d.document_id=i.document_id "
            "WHERE i.workspace_id=? AND i.config_id=? AND i.dimension=? AND i.state='ready'",
            (workspace_id, config.identity, config.dimension),
        ).fetchall()

    packed_blobs: list[bytes] = []
    meta_rows: list[tuple[str, str, str, str, str, str]] = []
    for row in raw_rows:
        vec = json.loads(row["vector_json"])
        packed_blobs.append(struct.pack(f"<{len(vec)}f", *vec))
        meta_rows.append((
            row["document_id"],
            row["evidence_id"],
            row["representation_id"],
            row["modality"],
            row["paper_id"],
            row["source_content_sha256"],
        ))

    # 4. Isolated Opt 2: Full validation + Dict lookup + Packed Float32 decode + map(mul) cosine
    opt_full_val_latencies: list[float] = []
    opt_full_max_diff = 0.0
    opt_full_parity = True
    for _ in range(PROFILING_REPEATS):
        for qid in qids:
            t0 = time.perf_counter()
            q_arr = array.array("f", query_vectors[qid])
            q_norm = math.sqrt(sum(map(operator.mul, q_arr, q_arr)))
            with repo.database.transaction(immediate=False) as db:
                evidence_maps: dict[str, dict[str, Any]] = {}
                for doc_id in {m[0] for m in meta_rows}:
                    comp = repo.latest_completed_on(db, workspace_id, doc_id)
                    evidence_maps[doc_id] = {e.evidence_id: e for e in comp.collection.evidence}
            best_by_key: dict[tuple[str, str], tuple[float, str, str, str]] = {}
            for idx, (doc_id, eid, rep_id, _mod, pid, _sha) in enumerate(meta_rows):
                item = evidence_maps[doc_id][eid]
                _ = _digest(item)
                v_arr, v_norm = _decode_packed_f32(packed_blobs[idx], config.dimension, config.normalized)
                sc = sum(map(operator.mul, q_arr, v_arr)) / (q_norm * v_norm)
                key = (doc_id, eid)
                prev = best_by_key.get(key)
                if prev is None or (-sc, rep_id) < (-prev[0], prev[2]):
                    best_by_key[key] = (sc, pid, rep_id, eid)
            ordered = sorted(best_by_key.values(), key=lambda x: (-x[0], x[1], x[3], x[2]))[:5]
            hits = [(x[3], x[0]) for x in ordered]
            opt_full_val_latencies.append(time.perf_counter() - t0)
            if [h[0] for h in hits] != [h[0] for h in prod_hits[qid]]:
                opt_full_parity = False
            for (_, s1), (_, s2) in zip(hits, prod_hits[qid]):
                opt_full_max_diff = max(opt_full_max_diff, abs(s1 - s2))

    # 5. Computational lower-bound experiment (NO per-query validation/restoration; cached decoded vectors)
    # Explicitly labeled as computational lower-bound, NOT production retrieval latency.
    cached_vecs = [_decode_packed_f32(b, config.dimension, config.normalized) for b in packed_blobs]
    lower_bound_latencies: list[float] = []
    lb_max_diff = 0.0
    lb_parity = True
    for _ in range(PROFILING_REPEATS):
        for qid in qids:
            t0 = time.perf_counter()
            q_arr = array.array("f", query_vectors[qid])
            q_norm = math.sqrt(sum(map(operator.mul, q_arr, q_arr)))
            best_by_key = {}
            for idx, (doc_id, eid, rep_id, _mod, pid, _sha) in enumerate(meta_rows):
                v_arr, v_norm = cached_vecs[idx]
                sc = sum(map(operator.mul, q_arr, v_arr)) / (q_norm * v_norm)
                key = (doc_id, eid)
                prev = best_by_key.get(key)
                if prev is None or (-sc, rep_id) < (-prev[0], prev[2]):
                    best_by_key[key] = (sc, pid, rep_id, eid)
            ordered = sorted(best_by_key.values(), key=lambda x: (-x[0], x[1], x[3], x[2]))[:5]
            hits = [(x[3], x[0]) for x in ordered]
            lower_bound_latencies.append(time.perf_counter() - t0)
            if [h[0] for h in hits] != [h[0] for h in prod_hits[qid]]:
                lb_parity = False
            for (_, s1), (_, s2) in zip(hits, prod_hits[qid]):
                lb_max_diff = max(lb_max_diff, abs(s1 - s2))

    results = {
        "protocol_id": PROTOCOL_ID,
        "corpus_vectors": len(raw_rows),
        "queries_per_pass": len(qids),
        "repeats": PROFILING_REPEATS,
        "total_warm_queries_per_mode": len(qids) * PROFILING_REPEATS,
        "numpy_available_in_backend_env": False,
        "production_baseline": _percentiles(prod_latencies),
        "stage_breakdown_p50_seconds": {k: statistics.median(v) for k, v in stage_samples.items()},
        "optimizations": {
            "dict_lookup_only_full_validation": {
                **_percentiles(dict_latencies),
                "top5_ranking_parity": dict_parity,
                "max_abs_score_diff": dict_max_diff,
                "within_tolerance": dict_max_diff <= SCORE_TOLERANCE,
            },
            "packed_f32_dict_lookup_full_validation": {
                **_percentiles(opt_full_val_latencies),
                "top5_ranking_parity": opt_full_parity,
                "max_abs_score_diff": opt_full_max_diff,
                "within_tolerance": opt_full_max_diff <= SCORE_TOLERANCE,
            },
            "computational_lower_bound_no_validation": {
                "label": "COMPUTATIONAL_LOWER_BOUND_NOT_PRODUCTION_LATENCY",
                **_percentiles(lower_bound_latencies),
                "top5_ranking_parity": lb_parity,
                "max_abs_score_diff": lb_max_diff,
                "within_tolerance": lb_max_diff <= SCORE_TOLERANCE,
            },
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    res = run_profiling()
    print("Production baseline:", res["production_baseline"])
    print("Stage breakdown (p50 s):")
    for k, v in res["stage_breakdown_p50_seconds"].items():
        print(f"  {k:34s}: {v:.4f} s")
    print("Optimizations:")
    for name, data in res["optimizations"].items():
        print(
            f"  {name:40s}: p50={data['p50']:.4f}s p95={data['p95']:.4f}s max={data['max']:.4f}s "
            f"parity={data['top5_ranking_parity']} max_diff={data['max_abs_score_diff']:.2e}"
        )
