"""Paired production-path benchmark: v3 baseline vs migrated v4 retrieval."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sqlite3
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend/src"))
sys.path.insert(0, str(ROOT / "experiments/phase5c3"))

from experiments.phase5c3.metrics import RankedCandidate, score_question  # noqa: E402
from scholarlens.core.retrieval import EmbeddingConfiguration, RankingPolicy  # noqa: E402
from scholarlens.storage import SCHEMA_VERSION, AssetStore, LocalRepository, SQLiteDatabase  # noqa: E402
from scholarlens.storage.retrieval import SQLiteEvidenceRetriever, _digest  # noqa: E402

SOURCE_WORKSPACE = ROOT / "artifacts/phase5c3/run-001/workspace"
RUN_CONFIG_PATH = ROOT / "experiments/phase5c3/run_config.json"
SUMMARY_PATH = ROOT / "artifacts/phase5c3/run-001/extraction_summary.json"
QUERY_VECTORS_PATH = ROOT / "artifacts/phase5c3/run-001/query_vectors.json"
QUESTIONS_PATH = ROOT / "experiments/phase5c3/questions.json"
JUDGMENTS_PATH = ROOT / "experiments/phase5c3/retrospective_judgments.json"
OUT_DIR = ROOT / "artifacts/phase5c4b"
POLICY_C_CONFIG_ID = "385c198b9820943d87fd3de3b289e0451cca44a60b1f9021b5b3ffc1034a4713"

WARMUP_QUERIES = 5
REPEATS = 2


def _load_policy_c_config(db_path: Path) -> EmbeddingConfiguration:
    cfg = json.loads(RUN_CONFIG_PATH.read_text(encoding="utf-8"))
    rt = cfg["runtime"]
    with sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True) as db:
        row = db.execute(
            "SELECT runtime_manifest_json FROM retrieval_indexes WHERE config_id=? LIMIT 1",
            (POLICY_C_CONFIG_ID,),
        ).fetchone()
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
    assert config.identity == POLICY_C_CONFIG_ID
    return config


def _percentiles(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    n = len(ordered)
    p95_idx = min(n - 1, int(0.95 * (n - 1)))
    return {
        "p50": statistics.median(ordered),
        "p95": ordered[p95_idx],
        "max": ordered[-1],
        "min": ordered[0],
        "mean": statistics.mean(ordered),
    }


def _v3_validate_vec(values: list[float], config: EmbeddingConfiguration) -> tuple[tuple[float, ...], float]:
    vec = tuple(float(v) for v in values)
    norm = math.sqrt(sum(v * v for v in vec))
    if len(vec) != config.dimension or norm == 0 or not math.isfinite(norm):
        raise ValueError("invalid v3 vector")
    if config.normalized and abs(norm - 1.0) > 1e-5:
        raise ValueError("non-unit v3 vector")
    return vec, norm


def _v3_query(
    repo: LocalRepository,
    workspace_id: str,
    query_vector: list[float],
    config: EmbeddingConfiguration,
    *,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """Exact pre-5C.4B production v3 query path (JSON decode + linear lookup + full validation)."""
    query, query_norm = _v3_validate_vec(query_vector, config)
    sql = (
        "SELECT v.*,i.document_id,i.snapshot_id,d.paper_id "
        "FROM retrieval_vectors v "
        "JOIN retrieval_indexes i USING(workspace_id,index_id) "
        "JOIN documents d ON d.workspace_id=i.workspace_id AND d.document_id=i.document_id "
        "WHERE i.workspace_id=? AND i.config_id=? AND i.dimension=? AND i.state='ready'"
    )
    completed_by_document: dict[str, Any] = {}
    best: dict[tuple[str, str], tuple[float, str, Any]] = {}
    with repo.database.transaction(immediate=False) as db:
        rows = db.execute(sql, (workspace_id, config.identity, config.dimension)).fetchall()
        for row in rows:
            doc_id = row["document_id"]
            if doc_id not in completed_by_document:
                completed_by_document[doc_id] = repo.latest_completed_on(db, workspace_id, doc_id)
            completed = completed_by_document[doc_id]
            if completed.snapshot.snapshot_id != row["snapshot_id"]:
                continue
            item = next((e for e in completed.collection.evidence if e.evidence_id == row["evidence_id"]), None)
            if (
                item is None
                or item.modality != row["modality"]
                or item.ownership.paper_id != row["paper_id"]
                or _digest(item) != row["source_content_sha256"]
            ):
                raise RuntimeError("invalid source binding")
            vector, norm = _v3_validate_vec(json.loads(row["vector_json"]), config)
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


def run_benchmark() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ws_copy = OUT_DIR / "workspace_copy"
    if ws_copy.exists():
        shutil.rmtree(ws_copy)
    shutil.copytree(SOURCE_WORKSPACE, ws_copy)

    db_path = ws_copy / "state.sqlite3"
    assets_path = ws_copy / "assets"
    config = _load_policy_c_config(db_path)
    workspace_id = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))["workspace_id"]
    query_vectors = json.loads(QUERY_VECTORS_PATH.read_text(encoding="utf-8"))
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))["questions"]
    judgments_by_id = {
        q["id"]: q for q in json.loads(JUDGMENTS_PATH.read_text(encoding="utf-8"))["questions"]
    }
    qids = sorted(query_vectors.keys())

    # Inspect v3 sizes before migration
    v3_physical_bytes = db_path.stat().st_size
    with sqlite3.connect(db_path) as conn:
        v3_version = conn.execute("PRAGMA user_version").fetchone()[0]
        v3_logical_bytes = int(
            conn.execute("SELECT coalesce(sum(length(CAST(vector_json AS BLOB))), 0) FROM retrieval_vectors").fetchone()[0]
        )
        v3_vector_count = int(conn.execute("SELECT count(*) FROM retrieval_vectors").fetchone()[0])

    # 1. Measure v3 baseline (do NOT call initialize(), which would migrate)
    v3_repo = LocalRepository(SQLiteDatabase(db_path), AssetStore(assets_path))
    for qid in qids[:WARMUP_QUERIES]:
        _v3_query(v3_repo, workspace_id, query_vectors[qid], config, top_k=5)

    v3_raw_timings: list[dict[str, Any]] = []
    v3_top5: dict[str, list[tuple[str, float]]] = {}
    for rep in range(REPEATS):
        for qid in qids:
            t0 = time.perf_counter()
            hits = _v3_query(v3_repo, workspace_id, query_vectors[qid], config, top_k=5)
            dt = time.perf_counter() - t0
            v3_raw_timings.append({"repeat": rep, "qid": qid, "seconds": dt})
            v3_top5[qid] = hits

    # 2. Run actual production v3 -> v4 migration
    v4_repo = LocalRepository(SQLiteDatabase(db_path), AssetStore(assets_path))
    t_mig0 = time.perf_counter()
    v4_repo.initialize()
    migration_seconds = time.perf_counter() - t_mig0

    v4_physical_bytes = db_path.stat().st_size
    with sqlite3.connect(db_path) as conn:
        v4_version = conn.execute("PRAGMA user_version").fetchone()[0]
        v4_logical_bytes = int(
            conn.execute("SELECT coalesce(sum(length(vector_blob)), 0) FROM retrieval_vectors").fetchone()[0]
        )
        v4_vector_count = int(conn.execute("SELECT count(*) FROM retrieval_vectors").fetchone()[0])
        assert v4_version == SCHEMA_VERSION == 4
        assert v4_vector_count == v3_vector_count

    # 3. Measure migrated v4 production retrieval (raw_cosine, query_aware, paper_scoped)
    retriever = SQLiteEvidenceRetriever(v4_repo)
    q_by_id = {q["id"]: q for q in questions}

    for qid in qids[:WARMUP_QUERIES]:
        retriever.query(workspace_id, query_vectors[qid], config, top_k=5, require_runtime_bound=True)

    modes = (
        ("v4_raw_cosine", RankingPolicy.RAW_COSINE, False),
        ("v4_query_aware", RankingPolicy.QUERY_AWARE, False),
        ("v4_paper_scoped_benchmark_scope", RankingPolicy.PAPER_SCOPED, True),
    )

    mode_results: dict[str, Any] = {}
    for mode_name, policy, use_scope in modes:
        timings: list[dict[str, Any]] = []
        top5_hits: dict[str, list[tuple[str, float]]] = {}
        for rep in range(REPEATS):
            for qid in qids:
                q_obj = q_by_id[qid]
                scope = tuple(q_obj["scope_papers"]) if (use_scope and q_obj.get("scope_papers")) else None
                effective_policy = (
                    RankingPolicy.QUERY_AWARE if (policy == RankingPolicy.PAPER_SCOPED and scope is None) else policy
                )
                t0 = time.perf_counter()
                hits = retriever.query(
                    workspace_id,
                    query_vectors[qid],
                    config,
                    top_k=5,
                    paper_ids=scope,
                    require_runtime_bound=True,
                    ranking_policy=effective_policy,
                    query_text=q_obj["question"],
                )
                dt = time.perf_counter() - t0
                timings.append({"repeat": rep, "qid": qid, "seconds": dt})
                top5_hits[qid] = [(h.hit.evidence_id, h.hit.cosine_similarity) for h in hits]

        # Judgment replay at top_k=5 and top_k=10 (1 pass)
        answerable_scores = []
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for q_obj in questions:
            if not q_obj.get("answerable", False):
                continue
            qid = q_obj["id"]
            scope = tuple(q_obj["scope_papers"]) if (use_scope and q_obj.get("scope_papers")) else None
            h10 = retriever.query(
                workspace_id,
                query_vectors[qid],
                config,
                top_k=10,
                paper_ids=scope,
                require_runtime_bound=True,
                ranking_policy=policy,
                query_text=q_obj["question"],
            )
            h_full = retriever.query(
                workspace_id,
                query_vectors[qid],
                config,
                top_k=2000,
                paper_ids=scope,
                require_runtime_bound=True,
                ranking_policy=policy,
                query_text=q_obj["question"],
            )
            rc_full = [
                RankedCandidate(
                    h.evidence.evidence_id,
                    h.evidence.ownership.paper_id,
                    h.evidence.modality,
                    h.hit.cosine_similarity,
                    "v4",
                    h.hit.rank,
                )
                for h in h_full
            ]
            rc_5 = rc_full[:5]
            rc_10 = [
                RankedCandidate(
                    h.evidence.evidence_id,
                    h.evidence.ownership.paper_id,
                    h.evidence.modality,
                    h.hit.cosine_similarity,
                    "v4",
                    h.hit.rank,
                )
                for h in h10
            ]
            req = [g["alternatives"] for g in judgments_by_id[qid]["groups"]]
            sc = score_question(rc_full, req, top5=rc_5, top10=rc_10)
            answerable_scores.append(sc)
            by_cat[q_obj["category"]].append(sc)

        n_q = len(answerable_scores)
        tg = sum(s["total_groups"] for s in answerable_scores)
        s5 = sum(s["satisfied_groups_5"] for s in answerable_scores)
        mode_results[mode_name] = {
            "latency": _percentiles([t["seconds"] for t in timings]),
            "per_query_timings": timings,
            "judgment_replay": {
                "scope_source": "benchmark_questions_scope_papers" if use_scope else "none",
                "micro_group_recall_at_5": s5 / tg,
                "satisfied_groups_5": s5,
                "total_groups": tg,
                "complete_count_5": int(sum(s["complete_success_at_5"] for s in answerable_scores)),
                "complete_count_10": int(sum(s["complete_success_at_10"] for s in answerable_scores)),
                "mrr_at_10": sum(s["mrr_at_10"] for s in answerable_scores) / n_q,
                "table_complete_5": sum(s["complete_success_at_5"] for s in by_cat["table"]) / len(by_cat["table"]),
                "figure_complete_5": sum(s["complete_success_at_5"] for s in by_cat["figure"]) / len(by_cat["figure"]),
                "cross_paper_complete_5": sum(s["complete_success_at_5"] for s in by_cat["cross-paper"]) / len(by_cat["cross-paper"]),
                "cross_paper_complete_10": sum(s["complete_success_at_10"] for s in by_cat["cross-paper"]) / len(by_cat["cross-paper"]),
            },
        }
        if mode_name == "v4_raw_cosine":
            # Parity check against v3 baseline
            rank_mismatches = []
            max_abs_diff = 0.0
            for qid in qids:
                ids_v3 = [x[0] for x in v3_top5[qid]]
                ids_v4 = [x[0] for x in top5_hits[qid]]
                if ids_v3 != ids_v4:
                    rank_mismatches.append({"qid": qid, "v3": ids_v3, "v4": ids_v4})
                for (_, s3), (_, s4) in zip(v3_top5[qid], top5_hits[qid]):
                    max_abs_diff = max(max_abs_diff, abs(s3 - s4))
            mode_results[mode_name]["parity_vs_v3"] = {
                "exact_top5_id_parity": len(rank_mismatches) == 0,
                "rank_mismatches": rank_mismatches,
                "max_abs_score_diff": max_abs_diff,
            }

    results = {
        "schema_v3_to_v4": {
            "v3_version": v3_version,
            "v4_version": v4_version,
            "migration_seconds": migration_seconds,
            "vector_count": v4_vector_count,
            "v3_logical_vector_json_bytes": v3_logical_bytes,
            "v4_logical_vector_blob_bytes": v4_logical_bytes,
            "v3_physical_db_bytes": v3_physical_bytes,
            "v4_physical_db_bytes": v4_physical_bytes,
        },
        "v3_baseline": {
            "latency": _percentiles([t["seconds"] for t in v3_raw_timings]),
            "per_query_timings": v3_raw_timings,
        },
        "v4_modes": mode_results,
    }
    (OUT_DIR / "benchmark_results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return results


if __name__ == "__main__":
    res = run_benchmark()
    m = res["schema_v3_to_v4"]
    print(
        f"Migration v{m['v3_version']}->v{m['v4_version']}: {m['migration_seconds']:.3f}s | "
        f"vectors={m['vector_count']} | logical={m['v3_logical_vector_json_bytes']}B -> {m['v4_logical_vector_blob_bytes']}B | "
        f"physical={m['v3_physical_db_bytes']}B -> {m['v4_physical_db_bytes']}B"
    )
    print("v3_baseline:", res["v3_baseline"]["latency"])
    for name, data in res["v4_modes"].items():
        print(name, "latency:", data["latency"], "replay:", data["judgment_replay"])
        if "parity_vs_v3" in data:
            print("  parity_vs_v3:", data["parity_vs_v3"])
