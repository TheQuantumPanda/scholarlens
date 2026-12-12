"""Offline CUDA evaluation of source-preserving contextual passage grouping."""
from __future__ import annotations

import argparse
import array
import json
import math
import operator
import statistics
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend/src"))
sys.path.insert(0, str(ROOT / "experiments/phase5c3"))

from experiments.phase5c3.metrics import (  # noqa: E402
    RankedCandidate,
    detect_mentioned_papers,
    score_question,
)
from experiments.phase5c4.grouping import GroupedPassage, group_completed_extraction  # noqa: E402
from experiments.phase5c4.protocol import (  # noqa: E402
    CUDA_BATCH_SIZE,
    GROUPING_POLICY_PRIMARY,
    GROUPING_POLICY_VARIANT,
    MAX_INFERENCE_WALL_CLOCK_SECONDS,
    PROTOCOL_ID,
    GroupingPolicyConfig,
)
from scholarlens.core.evidence import TextEvidence  # noqa: E402
from scholarlens.core.retrieval import EmbeddingInput  # noqa: E402
from scholarlens.embedding import QwenEmbeddingAdapter, QwenRuntimeConfig  # noqa: E402
from scholarlens.embedding.qwen import _read_proc_rss_bytes  # noqa: E402
from scholarlens.storage import AssetStore, LocalRepository, SQLiteDatabase  # noqa: E402

DEFAULT_WORKSPACE = ROOT / "artifacts/phase5c3/run-001/workspace"
DEFAULT_QUERY_VECTORS = ROOT / "artifacts/phase5c3/run-001/query_vectors.json"
DEFAULT_QUESTIONS = ROOT / "experiments/phase5c3/questions.json"
DEFAULT_JUDGMENTS = ROOT / "experiments/phase5c3/retrospective_judgments.json"
DEFAULT_FULL_RANKINGS = ROOT / "artifacts/phase5c3/run-001/full_rankings.json"
DEFAULT_OUT_DIR = ROOT / "artifacts/phase5c4/grouping-001"
POLICY_C_CONFIG_ID = "385c198b9820943d87fd3de3b289e0451cca44a60b1f9021b5b3ffc1034a4713"


def _cosine(q: array.array, q_norm: float, v: array.array, v_norm: float) -> float:
    return sum(map(operator.mul, q, v)) / (q_norm * v_norm)


def _baseline_budget_stats(
    repo: LocalRepository,
    workspace_id: str,
    full_rankings_c: dict[str, list[dict[str, Any]]],
    questions: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute mean exposed chars and evidence units for Policy C + R3 at top_k=5 and 10."""
    from experiments.phase5c3.metrics import rank_r3

    ev_chars: dict[str, int] = {}
    for doc in repo.list_documents(workspace_id):
        comp = repo.latest_completed(workspace_id, doc.document_id)
        for item in comp.collection.evidence:
            if isinstance(item, TextEvidence):
                ev_chars[item.evidence_id] = len(item.original_text.strip())
            else:
                ev_chars[item.evidence_id] = 0

    chars_5, chars_10 = [], []
    for q in questions:
        if not q.get("answerable", False):
            continue
        cands = [
            RankedCandidate(
                evidence_id=r["evidence_id"],
                paper_id=r["paper_id"],
                modality=r["modality"],
                cosine_similarity=float(r["cosine_similarity"]),
                representation_id=r["representation_id"],
                rank=int(r["rank"]),
            )
            for r in full_rankings_c[q["id"]]
        ]
        r5 = rank_r3(cands, question=q["question"], top_k=5)
        r10 = rank_r3(cands, question=q["question"], top_k=10)
        chars_5.append(sum(ev_chars.get(c.evidence_id, 0) for c in r5))
        chars_10.append(sum(ev_chars.get(c.evidence_id, 0) for c in r10))

    return {
        "mean_chars_at_5": statistics.mean(chars_5),
        "mean_chars_at_10": statistics.mean(chars_10),
        "mean_units_at_5": 5.0,
        "mean_units_at_10": 10.0,
    }


def _rank_units(
    policy_name: str,
    candidates: list[RankedCandidate],
    *,
    question: str,
    scope_papers: list[str],
    top_k: int,
) -> list[RankedCandidate]:
    from experiments.phase5c4.ranking_replay import apply_replay_policy

    return list(
        apply_replay_policy(
            policy_name,
            candidates,
            question=question,
            scope_papers=scope_papers,
            top_k=top_k,
        )
    )


def _evaluate_grouped_policy(
    units: list[dict[str, Any]],
    unit_vectors: list[tuple[array.array, float]],
    query_vectors: dict[str, list[float]],
    questions: list[dict[str, Any]],
    judgments_by_id: dict[str, Any],
    baseline_budget: dict[str, float],
) -> dict[str, Any]:
    """Score grouped index across ranking policies and both fixed-unit & matched budgets."""
    unit_by_id = {u["unit_id"]: u for u in units}
    qids = [q["id"] for q in questions if q.get("answerable", False)]

    # Precompute exact cosine rankings per question and measure retrieval latency
    latencies: list[float] = []
    raw_candidates_by_qid: dict[str, list[RankedCandidate]] = {}
    for qid in qids:
        t0 = time.perf_counter()
        q_arr = array.array("f", query_vectors[qid])
        q_norm = math.sqrt(sum(map(operator.mul, q_arr, q_arr)))
        cands: list[RankedCandidate] = []
        for idx, u in enumerate(units):
            v_arr, v_norm = unit_vectors[idx]
            sc = _cosine(q_arr, q_norm, v_arr, v_norm)
            cands.append(
                RankedCandidate(
                    evidence_id=u["unit_id"],
                    paper_id=u["paper_id"],
                    modality=u["modality"],
                    cosine_similarity=sc,
                    representation_id=u["representation_id"],
                    rank=0,
                )
            )
        cands.sort(key=lambda c: (-c.cosine_similarity, c.paper_id, c.evidence_id, c.representation_id))
        latencies.append(time.perf_counter() - t0)
        raw_candidates_by_qid[qid] = cands

    eval_policies = ("A_C_R1", "B_C_R3", "E_SCOPED_R3_SURFACE", "E_SCOPED_R3_WORKFLOW")
    policy_results: dict[str, Any] = {}

    for rpol in eval_policies:
        per_q: dict[str, Any] = {}
        scores_fixed: list[dict[str, Any]] = []
        scores_orig_eq: list[dict[str, Any]] = []
        scores_char_eq: list[dict[str, Any]] = []
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)

        exposed_units_5, exposed_units_10 = [], []
        exposed_chars_5, exposed_chars_10 = [], []

        for q in questions:
            if not q.get("answerable", False):
                continue
            qid = q["id"]
            req_groups = [g["alternatives"] for g in judgments_by_id[qid]["groups"]]
            cands = raw_candidates_by_qid[qid]
            scope_papers = q.get("scope_papers", [])

            full_ranked = _rank_units(rpol, cands, question=q["question"], scope_papers=scope_papers, top_k=len(cands))
            top5 = _rank_units(rpol, cands, question=q["question"], scope_papers=scope_papers, top_k=5)
            top10 = _rank_units(rpol, cands, question=q["question"], scope_papers=scope_papers, top_k=10)

            # Expand grouped units -> child evidence_ids
            def _expand(ranked_list: list[RankedCandidate]) -> list[RankedCandidate]:
                expanded: list[RankedCandidate] = []
                seen_children: set[str] = set()
                for rc in ranked_list:
                    u = unit_by_id[rc.evidence_id]
                    for cid in u["child_evidence_ids"]:
                        if cid not in seen_children:
                            seen_children.add(cid)
                            expanded.append(
                                RankedCandidate(
                                    evidence_id=cid,
                                    paper_id=rc.paper_id,
                                    modality=rc.modality,
                                    cosine_similarity=rc.cosine_similarity,
                                    representation_id=rc.representation_id,
                                    rank=rc.rank,
                                )
                            )
                return expanded

            exp_full = _expand(full_ranked)
            exp_5 = _expand(top5)
            exp_10 = _expand(top10)

            exposed_units_5.append(len(exp_5))
            exposed_units_10.append(len(exp_10))
            exposed_chars_5.append(sum(unit_by_id[rc.evidence_id]["char_count"] for rc in top5))
            exposed_chars_10.append(sum(unit_by_id[rc.evidence_id]["char_count"] for rc in top10))

            sc_fixed = score_question(exp_full, req_groups, top5=exp_5, top10=exp_10)
            sc_fixed["category"] = q["category"]
            scores_fixed.append(sc_fixed)
            by_cat[q["category"]].append(sc_fixed)

            # Budget-capped: original-evidence-equivalent (<=5 / <=10 child units)
            def _cap_units(ranked_list: list[RankedCandidate], max_units: int) -> list[RankedCandidate]:
                kept: list[RankedCandidate] = []
                used = 0
                for rc in ranked_list:
                    n_ch = len(unit_by_id[rc.evidence_id]["child_evidence_ids"])
                    if kept and used + n_ch > max_units:
                        break
                    kept.append(rc)
                    used += n_ch
                return _expand(kept)

            sc_orig_eq = score_question(
                exp_full,
                req_groups,
                top5=_cap_units(top5, 5),
                top10=_cap_units(top10, 10),
            )
            scores_orig_eq.append(sc_orig_eq)

            # Budget-capped: char-equivalent (<= baseline_c_r3_mean_chars)
            def _cap_chars(ranked_list: list[RankedCandidate], max_chars: float) -> list[RankedCandidate]:
                kept: list[RankedCandidate] = []
                used = 0
                for rc in ranked_list:
                    ch = unit_by_id[rc.evidence_id]["char_count"]
                    if kept and used + ch > max_chars:
                        break
                    kept.append(rc)
                    used += ch
                return _expand(kept)

            sc_char_eq = score_question(
                exp_full,
                req_groups,
                top5=_cap_chars(top5, baseline_budget["mean_chars_at_5"]),
                top10=_cap_chars(top10, baseline_budget["mean_chars_at_10"]),
            )
            scores_char_eq.append(sc_char_eq)
            per_q[qid] = sc_fixed

        def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
            n = len(items)
            tg = sum(s["total_groups"] for s in items)
            s5 = sum(s["satisfied_groups_5"] for s in items)
            s10 = sum(s["satisfied_groups_10"] for s in items)
            return {
                "macro_group_recall_at_5": sum(s["group_recall_at_5"] for s in items) / n,
                "micro_group_recall_at_5": s5 / tg,
                "micro_group_recall_at_10": s10 / tg,
                "satisfied_groups_5": s5,
                "satisfied_groups_10": s10,
                "total_groups": tg,
                "complete_at_5": sum(s["complete_success_at_5"] for s in items) / n,
                "complete_at_10": sum(s["complete_success_at_10"] for s in items) / n,
                "complete_count_5": int(sum(s["complete_success_at_5"] for s in items)),
                "complete_count_10": int(sum(s["complete_success_at_10"] for s in items)),
                "mrr_at_10": sum(s["mrr_at_10"] for s in items) / n,
            }

        cat_summary = {
            cat: {
                "n": len(items),
                "complete_at_5": sum(s["complete_success_at_5"] for s in items) / len(items),
                "complete_at_10": sum(s["complete_success_at_10"] for s in items) / len(items),
                "micro_group_recall_at_5": sum(s["satisfied_groups_5"] for s in items) / sum(s["total_groups"] for s in items),
                "mrr_at_10": sum(s["mrr_at_10"] for s in items) / len(items),
            }
            for cat, items in sorted(by_cat.items())
        }

        policy_results[rpol] = {
            "fixed_unit_budget": _agg(scores_fixed),
            "orig_evidence_equivalent_budget": _agg(scores_orig_eq),
            "char_equivalent_budget": _agg(scores_char_eq),
            "by_category": cat_summary,
            "mean_exposed_child_units_at_5": statistics.mean(exposed_units_5),
            "mean_exposed_child_units_at_10": statistics.mean(exposed_units_10),
            "mean_exposed_chars_at_5": statistics.mean(exposed_chars_5),
            "mean_exposed_chars_at_10": statistics.mean(exposed_chars_10),
            "per_question": per_q,
        }

    return {
        "in_memory_retrieval_latency_p50_s": statistics.median(latencies),
        "in_memory_retrieval_latency_max_s": max(latencies),
        "policies": policy_results,
    }


def run_grouping_experiment(
    *,
    python_executable: Path,
    model_dir: Path,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    repo = LocalRepository(
        SQLiteDatabase(DEFAULT_WORKSPACE / "state.sqlite3"),
        AssetStore(DEFAULT_WORKSPACE / "assets"),
    )
    query_vectors = json.loads(DEFAULT_QUERY_VECTORS.read_text(encoding="utf-8"))
    questions = json.loads(DEFAULT_QUESTIONS.read_text(encoding="utf-8"))["questions"]
    judgments_by_id = {
        q["id"]: q for q in json.loads(DEFAULT_JUDGMENTS.read_text(encoding="utf-8"))["questions"]
    }
    full_rankings_c = json.loads(DEFAULT_FULL_RANKINGS.read_text(encoding="utf-8"))["C"]
    baseline_budget = _baseline_budget_stats(repo, "eval-5paper", full_rankings_c, questions)

    # Load existing Policy C visual vectors (44 items: 19 tables + 25 figures)
    with repo.database.transaction(immediate=False) as db:
        visual_rows = db.execute(
            "SELECT v.evidence_id, v.representation_id, v.modality, v.vector_json, d.paper_id, i.document_id, i.snapshot_id "
            "FROM retrieval_vectors v "
            "JOIN retrieval_indexes i USING(workspace_id,index_id) "
            "JOIN documents d ON d.workspace_id=i.workspace_id AND d.document_id=i.document_id "
            "WHERE i.workspace_id='eval-5paper' AND i.config_id=? AND i.state='ready' AND v.modality IN ('table', 'figure')",
            (POLICY_C_CONFIG_ID,),
        ).fetchall()

    visual_units: list[dict[str, Any]] = []
    visual_vecs: list[tuple[array.array, float]] = []
    for row in visual_rows:
        vec = json.loads(row["vector_json"])
        arr = array.array("f", vec)
        norm = math.sqrt(sum(map(operator.mul, arr, arr)))
        visual_units.append({
            "unit_id": row["evidence_id"],
            "paper_id": row["paper_id"],
            "document_id": row["document_id"],
            "snapshot_id": row["snapshot_id"],
            "modality": row["modality"],
            "representation_id": row["representation_id"],
            "child_evidence_ids": [row["evidence_id"]],
            "char_count": 0,
            "word_count": 0,
        })
        visual_vecs.append((arr, norm))

    # Build grouped passages for both policies before starting GPU worker
    policies_to_run: tuple[GroupingPolicyConfig, ...] = (GROUPING_POLICY_PRIMARY, GROUPING_POLICY_VARIANT)
    grouped_by_policy: dict[str, list[GroupedPassage]] = {}
    for gpol in policies_to_run:
        all_groups: list[GroupedPassage] = []
        for doc in repo.list_documents("eval-5paper"):
            comp = repo.latest_completed("eval-5paper", doc.document_id)
            all_groups.extend(group_completed_extraction(comp, paper_id=doc.paper_id, policy=gpol))
        grouped_by_policy[gpol.policy_id] = all_groups

    # Start Qwen CUDA worker once and embed grouped text passages
    cfg = QwenRuntimeConfig(
        python_executable=python_executable,
        model_dir=model_dir,
        device="cuda",
        evidence_representation="canonical-multimodal-v1",
        max_batch_size=CUDA_BATCH_SIZE,
        startup_timeout_s=120.0,
        request_timeout_s=float(MAX_INFERENCE_WALL_CLOCK_SECONDS),
    )

    peak_worker_rss = 0
    stop_poll = threading.Event()
    experiment_summary: dict[str, Any] = {
        "protocol_id": PROTOCOL_ID,
        "independent_or_held_out": False,
        "reused_visual_vectors": len(visual_units),
        "reused_query_vectors": len(query_vectors),
        "baseline_c_r3_budget": baseline_budget,
        "policies": {},
    }

    t_inf_start = time.perf_counter()
    with QwenEmbeddingAdapter(cfg) as adapter:
        def _poll() -> None:
            nonlocal peak_worker_rss
            while not stop_poll.wait(0.2):
                proc = adapter._process
                if proc is not None and proc.poll() is None:
                    rss = _read_proc_rss_bytes(proc.pid)
                    if rss is not None:
                        peak_worker_rss = max(peak_worker_rss, rss)

        poller = threading.Thread(target=_poll, daemon=True)
        poller.start()
        try:
            t_init0 = time.perf_counter()
            manifest = adapter.ensure_ready()
            init_s = time.perf_counter() - t_init0
            experiment_summary["runtime_manifest"] = {
                "recipe_id": manifest.get("recipe_id"),
                "device": manifest.get("device"),
                "quantization": manifest.get("quantization"),
                "init_seconds": init_s,
            }

            # Cache identical combined_text across G1 and G2 if any singletons match
            text_vec_cache: dict[str, tuple[float, ...]] = {}

            for gpol in policies_to_run:
                groups = grouped_by_policy[gpol.policy_id]
                to_embed: list[EmbeddingInput] = []
                to_embed_indices: list[int] = []
                group_vecs: list[tuple[array.array, float] | None] = [None] * len(groups)

                reused_cnt = 0
                for idx, gp in enumerate(groups):
                    cached = text_vec_cache.get(gp.input_sha256)
                    if cached is not None:
                        arr = array.array("f", cached)
                        norm = math.sqrt(sum(map(operator.mul, arr, arr)))
                        group_vecs[idx] = (arr, norm)
                        reused_cnt += 1
                    else:
                        to_embed.append(
                            EmbeddingInput(
                                evidence_id=gp.group_id,
                                representation_id=f"grouped_text:{gp.input_sha256[:16]}",
                                input_sha256=gp.input_sha256,
                                text=gp.combined_text,
                            )
                        )
                        to_embed_indices.append(idx)

                t_emb0 = time.perf_counter()
                if to_embed:
                    outputs = adapter.embed_inputs(to_embed)
                    for idx, out in zip(to_embed_indices, outputs):
                        gp = groups[idx]
                        text_vec_cache[gp.input_sha256] = out.vector
                        arr = array.array("f", out.vector)
                        norm = math.sqrt(sum(map(operator.mul, arr, arr)))
                        group_vecs[idx] = (arr, norm)
                emb_s = time.perf_counter() - t_emb0

                # Combine grouped text units + reused visual units
                all_units = list(visual_units)
                all_vecs = list(visual_vecs)
                for gp, vec_pair in zip(groups, group_vecs):
                    assert vec_pair is not None
                    all_units.append({
                        "unit_id": gp.group_id,
                        "paper_id": gp.paper_id,
                        "document_id": gp.document_id,
                        "snapshot_id": gp.snapshot_id,
                        "modality": "text",
                        "representation_id": f"grouped_text:{gp.input_sha256[:16]}",
                        "child_evidence_ids": list(gp.child_evidence_ids),
                        "char_count": gp.char_count,
                        "word_count": gp.word_count,
                    })
                    all_vecs.append(vec_pair)

                eval_res = _evaluate_grouped_policy(
                    all_units,
                    all_vecs,
                    query_vectors,
                    questions,
                    judgments_by_id,
                    baseline_budget,
                )

                word_counts = sorted(gp.word_count for gp in groups)
                experiment_summary["policies"][gpol.policy_id] = {
                    "policy_version": gpol.policy_version,
                    "original_text_vectors": 1518,
                    "grouped_text_vectors": len(groups),
                    "total_index_vectors": len(all_units),
                    "freshly_embedded_texts": len(to_embed),
                    "reused_texts": reused_cnt,
                    "embed_seconds": emb_s,
                    "packed_f32_index_bytes": len(all_units) * 2048 * 4,
                    "word_distribution": {
                        "min": word_counts[0],
                        "p50": word_counts[len(word_counts) // 2],
                        "max": word_counts[-1],
                        "mean": statistics.mean(word_counts),
                    },
                    "evaluation": eval_res,
                }
        finally:
            stop_poll.set()
            poller.join(timeout=2.0)

    experiment_summary["total_wall_seconds"] = time.perf_counter() - t_inf_start
    experiment_summary["peak_worker_rss_bytes"] = peak_worker_rss

    (out_dir / "grouping_results.json").write_text(
        json.dumps(experiment_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return experiment_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--python-executable",
        default="/home/mash/Projects/scholarlens/.venv/bin/python",
    )
    parser.add_argument(
        "--model-dir",
        default="/home/mash/.cache/huggingface/hub/models--Qwen--Qwen3-VL-Embedding-2B/snapshots/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
    )
    args = parser.parse_args()
    res = run_grouping_experiment(
        python_executable=Path(args.python_executable),
        model_dir=Path(args.model_dir),
    )
    print(f"Total wall: {res['total_wall_seconds']:.2f}s | Peak RSS: {res['peak_worker_rss_bytes'] / (1024**3):.2f} GiB")
    for gpid, gdata in res["policies"].items():
        print(f"\n=== {gpid}: {gdata['grouped_text_vectors']} text + 44 visual = {gdata['total_index_vectors']} vectors (embed {gdata['embed_seconds']:.2f}s) ===")
        for rpol, rdata in gdata["evaluation"]["policies"].items():
            fx = rdata["fixed_unit_budget"]
            oe = rdata["orig_evidence_equivalent_budget"]
            ce = rdata["char_equivalent_budget"]
            cp = rdata["by_category"]["cross-paper"]
            print(
                f"  {rpol:20s} | Fixed@5 MicroR={fx['satisfied_groups_5']}/{fx['total_groups']} ({fx['micro_group_recall_at_5']:.4f}) "
                f"Comp@5={fx['complete_count_5']}/21 Comp@10={fx['complete_count_10']}/21 CP@10={cp['complete_at_10']:.2f} "
                f"| OrigEq@5={oe['satisfied_groups_5']}/{oe['total_groups']} CharEq@5={ce['satisfied_groups_5']}/{ce['total_groups']}"
            )
