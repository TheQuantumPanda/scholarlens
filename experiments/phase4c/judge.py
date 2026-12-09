"""Pure exact ranking and frozen multi-object judgments for Phase 4C."""

import numpy as np


def validate_vector(vector, identity, expected_identity, dims=2048):
    if identity != expected_identity:
        raise ValueError("incompatible vector identity")
    value = np.asarray(vector, dtype=np.float32)
    if value.shape != (dims,) or not np.isfinite(value).all():
        raise ValueError("invalid vector shape or values")
    norm = float(np.linalg.norm(value))
    if norm == 0 or abs(norm - 1.0) > 1e-3:
        raise ValueError("vector must have unit norm")
    return value


def rank(query, rows, identity, expected_identity, mode, category, top_k=5):
    q = validate_vector(query, identity, expected_identity)
    if mode not in {"raw", "filtered", "balanced"} or top_k < 1:
        raise ValueError("invalid ranking request")
    if len({item["id"] for item, _ in rows}) != len(rows):
        raise ValueError("duplicate source objects in index")
    if not rows:
        return []
    values = np.stack([validate_vector(v, identity, expected_identity) for _, v in rows])
    scored = [(item, float(score)) for (item, _), score in zip(rows, values @ q)]
    scored.sort(key=lambda pair: (-pair[1], pair[0]["id"]))
    text = [r for r in scored if r[0]["kind"] == "text"]
    visual = [r for r in scored if r[0]["kind"] != "text"]
    if mode == "raw":
        chosen = scored[:top_k]
    elif mode == "filtered":
        chosen = (text if category in {"text", "cross-paper"} else visual)[:top_k]
    else:
        visual_count = min(2, top_k // 2, len(visual))
        text_count = min(top_k - visual_count, len(text))
        if text_count + visual_count < top_k:
            visual_count = min(top_k - text_count, len(visual))
        chosen = text[:text_count] + visual[:visual_count]
    return [{"id": item["id"], "paper_id": item["paper_id"],
             "page": item["page"], "kind": item["kind"], "score": score}
            for item, score in chosen]


def judge(question, hits):
    if not question.get("required_groups") or any(not g for g in question["required_groups"]):
        raise ValueError("missing relevance evidence")
    positions = {hit["id"]: index + 1 for index, hit in enumerate(hits)}
    ranks = [min((positions.get(evidence, 10**9) for evidence in group), default=10**9)
             for group in question["required_groups"]]
    success = all(value <= len(hits) for value in ranks)
    return {"success": success, "top1": all(value == 1 for value in ranks),
            "matched_groups": sum(value <= len(hits) for value in ranks),
            "total_groups": len(ranks),
            "relevant_ranks": [value if value < 10**9 else None for value in ranks]}
