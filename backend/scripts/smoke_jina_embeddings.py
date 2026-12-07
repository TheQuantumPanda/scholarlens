"""Opt-in live Jina compatibility probe using only synthetic text.

Run from backend/: uv run --locked python scripts/smoke_jina_embeddings.py --live
This script is intentionally absent from the normal test suite.
"""

from __future__ import annotations

import argparse
import asyncio
import math
from dataclasses import replace
from time import perf_counter

from scholarlens.adapters.jina import JinaEmbedder, JinaEmbeddingConfig


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))


async def run() -> None:
    config = replace(JinaEmbeddingConfig.from_env(), max_retries=0)
    async with JinaEmbedder(config) as embedder:
        start = perf_counter()
        passages = await embedder.embed_documents([
            "Synthetic note: a blue marker was placed on a desk.",
            "Synthetic note: rainfall in a distant city measured five millimeters.",
        ])
        passage_latency = perf_counter() - start
        passage_usage = embedder.last_usage
        start = perf_counter()
        query = await embedder.embed_query("Where was the blue marker placed?")
        query_latency = perf_counter() - start
        query_usage = embedder.last_usage
    vectors = [*passages, query]
    if any(len(vector) != config.dimensions or not all(math.isfinite(x) for x in vector)
           or math.hypot(*vector) == 0 for vector in vectors):
        raise RuntimeError("Live Jina response failed smoke-test vector validation")
    if any(not math.isclose(math.hypot(*vector), 1.0, rel_tol=0.01, abs_tol=0.01)
           for vector in vectors):
        raise RuntimeError("Live Jina response was not approximately unit-normalized")
    print(f"model_identity={embedder.model_id} dimensions={config.dimensions}")
    print(f"passage_norms={[round(math.hypot(*v), 6) for v in passages]}")
    print(f"query_norm={math.hypot(*query):.6f}")
    similarities = [cosine(query, v) for v in passages]
    print(f"query_to_passage_cosines={[round(value, 6) for value in similarities]}")
    print(f"synthetic_retrieval_top_passage={1 + max(range(len(similarities)), key=similarities.__getitem__)}")
    print(f"passage_latency_seconds={passage_latency:.3f} query_latency_seconds={query_latency:.3f} operation_latency_seconds={passage_latency + query_latency:.3f}")
    print(f"passage_usage={passage_usage} query_usage={query_usage}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Allow two live Jina embedding requests with no automatic retries")
    args = parser.parse_args()
    if not args.live:
        parser.error("Pass --live to authorize this explicit provider check")
    asyncio.run(run())
