"""Opt-in live Jina compatibility probe using only synthetic text.

Run from backend/: uv run --locked python scripts/smoke_jina_embeddings.py --live
This script is intentionally absent from the normal test suite.
"""

from __future__ import annotations

import argparse
import asyncio
import math

from scholarlens.adapters.jina import JinaEmbedder, JinaEmbeddingConfig


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))


async def run() -> None:
    config = JinaEmbeddingConfig.from_env()
    async with JinaEmbedder(config) as embedder:
        passages = await embedder.embed_documents([
            "Synthetic study: a blue marker was placed on a desk.",
            "Synthetic study: a green marker was placed on a shelf.",
        ])
        passage_usage = embedder.last_usage
        query = await embedder.embed_query("Where was the blue marker placed?")
        query_usage = embedder.last_usage
    vectors = [*passages, query]
    if any(len(vector) != config.dimensions or not all(math.isfinite(x) for x in vector)
           or math.hypot(*vector) == 0 for vector in vectors):
        raise RuntimeError("Live Jina response failed smoke-test vector validation")
    print(f"model_identity={embedder.model_id} dimensions={config.dimensions}")
    print(f"passage_norms={[round(math.hypot(*v), 6) for v in passages]}")
    print(f"query_norm={math.hypot(*query):.6f}")
    print(f"query_to_passage_cosines={[round(cosine(query, v), 6) for v in passages]}")
    print(f"passage_usage={passage_usage} query_usage={query_usage}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Allow the two live Jina embedding requests")
    args = parser.parse_args()
    if not args.live:
        parser.error("Pass --live to authorize this explicit provider check")
    asyncio.run(run())
