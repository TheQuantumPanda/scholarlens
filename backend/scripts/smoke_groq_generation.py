"""Explicitly opt-in live Groq compatibility probe using synthetic text only."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import replace
from time import perf_counter

from pydantic import BaseModel, ConfigDict

from scholarlens.adapters.groq import GroqClient, GroqConfig
from scholarlens.core.verification import VerificationResponse


class SmallResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    answer: str


async def run_live() -> None:
    config = replace(GroqConfig.from_env(), max_completion_tokens=512,
                     structured_output_mode="strict", max_retries=0)
    async with GroqClient(config) as client:
        start = perf_counter()
        plain = await client.generate([
            {"role": "system", "content": "Answer only from the supplied synthetic statement."},
            {"role": "user", "content": "Synthetic statement: Sample A has two items. How many items?"},
        ])
        if not plain.strip():
            raise RuntimeError("Empty text completion")
        print(f"text: completed; latency_seconds={perf_counter() - start:.3f}; usage:", client.last_usage)

        start = perf_counter()
        small = await client.generate([
            {"role": "system", "content": "Return the requested JSON from the synthetic statement only."},
            {"role": "user", "content": "Synthetic statement: Sample A has two items. Answer: two."},
        ], response_schema=SmallResponse.model_json_schema())
        SmallResponse.model_validate_json(small)
        print(f"small strict schema: validated; latency_seconds={perf_counter() - start:.3f}; usage:", client.last_usage)

        start = perf_counter()
        representative = await client.generate([
            {"role": "system", "content": "Return one verification decision for the synthetic claim only."},
            {"role": "user", "content": json.dumps({"claim_key": "synthetic-1",
                "claim": "Sample A has two items.", "evidence": "Sample A has two items."})},
        ], response_schema=VerificationResponse.model_json_schema())
        result = VerificationResponse.model_validate_json(representative)
        if len(result.results) != 1 or result.results[0].claim_key != "synthetic-1":
            raise RuntimeError("Unexpected verification response shape")
        print(f"verification schema: validated; latency_seconds={perf_counter() - start:.3f}; usage:", client.last_usage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Make three real Groq requests with no automatic retries")
    args = parser.parse_args()
    if not args.live:
        parser.error("Pass --live after separate authorization to make provider requests")
    asyncio.run(run_live())


if __name__ == "__main__":
    main()
