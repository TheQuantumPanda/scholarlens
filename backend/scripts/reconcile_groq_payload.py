"""Offline synthetic wire-size comparison; no tokenization or provider access."""

from __future__ import annotations

import asyncio
import json

import httpx

from scholarlens.adapters.groq import GroqClient, GroqConfig
from scholarlens.compat_payload import build_chat_payload
from scholarlens.core.analysis import (
    AnalysisConfig, GROUP_RESEARCH_FRAMING, _grouped_messages,
    estimate_grouped_request_tokens, get_group_response_model,
)
from scholarlens.core.cross_paper import (
    CrossPaperPool, PaperCandidates, CrossPaperResponse, build_cross_paper_messages,
    estimate_cross_paper_tokens,
)
from scholarlens.core.models import RetrievalResult
from scholarlens.core.synthesis import SynthesisResponse, _messages as synthesis_messages, _tokens as synthesis_tokens
from scholarlens.core.verification import (
    ClaimVerification, VerificationEvidence, VerificationResponse, build_verification_messages,
)


def cases():
    a = RetrievalResult(1, "paper-a", "paper-a.pdf", 1, "a:1", "Synthetic passage A.", .1)
    b = RetrievalResult(1, "paper-b", "paper-b.pdf", 2, "b:1", "Synthetic passage B.", .1)
    pool = CrossPaperPool("Compare synthetic methods", (
        PaperCandidates("paper-a", (a,)), PaperCandidates("paper-b", (b,)),
    ), (a, b))
    claim = ClaimVerification("claim-1", "paper-a", "Synthetic passage A.", ("E1",),
                              (VerificationEvidence("E1", a.text),))
    return [
        ("analysis", _grouped_messages((a,), GROUP_RESEARCH_FRAMING),
         get_group_response_model(GROUP_RESEARCH_FRAMING).model_json_schema(),
         lambda messages, model: estimate_grouped_request_tokens(
             messages, get_group_response_model(GROUP_RESEARCH_FRAMING).model_json_schema(),
             model, AnalysisConfig())),
        ("cross_paper", build_cross_paper_messages(pool), CrossPaperResponse.model_json_schema(),
         estimate_cross_paper_tokens),
        ("verification", build_verification_messages((claim,)), VerificationResponse.model_json_schema(),
         None),
        ("synthesis", synthesis_messages(pool), SynthesisResponse.model_json_schema(),
         synthesis_tokens),
    ]


async def main():
    rows = []
    for name, messages, schema, estimator in cases():
        captured = []

        def handle(request):
            captured.append(request)
            model = json.loads(request.content)["model"]
            return httpx.Response(200, json={"model": model, "choices": [{
                "finish_reason": "stop", "message": {"role": "assistant", "content": "synthetic"},
            }]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client = GroqClient(GroqConfig(api_key="synthetic"), client=http)
            await client.generate(messages, response_schema=schema)
        payload = json.loads(captured[0].content)
        historical = build_chat_payload(messages, payload["model"], provider="groq", response_schema=schema)
        rows.append({
            "workflow": name,
            "serialized_http_json_bytes": len(captured[0].content),
            "historical_groq_json_bytes": len(json.dumps(historical).encode("utf-8")),
            "historical_prompt_estimate": estimator(messages, payload["model"]) if estimator else None,
            "max_completion_tokens": payload["max_completion_tokens"],
            "reasoning_effort": payload["reasoning_effort"],
            "structured_output_strict": payload["response_format"]["json_schema"]["strict"],
            "provider_reported_tokens": None,
        })
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
