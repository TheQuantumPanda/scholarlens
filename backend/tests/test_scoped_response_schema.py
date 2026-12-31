import asyncio
import json

import httpx
import pytest

from scholarlens.adapters.groq import GroqClient, GroqConfig
from scholarlens.core.inference import constrain_schema_string_enums


def test_schema_enum_constraints_are_copying_deterministic_and_request_scoped():
    source = {"type": "object", "properties": {"paper_ref": {"type": "string"}}}
    first = constrain_schema_string_enums(source, {("properties", "paper_ref"): ("P2", "P1")})
    second = constrain_schema_string_enums(source, {("properties", "paper_ref"): ("P1", "P2")})
    assert first == second
    assert first["properties"]["paper_ref"]["enum"] == ["P1", "P2"]
    assert "enum" not in source["properties"]["paper_ref"]
    other = constrain_schema_string_enums(source, {("properties", "paper_ref"): ("P3",)})
    assert other["properties"]["paper_ref"]["enum"] == ["P3"]
    assert first["properties"]["paper_ref"]["enum"] == ["P1", "P2"]


@pytest.mark.parametrize("constraints", [
    {("properties", "paper_ref"): ()},
    {("properties", "missing"): ("P1",)},
    {("properties", "paper_ref"): ("P1", "P1")},
    {("properties", "paper_ref"): ("",)},
])
def test_schema_enum_constraints_fail_closed(constraints):
    source = {"type": "object", "properties": {"paper_ref": {"type": "string"}}}
    with pytest.raises(ValueError):
        constrain_schema_string_enums(source, constraints)


def test_groq_serialization_keeps_scoped_enum_in_strict_response_format():
    schema = constrain_schema_string_enums(
        {"type": "object", "properties": {"paper_ref": {"type": "string"}},
         "required": ["paper_ref"], "additionalProperties": False},
        {("properties", "paper_ref"): ("P1",)},
    )
    recorded = []

    def handler(request):
        recorded.append(json.loads(request.content))
        return httpx.Response(200, json={"model": "qwen/qwen3.8-27b", "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"paper_ref":"P1"}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}})

    async def run():
        client = GroqClient(GroqConfig(api_key="offline-test-key", model="qwen/qwen3.8-27b",
            reasoning_effort="default", structured_output_mode="strict", max_retries=0,
            max_retry_delay_seconds=0, max_total_retry_delay_seconds=0),
            client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        try:
            await client.generate([{"role": "user", "content": "Use only P1."}], response_schema=schema)
        finally:
            await client.aclose()

    asyncio.run(run())
    wire = recorded[0]["response_format"]["json_schema"]
    assert wire["strict"] is True
    assert wire["schema"]["properties"]["paper_ref"]["enum"] == ["P1"]
