"""Qwen transport and probe controls use only deterministic HTTP mocks."""

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import compare_qwen_phase3c2b as comparison_probe
from scripts.compare_qwen_phase3c2b import MODEL, WORKFLOWS, QwenProbeClient, plan
from scripts.phase3c2a_pacing import TokenPacer, estimated_input_tokens
from scholarlens.adapters.groq import GroqClient, GroqConfig, GroqGenerationError
from scholarlens.core.analysis import AnalysisConfig, EXTRACTION_GROUPS, get_group_response_model
from scholarlens.core.comparison import make_analysis_cache_key
from scholarlens.core.generation import GenerationError


KEY = "synthetic-key"
MESSAGES = [{"role": "system", "content": "Use source evidence"},
            {"role": "user", "content": "Synthetic passage"}]


def _response(request, *, content='{"ok":true}', model=None):
    body = json.loads(request.content)
    return httpx.Response(200, json={"model": model or body["model"], "choices": [{
        "index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": content, "reasoning": "not an answer"}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}})


def test_qwen_supported_reasoning_values_and_gpt_defaults_unchanged():
    assert GroqConfig(api_key=KEY).model == "openai/gpt-oss-120b"
    assert GroqConfig(api_key=KEY).reasoning_effort == "low"
    for effort in ("none", "default", "low", "medium", "high"):
        assert GroqConfig(api_key=KEY, model=MODEL, reasoning_effort=effort).reasoning_effort == effort
    for effort in ("none", "default"):
        with pytest.raises(ValueError, match="REASONING_EFFORT"):
            GroqConfig(api_key=KEY, reasoning_effort=effort)
    with pytest.raises(ValueError, match="REASONING_EFFORT"):
        GroqConfig(api_key=KEY, model=MODEL, reasoning_effort="xhigh")
    assert GroqConfig(api_key=KEY, model=MODEL, max_completion_tokens=16384).max_completion_tokens == 16384
    with pytest.raises(ValueError, match="documented Qwen maximum"):
        GroqConfig(api_key=KEY, model=MODEL, max_completion_tokens=16385)


def test_qwen_strict_request_hidden_reasoning_schema_and_response():
    seen = []
    schema = get_group_response_model(EXTRACTION_GROUPS[0]).model_json_schema()
    original = json.dumps(schema, sort_keys=True)

    def handler(request):
        seen.append(json.loads(request.content))
        return _response(request)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            adapter = GroqClient(GroqConfig(api_key=KEY, model=MODEL, reasoning_effort="none"), client=http)
            assert await adapter.generate(MESSAGES, response_schema=schema) == '{"ok":true}'
            assert adapter.last_usage.total_tokens == 25

    asyncio.run(run())
    body = seen[0]
    assert body["model"] == MODEL and body["messages"] == MESSAGES
    assert body["reasoning_effort"] == "none" and body["reasoning_format"] == "hidden"
    assert "include_reasoning" not in body and body["temperature"] == 0.2
    assert body["response_format"]["json_schema"]["strict"] is True
    assert "pattern" not in body["response_format"]["json_schema"]["schema"]["$defs"]["SupportedResponse"]["properties"]["value"]
    assert json.dumps(schema, sort_keys=True) == original


def test_qwen_model_mismatch_fails_and_gpt_payload_remains_unchanged():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return _response(request, model="openai/gpt-oss-120b")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            qwen = GroqClient(GroqConfig(api_key=KEY, model=MODEL), client=http)
            with pytest.raises(GroqGenerationError, match="model_mismatch"):
                await qwen.generate(MESSAGES)
            gpt = GroqClient(GroqConfig(api_key=KEY), client=http)
            assert await gpt.generate(MESSAGES) == '{"ok":true}'

    asyncio.run(run())
    assert bodies[0]["reasoning_format"] == "hidden" and "include_reasoning" not in bodies[0]
    assert bodies[1]["include_reasoning"] is False and "reasoning_format" not in bodies[1]


def test_qwen_cache_identity_and_analysis_key_distinguish_models_and_efforts():
    gpt = GroqClient(GroqConfig(api_key=KEY))
    qwen_none = GroqClient(GroqConfig(api_key=KEY, model=MODEL, reasoning_effort="none"))
    qwen_low = GroqClient(GroqConfig(api_key=KEY, model=MODEL, reasoning_effort="low"))
    assert len({gpt.cache_identity, qwen_none.cache_identity, qwen_low.cache_identity}) == 3
    assert make_analysis_cache_key("w", "p", ("sig",), "embed", gpt, AnalysisConfig()).generation_config_id != make_analysis_cache_key("w", "p", ("sig",), "embed", qwen_none, AnalysisConfig()).generation_config_id


def test_probe_plan_selectable_workflows_same_fixture_and_bounded_allocations():
    all_plan = plan([])
    assert tuple(all_plan["workflows"]) == WORKFLOWS
    assert all_plan["max_requests"] == 4
    assert all_plan["maximum_completion_allocation"] == 8192
    assert all_plan["max_retries"] == 0 and all_plan["operating_tpm"] == 6000
    assert all(value["message_bytes"] + value["original_schema_bytes"] < 12000
               for value in all_plan["measurements"].values())
    assert plan(["technical_approach"])["max_requests"] == 1
    assert plan(["cross_paper"])["max_requests"] == 2


def test_reconciled_pacing_uses_metered_output_but_keeps_missing_usage_reservation():
    async def run():
        time = [0.0]
        waits = []

        async def sleep(seconds):
            waits.append(seconds)
            time[0] += seconds

        pacer = TokenPacer(now=lambda: time[0], sleep=sleep)
        messages = [{"role": "user", "content": "synthetic" * 100}]
        estimated = estimated_input_tokens(messages, None)
        full = await pacer.reserve(messages, None, 2048)
        pacer.reconcile_last(reported_total=300, estimated_input=estimated)
        assert pacer.reservations[-1][1] == estimated
        await pacer.observe_headers(httpx.Response(200, headers={
            "x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "7000",
            "x-ratelimit-reset-tokens": "12s"}))
        assert await pacer.reserve(messages, None, 2048) == full
        assert waits == []
        pacer.reconcile_last(reported_total=None, estimated_input=estimated)
        assert pacer.reservations[-1][1] == full

    asyncio.run(run())


def test_probe_guard_blocks_oversized_input_before_http():
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: pytest.fail("unexpected HTTP"))) as http:
            adapter = GroqClient(replace(GroqConfig(api_key=KEY, model=MODEL), max_retries=0), client=http)
            client = QwenProbeClient(adapter, TokenPacer(), 1)
            with pytest.raises(RuntimeError, match="input byte cap"):
                await client.generate([{"role": "user", "content": "x" * 12001}])
            assert client.calls == 0

    asyncio.run(run())


def test_application_rejection_does_not_block_independent_selected_workflows(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("GROQ_REASONING_EFFORT", "low")
    monkeypatch.setattr(comparison_probe, "ARTIFACTS", tmp_path)
    called = []

    async def fake_workflow(name, _client):
        called.append(name)
        if name == "cross_paper":
            raise GenerationError("Synthetic application rejection")
        return {"synthetic": name}

    monkeypatch.setattr(comparison_probe, "_run_workflow", fake_workflow)
    path = asyncio.run(comparison_probe.run_live([]))
    report = json.loads(path.read_text())
    assert called == list(WORKFLOWS)
    assert report["workflows"]["cross_paper"]["status"] == "application_rejected"
    assert report["workflows"]["technical_approach"]["status"] == "application_valid"
    assert report["workflows"]["evaluation_outcomes"]["status"] == "application_valid"
    assert report["request_count"] == 0
    with pytest.raises(RuntimeError, match="already exists"):
        asyncio.run(comparison_probe.run_live([]))
