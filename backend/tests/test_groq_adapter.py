"""Groq transport contract checks; every request uses HTTPX MockTransport."""

import asyncio
import copy
import json
from dataclasses import replace

import httpx
import pytest

from scholarlens.adapters.groq import (
    ENDPOINT, GroqClient, GroqConfig, GroqGenerationError, GroqUsage,
    _adapt_schema, _retry_after_seconds,
)
from scholarlens.core.analysis import EXTRACTION_GROUPS, get_group_response_model
from scholarlens.core.comparison import make_analysis_cache_key
from scholarlens.core.analysis import AnalysisConfig
from scholarlens.core.cross_paper import CrossPaperResponse
from scholarlens.core.synthesis import SynthesisResponse
from scholarlens.core.verification import VerificationResponse

KEY = "fixture-key"
MESSAGES = [{"role": "system", "content": "Use only evidence"},
            {"role": "user", "content": "PRIVATE passage [E1]"}]
SIMPLE_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}},
                 "required": ["answer"], "additionalProperties": False}


def cfg(**changes):
    return replace(GroqConfig(api_key=KEY), **changes)


def completed(request, *, content="Grounded [E1]", usage=None):
    body = json.loads(request.content)
    return httpx.Response(200, json={"model": body["model"], "choices": [{"index": 0,
        "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        **({"usage": usage} if usage is not None else {})})


def run_with(handler, operation, config=None, sleep=asyncio.sleep):
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            adapter = GroqClient(config or cfg(), client=http, sleep=sleep)
            return await operation(adapter)
    return asyncio.run(run())


def test_plain_text_endpoint_auth_order_evidence_config_and_usage():
    seen = []

    def handle(request):
        seen.append(request)
        return completed(request, usage={"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14})

    async def operation(adapter):
        assert await adapter.generate(MESSAGES) == "Grounded [E1]"
        assert adapter.last_usage == GroqUsage(10, 4, 14)
        assert adapter.provider_id == "groq"
        assert adapter.model_id == "openai/gpt-oss-120b"

    run_with(handle, operation)
    assert len(seen) == 1
    request = seen[0]
    assert request.method == "POST" and str(request.url) == ENDPOINT
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    body = json.loads(request.content)
    assert body["messages"] == MESSAGES
    assert body["temperature"] == .2 and body["max_completion_tokens"] == 4096
    assert body["reasoning_effort"] == "low" and body["include_reasoning"] is False
    assert body["tool_choice"] == "none" and body["stream"] is False
    assert "response_format" not in body and "tools" not in body


def test_strict_schema_unchanged_and_raw_content_returned():
    original = copy.deepcopy(SIMPLE_SCHEMA)
    seen = []

    def handle(request):
        seen.append(json.loads(request.content))
        return completed(request, content='{"answer":"Grounded"}')

    async def operation(adapter):
        assert await adapter.generate(MESSAGES, response_schema=SIMPLE_SCHEMA) == '{"answer":"Grounded"}'
        assert adapter.last_usage is None

    run_with(handle, operation)
    assert SIMPLE_SCHEMA == original
    assert seen[0]["response_format"] == {"type": "json_schema", "json_schema": {
        "name": "scholarlens_response", "strict": True, "schema": SIMPLE_SCHEMA}}


@pytest.mark.parametrize("messages", [[], "text", [{"role": [], "content": "text"}],
    [{"role": "user", "content": " "}], [{"role": "tool", "content": "text"}],
    [{"role": "user", "content": "text", "tools": []}]])
def test_malformed_messages_fail_before_transport(messages):
    def handle(request):
        raise AssertionError("Invalid messages must not reach HTTP")
    async def operation(adapter):
        with pytest.raises(ValueError):
            await adapter.generate(messages)
    run_with(handle, operation)


def test_existing_workflow_schema_compatibility_and_targeted_analysis_adaptation():
    for group in EXTRACTION_GROUPS:
        original = get_group_response_model(group).model_json_schema()
        snapshot = copy.deepcopy(original)
        with pytest.raises(GroqGenerationError, match="unsupported_schema"):
            _adapt_schema(original, strict=True)
        adapted = _adapt_schema(original, strict=True, omit_known_analysis_pattern=True)
        assert adapted["$defs"]["SupportedResponse"]["properties"]["status"]["enum"] == ["supported"]
        assert "pattern" not in adapted["$defs"]["SupportedResponse"]["properties"]["value"]
        assert adapted["$defs"]["SupportedResponse"]["properties"]["evidence_ids"]["minItems"] == 1
        assert adapted["$defs"]["InsufficientResponse"]["properties"]["evidence_ids"]["maxItems"] == 0
        assert "anyOf" in next(iter(adapted["properties"].values()))
        assert adapted["additionalProperties"] is False
        assert adapted["required"] == list(adapted["properties"])
        assert original == snapshot
    for model in (CrossPaperResponse, VerificationResponse, SynthesisResponse):
        schema = model.model_json_schema()
        assert _adapt_schema(schema, strict=True) == schema


def test_compatibility_mode_is_explicit_and_preserves_nullable_vs_missing():
    schema = {"type": "object", "properties": {
        "optional": {"type": "string"}, "nullable": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
        "required": ["nullable"], "additionalProperties": False}
    with pytest.raises(GroqGenerationError, match="unsupported_schema"):
        _adapt_schema(schema, strict=True)
    assert _adapt_schema(schema, strict=False) == schema
    invalid_pattern = copy.deepcopy(schema)
    invalid_pattern["properties"]["optional"]["pattern"] = "x"
    with pytest.raises(GroqGenerationError, match="unsupported_schema"):
        _adapt_schema(invalid_pattern, strict=False)


def test_default_schema_aware_rejects_unknown_regex_and_strict_mode_rejects_analysis_before_http():
    analysis = get_group_response_model(EXTRACTION_GROUPS[0]).model_json_schema()
    unknown = copy.deepcopy(analysis)
    unknown["title"] = "UnknownAnalysis"

    def handle(request):
        raise AssertionError("Unsupported schema must fail before HTTP")

    async def operation(adapter):
        with pytest.raises(GroqGenerationError, match="unsupported_schema"):
            await adapter.generate(MESSAGES, response_schema=unknown)

    run_with(handle, operation)

    async def strict_operation(adapter):
        with pytest.raises(GroqGenerationError, match="unsupported_schema"):
            await adapter.generate(MESSAGES, response_schema=analysis)

    run_with(handle, strict_operation, cfg(structured_output_mode="strict"))


def test_rejected_strict_request_never_falls_back_to_best_effort():
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return httpx.Response(400, text="PRIVATE provider error")

    async def operation(adapter):
        with pytest.raises(GroqGenerationError, match="request_rejected"):
            await adapter.generate(MESSAGES, response_schema=SIMPLE_SCHEMA)

    run_with(handle, operation)
    assert len(requests) == 1
    assert requests[0]["response_format"]["json_schema"]["strict"] is True


@pytest.mark.parametrize("schema", [None, [], {"type": "array"},
    {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
    {"type": "object", "properties": {"x": {"not": {"type": "null"}}},
     "required": ["x"], "additionalProperties": False},
    {"type": "object", "properties": {"x": {"oneOf": [{"type": "string"}, {"type": "null"}]}},
     "required": ["x"], "additionalProperties": False}])
def test_invalid_or_unsupported_schema_never_reaches_transport(schema):
    if schema is None:
        return  # None deliberately means ordinary text generation.
    def handle(request):
        raise AssertionError("Invalid schema must fail locally")

    async def operation(adapter):
        with pytest.raises(GroqGenerationError, match="unsupported_schema"):
            await adapter.generate(MESSAGES, response_schema=schema)

    run_with(handle, operation)


@pytest.mark.parametrize("field,value,category", [
    ("model", [], "invalid_response"), ("model", {}, "invalid_response"),
    ("model", True, "invalid_response"), ("model", "other/model", "model_mismatch"),
    ("choices", [], "invalid_response"), ("choices", [{"message": {}}], "invalid_response"),
    ("finish_reason", "length", "incomplete_response"),
    ("finish_reason", "content_filter", "content_filtered"),
    ("finish_reason", "tool_calls", "invalid_response"),
    ("content", None, "invalid_response"), ("content", "  ", "invalid_response"),
    ("role", "tool", "invalid_response"), ("tool_calls", [{"id": "x"}], "unexpected_tool_call"),
    ("refusal", "Cannot comply", "refused"),
    ("usage", {"prompt_tokens": True}, "invalid_response"),
])
def test_malformed_or_incomplete_response_fails_safely(field, value, category):
    def handle(request):
        payload = completed(request).json()
        if field in {"finish_reason"}:
            payload["choices"][0][field] = value
        elif field in {"content", "role", "tool_calls", "refusal"}:
            payload["choices"][0]["message"][field] = value
        else:
            payload[field] = value
        return httpx.Response(200, json=payload)

    async def operation(adapter):
        with pytest.raises(GroqGenerationError) as error:
            await adapter.generate(MESSAGES)
        assert error.value.category == category
        assert KEY not in str(error.value) and "PRIVATE" not in str(error.value)
        assert adapter.last_usage is None

    run_with(handle, operation)


@pytest.mark.parametrize("raw", ["not json", "[]", "null", "{}"])
def test_invalid_json_and_top_level_response(raw):
    async def operation(adapter):
        with pytest.raises(GroqGenerationError, match="invalid_response"):
            await adapter.generate(MESSAGES)
    run_with(lambda request: httpx.Response(200, text=raw), operation)


def test_missing_usage_metrics_remain_unknown():
    async def operation(adapter):
        assert await adapter.generate(MESSAGES) == "Grounded [E1]"
        assert adapter.last_usage == GroqUsage(3, None, None)
    run_with(lambda request: completed(request, usage={"prompt_tokens": 3}), operation)


@pytest.mark.parametrize("status,category", [(400, "request_rejected"), (401, "authentication_failed"),
    (402, "insufficient_balance"), (403, "access_denied"), (404, "model_unavailable"),
    (422, "request_rejected")])
def test_permanent_failures_are_not_retried_or_leaked(status, category):
    calls = 0
    def handle(request):
        nonlocal calls
        calls += 1
        return httpx.Response(status, text=f"PRIVATE {KEY}")
    async def operation(adapter):
        with pytest.raises(GroqGenerationError) as error:
            await adapter.generate(MESSAGES)
        assert error.value.category == category and KEY not in str(error.value)
    run_with(handle, operation)
    assert calls == 1


def test_rejection_diagnostics_keep_only_sanitized_metadata():
    def handle(_request):
        return httpx.Response(400, headers={
            "x-request-id": "req-synthetic-1",
            "x-ratelimit-limit-tokens": "8000",
            "x-ratelimit-remaining-tokens": "5000",
            "x-ratelimit-reset-tokens": "12s",
            "Authorization": f"Bearer {KEY}",
        }, json={"error": {"message": f"Schema contains PRIVATE passage and {KEY}",
                           "type": "invalid_request_error", "code": "json_schema_error"}})

    async def operation(adapter):
        with pytest.raises(GroqGenerationError) as caught:
            await adapter.generate(MESSAGES, response_schema=SIMPLE_SCHEMA)
        error = caught.value
        assert error.category == "request_rejected"
        assert error.diagnostics == {
            "http_status": 400, "request_id": "req-synthetic-1",
            "rate_headers": {"x-ratelimit-limit-tokens": "8000",
                              "x-ratelimit-remaining-tokens": "5000",
                              "x-ratelimit-reset-tokens": "12s"},
            "provider_type": "invalid_request_error", "provider_code": "json_schema_error",
        }
        assert KEY not in repr(error.diagnostics)
        assert "PRIVATE" not in repr(error.diagnostics)
        assert "message" not in repr(error.diagnostics)

    run_with(handle, operation, cfg(max_retries=0))


@pytest.mark.parametrize("status,header,delay", [(429, "0.5", 0.5), (503, "0.75", .75),
    (503, "invalid", .25)])
def test_retry_after_and_fallback(status, header, delay):
    calls, delays = 0, []
    def handle(request):
        nonlocal calls
        calls += 1
        return httpx.Response(status, headers={"Retry-After": header}) if calls == 1 else completed(request)
    async def sleep(seconds):
        delays.append(seconds)
    run_with(handle, lambda adapter: adapter.generate(MESSAGES), sleep=sleep)
    assert calls == 2 and delays == [delay]


@pytest.mark.parametrize("status,category", [(429, "rate_limited"), (503, "server_error")])
def test_excess_retry_after_fails_instead_of_retrying_early(status, category):
    calls = 0
    def handle(request):
        nonlocal calls
        calls += 1
        return httpx.Response(status, headers={"Retry-After": "60"})
    async def no_sleep(seconds):
        raise AssertionError("Must not shorten requested wait")
    async def operation(adapter):
        with pytest.raises(GroqGenerationError) as error:
            await adapter.generate(MESSAGES)
        assert error.value.category == category
    run_with(handle, operation, sleep=no_sleep)
    assert calls == 1


def test_repeated_rate_limit_and_cumulative_delay_budget():
    calls, delays = 0, []
    def handle(request):
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"Retry-After": "0.75"})
    async def sleep(seconds):
        delays.append(seconds)
    async def operation(adapter):
        with pytest.raises(GroqGenerationError, match="rate_limited"):
            await adapter.generate(MESSAGES)
    run_with(handle, operation, cfg(max_total_retry_delay_seconds=1), sleep=sleep)
    assert calls == 2 and delays == [.75]


def test_permanent_error_after_rate_limit_surfaces_without_more_retries():
    calls = 0
    def handle(request):
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"Retry-After": "0"}) if calls == 1 else httpx.Response(400)
    async def sleep(seconds):
        assert seconds == 0
    async def operation(adapter):
        with pytest.raises(GroqGenerationError, match="request_rejected"):
            await adapter.generate(MESSAGES)
    run_with(handle, operation, sleep=sleep)
    assert calls == 2


def test_timeout_then_network_error_exhaustion_is_sanitized():
    calls, delays = 0, []
    def handle(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectTimeout(f"PRIVATE {KEY}")
        raise httpx.ConnectError("PRIVATE passage")
    async def sleep(seconds):
        delays.append(seconds)
    async def operation(adapter):
        with pytest.raises(GroqGenerationError) as error:
            await adapter.generate(MESSAGES)
        assert error.value.category == "network_error"
        assert KEY not in str(error.value) and "PRIVATE" not in str(error.value)
    run_with(handle, operation, sleep=sleep)
    assert calls == 3 and delays == [.25, .5]


def test_cancellation_and_concurrent_use():
    calls, active, peak = 0, 0, 0
    async def handle(request):
        nonlocal calls, active, peak
        calls += 1
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return completed(request)
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            adapter = GroqClient(cfg(), client=http)
            assert await asyncio.gather(adapter.generate(MESSAGES), adapter.generate(MESSAGES)) == ["Grounded [E1]"] * 2
    asyncio.run(run())
    assert calls == 2 and peak == 1

    async def cancelled(request):
        raise asyncio.CancelledError()
    async def operation(adapter):
        with pytest.raises(asyncio.CancelledError):
            await adapter.generate(MESSAGES)
    run_with(cancelled, operation)


def test_client_lifecycle_missing_key_config_and_cache_identity(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqClient()
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    assert GroqConfig.from_env().model == "openai/gpt-oss-120b"
    assert GroqConfig.from_env().structured_output_mode == "schema_aware"
    assert KEY not in repr(cfg())
    async def run():
        async with GroqClient(cfg()) as owned:
            internal = owned._client
        assert internal.is_closed
        with pytest.raises(GroqGenerationError, match="closed"):
            await owned.generate(MESSAGES)
        external = httpx.AsyncClient(transport=httpx.MockTransport(completed))
        adapter = GroqClient(cfg(), client=external)
        await adapter.aclose()
        assert not external.is_closed
        await external.aclose()
    asyncio.run(run())
    first = GroqClient(cfg())
    second = GroqClient(cfg(temperature=.3))
    assert first.model_id == second.model_id and first.cache_identity != second.cache_identity
    key1 = make_analysis_cache_key("w", "p", ("sig",), "embed", first, AnalysisConfig())
    key2 = make_analysis_cache_key("w", "p", ("sig",), "embed", second, AnalysisConfig())
    assert key1 != key2
    precise_a = GroqClient(cfg(temperature=0.2000001))
    precise_b = GroqClient(cfg(temperature=0.2000002))
    assert precise_a.cache_identity != precise_b.cache_identity
    assert precise_a.model_id == precise_b.model_id
    assert make_analysis_cache_key("w", "p", ("sig",), "embed", precise_a, AnalysisConfig()) != make_analysis_cache_key(
        "w", "p", ("sig",), "embed", precise_b, AnalysisConfig(),
    )
    asyncio.run(first.aclose())
    asyncio.run(second.aclose())
    asyncio.run(precise_a.aclose())
    asyncio.run(precise_b.aclose())


def test_cache_identity_covers_generation_settings_but_not_secrets_or_transport():
    clients = [GroqClient(config) for config in (
        cfg(), cfg(model="openai/gpt-oss-20b"), cfg(temperature=.3),
        cfg(max_completion_tokens=2048), cfg(reasoning_effort="medium"),
        cfg(structured_output_mode="strict"),
    )]
    try:
        assert len({client.cache_identity for client in clients}) == len(clients)
        transport_only = GroqClient(cfg(api_key="different-fixture-key", timeout_seconds=9,
                                        max_retries=0, max_retry_delay_seconds=1))
        try:
            assert transport_only.cache_identity == clients[0].cache_identity
            assert KEY not in clients[0].cache_identity
            assert "different-fixture-key" not in transport_only.cache_identity
        finally:
            asyncio.run(transport_only.aclose())
    finally:
        for client in clients:
            asyncio.run(client.aclose())


@pytest.mark.parametrize("changes", [{"api_key": ""}, {"api_key": "bad\nkey"},
    {"model": "unknown"}, {"model": []}, {"temperature": -1}, {"temperature": float("nan")},
    {"max_completion_tokens": 0}, {"reasoning_effort": "none"},
    {"reasoning_effort": []}, {"structured_output_mode": "automatic"},
    {"structured_output_mode": {}}, {"timeout_seconds": 0},
    {"max_retries": 6}, {"max_retry_delay_seconds": -1}])
def test_invalid_configuration_rejected(changes):
    with pytest.raises(ValueError):
        cfg(**changes)


def test_retry_after_parser():
    assert _retry_after_seconds("1.5") == 1.5
    assert _retry_after_seconds("invalid") is None
    assert _retry_after_seconds("-1") == 0
