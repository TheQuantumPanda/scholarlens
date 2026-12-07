"""HTTPX MockTransport checks; no test in this file can reach Jina."""

import asyncio
import json
import math
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx
import pytest

from scholarlens.adapters.jina import (
    ENDPOINT, EmbeddingUsage, JinaEmbedder, JinaEmbeddingConfig, JinaEmbeddingError,
    _retry_after_seconds,
)
from scholarlens.core.analysis import prepare_query_vectors


KEY = "fixture-key"


def test_v5_default_request_modes_ordering_and_identity():
    seen = []

    def handle(request):
        body = json.loads(request.content)
        seen.append(body)
        data = [{"index": i, "embedding": [float(i + 1)] + [0.0] * 511}
                for i in range(len(body["input"]))]
        return httpx.Response(200, json={"model": "jina-ai/jina-embeddings-v5-text-small",
                                         "data": list(reversed(data))})

    async def run():
        async with client(handle) as http:
            embedder = JinaEmbedder(JinaEmbeddingConfig(api_key=KEY), client=http)
            assert embedder.dimensions == 512
            assert await embedder.embed_documents(["a", "b"]) == [
                [1.0] + [0.0] * 511, [2.0] + [0.0] * 511]
            assert await embedder.embed_queries(["question"]) == [[1.0] + [0.0] * 511]
            assert "jina-embeddings-v5-text-small:dim=512" in embedder.model_id
            assert "late_chunking" not in embedder.model_id
            assert embedder.model_id != JinaEmbedder(config(), client=http).model_id
    asyncio.run(run())
    assert [body["task"] for body in seen] == ["retrieval.passage", "retrieval.query"]
    assert all(body["model"] == "jina-embeddings-v5-text-small"
               and body["dimensions"] == 512 and body["embedding_type"] == "float"
               and body["normalized"] is True and body["truncate"] is False
               and "late_chunking" not in body for body in seen)


@pytest.mark.parametrize("dimensions", [1, 2, 3, 768, 1023])
def test_v5_rejects_unpublished_matryoshka_dimensions(dimensions):
    with pytest.raises(ValueError, match="unsupported for v5-text-small"):
        JinaEmbeddingConfig(api_key=KEY, dimensions=dimensions)


def config(**changes):
    return replace(JinaEmbeddingConfig(api_key=KEY, model="jina-embeddings-v3", dimensions=2), **changes)


def response_for(request, *, reorder=False, usage=True):
    body = json.loads(request.content)
    data = [{"object": "embedding", "index": i, "embedding": [float(i + 1), 1.0]}
            for i in range(len(body["input"]))]
    if reorder:
        data.reverse()
    result = {"object": "list", "model": body["model"], "data": data}
    if usage:
        result["usage"] = {"prompt_tokens": len(data), "total_tokens": len(data)}
    return httpx.Response(200, json=result)


def client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_endpoint_auth_task_modes_model_dimensions_and_usage():
    seen = []

    def handle(request):
        seen.append(request)
        return response_for(request)

    async def run():
        async with client(handle) as http:
            embedder = JinaEmbedder(config(model="jina-embeddings-v3", dimensions=2), client=http)
            assert await embedder.embed_documents(["passage one", "passage two"]) == [[1.0, 1.0], [2.0, 1.0]]
            assert await embedder.embed_queries(["question one", "question two"]) == [[1.0, 1.0], [2.0, 1.0]]
            assert await embedder.embed_query("single question") == [1.0, 1.0]
            assert embedder.last_usage == EmbeddingUsage(1, 1)
    asyncio.run(run())

    assert len(seen) == 3
    for request in seen:
        assert str(request.url) == ENDPOINT and request.method == "POST"
        assert request.headers["Authorization"] == f"Bearer {KEY}"
        assert request.headers["Accept"] == "application/json"
        body = json.loads(request.content)
        assert body["model"] == "jina-embeddings-v3" and body["dimensions"] == 2
        assert body["embedding_type"] == "float" and body["normalized"] is True
        assert body["truncate"] is False and body["late_chunking"] is False
    assert [json.loads(request.content)["task"] for request in seen] == [
        "retrieval.passage", "retrieval.query", "retrieval.query",
    ]


def test_sequential_batches_reordered_indices_and_all_or_error_usage():
    calls = []

    def handle(request):
        calls.append(json.loads(request.content)["input"])
        return response_for(request, reorder=True)

    async def run():
        async with client(handle) as http:
            embedder = JinaEmbedder(config(batch_size=2), client=http)
            vectors = await embedder.embed_documents(["a", "b", "c", "d", "e"])
            assert vectors == [[1.0, 1.0], [2.0, 1.0], [1.0, 1.0], [2.0, 1.0], [1.0, 1.0]]
            assert embedder.last_usage == EmbeddingUsage(5, 5)
    asyncio.run(run())
    assert calls == [["a", "b"], ["c", "d"], ["e"]]


@pytest.mark.parametrize("missing_batch", [1, 2])
def test_usage_is_unknown_when_either_batch_omits_metadata(missing_batch):
    calls = 0

    def handle(request):
        nonlocal calls
        calls += 1
        return response_for(request, usage=calls != missing_batch)

    async def run():
        async with client(handle) as http:
            embedder = JinaEmbedder(config(batch_size=1), client=http)
            assert await embedder.embed_documents(["first", "second"]) == [[1.0, 1.0], [1.0, 1.0]]
            assert embedder.last_usage == EmbeddingUsage(None, None)
    asyncio.run(run())
    assert calls == 2


@pytest.mark.parametrize("missing_metric,expected", [
    ("prompt_tokens", EmbeddingUsage(None, 2)),
    ("total_tokens", EmbeddingUsage(2, None)),
])
def test_usage_metrics_are_aggregated_independently(missing_metric, expected):
    calls = 0

    def handle(request):
        nonlocal calls
        calls += 1
        payload = response_for(request).json()
        if calls == 2:
            del payload["usage"][missing_metric]
        return httpx.Response(200, json=payload)

    async def run():
        async with client(handle) as http:
            embedder = JinaEmbedder(config(batch_size=1), client=http)
            assert await embedder.embed_queries(["first", "second"]) == [[1.0, 1.0], [1.0, 1.0]]
            assert embedder.last_usage == expected
    asyncio.run(run())
    assert calls == 2


def test_no_usage_metadata_preserves_none():
    async def run():
        async with client(lambda request: response_for(request, usage=False)) as http:
            embedder = JinaEmbedder(config(batch_size=1), client=http)
            assert await embedder.embed_documents(["first", "second"]) == [[1.0, 1.0], [1.0, 1.0]]
            assert embedder.last_usage is None
    asyncio.run(run())


def test_shared_adapter_serializes_simultaneous_operations():
    active = 0
    peak = 0

    async def handle(request):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return response_for(request)

    async def run():
        async with client(handle) as http:
            embedder = JinaEmbedder(config(), client=http)
            results = await asyncio.gather(embedder.embed_query("a"), embedder.embed_query("b"))
            assert results == [[1.0, 1.0], [1.0, 1.0]]
    asyncio.run(run())
    assert peak == 1


@pytest.mark.parametrize("mutate", [
    lambda data: data.update(data=None),
    lambda data: data.update(object="unexpected"),
    lambda data: data["data"].pop(),
    lambda data: data["data"].append(data["data"][0]),
    lambda data: data["data"][1].update(index=0),
    lambda data: data["data"][0].update(index=2),
    lambda data: data["data"][0].update(index=True),
    lambda data: data["data"][0].pop("embedding"),
    lambda data: data["data"][0].update(object="unexpected"),
    lambda data: data["data"][0].update(embedding=[1.0]),
    lambda data: data["data"][0].update(embedding="base64"),
    lambda data: data["data"][0].update(embedding=[True, 1]),
    lambda data: data["data"][0].update(embedding=["1", 1]),
    lambda data: data["data"][0].update(embedding=[float("nan"), 1]),
    lambda data: data["data"][0].update(embedding=[float("inf"), 1]),
    lambda data: data["data"][0].update(embedding=[0, 0]),
    lambda data: data.update(model="different-model"),
    lambda data: data.update(usage={"total_tokens": "bad"}),
])
def test_malformed_response_fails_explicitly_without_partial_vectors(mutate):
    def handle(request):
        payload = response_for(request).json()
        mutate(payload)
        # Raw malformed JSON tokens can appear on the wire even though HTTPX's
        # json= helper intentionally refuses to serialize NaN or Infinity.
        return httpx.Response(200, content=json.dumps(payload).encode())

    async def run():
        async with client(handle) as http:
            embedder = JinaEmbedder(config(), client=http)
            with pytest.raises(JinaEmbeddingError) as error:
                await embedder.embed_queries(["a", "b"])
            assert error.value.category in {"invalid_response", "model_mismatch"}
            assert embedder.last_usage is None
    asyncio.run(run())


@pytest.mark.parametrize("returned_model", [[], {}, 123, True])
def test_non_string_returned_model_is_sanitized_invalid_response(returned_model):
    def handle(request):
        payload = response_for(request).json()
        payload["model"] = returned_model
        return httpx.Response(200, json=payload)

    async def run():
        async with client(handle) as http:
            embedder = JinaEmbedder(config(), client=http)
            with pytest.raises(JinaEmbeddingError) as error:
                await embedder.embed_query("private query")
            assert error.value.category == "invalid_response"
            assert "private query" not in str(error.value)
    asyncio.run(run())


@pytest.mark.parametrize("returned_model,expected_category", [
    (None, None),
    ("jina-ai/jina-embeddings-v3", None),
    ("different-model", "model_mismatch"),
])
def test_returned_model_absence_alias_and_mismatch(returned_model, expected_category):
    def handle(request):
        payload = response_for(request).json()
        if returned_model is None:
            del payload["model"]
        else:
            payload["model"] = returned_model
        return httpx.Response(200, json=payload)

    async def run():
        async with client(handle) as http:
            embedder = JinaEmbedder(config(), client=http)
            if expected_category is None:
                assert await embedder.embed_query("text") == [1.0, 1.0]
            else:
                with pytest.raises(JinaEmbeddingError) as error:
                    await embedder.embed_query("text")
                assert error.value.category == expected_category
    asyncio.run(run())


@pytest.mark.parametrize("body", ["not json", "[]", "null", '{"data":{}}'])
def test_invalid_json_or_top_level_type(body):
    async def run():
        async with client(lambda request: httpx.Response(200, text=body)) as http:
            with pytest.raises(JinaEmbeddingError, match="invalid_response"):
                await JinaEmbedder(config(), client=http).embed_query("text")
    asyncio.run(run())


def test_later_batch_failure_returns_no_partial_result_or_usage():
    calls = 0

    def handle(request):
        nonlocal calls
        calls += 1
        return response_for(request) if calls == 1 else httpx.Response(200, json={"data": []})

    async def run():
        async with client(handle) as http:
            embedder = JinaEmbedder(config(batch_size=1), client=http)
            with pytest.raises(JinaEmbeddingError, match="invalid_response"):
                await embedder.embed_documents(["first", "second"])
            assert embedder.last_usage is None
    asyncio.run(run())
    assert calls == 2


def test_empty_input_has_no_transport_and_bad_inputs_fail_locally():
    calls = 0

    def handle(request):
        nonlocal calls
        calls += 1
        return response_for(request)

    async def run():
        async with client(handle) as http:
            embedder = JinaEmbedder(config(), client=http)
            assert await embedder.embed_documents([]) == []
            assert await embedder.embed_queries([]) == []
            assert embedder.last_usage is None
            for items in (["ok", " "], ["ok", 3], "not-a-sequence"):
                with pytest.raises(ValueError):
                    await embedder.embed_documents(items)
    asyncio.run(run())
    assert calls == 0


@pytest.mark.parametrize("status,category", [
    (400, "request_rejected"), (401, "authentication_or_access_denied"),
    (402, "insufficient_balance"), (403, "authentication_or_access_denied"),
    (422, "request_rejected"),
])
def test_permanent_failures_are_not_retried_or_exposed(status, category):
    calls = 0

    def handle(request):
        nonlocal calls
        calls += 1
        return httpx.Response(status, text=f"PRIVATE passage {KEY} Authorization: Bearer {KEY}")

    async def run():
        async with client(handle) as http:
            with pytest.raises(JinaEmbeddingError) as error:
                await JinaEmbedder(config(), client=http).embed_query("PRIVATE question")
            assert error.value.category == category
            assert "PRIVATE" not in str(error.value) and KEY not in str(error.value)
    asyncio.run(run())
    assert calls == 1


def test_rate_limit_and_server_retries_are_bounded_and_respect_retry_after():
    statuses = [httpx.Response(429, headers={"Retry-After": "0.5"}, text="PRIVATE"),
                httpx.Response(503, text="PRIVATE"), None]
    delays = []
    calls = 0

    def handle(request):
        nonlocal calls
        value = statuses[calls]
        calls += 1
        return value if value is not None else response_for(request)

    async def fake_sleep(seconds):
        delays.append(seconds)

    async def run():
        async with client(handle) as http:
            assert await JinaEmbedder(config(), client=http, sleep=fake_sleep).embed_query("text") == [1.0, 1.0]
    asyncio.run(run())
    assert calls == 3 and delays == [0.5, 0.5]


def test_long_retry_after_and_exhaustion_never_spin():
    calls = 0

    def handle(request):
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"Retry-After": "60"})

    async def no_sleep(seconds):
        raise AssertionError("Long Retry-After must not be shortened")

    async def run():
        async with client(handle) as http:
            with pytest.raises(JinaEmbeddingError, match="rate_limited"):
                await JinaEmbedder(config(), client=http, sleep=no_sleep).embed_query("text")
    asyncio.run(run())
    assert calls == 1


@pytest.mark.parametrize("retry_after,expected_delay", [("0.75", 0.75), ("invalid", 0.25)])
def test_server_unavailable_retry_after_or_exponential_fallback(retry_after, expected_delay):
    calls = 0
    delays = []

    def handle(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, headers={"Retry-After": retry_after})
        return response_for(request)

    async def fake_sleep(seconds):
        delays.append(seconds)

    async def run():
        async with client(handle) as http:
            assert await JinaEmbedder(config(), client=http, sleep=fake_sleep).embed_query("text") == [1.0, 1.0]
    asyncio.run(run())
    assert calls == 2 and delays == [expected_delay]


def test_server_unavailable_excessive_retry_after_fails_without_early_retry():
    calls = 0

    def handle(request):
        nonlocal calls
        calls += 1
        return httpx.Response(503, headers={"Retry-After": "60"})

    async def no_sleep(seconds):
        raise AssertionError("Excessive Retry-After must not be shortened")

    async def run():
        async with client(handle) as http:
            with pytest.raises(JinaEmbeddingError) as error:
                await JinaEmbedder(config(), client=http, sleep=no_sleep).embed_query("text")
            assert error.value.category == "server_error"
    asyncio.run(run())
    assert calls == 1


def test_transient_network_and_timeout_retries_then_sanitized_failure():
    calls = 0
    delays = []

    def handle(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectTimeout("PRIVATE question")
        raise httpx.ConnectError("PRIVATE key")

    async def fake_sleep(seconds):
        delays.append(seconds)

    async def run():
        async with client(handle) as http:
            with pytest.raises(JinaEmbeddingError, match="network_error") as error:
                await JinaEmbedder(config(), client=http, sleep=fake_sleep).embed_query("private")
            assert "PRIVATE" not in str(error.value)
    asyncio.run(run())
    assert calls == 3 and delays == [0.25, 0.5]


def test_cancellation_propagates_without_retry():
    calls = 0

    def handle(request):
        nonlocal calls
        calls += 1
        raise asyncio.CancelledError()

    async def run():
        async with client(handle) as http:
            with pytest.raises(asyncio.CancelledError):
                await JinaEmbedder(config(), client=http).embed_query("text")
    asyncio.run(run())
    assert calls == 1


def test_client_ownership_cleanup_and_closed_error():
    async def run():
        async with JinaEmbedder(config()) as owned:
            internal = owned._client
            assert not internal.is_closed
        assert internal.is_closed
        with pytest.raises(JinaEmbeddingError, match="closed"):
            await owned.embed_query("text")

        external = client(response_for)
        adapter = JinaEmbedder(config(), client=external)
        await adapter.aclose()
        assert not external.is_closed
        with pytest.raises(JinaEmbeddingError, match="closed"):
            await adapter.embed_query("text")
        await external.aclose()
    asyncio.run(run())


def test_configuration_identity_and_environment_are_validated(monkeypatch):
    monkeypatch.delenv("JINA_API_KEY", raising=False)
    with pytest.raises(ValueError, match="JINA_API_KEY"):
        JinaEmbedder()
    monkeypatch.setenv("JINA_API_KEY", KEY)
    monkeypatch.setenv("JINA_EMBEDDING_DIMENSIONS", "512")
    cfg = JinaEmbeddingConfig.from_env()
    assert cfg.dimensions == 512 and cfg.batch_size == 32
    assert KEY not in repr(cfg)
    first = JinaEmbedder(config())
    second = JinaEmbedder(config(dimensions=3))
    third = JinaEmbedder(config(model="other-model"))
    assert first.model_id != second.model_id != third.model_id
    assert "jina:" in first.model_id and ":dim=2:" in first.model_id
    async def close():
        await first.aclose(); await second.aclose(); await third.aclose()
    asyncio.run(close())
    for changes in ({"api_key": ""}, {"api_key": "line\nbreak"}, {"model": ""},
                    {"model": "bad:model"},
                    {"dimensions": 0}, {"dimensions": 1025}, {"batch_size": 0},
                    {"timeout_seconds": 0}, {"max_retries": 6},
                    {"max_total_retry_delay_seconds": -1}):
        with pytest.raises(ValueError):
            config(**changes)


def test_retry_after_supports_seconds_and_http_date():
    future = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=2))
    assert _retry_after_seconds("1.5") == 1.5
    assert 0 <= _retry_after_seconds(future) <= 2.1
    assert _retry_after_seconds("nonsense") is None
    assert _retry_after_seconds("-3") == 0


def test_static_research_queries_use_query_mode_in_one_batch():
    seen = []

    def handle(request):
        seen.append(json.loads(request.content))
        return response_for(request)

    async def run():
        async with client(handle) as http:
            embedder = JinaEmbedder(config(batch_size=32), client=http)
            vectors = await prepare_query_vectors(embedder)
            assert len(vectors.queries) == len(vectors.vectors) == 11
            assert vectors.model_id == embedder.model_id
    asyncio.run(run())
    assert len(seen) == 1
    assert seen[0]["task"] == "retrieval.query" and len(seen[0]["input"]) == 11
