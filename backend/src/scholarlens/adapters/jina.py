"""Async Jina text embeddings with strict vector and retry boundaries."""

from __future__ import annotations

import asyncio
import math
import os
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx


ENDPOINT = "https://api.jina.ai/v1/embeddings"
V5_TEXT_SMALL = "jina-embeddings-v5-text-small"
V5_TEXT_SMALL_DIMENSIONS = frozenset({32, 64, 128, 256, 512, 1024})


class JinaEmbeddingError(Exception):
    """Safe category for callers; never includes request or response content."""

    def __init__(self, category: str):
        self.category = category
        super().__init__(f"Jina embedding {category}.")


@dataclass(frozen=True)
class JinaEmbeddingConfig:
    api_key: str = field(repr=False)
    model: str = V5_TEXT_SMALL
    dimensions: int = 512
    batch_size: int = 32
    timeout_seconds: float = 30.0
    max_retries: int = 2
    max_retry_delay_seconds: float = 2.0
    max_total_retry_delay_seconds: float = 4.0

    def __post_init__(self) -> None:
        if (not isinstance(self.api_key, str) or not self.api_key.strip()
                or any(not 33 <= ord(character) <= 126 for character in self.api_key)):
            raise ValueError("JINA_API_KEY is required for the embedding adapter")
        if not isinstance(self.model, str) or re.fullmatch(r"[A-Za-z0-9_./-]+", self.model) is None:
            raise ValueError("JINA_EMBEDDING_MODEL must be a valid model identifier")
        if not isinstance(self.dimensions, int) or isinstance(self.dimensions, bool) or not 1 <= self.dimensions <= 1024:
            raise ValueError("JINA_EMBEDDING_DIMENSIONS must be between 1 and 1024")
        if self.model == V5_TEXT_SMALL and self.dimensions not in V5_TEXT_SMALL_DIMENSIONS:
            raise ValueError("JINA_EMBEDDING_DIMENSIONS is unsupported for v5-text-small")
        if not isinstance(self.batch_size, int) or isinstance(self.batch_size, bool) or self.batch_size < 1:
            raise ValueError("JINA_EMBEDDING_BATCH_SIZE must be positive")
        if isinstance(self.timeout_seconds, bool) or not isinstance(self.timeout_seconds, (int, float)) or not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("JINA_EMBEDDING_TIMEOUT_SECONDS must be positive and finite")
        if not isinstance(self.max_retries, int) or isinstance(self.max_retries, bool) or not 0 <= self.max_retries <= 5:
            raise ValueError("JINA_EMBEDDING_MAX_RETRIES must be between 0 and 5")
        if (any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
                for value in (self.max_retry_delay_seconds, self.max_total_retry_delay_seconds))):
            raise ValueError("Jina retry delays must be nonnegative and finite")

    @classmethod
    def from_env(cls) -> JinaEmbeddingConfig:
        return cls(
            api_key=os.environ.get("JINA_API_KEY", ""),
            model=os.environ.get("JINA_EMBEDDING_MODEL", V5_TEXT_SMALL),
            dimensions=int(os.environ.get("JINA_EMBEDDING_DIMENSIONS", "512")),
            batch_size=int(os.environ.get("JINA_EMBEDDING_BATCH_SIZE", "32")),
            timeout_seconds=float(os.environ.get("JINA_EMBEDDING_TIMEOUT_SECONDS", "30")),
            max_retries=int(os.environ.get("JINA_EMBEDDING_MAX_RETRIES", "2")),
            max_retry_delay_seconds=float(os.environ.get("JINA_EMBEDDING_MAX_RETRY_DELAY_SECONDS", "2")),
            max_total_retry_delay_seconds=float(os.environ.get("JINA_EMBEDDING_MAX_TOTAL_RETRY_DELAY_SECONDS", "4")),
        )


@dataclass(frozen=True)
class EmbeddingUsage:
    prompt_tokens: int | None
    total_tokens: int | None


def _retry_after_seconds(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            seconds = (when - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


def _usage(payload: dict[str, Any]) -> EmbeddingUsage | None:
    raw = payload.get("usage")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise JinaEmbeddingError("invalid_response")
    values = []
    for key in ("prompt_tokens", "total_tokens"):
        value = raw.get(key)
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
            raise JinaEmbeddingError("invalid_response")
        values.append(value)
    return EmbeddingUsage(*values)


class JinaEmbedder:
    """Sequential batches, shared HTTP client, and all-or-error returned vectors.

    The adapter closes only a client it created. Call ``aclose`` or use ``async
    with`` for owned clients; injected clients remain the caller's responsibility.
    """

    def __init__(
        self, config: JinaEmbeddingConfig | None = None, *,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.config = config or JinaEmbeddingConfig.from_env()
        self._owned_client = client is None
        self._client = client if client is not None else httpx.AsyncClient(
            timeout=self.config.timeout_seconds, limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
        )
        self._sleep = sleep
        self._operation_lock = asyncio.Lock()
        self._closed = False
        self.last_usage: EmbeddingUsage | None = None

    @property
    def model_id(self) -> str:
        """Compatibility identity for current core and future stored vectors."""
        identity = f"jina:{self.config.model}:dim={self.config.dimensions}:float:normalized:truncate=false"
        return identity if self.config.model == V5_TEXT_SMALL else f"{identity}:late_chunking=false"

    @property
    def dimensions(self) -> int:
        return self.config.dimensions

    async def __aenter__(self) -> JinaEmbedder:
        if self._closed:
            raise RuntimeError("Jina embedder is closed")
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        async with self._operation_lock:
            if not self._closed and self._owned_client:
                await self._client.aclose()
            self._closed = True

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts, "retrieval.passage")

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts, "retrieval.query")

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_queries([text]))[0]

    async def _embed(self, texts: Sequence[str], task: str) -> list[list[float]]:
        async with self._operation_lock:
            return await self._embed_serial(texts, task)

    async def _embed_serial(self, texts: Sequence[str], task: str) -> list[list[float]]:
        if self._closed or self._client.is_closed:
            raise JinaEmbeddingError("closed")
        self.last_usage = None
        if isinstance(texts, (str, bytes)):
            raise ValueError("Embedding inputs must be a sequence of text items")
        items = tuple(texts)
        if any(not isinstance(item, str) or not item.strip() for item in items):
            raise ValueError("Embedding inputs must be nonempty text")
        if not items:
            return []
        vectors: list[list[float]] = []
        usages: list[EmbeddingUsage | None] = []
        for start in range(0, len(items), self.config.batch_size):
            batch_vectors, usage = await self._request(items[start:start + self.config.batch_size], task)
            vectors.extend(batch_vectors)
            usages.append(usage)
        if any(usage is not None for usage in usages):
            self.last_usage = EmbeddingUsage(
                sum(usage.prompt_tokens for usage in usages if usage is not None and usage.prompt_tokens is not None)
                if all(usage is not None and usage.prompt_tokens is not None for usage in usages) else None,
                sum(usage.total_tokens for usage in usages if usage is not None and usage.total_tokens is not None)
                if all(usage is not None and usage.total_tokens is not None for usage in usages) else None,
            )
        return vectors

    async def _request(self, inputs: tuple[str, ...], task: str) -> tuple[list[list[float]], EmbeddingUsage | None]:
        body = {
            "model": self.config.model, "dimensions": self.config.dimensions,
            "embedding_type": "float", "normalized": True,
            "truncate": False,
            "task": task, "input": list(inputs),
        }
        if self.config.model != V5_TEXT_SMALL:
            body["late_chunking"] = False
        total_delay = 0.0
        for attempt in range(self.config.max_retries + 1):
            try:
                response = await self._client.post(
                    ENDPOINT, json=body, timeout=self.config.timeout_seconds,
                    follow_redirects=False,
                    headers={"Authorization": f"Bearer {self.config.api_key}", "Accept": "application/json"},
                )
            except httpx.TimeoutException:
                category = "timeout"
                delay = 0.25 * 2**attempt
            except httpx.TransportError:
                category = "network_error"
                delay = 0.25 * 2**attempt
            else:
                if response.status_code == 200:
                    return self._parse(response, len(inputs))
                if response.status_code in (401, 403):
                    raise JinaEmbeddingError("authentication_or_access_denied")
                if response.status_code == 402:
                    raise JinaEmbeddingError("insufficient_balance")
                if response.status_code == 429:
                    category = "rate_limited"
                    delay = _retry_after_seconds(response.headers.get("Retry-After"))
                    if delay is None:
                        delay = 0.25 * 2**attempt
                elif 500 <= response.status_code <= 599:
                    category = "server_error"
                    delay = (_retry_after_seconds(response.headers.get("Retry-After"))
                             if response.status_code == 503 else None)
                    if delay is None:
                        delay = 0.25 * 2**attempt
                else:
                    raise JinaEmbeddingError("request_rejected")
            if (attempt >= self.config.max_retries or delay > self.config.max_retry_delay_seconds
                    or total_delay + delay > self.config.max_total_retry_delay_seconds):
                raise JinaEmbeddingError(category)
            total_delay += delay
            await self._sleep(delay)
        raise JinaEmbeddingError("retry_exhausted")

    def _parse(self, response: httpx.Response, count: int) -> tuple[list[list[float]], EmbeddingUsage | None]:
        try:
            payload = response.json()
        except (ValueError, UnicodeError):
            raise JinaEmbeddingError("invalid_response") from None
        if (not isinstance(payload, dict) or not isinstance(payload.get("data"), list)
                or payload.get("object", "list") != "list"):
            raise JinaEmbeddingError("invalid_response")
        returned_model = payload.get("model")
        allowed_models = {self.config.model}
        if not self.config.model.startswith("jina-ai/"):
            allowed_models.add(f"jina-ai/{self.config.model}")
        if returned_model is not None:
            if not isinstance(returned_model, str):
                raise JinaEmbeddingError("invalid_response")
            if returned_model not in allowed_models:
                raise JinaEmbeddingError("model_mismatch")
        data = payload["data"]
        if len(data) != count:
            raise JinaEmbeddingError("invalid_response")
        ordered: list[list[float] | None] = [None] * count
        for item in data:
            if (not isinstance(item, dict) or item.get("object", "embedding") != "embedding"
                    or not isinstance(item.get("index"), int) or isinstance(item["index"], bool)):
                raise JinaEmbeddingError("invalid_response")
            index = item["index"]
            vector = item.get("embedding")
            if not 0 <= index < count or ordered[index] is not None or not isinstance(vector, list) or len(vector) != self.config.dimensions:
                raise JinaEmbeddingError("invalid_response")
            try:
                valid = all(not isinstance(value, bool) and isinstance(value, (int, float))
                            and math.isfinite(value) for value in vector)
            except OverflowError:
                valid = False
            if not valid:
                raise JinaEmbeddingError("invalid_response")
            values = [float(value) for value in vector]
            norm = math.hypot(*values)
            if not math.isfinite(norm) or norm == 0:
                raise JinaEmbeddingError("invalid_response")
            ordered[index] = values
        if any(vector is None for vector in ordered):
            raise JinaEmbeddingError("invalid_response")
        return [vector for vector in ordered if vector is not None], _usage(payload)
