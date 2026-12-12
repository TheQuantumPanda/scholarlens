"""Provider-independent asynchronous I/O contracts for future workflows.

Implementations own network/database access. Core transformations remain synchronous.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from scholarlens.core.models import RetrievalResult
from scholarlens.core.inference import PreparedInferenceRequest, ResearchInferenceResponse
from scholarlens.core.accounting import PreparedOutboundPayload, RequestAccounting
from scholarlens.core.research_scheduler import DispatchApproval


class Embedder(Protocol):
    @property
    def model_id(self) -> str: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class Retriever(Protocol):
    """Return ascending cosine distances with original source provenance.

    Scope by workspace (and paper where given) before selecting top_k. Empty
    scopes return []; ranks start at 1. If query_embedding is supplied, use it
    rather than embedding query_text again. The adapter validates its dimensions.
    """

    @property
    def embedding_model_id(self) -> str: ...

    async def query(
        self,
        workspace_id: str,
        query_text: str,
        top_k: int = 5,
        *,
        query_embedding: Sequence[float] | None = None,
    ) -> list[RetrievalResult]: ...

    async def query_paper(
        self,
        workspace_id: str,
        paper_id: str,
        query_text: str,
        top_k: int = 5,
        *,
        query_embedding: Sequence[float] | None = None,
    ) -> list[RetrievalResult]: ...


class LLMClient(Protocol):
    """Return raw content; workflow schemas validate it before use."""

    @property
    def model_id(self) -> str: ...

    @property
    def provider_id(self) -> str: ...

    async def generate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        response_schema: dict[str, object] | None = None,
    ) -> str: ...


class TypedInferenceClient(Protocol):
    """Transport only exact payloads approved by the shared research scheduler."""

    @property
    def model_id(self) -> str: ...

    @property
    def provider_id(self) -> str: ...

    async def generate_typed(self, request: PreparedInferenceRequest, *, payload: PreparedOutboundPayload,
                             accounting: RequestAccounting,
                             approval: DispatchApproval) -> ResearchInferenceResponse: ...
