import asyncio
from collections.abc import Sequence

from pydantic import BaseModel

from scholarlens.core.models import RetrievalResult
from scholarlens.core.ports import Embedder, LLMClient, Retriever


class FakeEmbedder:
    model_id = "fake-embeddings"

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(("passage", tuple(texts)))
        return [[1.0, 0.0] for _ in texts]

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(("query_batch", tuple(texts)))
        return [[0.0, 1.0] for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        self.calls.append(("query", (text,)))
        return [0.0, 1.0]


class FakeRetriever:
    """Test double for the intended scope/order contract, not a database test."""

    embedding_model_id = "fake-embeddings"

    def __init__(self) -> None:
        self.seen_embeddings: list[tuple[float, ...] | None] = []
        self.rows = [
            ("other", RetrievalResult(0, "a", "other.pdf", 1, "other", "wrong workspace", 0.01)),
            ("ours", RetrievalResult(0, "a", "a.pdf", 3, "a-3", "same paper", 0.3)),
            ("ours", RetrievalResult(0, "b", "b.pdf", 2, "b-2", "other paper", 0.1)),
            ("ours", RetrievalResult(0, "a", "a.pdf", 1, "a-1", "best same paper", 0.2)),
        ]

    async def query(self, workspace_id: str, query_text: str, top_k: int = 5,
                    *, query_embedding: Sequence[float] | None = None) -> list[RetrievalResult]:
        return await self._select(workspace_id, None, top_k, query_embedding)

    async def query_paper(self, workspace_id: str, paper_id: str, query_text: str,
                          top_k: int = 5, *, query_embedding: Sequence[float] | None = None
                          ) -> list[RetrievalResult]:
        return await self._select(workspace_id, paper_id, top_k, query_embedding)

    async def _select(self, workspace_id: str, paper_id: str | None, top_k: int,
                      embedding: Sequence[float] | None) -> list[RetrievalResult]:
        self.seen_embeddings.append(tuple(embedding) if embedding is not None else None)
        from dataclasses import replace
        scoped = [r for workspace, r in self.rows if workspace == workspace_id
                  and (paper_id is None or r.paper_id == paper_id)]
        return [replace(r, rank=i) for i, r in enumerate(
            sorted(scoped, key=lambda r: r.distance)[:top_k], start=1
        )]


class FakeLLM:
    model_id = "fake-model"
    provider_id = "fake"

    async def generate(self, messages: Sequence[dict[str, str]], *,
                       response_schema: dict[str, object] | None = None) -> str:
        assert response_schema is not None
        assert messages[0]["role"] == "system"
        return '{"answer":"supported"}'


class StructuredAnswer(BaseModel):
    answer: str


def test_embedding_tasks_and_batch_order() -> None:
    async def exercise(embedder: Embedder) -> None:
        assert embedder.model_id == "fake-embeddings"
        assert await embedder.embed_documents(["p1", "p2"]) == [[1.0, 0.0], [1.0, 0.0]]
        assert await embedder.embed_queries(["q1", "q2"]) == [[0.0, 1.0], [0.0, 1.0]]
        assert await embedder.embed_query("q3") == [0.0, 1.0]

    fake = FakeEmbedder()
    asyncio.run(exercise(fake))
    assert fake.calls == [
        ("passage", ("p1", "p2")), ("query_batch", ("q1", "q2")), ("query", ("q3",))
    ]


def test_retrieval_scope_precedes_top_k_and_preserves_distance_and_provenance() -> None:
    async def exercise(retriever: Retriever) -> None:
        selected = await retriever.query_paper("ours", "a", "question", top_k=1,
                                               query_embedding=[0.0, 1.0])
        assert [(r.rank, r.paper_id, r.source_filename, r.page_number, r.chunk_id,
                 r.text, r.distance) for r in selected] == [
            (1, "a", "a.pdf", 1, "a-1", "best same paper", 0.2)
        ]
        all_papers = await retriever.query("ours", "question", top_k=2)
        assert [r.distance for r in all_papers] == [0.1, 0.2]
        assert await retriever.query_paper("ours", "absent", "question") == []

    fake = FakeRetriever()
    asyncio.run(exercise(fake))
    assert fake.seen_embeddings == [(0.0, 1.0), None, None]


def test_structured_generation_contract_keeps_validation_with_caller() -> None:
    async def exercise(client: LLMClient) -> None:
        raw = await client.generate([{"role": "system", "content": "Ground claims"}],
                                    response_schema=StructuredAnswer.model_json_schema())
        assert StructuredAnswer.model_validate_json(raw).answer == "supported"
        assert (client.provider_id, client.model_id) == ("fake", "fake-model")

    asyncio.run(exercise(FakeLLM()))
