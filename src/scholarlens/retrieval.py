from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol
from uuid import uuid4

from scholarlens.embeddings import Embedder, MultimodalEmbedder
from scholarlens.models import PageVisual, RetrievalResult, TextChunk


class ChromaCollection(Protocol):
    def add(self, **kwargs: Any) -> None: ...

    def count(self) -> int: ...

    def query(self, **kwargs: Any) -> dict[str, Any]: ...


class ChromaClient(Protocol):
    def create_collection(self, **kwargs: Any) -> ChromaCollection: ...


class SemanticRetriever:
    """Index and retrieve provenance-preserving chunks with transient Chroma."""

    def __init__(
        self,
        embedder: Embedder,
        client: ChromaClient | None = None,
        collection_name: str | None = None,
    ) -> None:
        if client is None:
            import chromadb

            client = chromadb.EphemeralClient()

        self._embedder = embedder
        self._collection = client.create_collection(
            name=collection_name or f"scholarlens-{uuid4().hex}",
            metadata={"hnsw:space": "cosine"},
        )

    def index(self, chunks: Sequence[TextChunk]) -> None:
        if not chunks:
            return

        documents = [chunk.text for chunk in chunks]
        embeddings = self._embedder.embed_documents(documents)
        if len(embeddings) != len(chunks):
            raise ValueError("Embedder returned a different number of embeddings than chunks")

        self._collection.add(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=documents,
            embeddings=embeddings,
            metadatas=[
                {
                    "paper_id": chunk.paper_id,
                    "source_filename": chunk.source_filename,
                    "page_number": chunk.page_number,
                    "chunk_id": chunk.chunk_id,
                }
                for chunk in chunks
            ],
        )

    def query(self, query_text: str, top_k: int = 5) -> list[RetrievalResult]:
        """Global multi-paper retrieval for interactive QA."""
        return self._query(query_text, top_k)

    def query_paper(
        self, paper_id: str, query_text: str, top_k: int = 5
    ) -> list[RetrievalResult]:
        """Retrieve within one paper, filtering before Top-K selection."""
        if not paper_id.strip():
            raise ValueError("paper_id cannot be empty")
        return self._query(query_text, top_k, paper_id=paper_id)

    def _query(
        self, query_text: str, top_k: int, paper_id: str | None = None
    ) -> list[RetrievalResult]:
        normalized_query = query_text.strip()
        if not normalized_query:
            raise ValueError("query_text cannot be empty")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        indexed_count = self._collection.count()
        if indexed_count == 0:
            return []

        raw_results = self._collection.query(
            query_embeddings=[self._embedder.embed_query(normalized_query)],
            n_results=min(top_k, indexed_count),
            include=["documents", "metadatas", "distances"],
            **({"where": {"paper_id": paper_id}} if paper_id is not None else {}),
        )
        results = _convert_query_results(raw_results)
        if paper_id is not None and any(result.paper_id != paper_id for result in results):
            raise ValueError("Paper-scoped retrieval returned evidence from another paper")
        return results


class MultimodalRetriever:
    """Separate experimental Chroma index for multimodal text + page-image retrieval."""

    def __init__(
        self,
        embedder: MultimodalEmbedder,
        client: ChromaClient | None = None,
        collection_name: str | None = None,
    ) -> None:
        backend_name = getattr(embedder, "backend_name", None)
        if backend_name == "bge" or not hasattr(embedder, "embed_images"):
            raise ValueError("MultimodalRetriever requires a multimodal embedder (never mix with BGE)")
        if client is None:
            import chromadb

            client = chromadb.EphemeralClient()

        self._embedder = embedder
        self.backend_name = str(backend_name or "qwen")
        self.model_name = str(getattr(embedder, "model_name", "unknown"))
        self.model_revision = str(getattr(embedder, "resolved_revision", None) or getattr(embedder, "revision", "") or "")
        self.embedding_dimensions = int(getattr(embedder, "embedding_dimensions", 0) or 0)
        self._collection = client.create_collection(
            name=collection_name or f"scholarlens-{self.backend_name}-{uuid4().hex}",
            metadata={
                "hnsw:space": "cosine",
                "embedding_backend": self.backend_name,
                "embedding_model": self.model_name,
                "embedding_revision": self.model_revision,
                "embedding_dims": str(self.embedding_dimensions),
            },
        )
        self._indexed_ids: set[str] = set()
        self._visuals: dict[str, PageVisual] = {}
        self._text_count = 0
        self._visual_count = 0

    def counts(self) -> dict[str, int]:
        return {
            "total": self._collection.count(),
            "text": self._text_count,
            "page_image": self._visual_count,
        }

    def index(self, chunks: Sequence[TextChunk]) -> None:
        self.index_multimodal(chunks, ())

    def index_multimodal(
        self,
        chunks: Sequence[TextChunk],
        visuals: Sequence[PageVisual],
    ) -> tuple[int, int]:
        """Index text chunks and rendered page images without duplicate IDs."""
        new_chunks = [c for c in chunks if c.chunk_id not in self._indexed_ids]
        new_visuals = [v for v in visuals if v.visual_id not in self._indexed_ids]

        added_text = 0
        if new_chunks:
            documents = [chunk.text for chunk in new_chunks]
            embeddings = self._embedder.embed_documents(documents)
            self._validate_embeddings(embeddings, len(new_chunks))
            self._collection.add(
                ids=[chunk.chunk_id for chunk in new_chunks],
                documents=documents,
                embeddings=embeddings,
                metadatas=[
                    {
                        "paper_id": chunk.paper_id,
                        "source_filename": chunk.source_filename,
                        "page_number": chunk.page_number,
                        "chunk_id": chunk.chunk_id,
                        "content_type": "text",
                    }
                    for chunk in new_chunks
                ],
            )
            self._indexed_ids.update(chunk.chunk_id for chunk in new_chunks)
            added_text = len(new_chunks)
            self._text_count += added_text

        added_visuals = 0
        if new_visuals:
            images = [visual.image_bytes for visual in new_visuals]
            embeddings = self._embedder.embed_images(images)
            self._validate_embeddings(embeddings, len(new_visuals))
            self._collection.add(
                ids=[visual.visual_id for visual in new_visuals],
                documents=[visual.description for visual in new_visuals],
                embeddings=embeddings,
                metadatas=[
                    {
                        "paper_id": visual.paper_id,
                        "source_filename": visual.source_filename,
                        "page_number": visual.page_number,
                        "chunk_id": visual.visual_id,
                        "content_type": "page_image",
                        "width": visual.width,
                        "height": visual.height,
                        "dpi": visual.dpi,
                    }
                    for visual in new_visuals
                ],
            )
            for visual in new_visuals:
                self._indexed_ids.add(visual.visual_id)
                self._visuals[visual.visual_id] = visual
            added_visuals = len(new_visuals)
            self._visual_count += added_visuals

        return added_text, added_visuals

    def _validate_embeddings(self, embeddings: Sequence[Sequence[float]], expected_count: int) -> None:
        if len(embeddings) != expected_count:
            raise ValueError("Embedder returned a different number of embeddings than inputs")
        if self.embedding_dimensions and any(len(vec) != self.embedding_dimensions for vec in embeddings):
            raise ValueError(
                f"Embedding dimension mismatch for {self.backend_name} index "
                f"(expected {self.embedding_dimensions})"
            )

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        *,
        content_types: Sequence[str] | None = None,
        balance_modalities: bool = True,
    ) -> list[RetrievalResult]:
        """Global multimodal retrieval across text chunks and page images.

        When both modalities are indexed and content_types is omitted,
        balance_modalities reserves up to floor(top_k / 2) (capped at 2) slots
        for visual page images using a single query embedding, preventing the
        observed text-vs-image cosine distance gap from crowding out figures.
        """
        if (
            balance_modalities
            and content_types is None
            and top_k >= 2
            and self._text_count > 0
            and self._visual_count > 0
        ):
            return self._balanced_query(query_text, top_k)
        return self._query(query_text, top_k, content_types=content_types)

    def _balanced_query(self, query_text: str, top_k: int) -> list[RetrievalResult]:
        normalized_query = query_text.strip()
        if not normalized_query:
            raise ValueError("query_text cannot be empty")
        query_vec = self._embedder.embed_query(normalized_query)
        if self.embedding_dimensions and len(query_vec) != self.embedding_dimensions:
            raise ValueError(
                f"Query embedding dimension mismatch for {self.backend_name} index"
            )

        visual_quota = min(2, top_k // 2, self._visual_count)
        text_quota = min(top_k - visual_quota, self._text_count)
        if text_quota + visual_quota < top_k:
            visual_quota = min(top_k - text_quota, self._visual_count)

        text_hits = self._execute_vector_query(
            query_vec, text_quota, where={"content_type": "text"},
        ) if text_quota > 0 else []
        visual_hits = self._execute_vector_query(
            query_vec, visual_quota, where={"content_type": "page_image"},
        ) if visual_quota > 0 else []

        combined = [*text_hits, *visual_hits]
        return [
            RetrievalResult(
                rank=idx,
                paper_id=item.paper_id,
                source_filename=item.source_filename,
                page_number=item.page_number,
                chunk_id=item.chunk_id,
                text=item.text,
                distance=item.distance,
                content_type=item.content_type,
                image_bytes=item.image_bytes,
            )
            for idx, item in enumerate(combined, start=1)
        ]

    def query_paper(
        self,
        paper_id: str,
        query_text: str,
        top_k: int = 5,
        *,
        content_types: Sequence[str] | None = ("text",),
    ) -> list[RetrievalResult]:
        """Paper-scoped retrieval; defaults to text-only for structured extraction safety."""
        if not paper_id.strip():
            raise ValueError("paper_id cannot be empty")
        return self._query(query_text, top_k, paper_id=paper_id, content_types=content_types)

    def _query(
        self,
        query_text: str,
        top_k: int,
        *,
        paper_id: str | None = None,
        content_types: Sequence[str] | None = None,
    ) -> list[RetrievalResult]:
        normalized_query = query_text.strip()
        if not normalized_query:
            raise ValueError("query_text cannot be empty")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        indexed_count = self._collection.count()
        if indexed_count == 0:
            return []

        clauses: list[dict[str, Any]] = []
        if paper_id is not None:
            clauses.append({"paper_id": paper_id})
        if content_types:
            unique_types = tuple(dict.fromkeys(content_types))
            if len(unique_types) == 1:
                clauses.append({"content_type": unique_types[0]})
            else:
                clauses.append({"content_type": {"$in": list(unique_types)}})

        where: dict[str, Any] | None = None
        if len(clauses) == 1:
            where = clauses[0]
        elif len(clauses) > 1:
            where = {"$and": clauses}

        query_vec = self._embedder.embed_query(normalized_query)
        if self.embedding_dimensions and len(query_vec) != self.embedding_dimensions:
            raise ValueError(
                f"Query embedding dimension mismatch for {self.backend_name} index"
            )

        results = self._execute_vector_query(query_vec, min(top_k, indexed_count), where=where)
        if paper_id is not None and any(result.paper_id != paper_id for result in results):
            raise ValueError("Paper-scoped retrieval returned evidence from another paper")
        return results

    def _execute_vector_query(
        self,
        query_vec: list[float],
        n_results: int,
        *,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        raw_results = self._collection.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
            **({"where": where} if where is not None else {}),
        )
        return _convert_query_results(raw_results, visuals=self._visuals)


def _convert_query_results(
    raw_results: dict[str, Any],
    *,
    visuals: dict[str, PageVisual] | None = None,
) -> list[RetrievalResult]:
    documents = _first_query_values(raw_results, "documents")
    metadatas = _first_query_values(raw_results, "metadatas")
    distances = _first_query_values(raw_results, "distances")

    if not (len(documents) == len(metadatas) == len(distances)):
        raise ValueError("Chroma returned inconsistent result lengths")

    results: list[RetrievalResult] = []
    for rank, (document, metadata, distance) in enumerate(
        zip(documents, metadatas, distances, strict=True),
        start=1,
    ):
        if document is None or metadata is None or distance is None:
            raise ValueError("Chroma returned an incomplete retrieval result")

        chunk_id = str(metadata["chunk_id"])
        content_type = str(metadata.get("content_type") or "text")
        image_bytes = None
        if content_type == "page_image" and visuals is not None:
            visual = visuals.get(chunk_id)
            if visual is not None:
                image_bytes = visual.image_bytes

        results.append(
            RetrievalResult(
                rank=rank,
                paper_id=str(metadata["paper_id"]),
                source_filename=str(metadata["source_filename"]),
                page_number=int(metadata["page_number"]),
                chunk_id=chunk_id,
                text=str(document),
                distance=float(distance),
                content_type=content_type,
                image_bytes=image_bytes,
            )
        )

    return results


def _first_query_values(raw_results: dict[str, Any], key: str) -> list[Any]:
    values = raw_results.get(key)
    if not values:
        return []
    return list(values[0])