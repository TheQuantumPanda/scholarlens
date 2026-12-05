"""V1-style grounded question answering over one retrieval snapshot.

The answer is raw model text, not a semantically verified finding. A later
presentation layer must show the exact supporting retrieval snapshot.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from scholarlens.core.generation import (
    GenerationError, GenerationResult, INSUFFICIENT_EVIDENCE, build_messages,
)
from scholarlens.core.models import RetrievalResult
from scholarlens.core.ports import Embedder, LLMClient, Retriever


async def retrieve_evidence(
    workspace_id: str, question: str, retriever: Retriever, embedder: Embedder,
    *, top_k: int = 5, paper_id: str | None = None,
) -> tuple[RetrievalResult, ...]:
    """Retrieve the V1 Top-K snapshot with explicit V2 workspace scope."""
    if not workspace_id.strip() or not question.strip() or top_k < 1:
        raise ValueError("Workspace, question, and positive Top-K are required")
    if paper_id is not None and not paper_id.strip():
        raise ValueError("paper_id cannot be blank")
    if embedder.model_id != retriever.embedding_model_id:
        raise GenerationError("Query and retrieval embedding models do not match")
    try:
        vector = await embedder.embed_query(question.strip())
        if not vector or not all(math.isfinite(value) for value in vector):
            raise ValueError("Invalid query vector")
        if paper_id is None:
            results = tuple(await retriever.query(
                workspace_id, question, top_k=top_k, query_embedding=vector,
            ))
        else:
            results = tuple(await retriever.query_paper(
                workspace_id, paper_id, question, top_k=top_k,
                query_embedding=vector,
            ))
        if len(results) > top_k or any(
            not math.isfinite(result.distance)
            or (paper_id is not None and result.paper_id != paper_id)
            for result in results
        ):
            raise ValueError("Invalid retrieval result")
        return results
    except Exception:
        raise GenerationError("Could not retrieve question evidence.") from None


async def generate_answer(
    question: str, results: Sequence[RetrievalResult], client: LLMClient,
) -> GenerationResult:
    """Retain V1's raw grounded answer and no-evidence abstention behavior."""
    evidence = tuple(results)
    messages = build_messages(question, evidence)
    if not evidence:
        return GenerationResult(question, INSUFFICIENT_EVIDENCE, None, None, evidence)
    try:
        answer = await client.generate(messages)
    except Exception:
        raise GenerationError("Could not generate an answer.") from None
    return GenerationResult(question, answer, client.model_id, client.provider_id, evidence)


async def ask(
    workspace_id: str, question: str, retriever: Retriever, embedder: Embedder,
    client: LLMClient, *, top_k: int = 5, paper_id: str | None = None,
) -> GenerationResult:
    evidence = await retrieve_evidence(
        workspace_id, question, retriever, embedder, top_k=top_k, paper_id=paper_id,
    )
    return await generate_answer(question, evidence, client)
