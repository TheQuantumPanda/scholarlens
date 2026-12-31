"""Application service connecting canonical evidence, local embedding and SQLite retrieval."""
from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace

from scholarlens.core.models import ResolvedEvidenceHit
from scholarlens.core.retrieval import (EmbeddingConfiguration, EmbeddingOutput, IndexCoverage,
    MultimodalEmbedder, PreparedQueryVector, RankingPolicy)
from scholarlens.embedding.errors import EmbeddingInputValidationError, EmbeddingRuntimeError
from scholarlens.embedding.planning import (DEFAULT_MAX_TEXT_CHARS, POLICY_VERSION,
    SUPPORTED_REPRESENTATION_POLICIES, plan_document_representations)
from scholarlens.storage.repository import LocalRepository
from scholarlens.storage.retrieval import SQLiteEvidenceRetriever


def _validate_output_vector(values: Sequence[float], config: EmbeddingConfiguration) -> tuple[float, ...]:
    if len(values) != config.dimension:
        raise EmbeddingRuntimeError(f"expected dimension {config.dimension}, got {len(values)}")
    vector = tuple(float(v) for v in values)
    if not all(math.isfinite(v) for v in vector):
        raise EmbeddingRuntimeError("embedder returned nonfinite vector")
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0 or not math.isfinite(norm):
        raise EmbeddingRuntimeError("embedder returned zero-norm vector")
    if config.normalized and abs(norm - 1.0) > 1e-5:
        raise EmbeddingRuntimeError(f"embedder output norm {norm} violates unit normalization")
    return vector


@dataclass(frozen=True)
class IndexBuildOutcome:
    """Result of planning, embedding and publishing an index for one completed snapshot."""

    workspace_id: str
    document_id: str
    snapshot_id: str
    index_id: str
    config: EmbeddingConfiguration
    coverage: IndexCoverage
    indexed_count: int
    excluded_count: int
    construction_elapsed_seconds: float = 0.0
    embedding_elapsed_seconds: float = 0.0
    publication_elapsed_seconds: float = 0.0
    storage_bytes: int | None = None
    embedding_usage_tokens: int | None = None


class LocalEmbeddingService:
    """Coordinates canonical representation planning, isolated inference and SQLite indexing."""

    def __init__(
        self,
        repository: LocalRepository,
        retriever: SQLiteEvidenceRetriever,
        embedder: MultimodalEmbedder,
        *,
        max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
        evidence_representation: str | None = None,
    ) -> None:
        if max_text_chars < 1:
            raise ValueError("max_text_chars must be positive")
        if evidence_representation is not None and evidence_representation not in SUPPORTED_REPRESENTATION_POLICIES:
            raise ValueError("unsupported evidence representation policy")
        self.repository = repository
        self.retriever = retriever
        self.embedder = embedder
        self.max_text_chars = max_text_chars
        self.evidence_representation = evidence_representation

    @property
    def configuration(self) -> EmbeddingConfiguration:
        """Runtime-verified model settings with an explicit policy-specific identity."""
        config = self.embedder.configuration
        if self.evidence_representation is None:
            return config
        if config.evidence_representation not in SUPPORTED_REPRESENTATION_POLICIES:
            raise EmbeddingRuntimeError("runtime evidence representation identity is unsupported")
        return replace(config, evidence_representation=self.evidence_representation)

    @property
    def configuration_identity(self) -> str:
        """Current embedding identity, exposed for preflight research-scope validation."""
        return self.configuration.identity

    def validate_index_binding(self, binding) -> None:
        """Delegate exact persisted-index preflight to the storage retrieval boundary."""
        self.retriever.validate_index_binding(
            binding.workspace_id, binding.index_id, self.configuration,
            document_id=binding.document_id, snapshot_id=binding.snapshot_id,
            paper_id=binding.paper_id, pdf_sha256=binding.pdf_sha256,
            extraction_revision=binding.extraction_revision, pipeline_version=binding.pipeline_version,
            schema_version=binding.schema_version, require_runtime_bound=True,
        )

    def embed_query_vector(self, query_text: str) -> PreparedQueryVector:
        """Embed a query once and bind its validated vector to query and runtime identity."""
        if not isinstance(query_text, str) or not query_text.strip():
            raise EmbeddingInputValidationError("query text must be non-empty")
        if len(query_text) > self.max_text_chars:
            raise EmbeddingInputValidationError(f"query exceeds max_text_chars={self.max_text_chars}")
        before = self.configuration
        vector = _validate_output_vector(self.embedder.embed_query(query_text), before)
        if before.identity != self.configuration.identity:
            raise EmbeddingRuntimeError("embedding runtime identity changed during query")
        return PreparedQueryVector(query_text=query_text, configuration_identity=before.identity, values=vector)

    def query_with_vector(
        self, workspace_id: str, query_text: str, query_vector: PreparedQueryVector, *,
        top_k: int = 5, paper_ids: Sequence[str] | None = None,
        index_id: str | None = None, index_ids: Sequence[str] | None = None,
        ranking_policy: RankingPolicy | str = RankingPolicy.RAW_COSINE,
    ) -> tuple[ResolvedEvidenceHit, ...]:
        config = self.configuration
        query_vector = PreparedQueryVector.model_validate(query_vector.model_dump(mode="python"))
        if query_vector.query_text != query_text:
            raise EmbeddingInputValidationError("prepared query vector belongs to a different query")
        if query_vector.configuration_identity != config.identity:
            raise EmbeddingRuntimeError("prepared query vector belongs to a different embedding configuration")
        vector = _validate_output_vector(query_vector.values, config)
        if config.identity != self.configuration.identity:
            raise EmbeddingRuntimeError("embedding runtime identity changed before retrieval")
        if index_ids is not None:
            if index_id is not None or paper_ids is None:
                raise ValueError("multiple exact indexes require an explicit paper scope")
            return self.retriever.query_indexes(
                workspace_id, vector, config, index_ids=index_ids, paper_ids=paper_ids,
                top_k=top_k, ranking_policy=ranking_policy, query_text=query_text,
            )
        return self.retriever.query(
            workspace_id, vector, config, top_k=top_k, paper_ids=paper_ids,
            index_id=index_id, require_runtime_bound=True,
            ranking_policy=ranking_policy, query_text=query_text,
        )

    def index_document(
        self,
        workspace_id: str,
        document_id: str,
        *,
        index_id: str | None = None,
        batch_size: int | None = None,
    ) -> IndexBuildOutcome:
        started_at = time.perf_counter()
        if batch_size is not None and batch_size < 1:
            raise ValueError("batch_size must be positive")

        completed = self.repository.latest_completed(workspace_id, document_id)
        plan = plan_document_representations(
            self.repository, completed, max_text_chars=self.max_text_chars,
            evidence_representation=(self.evidence_representation or self.embedder.configuration.evidence_representation),
        )
        inputs = tuple(item.embedding_input for item in plan.items)
        if not inputs:
            raise EmbeddingRuntimeError("indexing plan excludes every representation; no runtime-bound index was published")

        outputs: list[EmbeddingOutput] = []
        resolved_identity: str | None = None
        embedding_started = time.perf_counter()
        if inputs:
            if batch_size is None:
                outputs.extend(self.embedder.embed_inputs(inputs))
                resolved_identity = self.configuration.identity
            else:
                for start in range(0, len(inputs), batch_size):
                    outputs.extend(self.embedder.embed_inputs(inputs[start : start + batch_size]))
                    batch_identity = self.configuration.identity
                    if resolved_identity is not None and batch_identity != resolved_identity:
                        raise EmbeddingRuntimeError("embedding runtime identity changed across batches")
                    resolved_identity = batch_identity
        embedding_elapsed = max(0.0, time.perf_counter() - embedding_started)

        config = self.configuration
        if resolved_identity != config.identity:
            raise EmbeddingRuntimeError("embedding runtime identity changed before index publication")
        if len(outputs) != len(inputs):
            raise EmbeddingRuntimeError(
                f"embedder returned {len(outputs)} vectors for {len(inputs)} expected inputs"
            )

        records: list[tuple[str, str, tuple[float, ...]]] = []
        for expected_input, output in zip(inputs, outputs):
            if (output.evidence_id, output.representation_id, output.input_sha256) != (
                expected_input.evidence_id,
                expected_input.representation_id,
                expected_input.input_sha256,
            ):
                raise EmbeddingRuntimeError("embedder output identity or order mismatch")
            vector = _validate_output_vector(output.vector, config)
            records.append((output.evidence_id, output.representation_id, vector))

        runtime_manifest = self.embedder.runtime_manifest
        publication_started = time.perf_counter()
        published_id = self.retriever.index(
            workspace_id,
            document_id,
            completed.snapshot.snapshot_id,
            config,
            records,
            coverage=plan.coverage,
            provenance=tuple(item.provenance for item in plan.items),
            runtime_manifest=runtime_manifest,
            index_id=index_id,
        )
        publication_elapsed = max(0.0, time.perf_counter() - publication_started)
        return IndexBuildOutcome(
            workspace_id=workspace_id,
            document_id=document_id,
            snapshot_id=completed.snapshot.snapshot_id,
            index_id=published_id,
            config=config,
            coverage=plan.coverage,
            indexed_count=len(records),
            excluded_count=len(plan.coverage.excluded),
            construction_elapsed_seconds=max(0.0, time.perf_counter() - started_at),
            embedding_elapsed_seconds=embedding_elapsed,
            publication_elapsed_seconds=publication_elapsed,
        )

    def query(
        self,
        workspace_id: str,
        query_text: str,
        *,
        top_k: int = 5,
        paper_ids: Sequence[str] | None = None,
        modalities: Sequence[str] | None = None,
        index_id: str | None = None,
        ranking_policy: RankingPolicy | str = RankingPolicy.RAW_COSINE,
    ) -> tuple[ResolvedEvidenceHit, ...]:
        if not isinstance(query_text, str) or not query_text.strip():
            raise EmbeddingInputValidationError("query text must be non-empty")
        if len(query_text) > self.max_text_chars:
            raise EmbeddingInputValidationError(f"query exceeds max_text_chars={self.max_text_chars}")
        policy = RankingPolicy(ranking_policy)
        if policy == RankingPolicy.PAPER_SCOPED and (
            paper_ids is None
            or not paper_ids
            or len(set(paper_ids)) != len(paper_ids)
            or any(not p for p in paper_ids)
        ):
            raise ValueError("paper_scoped ranking requires explicit paper_ids")

        config_before = self.configuration
        raw_vector = self.embedder.embed_query(query_text)
        config = self.configuration
        if config_before.identity != config.identity:
            raise EmbeddingRuntimeError("embedding runtime identity changed during query")
        query_vector = _validate_output_vector(raw_vector, config)
        if config.identity != self.configuration.identity:
            raise EmbeddingRuntimeError("embedding runtime identity changed during query")
        return self.retriever.query(
            workspace_id,
            query_vector,
            config,
            top_k=top_k,
            paper_ids=paper_ids,
            modalities=modalities,
            index_id=index_id,
            require_runtime_bound=True,
            ranking_policy=policy,
            query_text=query_text,
        )
