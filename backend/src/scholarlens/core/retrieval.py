"""Model-independent contracts for retrieval over canonical evidence."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Protocol, Sequence
from scholarlens.core.models import ResolvedEvidenceHit


@dataclass(frozen=True)
class EmbeddingConfiguration:
    model_id: str
    revision: str
    runtime: str
    implementation_version: str
    device: str
    quantization: str
    compute_dtype: str
    dimension: int
    normalized: bool
    preprocessing: str
    instruction: str
    pooling: str
    evidence_representation: str

    @property
    def identity(self) -> str:
        if not all((self.model_id, self.revision, self.runtime, self.implementation_version,
                    self.device, self.compute_dtype, self.preprocessing, self.pooling,
                    self.evidence_representation)) or self.dimension < 1:
            raise ValueError("embedding configuration is incomplete")
        raw = json.dumps(self.__dict__, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()


class MultimodalEmbedder(Protocol):
    @property
    def configuration(self) -> EmbeddingConfiguration: ...
    def embed(self, evidence: Sequence[object]) -> Sequence[Sequence[float]]: ...
    def embed_query(self, query: str) -> Sequence[float]: ...


class EvidenceRetriever(Protocol):
    def query(self, workspace_id: str, query_vector: Sequence[float], config: EmbeddingConfiguration, *,
              top_k: int, paper_ids: Sequence[str] | None = None,
              modalities: Sequence[str] | None = None, index_id: str | None = None) -> tuple[ResolvedEvidenceHit, ...]: ...
