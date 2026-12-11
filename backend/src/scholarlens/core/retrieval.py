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


@dataclass(frozen=True)
class ExpectedRepresentation:
    """One expected derived vector representation for a canonical evidence record."""

    evidence_id: str
    representation_id: str

    def __post_init__(self) -> None:
        if not self.evidence_id or not self.evidence_id.strip():
            raise ValueError("expected representation requires an evidence_id")
        if not self.representation_id or not self.representation_id.strip():
            raise ValueError("expected representation requires a representation_id")


@dataclass(frozen=True)
class ExcludedEvidence:
    """Explicitly declared exclusion of an evidence item or representation from indexing."""

    evidence_id: str
    reason: str
    representation_id: str | None = None

    def __post_init__(self) -> None:
        if not self.evidence_id or not self.evidence_id.strip():
            raise ValueError("excluded evidence requires an evidence_id")
        if not self.reason or not self.reason.strip():
            raise ValueError("excluded evidence requires a non-empty reason")
        if self.representation_id is not None and not self.representation_id.strip():
            raise ValueError("representation_id cannot be blank when provided")


@dataclass(frozen=True)
class IndexCoverage:
    """Model-independent inventory of expected representations and intentional exclusions."""

    expected: tuple[ExpectedRepresentation, ...] = ()
    excluded: tuple[ExcludedEvidence, ...] = ()

    def __post_init__(self) -> None:
        if not self.expected and not self.excluded:
            raise ValueError("index coverage inventory cannot be empty")
        expected_pairs = [(item.evidence_id, item.representation_id) for item in self.expected]
        if len(set(expected_pairs)) != len(expected_pairs):
            raise ValueError("duplicate expected representation in coverage inventory")
        expected_set = set(expected_pairs)
        expected_by_evidence = {eid for eid, _ in expected_set}

        whole_excluded: set[str] = set()
        rep_excluded: set[tuple[str, str]] = set()
        for item in self.excluded:
            if item.representation_id is None:
                if item.evidence_id in whole_excluded:
                    raise ValueError("duplicate excluded evidence in coverage inventory")
                whole_excluded.add(item.evidence_id)
            else:
                pair = (item.evidence_id, item.representation_id)
                if pair in rep_excluded:
                    raise ValueError("duplicate excluded representation in coverage inventory")
                rep_excluded.add(pair)

        if whole_excluded & expected_by_evidence:
            raise ValueError("evidence cannot be both whole-excluded and expected")
        if whole_excluded & {eid for eid, _ in rep_excluded}:
            raise ValueError("evidence cannot have both whole-evidence and representation exclusions")
        if expected_set & rep_excluded:
            raise ValueError("representation cannot be both expected and excluded")


class MultimodalEmbedder(Protocol):
    @property
    def configuration(self) -> EmbeddingConfiguration: ...
    def embed(self, evidence: Sequence[object]) -> Sequence[Sequence[float]]: ...
    def embed_query(self, query: str) -> Sequence[float]: ...


class EvidenceRetriever(Protocol):
    def query(self, workspace_id: str, query_vector: Sequence[float], config: EmbeddingConfiguration, *,
              top_k: int, paper_ids: Sequence[str] | None = None,
              modalities: Sequence[str] | None = None, index_id: str | None = None) -> tuple[ResolvedEvidenceHit, ...]: ...
