"""Model-independent contracts for retrieval over canonical evidence."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, Sequence
from pydantic import ConfigDict, Field, field_validator
from scholarlens.core.evidence import StrictRecord
from scholarlens.core.models import ResolvedEvidenceHit


class RankingPolicy(str, Enum):
    """Explicit retrieval ranking policy."""

    RAW_COSINE = "raw_cosine"
    QUERY_AWARE = "query_aware"
    PAPER_SCOPED = "paper_scoped"


EVIDENCE_REPRESENTATION_MULTIMODAL_V1 = "canonical-multimodal-v1"
EVIDENCE_REPRESENTATION_TEXT_ONLY_V1 = "canonical-text-only-v1"


class PreparedQueryVector(StrictRecord):
    """Immutable validated vector bound to the exact query and embedding identity."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    query_text: str = Field(min_length=1)
    configuration_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    values: tuple[float, ...] = Field(min_length=1)

    @field_validator("query_text")
    @classmethod
    def nonblank_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prepared query vector requires nonblank query text")
        return value

    @field_validator("values")
    @classmethod
    def finite_vector(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        import math
        if not all(math.isfinite(value) for value in values):
            raise ValueError("prepared query vector values must be finite")
        return values


MODALITY_CUE_BOOST = 0.05
PAPER_SCOPED_ROUNDS = 2

_TABLE_CUE_RE = re.compile(
    r"\b(?:table|tables|row|rows|column|columns|metric|metrics|bleu|iou|throughput|error rates?|comparison table|runtime characteristics)\b",
    re.IGNORECASE,
)
_FIGURE_CUE_RE = re.compile(
    r"\b(?:figure|figures|diagram|diagrams|chart|charts|schematic|flowchart|visual|visuals|illustration|plot|network diagram)\b",
    re.IGNORECASE,
)


def detect_query_modalities(query_text: str) -> tuple[str, ...]:
    """Detect generic table/figure surface cues from query text without paper-specific rules."""
    boosted: list[str] = []
    if _TABLE_CUE_RE.search(query_text):
        boosted.append("table")
    if _FIGURE_CUE_RE.search(query_text):
        boosted.append("figure")
    return tuple(boosted)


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


@dataclass(frozen=True)
class EmbeddingInput:
    """Typed, model-independent input payload for embedding one canonical representation."""

    evidence_id: str
    representation_id: str
    input_sha256: str
    text: str | None = None
    image_path: str | None = None
    image_sha256: str | None = None

    def __post_init__(self) -> None:
        if not self.evidence_id or not self.evidence_id.strip():
            raise ValueError("embedding input requires evidence_id")
        if not self.representation_id or not self.representation_id.strip():
            raise ValueError("embedding input requires representation_id")
        if len(self.input_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.input_sha256):
            raise ValueError("embedding input requires lowercase SHA-256 input_sha256")
        if self.text is not None and not self.text.strip():
            raise ValueError("embedding text cannot be blank when provided")
        if (self.image_path is None) != (self.image_sha256 is None):
            raise ValueError("image_path and image_sha256 must be provided together")
        if self.image_sha256 is not None and (
            len(self.image_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.image_sha256)
        ):
            raise ValueError("image_sha256 must be lowercase SHA-256")
        if self.text is None and self.image_path is None:
            raise ValueError("embedding input requires text or image")


@dataclass(frozen=True)
class EmbeddingOutput:
    """Typed vector output bound to one EmbeddingInput."""

    evidence_id: str
    representation_id: str
    input_sha256: str
    vector: tuple[float, ...]


@dataclass(frozen=True)
class RepresentationProvenance:
    """Persisted audit metadata binding an indexed vector to its exact source inputs."""

    evidence_id: str
    representation_id: str
    representation_kind: str
    input_sha256: str
    crop_asset_id: str | None = None
    crop_content_sha256: str | None = None
    caption_evidence_ids: tuple[str, ...] = ()
    metadata_json: str = "{}"

    def __post_init__(self) -> None:
        if not self.evidence_id or not self.evidence_id.strip():
            raise ValueError("provenance requires evidence_id")
        if not self.representation_id or not self.representation_id.strip():
            raise ValueError("provenance requires representation_id")
        if not self.representation_kind or not self.representation_kind.strip():
            raise ValueError("provenance requires representation_kind")
        if len(self.input_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.input_sha256):
            raise ValueError("provenance requires lowercase SHA-256 input_sha256")
        if (self.crop_asset_id is None) != (self.crop_content_sha256 is None):
            raise ValueError("crop_asset_id and crop_content_sha256 must be provided together")
        if self.crop_content_sha256 is not None and (
            len(self.crop_content_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.crop_content_sha256)
        ):
            raise ValueError("crop_content_sha256 must be lowercase SHA-256")


class MultimodalEmbedder(Protocol):
    @property
    def configuration(self) -> EmbeddingConfiguration: ...
    @property
    def runtime_manifest(self) -> dict[str, Any]: ...
    def embed_inputs(self, inputs: Sequence[EmbeddingInput]) -> Sequence[EmbeddingOutput]: ...
    def embed_query(self, query: str) -> Sequence[float]: ...
    def close(self) -> None: ...


class EvidenceRetriever(Protocol):
    def query(self, workspace_id: str, query_vector: Sequence[float], config: EmbeddingConfiguration, *,
              top_k: int, paper_ids: Sequence[str] | None = None,
              modalities: Sequence[str] | None = None, index_id: str | None = None,
              ranking_policy: RankingPolicy | str = RankingPolicy.RAW_COSINE,
              query_text: str | None = None) -> tuple[ResolvedEvidenceHit, ...]: ...
