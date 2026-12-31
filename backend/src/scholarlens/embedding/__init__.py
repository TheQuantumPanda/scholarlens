"""Lazy local multimodal embedding integration over canonical evidence."""
from __future__ import annotations

from scholarlens.embedding.errors import (
    EmbeddingError,
    EmbeddingInputValidationError,
    EmbeddingResourceError,
    EmbeddingRuntimeError,
)
from scholarlens.embedding.planning import (
    DEFAULT_MAX_TEXT_CHARS,
    POLICY_VERSION,
    TEXT_ONLY_POLICY_VERSION,
    SUPPORTED_REPRESENTATION_POLICIES,
    PlannedRepresentation,
    RepresentationPlan,
    plan_document_representations,
)
from scholarlens.embedding.qwen import QwenEmbeddingAdapter, QwenRuntimeConfig
from scholarlens.embedding.service import IndexBuildOutcome, LocalEmbeddingService

__all__ = [
    "DEFAULT_MAX_TEXT_CHARS",
    "EmbeddingError",
    "EmbeddingInputValidationError",
    "EmbeddingResourceError",
    "EmbeddingRuntimeError",
    "IndexBuildOutcome",
    "LocalEmbeddingService",
    "POLICY_VERSION",
    "TEXT_ONLY_POLICY_VERSION",
    "SUPPORTED_REPRESENTATION_POLICIES",
    "PlannedRepresentation",
    "QwenEmbeddingAdapter",
    "QwenRuntimeConfig",
    "RepresentationPlan",
    "plan_document_representations",
]
