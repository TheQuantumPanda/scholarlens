"""Explicit error types for local multimodal embedding and representation planning."""
from __future__ import annotations


class EmbeddingError(RuntimeError):
    """Base error for local multimodal embedding operations."""


class EmbeddingInputValidationError(ValueError):
    """Input evidence, representation or query failed explicit validation."""


class EmbeddingRuntimeError(EmbeddingError):
    """The isolated local embedding runtime failed to load, verify or execute."""


class EmbeddingResourceError(EmbeddingRuntimeError):
    """The embedding runtime exceeded configured resource or timeout limits."""
