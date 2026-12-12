"""Portable versioned IEEE-754 Float32 little-endian vector codec."""
from __future__ import annotations

import array
import math
import operator
import struct
import sys
from collections.abc import Sequence

VECTOR_FORMAT_FLOAT32_LE = "f32le-v1"
SUPPORTED_VECTOR_FORMATS = (VECTOR_FORMAT_FLOAT32_LE,)
UNIT_NORM_TOLERANCE = 1e-5
PRE_ENCODE_UNIT_NORM_TOLERANCE = UNIT_NORM_TOLERANCE
POST_FLOAT32_UNIT_NORM_TOLERANCE = UNIT_NORM_TOLERANCE


def _validate_float_sequence(
    values: Sequence[float],
    dimension: int,
    *,
    normalized: bool,
    norm_tolerance: float,
) -> tuple[tuple[float, ...], float]:
    if dimension < 1:
        raise ValueError("vector dimension must be positive")
    if len(values) != dimension:
        raise ValueError("vector dimension mismatch")
    floats = tuple(float(value) for value in values)
    if not all(math.isfinite(value) for value in floats):
        raise ValueError("vector must be finite")
    norm = math.sqrt(sum(map(operator.mul, floats, floats)))
    if norm == 0.0 or not math.isfinite(norm):
        raise ValueError("vector must be finite and nonzero")
    if normalized and abs(norm - 1.0) > norm_tolerance:
        raise ValueError("vector must have unit norm")
    return floats, norm


def _unpack_f32le_array(blob: bytes, dimension: int) -> array.array:
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise ValueError("vector payload must be bytes")
    raw = bytes(blob)
    expected_bytes = dimension * 4
    if len(raw) != expected_bytes:
        raise ValueError(
            f"vector byte length mismatch: expected {expected_bytes} bytes for dimension {dimension}, got {len(raw)}"
        )
    arr = array.array("f")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def encode_vector_f32le(
    values: Sequence[float],
    *,
    dimension: int,
    normalized: bool,
    vector_format: str = VECTOR_FORMAT_FLOAT32_LE,
) -> bytes:
    """Validate values before and after Float32 conversion, returning deterministic little-endian bytes."""
    if vector_format != VECTOR_FORMAT_FLOAT32_LE:
        raise ValueError(f"unsupported vector format: {vector_format}")
    floats, _ = _validate_float_sequence(
        values,
        dimension,
        normalized=normalized,
        norm_tolerance=PRE_ENCODE_UNIT_NORM_TOLERANCE,
    )
    try:
        blob = struct.pack(f"<{dimension}f", *floats)
    except (OverflowError, struct.error) as exc:
        raise ValueError("vector contains value that overflows IEEE-754 Float32") from exc

    # Re-validate after Float32 conversion (catches underflow-to-zero or norm drift).
    decode_vector_f32le(
        blob,
        dimension=dimension,
        normalized=normalized,
        vector_format=vector_format,
    )
    return blob


def decode_vector_f32le(
    blob: bytes,
    *,
    dimension: int,
    normalized: bool,
    vector_format: str = VECTOR_FORMAT_FLOAT32_LE,
) -> tuple[array.array, float]:
    """Decode and validate an IEEE-754 Float32 little-endian vector."""
    if vector_format != VECTOR_FORMAT_FLOAT32_LE:
        raise ValueError(f"unsupported vector format: {vector_format}")
    if dimension < 1:
        raise ValueError("vector dimension must be positive")
    arr = _unpack_f32le_array(blob, dimension)
    if not all(math.isfinite(value) for value in arr):
        raise ValueError("vector must be finite")
    norm = math.sqrt(sum(map(operator.mul, arr, arr)))
    if norm == 0.0 or not math.isfinite(norm):
        raise ValueError("vector must be finite and nonzero")
    if normalized and abs(norm - 1.0) > POST_FLOAT32_UNIT_NORM_TOLERANCE:
        raise ValueError("vector must have unit norm")
    return arr, norm


def validate_query_vector(
    values: Sequence[float],
    *,
    dimension: int,
    normalized: bool,
    as_float32: bool = True,
) -> tuple[array.array | tuple[float, ...], float]:
    """Validate a query vector; optionally convert to Float32 for parity with stored vectors."""
    if as_float32:
        blob = encode_vector_f32le(values, dimension=dimension, normalized=normalized)
        return decode_vector_f32le(blob, dimension=dimension, normalized=normalized)
    return _validate_float_sequence(
        values,
        dimension,
        normalized=normalized,
        norm_tolerance=PRE_ENCODE_UNIT_NORM_TOLERANCE,
    )
