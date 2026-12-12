"""Deterministic tests for portable IEEE-754 Float32 little-endian vector codec."""
from __future__ import annotations

import math
import struct

import pytest

from scholarlens.storage.vector_codec import (
    VECTOR_FORMAT_FLOAT32_LE,
    decode_vector_f32le,
    encode_vector_f32le,
    validate_query_vector,
)


def test_round_trip_and_little_endian_bytes() -> None:
    vec = (1.0, 0.0, -0.5, 0.25)
    blob = encode_vector_f32le(vec, dimension=4, normalized=False)
    assert len(blob) == 16
    assert blob == struct.pack("<4f", *vec)
    decoded, norm = decode_vector_f32le(blob, dimension=4, normalized=False)
    assert list(decoded) == list(vec)
    assert math.isclose(norm, math.sqrt(1.0 + 0.25 + 0.0625), rel_tol=1e-6)


def test_non_exact_float_representation_and_unit_norm_tolerance() -> None:
    raw = (1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
    blob = encode_vector_f32le(raw, dimension=3, normalized=True)
    decoded, norm = decode_vector_f32le(blob, dimension=3, normalized=True)
    assert abs(norm - 1.0) <= 1e-4
    assert all(abs(a - b) < 1e-6 for a, b in zip(decoded, raw))


def test_rejects_dimension_byte_length_and_format_mismatches() -> None:
    blob = encode_vector_f32le((1.0, 0.0), dimension=2, normalized=True)
    with pytest.raises(ValueError, match="dimension mismatch"):
        encode_vector_f32le((1.0, 0.0, 0.0), dimension=2, normalized=True)
    with pytest.raises(ValueError, match="byte length mismatch"):
        decode_vector_f32le(blob[:-1], dimension=2, normalized=True)
    with pytest.raises(ValueError, match="unsupported vector format"):
        encode_vector_f32le((1.0, 0.0), dimension=2, normalized=True, vector_format="f64le-v1")
    with pytest.raises(ValueError, match="unsupported vector format"):
        decode_vector_f32le(blob, dimension=2, normalized=True, vector_format="f64le-v1")


@pytest.mark.parametrize(
    "bad",
    [
        (float("nan"), 1.0),
        (float("inf"), 0.0),
        (0.0, 0.0),
        (1e40, 0.0),
        (1e-46, 0.0),
    ],
)
def test_rejects_nonfinite_zero_overflow_and_underflow_to_zero(bad: tuple[float, float]) -> None:
    with pytest.raises(ValueError):
        encode_vector_f32le(bad, dimension=2, normalized=False)


def test_rejects_non_unit_vector_when_normalized_required() -> None:
    with pytest.raises(ValueError, match="unit norm"):
        encode_vector_f32le((0.9, 0.0), dimension=2, normalized=True)
    bad_blob = struct.pack("<2f", 0.9, 0.0)
    with pytest.raises(ValueError, match="unit norm"):
        decode_vector_f32le(bad_blob, dimension=2, normalized=True)


def test_unit_norm_boundary_1e_5_tolerance() -> None:
    # Norm = 1.0 + 5e-6 is within 1e-5 tolerance (accepted).
    ok_vec = (1.0 + 5e-6, 0.0)
    blob = encode_vector_f32le(ok_vec, dimension=2, normalized=True)
    decoded, norm = decode_vector_f32le(blob, dimension=2, normalized=True)
    assert len(decoded) == 2
    assert abs(norm - 1.0) <= 1e-5

    # Norm = 1.0 + 2e-5 exceeds 1e-5 tolerance (rejected both pre-encode and post-decode).
    bad_vec = (1.0 + 2e-5, 0.0)
    with pytest.raises(ValueError, match="unit norm"):
        encode_vector_f32le(bad_vec, dimension=2, normalized=True)
    bad_blob = struct.pack("<2f", *bad_vec)
    with pytest.raises(ValueError, match="unit norm"):
        decode_vector_f32le(bad_blob, dimension=2, normalized=True)


def test_validate_query_vector_modes() -> None:
    q = (0.6, 0.8)
    arr, norm32 = validate_query_vector(q, dimension=2, normalized=True, as_float32=True)
    assert len(arr) == 2
    assert abs(norm32 - 1.0) <= 1e-4
    tup, norm64 = validate_query_vector(q, dimension=2, normalized=True, as_float32=False)
    assert isinstance(tup, tuple)
    assert abs(norm64 - 1.0) <= 1e-5
    assert VECTOR_FORMAT_FLOAT32_LE == "f32le-v1"
