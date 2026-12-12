"""Frozen experimental protocol and configuration for Phase 5C.4A."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PROTOCOL_ID = "phase5c4a-optimization-protocol-v1"
DEVELOPMENT_SET_DISCLOSURE = (
    "Development-set optimization over the 5-paper Phase 5C.3 corpus and retrospective "
    "32-group judgments. Not an independent or held-out research benchmark."
)

# Frozen ranking replay policies
RANKING_REPLAY_POLICIES = (
    "A_C_R1",           # Existing C + R1 baseline
    "B_C_R3",           # Existing C + R3 baseline (+0.05 modality boost)
    "C_C_R2",           # Fixed visual slot reservation (2 visual slots) diagnostic
    "D_SCOPED_SURFACE", # Strictly paper-scoped (>=2 surface paper refs), no modality boost
    "D_SCOPED_WORKFLOW",# Strictly paper-scoped (explicit workflow scope_papers), no modality boost
    "E_SCOPED_R3_SURFACE",  # Scoped (>=2 surface paper refs) + R3 modality boost
    "E_SCOPED_R3_WORKFLOW", # Scoped (explicit workflow scope_papers) + R3 modality boost
)

R3_MODALITY_BOOST = 0.05
R2_VISUAL_SLOTS = 2
SCOPED_ROUNDS = 2

# Frozen grouping policy parameters
@dataclass(frozen=True)
class GroupingPolicyConfig:
    policy_id: str
    policy_version: str
    min_target_words: int
    max_target_words: int
    max_chars: int
    overlap_items: int = 0
    page_local: bool = True
    respect_section_boundaries: bool = True
    exclude_relationship_sources: bool = True


GROUPING_POLICY_PRIMARY = GroupingPolicyConfig(
    policy_id="G1_conservative",
    policy_version="contextual-grouping-v1",
    min_target_words=150,
    max_target_words=250,
    max_chars=12000,
    overlap_items=0,
    page_local=True,
    respect_section_boundaries=True,
    exclude_relationship_sources=True,
)

GROUPING_POLICY_VARIANT = GroupingPolicyConfig(
    policy_id="G2_compact",
    policy_version="contextual-grouping-compact-v1",
    min_target_words=100,
    max_target_words=150,
    max_chars=12000,
    overlap_items=0,
    page_local=True,
    respect_section_boundaries=True,
    exclude_relationship_sources=True,
)

# Frozen execution bounds
MAX_INFERENCE_WALL_CLOCK_SECONDS = 900
CUDA_BATCH_SIZE = 4
PROFILING_WARMUP_QUERIES = 5
PROFILING_REPEATS = 3
SCORE_TOLERANCE = 1e-5


def freeze_protocol(artifact_dir: Path) -> dict[str, Any]:
    """Persist the frozen Phase 5C.4A protocol before running experiments."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "protocol_id": PROTOCOL_ID,
        "independent_or_held_out": False,
        "development_set_optimization": True,
        "disclosure": DEVELOPMENT_SET_DISCLOSURE,
        "ranking_replay": {
            "policies": list(RANKING_REPLAY_POLICIES),
            "r3_modality_boost": R3_MODALITY_BOOST,
            "r2_visual_slots": R2_VISUAL_SLOTS,
            "scoped_rounds": SCOPED_ROUNDS,
            "depths": [5, 10],
        },
        "grouping": {
            "primary": asdict(GROUPING_POLICY_PRIMARY),
            "variant": asdict(GROUPING_POLICY_VARIANT),
        },
        "execution_bounds": {
            "device": "cuda",
            "batch_size": CUDA_BATCH_SIZE,
            "max_inference_wall_clock_seconds": MAX_INFERENCE_WALL_CLOCK_SECONDS,
            "profiling_warmup_queries": PROFILING_WARMUP_QUERIES,
            "profiling_repeats": PROFILING_REPEATS,
            "score_tolerance": SCORE_TOLERANCE,
        },
    }
    raw = json.dumps(payload, indent=2, sort_keys=True)
    payload["protocol_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    (artifact_dir / "protocol_lock.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload
