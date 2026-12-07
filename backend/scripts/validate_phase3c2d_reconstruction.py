"""Offline reconstruction helper for the saved Phase 3C.2c synthesis result."""

from __future__ import annotations

import json
from pathlib import Path

from scholarlens.core.generation import assign_evidence_ids
from scholarlens.core.synthesis import SynthesisResponse
from scholarlens.core.verification import (ClaimVerification, VerificationEvidence,
                                            build_verification_messages,
                                            build_verification_response_schema)
from scholarlens.core.cross_paper import paper_aliases

from scripts.phase3c2_fixture import pool
from scripts.validate_phase3c2c_verification import SAVED_QWEN


def reconstruct(path: Path | None = None) -> dict:
    source = json.loads((path or SAVED_QWEN).read_text(encoding="utf-8"))
    request = next((item for item in source["requests"]
                    if item.get("schema_title") == "SynthesisResponse"), None)
    raw_synthesis = request.get("content") if request else source.get("saved_synthesis_response")
    if not isinstance(raw_synthesis, str):
        raise ValueError("Saved synthesis response unavailable")
    evidence_pool = pool(all_evidence=True)
    synthesis = SynthesisResponse.model_validate_json(raw_synthesis)
    aliases = paper_aliases(evidence_pool)
    indexed = assign_evidence_ids(evidence_pool.evidence)
    claims = []
    for index, finding in enumerate(synthesis.findings):
        for side in finding.sides:
            if side.claim is None:
                continue
            paper_id = aliases[side.paper_id].paper_id
            claims.append(ClaimVerification(
                f"{index}:{paper_id}", paper_id, side.claim,
                tuple(ref.evidence_id for ref in side.evidence),
                tuple(VerificationEvidence(ref.evidence_id, indexed[ref.evidence_id].text)
                      for ref in side.evidence),
            ))
    # Reapply synthesis provenance validation against the exact full-corpus E-ID map.
    for finding in synthesis.findings:
        for side in finding.sides:
            for ref in side.evidence:
                record = indexed.get(ref.evidence_id)
                if record is None or record.paper_id != aliases[side.paper_id].paper_id:
                    raise ValueError("Saved synthesis reference does not resolve canonically")
                if ref.anchor is not None and (not ref.anchor.strip() or ref.anchor not in record.text):
                    raise ValueError("Saved synthesis anchor is not an exact source substring")
    messages = build_verification_messages(claims)
    schema = build_verification_response_schema([claim.claim_key for claim in claims])
    size = sum(len(message["content"].encode("utf-8")) for message in messages)
    schema_size = len(json.dumps(schema).encode("utf-8"))
    return {"saved_response": raw_synthesis, "claims": claims,
            "messages": messages, "schema": schema,
            "reconstructed_request": {"message_bytes": size, "schema_bytes": schema_size,
                                       "combined_bytes": size + schema_size}}
