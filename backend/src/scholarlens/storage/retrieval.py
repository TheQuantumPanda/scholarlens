"""SQLite exact cosine index over immutable canonical extraction snapshots."""
from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from scholarlens.core.evidence import CanonicalEvidence
from scholarlens.core.models import EvidenceRetrievalHit, ResolvedEvidenceHit
from scholarlens.core.retrieval import EmbeddingConfiguration, IndexCoverage, RepresentationProvenance
from scholarlens.storage.repository import (
    CompletedExtraction,
    LocalRepository,
    NotFoundError,
    OwnershipError,
    PersistenceValidationError,
)


def _digest(evidence: CanonicalEvidence) -> str:
    raw = json.dumps(evidence.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _vector(values: Sequence[float], config: EmbeddingConfiguration) -> tuple[tuple[float, ...], float]:
    if len(values) != config.dimension:
        raise ValueError("vector dimension mismatch")
    normalized = tuple(float(value) for value in values)
    if not all(math.isfinite(value) for value in normalized):
        raise ValueError("vector must be finite")
    norm = math.sqrt(sum(value * value for value in normalized))
    if norm == 0 or not math.isfinite(norm):
        raise ValueError("vector must be finite and nonzero")
    if config.normalized and abs(norm - 1) > 1e-5:
        raise ValueError("vector must have unit norm")
    return normalized, norm


class SQLiteEvidenceRetriever:
    def __init__(self, repository: LocalRepository) -> None:
        self.repository = repository

    def index(
        self,
        workspace_id: str,
        document_id: str,
        snapshot_id: str,
        config: EmbeddingConfiguration,
        records: Sequence[tuple[str, str, Sequence[float]]],
        *,
        coverage: IndexCoverage,
        provenance: Sequence[RepresentationProvenance] = (),
        runtime_manifest: Mapping[str, Any] | None = None,
        index_id: str | None = None,
    ) -> str:
        config_id = config.identity
        if not isinstance(coverage, IndexCoverage):
            raise TypeError("coverage must be an IndexCoverage")
        if index_id is not None and (not index_id or not index_id.strip()):
            raise ValueError("index identity cannot be blank")
        index_id = index_id if index_id is not None else "idx_" + uuid.uuid4().hex
        runtime_manifest_json = (
            json.dumps(dict(runtime_manifest), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            if runtime_manifest is not None
            else None
        )

        with self.repository.database.transaction() as db:
            completed = self.repository.latest_completed_on(db, workspace_id, document_id)
            if completed.snapshot.snapshot_id != snapshot_id:
                raise OwnershipError("index snapshot is not current")
            evidence = {item.evidence_id: item for item in completed.collection.evidence}
            if not evidence:
                raise ValueError("snapshot contains no evidence to index")

            covered_ids = {item.evidence_id for item in coverage.expected} | {
                item.evidence_id for item in coverage.excluded
            }
            if not covered_ids.issubset(evidence):
                raise OwnershipError("coverage inventory evidence is not in the snapshot")
            if covered_ids != set(evidence):
                raise ValueError("coverage inventory does not cover all snapshot evidence")

            expected_pairs = {(item.evidence_id, item.representation_id) for item in coverage.expected}
            submitted_pairs: set[tuple[str, str]] = set()
            prepared: list[tuple[str, str, str, str, str]] = []
            for evidence_id, representation_id, values in records:
                item = evidence.get(evidence_id)
                if item is None:
                    raise OwnershipError("vector evidence is not in the snapshot")
                if not representation_id or not representation_id.strip():
                    raise ValueError("representation identity is required")
                pair = (evidence_id, representation_id)
                if pair in submitted_pairs:
                    raise ValueError("duplicate representation")
                if pair not in expected_pairs:
                    raise ValueError("unexpected representation in submitted vectors")
                vector, _ = _vector(values, config)
                submitted_pairs.add(pair)
                prepared.append((evidence_id, representation_id, item.modality, _digest(item), json.dumps(vector)))

            if submitted_pairs != expected_pairs:
                raise ValueError("submitted vectors do not match expected coverage inventory")

            prepared_exclusions = sorted(
                (item.evidence_id, item.representation_id or "", item.reason) for item in coverage.excluded
            )
            prepared_provenance: list[tuple[str, str, str, str, str | None, str | None, str, str]] = []
            if provenance:
                prov_pairs = [(p.evidence_id, p.representation_id) for p in provenance]
                if len(set(prov_pairs)) != len(prov_pairs) or set(prov_pairs) != expected_pairs:
                    raise ValueError("representation provenance must match expected coverage inventory")
                prepared_provenance = sorted(
                    (
                        p.evidence_id,
                        p.representation_id,
                        p.representation_kind,
                        p.input_sha256,
                        p.crop_asset_id,
                        p.crop_content_sha256,
                        json.dumps(list(p.caption_evidence_ids), separators=(",", ":")),
                        p.metadata_json,
                    )
                    for p in provenance
                )

            existing = db.execute(
                "SELECT * FROM retrieval_indexes WHERE workspace_id=? AND index_id=?",
                (workspace_id, index_id),
            ).fetchone()
            if existing is not None:
                saved_vectors = db.execute(
                    "SELECT evidence_id,representation_id,modality,source_content_sha256,vector_json "
                    "FROM retrieval_vectors WHERE workspace_id=? AND index_id=? "
                    "ORDER BY evidence_id,representation_id",
                    (workspace_id, index_id),
                ).fetchall()
                saved_exclusions = db.execute(
                    "SELECT evidence_id,representation_id,reason "
                    "FROM retrieval_exclusions WHERE workspace_id=? AND index_id=? "
                    "ORDER BY evidence_id,representation_id",
                    (workspace_id, index_id),
                ).fetchall()
                saved_provenance = db.execute(
                    "SELECT evidence_id,representation_id,representation_kind,input_sha256,"
                    "crop_asset_id,crop_content_sha256,caption_evidence_ids_json,metadata_json "
                    "FROM retrieval_representations WHERE workspace_id=? AND index_id=? "
                    "ORDER BY evidence_id,representation_id",
                    (workspace_id, index_id),
                ).fetchall()
                if (
                    existing["state"] == "ready"
                    and (
                        existing["document_id"],
                        existing["snapshot_id"],
                        existing["config_id"],
                        existing["dimension"],
                        existing["runtime_manifest_json"],
                    )
                    == (document_id, snapshot_id, config_id, config.dimension, runtime_manifest_json)
                    and [tuple(row) for row in saved_vectors] == sorted(prepared)
                    and [tuple(row) for row in saved_exclusions] == prepared_exclusions
                    and [tuple(row) for row in saved_provenance] == prepared_provenance
                ):
                    return index_id
                raise PersistenceValidationError("index identity conflicts with existing index")

            db.execute(
                "INSERT INTO retrieval_indexes(workspace_id,index_id,document_id,snapshot_id,"
                "config_id,dimension,state,created_at,runtime_manifest_json) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    workspace_id,
                    index_id,
                    document_id,
                    snapshot_id,
                    config_id,
                    config.dimension,
                    "building",
                    datetime.now(timezone.utc).isoformat(),
                    runtime_manifest_json,
                ),
            )
            for row in prepared:
                db.execute("INSERT INTO retrieval_vectors VALUES (?,?,?,?,?,?,?)", (workspace_id, index_id, *row))
            for row in prepared_exclusions:
                db.execute(
                    "INSERT INTO retrieval_exclusions VALUES (?,?,?,?,?)",
                    (workspace_id, index_id, *row),
                )
            for row in prepared_provenance:
                db.execute(
                    "INSERT INTO retrieval_representations VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (workspace_id, index_id, *row),
                )
            # Atomic replacement: only one ready index may exist per (workspace, document, snapshot, config).
            db.execute(
                "DELETE FROM retrieval_indexes "
                "WHERE workspace_id=? AND document_id=? AND snapshot_id=? AND config_id=? "
                "AND state='ready' AND index_id != ?",
                (workspace_id, document_id, snapshot_id, config_id, index_id),
            )
            db.execute(
                "UPDATE retrieval_indexes SET state='ready' WHERE workspace_id=? AND index_id=?",
                (workspace_id, index_id),
            )
        return index_id

    def invalidate(self, workspace_id: str, index_id: str) -> None:
        with self.repository.database.transaction() as db:
            if (
                db.execute(
                    "SELECT 1 FROM retrieval_indexes WHERE workspace_id=? AND index_id=?",
                    (workspace_id, index_id),
                ).fetchone()
                is None
            ):
                raise NotFoundError("index not found in workspace")
            db.execute(
                "DELETE FROM retrieval_indexes WHERE workspace_id=? AND index_id=?",
                (workspace_id, index_id),
            )

    def query(
        self,
        workspace_id: str,
        query_vector: Sequence[float],
        config: EmbeddingConfiguration,
        *,
        top_k: int = 5,
        paper_ids: Sequence[str] | None = None,
        modalities: Sequence[str] | None = None,
        index_id: str | None = None,
        require_runtime_bound: bool = False,
    ) -> tuple[ResolvedEvidenceHit, ...]:
        if (
            not workspace_id
            or top_k < 1
            or (
                paper_ids is not None
                and (not paper_ids or len(set(paper_ids)) != len(paper_ids) or any(not p for p in paper_ids))
            )
        ):
            raise ValueError("invalid retrieval scope")
        if modalities is not None and (not modalities or any(m not in ("text", "table", "figure") for m in modalities)):
            raise ValueError("invalid modality selection")
        query, query_norm = _vector(query_vector, config)
        args: list[object] = [workspace_id, config.identity, config.dimension]
        sql = (
            "SELECT v.*,i.document_id,i.snapshot_id,d.paper_id "
            "FROM retrieval_vectors v "
            "JOIN retrieval_indexes i USING(workspace_id,index_id) "
            "JOIN documents d ON d.workspace_id=i.workspace_id AND d.document_id=i.document_id "
            "WHERE i.workspace_id=? AND i.config_id=? AND i.dimension=? AND i.state='ready'"
        )
        if require_runtime_bound:
            sql += (
                " AND i.runtime_manifest_json IS NOT NULL"
                " AND EXISTS (SELECT 1 FROM retrieval_representations p WHERE"
                " p.workspace_id=v.workspace_id AND p.index_id=v.index_id"
                " AND p.evidence_id=v.evidence_id AND p.representation_id=v.representation_id)"
            )
        if index_id is not None:
            sql += " AND i.index_id=?"
            args.append(index_id)
        if paper_ids is not None:
            sql += " AND d.paper_id IN (" + ",".join("?" for _ in paper_ids) + ")"
            args.extend(paper_ids)
        if modalities is not None:
            sql += " AND v.modality IN (" + ",".join("?" for _ in modalities) + ")"
            args.extend(modalities)

        completed_by_document: dict[str, CompletedExtraction] = {}
        best: dict[tuple[str, str], tuple[float, str, CanonicalEvidence]] = {}
        with self.repository.database.transaction(immediate=False) as db:
            selected = None
            if index_id is not None:
                selected = db.execute(
                    "SELECT document_id,snapshot_id,config_id,dimension,state,runtime_manifest_json "
                    "FROM retrieval_indexes WHERE workspace_id=? AND index_id=?",
                    (workspace_id, index_id),
                ).fetchone()
                if selected is None:
                    raise NotFoundError("index not found in workspace")
                if (selected["config_id"], selected["dimension"], selected["state"]) != (
                    config.identity,
                    config.dimension,
                    "ready",
                ):
                    raise PersistenceValidationError("index configuration or state is incompatible")
                if require_runtime_bound:
                    if selected["runtime_manifest_json"] is None or db.execute(
                        "SELECT 1 FROM retrieval_vectors v WHERE v.workspace_id=? AND v.index_id=? "
                        "AND NOT EXISTS (SELECT 1 FROM retrieval_representations p WHERE "
                        "p.workspace_id=v.workspace_id AND p.index_id=v.index_id "
                        "AND p.evidence_id=v.evidence_id AND p.representation_id=v.representation_id) LIMIT 1",
                        (workspace_id, index_id),
                    ).fetchone() is not None:
                        raise PersistenceValidationError("legacy index requires rebuilding for runtime-bound retrieval")

            if paper_ids is not None:
                found = {
                    row[0]
                    for row in db.execute(
                        "SELECT paper_id FROM documents WHERE workspace_id=? AND paper_id IN ("
                        + ",".join("?" for _ in paper_ids)
                        + ")",
                        (workspace_id, *paper_ids),
                    )
                }
                if found != set(paper_ids):
                    raise OwnershipError("selected paper is outside workspace")

            if selected is not None:
                try:
                    latest = self.repository.latest_completed_on(db, workspace_id, selected["document_id"])
                except NotFoundError as exc:
                    raise PersistenceValidationError("index is stale") from exc
                if latest.snapshot.snapshot_id != selected["snapshot_id"]:
                    raise PersistenceValidationError("index is stale")
                completed_by_document[selected["document_id"]] = latest
            else:
                competing = db.execute(
                    "SELECT 1 FROM retrieval_indexes "
                    "WHERE workspace_id=? AND config_id=? AND dimension=? AND state='ready' "
                    "GROUP BY document_id, snapshot_id, config_id HAVING count(*) > 1 LIMIT 1",
                    (workspace_id, config.identity, config.dimension),
                ).fetchone()
                if competing is not None:
                    raise PersistenceValidationError(
                        "multiple ready indexes compete for a document snapshot configuration"
                    )

            rows = db.execute(sql, args).fetchall()
            for row in rows:
                document_id = row["document_id"]
                if document_id not in completed_by_document:
                    completed_by_document[document_id] = self.repository.latest_completed_on(
                        db, workspace_id, document_id
                    )
                completed = completed_by_document[document_id]
                if completed.snapshot.snapshot_id != row["snapshot_id"]:
                    if index_id is not None:
                        raise PersistenceValidationError("index is stale")
                    continue
                item = next((e for e in completed.collection.evidence if e.evidence_id == row["evidence_id"]), None)
                if (
                    item is None
                    or item.modality != row["modality"]
                    or item.ownership.paper_id != row["paper_id"]
                    or _digest(item) != row["source_content_sha256"]
                ):
                    raise PersistenceValidationError("vector source binding is invalid")
                try:
                    vector, norm = _vector(json.loads(row["vector_json"]), config)
                except (ValueError, TypeError, OverflowError) as exc:
                    raise PersistenceValidationError("stored vector is invalid") from exc
                score = sum(a * b for a, b in zip(query, vector)) / (query_norm * norm)
                key = (document_id, item.evidence_id)
                candidate = (score, row["representation_id"], item)
                previous = best.get(key)
                if previous is None or (-score, candidate[1]) < (-previous[0], previous[1]):
                    best[key] = candidate

        ordered = sorted(
            best.values(),
            key=lambda value: (-value[0], value[2].ownership.paper_id, value[2].evidence_id, value[1]),
        )[:top_k]
        return tuple(
            ResolvedEvidenceHit(EvidenceRetrievalHit(value[2].evidence_id, rank, value[0]), value[2])
            for rank, value in enumerate(ordered, 1)
        )
