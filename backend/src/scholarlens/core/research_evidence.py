"""Explicit, provider-independent resolution of canonical research evidence."""
from __future__ import annotations

import hashlib
import base64
import json
from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from scholarlens.core.evidence import (CanonicalEvidence, CaptionRelationship, FigureEvidence, StrictRecord,
    TableCell, TableEvidence, TextEvidence)
from scholarlens.storage.repository import LocalRepository


class ResearchScope(StrictRecord):
    workspace_id: str = Field(min_length=1)
    paper_ids: tuple[str, ...] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def unique_papers(self) -> "ResearchScope":
        if len(set(self.paper_ids)) != len(self.paper_ids):
            raise ValueError("selected paper IDs must be unique")
        return self

    @classmethod
    def for_papers(cls, workspace_id: str, paper_ids: tuple[str, ...]) -> "ResearchScope":
        if len(set(paper_ids)) != len(paper_ids):
            raise ValueError("selected paper IDs must be unique")
        return cls(workspace_id=workspace_id, paper_ids=paper_ids)


class EvidenceCandidate(StrictRecord):
    """Caller-selected reference plus the source identities it expects to resolve."""

    paper_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    snapshot_id: str = Field(pattern=r"^snap_[0-9a-f]{32}$")
    evidence_id: str = Field(min_length=1)
    pdf_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    extraction_revision: str = Field(min_length=1)
    pipeline_version: str = Field(min_length=1)
    schema_version: str = Field(min_length=1)


class ResolvedSource(StrictRecord):
    candidate: EvidenceCandidate
    evidence: CanonicalEvidence
    snapshot_id: str
    modality: Literal["text", "table", "figure"]
    accepted_captions: tuple[TextEvidence, ...] = ()
    caption_relationships: tuple[CaptionRelationship, ...] = ()


class ResolvedSources(StrictRecord):
    workspace_id: str
    paper_ids: tuple[str, ...]
    sources: tuple[ResolvedSource, ...]


class AssemblyRequirements(StrictRecord):
    """Task-specific representation requirements; `both` makes both table forms essential."""

    table_mode: Literal["cells", "crop", "both"] = "both"
    require_figure_crop: bool = True


TEXT_ONLY_ASSEMBLY_REQUIREMENTS = AssemblyRequirements(table_mode="cells", require_figure_crop=False)


class EvidenceRepresentation(StrictRecord):
    modality: Literal["text", "table_cells", "image"]
    content_sha256: str
    text: str | None = None
    table_cells: tuple[TableCell, ...] = ()
    asset_id: str | None = None
    media_type: str | None = None
    asset_bytes: bytes | None = None
    limitations: tuple[str, ...] = ()


class AssembledEvidence(StrictRecord):
    alias: str
    evidence_id: str
    evidence: CanonicalEvidence
    representations: tuple[EvidenceRepresentation, ...]
    exclusions: tuple[str, ...] = ()


class EvidenceAssembly(StrictRecord):
    evidence: tuple[AssembledEvidence, ...]
    exclusions: tuple[str, ...]


class CapacityLimits(StrictRecord):
    max_evidence_objects: int = Field(ge=1)
    max_representations: int = Field(ge=1)
    max_content_bytes: int = Field(ge=1)


class ManifestRepresentation(StrictRecord):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, ser_json_bytes="base64", val_json_bytes="base64")
    alias: str = Field(min_length=1)
    evidence_id: str = Field(min_length=1)
    modality: Literal["text", "table_cells", "image"]
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    text: str | None = None
    table_cells: tuple[TableCell, ...] = ()
    asset_id: str | None = None
    media_type: str | None = None
    asset_bytes: bytes | None = None
    limitations: tuple[str, ...] = ()


class ManifestSource(StrictRecord):
    workspace_id: str = Field(min_length=1)
    binding: EvidenceCandidate
    evidence: CanonicalEvidence


class ManifestCandidateBinding(StrictRecord):
    workspace_id: str = Field(min_length=1)
    candidate: EvidenceCandidate


class ManifestCaptionLink(StrictRecord):
    source_evidence_id: str = Field(min_length=1)
    target_evidence_id: str = Field(min_length=1)
    relationship: CaptionRelationship


class AliasMapping(StrictRecord):
    alias: str = Field(min_length=1)
    evidence_id: str = Field(min_length=1)


class PreparedEvidenceManifest(StrictRecord):
    manifest_version: Literal["prepared-evidence-v1"] = "prepared-evidence-v1"
    scope: ResearchScope
    candidate_priority: tuple[str, ...] = Field(min_length=1)
    candidate_bindings: tuple[ManifestCandidateBinding, ...] = Field(min_length=1)
    sources: tuple[ManifestSource, ...]
    caption_links: tuple[ManifestCaptionLink, ...]
    aliases: tuple[AliasMapping, ...]
    representations: tuple[ManifestRepresentation, ...]
    assembly_requirements: AssemblyRequirements
    capacity_limits: CapacityLimits
    exclusions: tuple[str, ...]
    capacity_exclusions: tuple[str, ...]
    manifest_id: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validated_contract(self) -> "PreparedEvidenceManifest":
        _validate_manifest_body(self)
        return self


def _json_bytes(value: object) -> bytes:
    return json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _json_safe(value: object) -> object:
    if isinstance(value, bytes):
        return {"$bytes_base64": base64.b64encode(value).decode("ascii")}
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _representation_body(rep: ManifestRepresentation) -> bytes:
    if rep.modality == "text":
        if rep.text is None or rep.table_cells or rep.asset_bytes is not None or rep.asset_id is not None:
            raise ValueError("text representation has inconsistent payload")
        return rep.text.encode("utf-8")
    if rep.modality == "table_cells":
        if not rep.table_cells or rep.text is not None or rep.asset_bytes is not None or rep.asset_id is not None:
            raise ValueError("table-cell representation has inconsistent payload")
        return _json_bytes({"cells": [cell.model_dump(mode="json") for cell in rep.table_cells]})
    if rep.asset_bytes is None or rep.asset_id is None or not rep.media_type or rep.text is not None or rep.table_cells:
        raise ValueError("image representation has inconsistent payload")
    return rep.asset_bytes


def _validate_manifest_body(manifest: PreparedEvidenceManifest) -> None:
    if len(set(manifest.scope.paper_ids)) != len(manifest.scope.paper_ids):
        raise ValueError("manifest scope contains duplicate papers")
    binding_ids = [item.candidate.evidence_id for item in manifest.candidate_bindings]
    if len(set(binding_ids)) != len(binding_ids):
        raise ValueError("manifest candidate bindings contain duplicate evidence")
    if len(set(manifest.candidate_priority)) != len(manifest.candidate_priority) or not set(manifest.candidate_priority).issubset(binding_ids):
        raise ValueError("manifest candidate priority does not bind to selected evidence")
    for item in manifest.candidate_bindings:
        candidate = item.candidate
        if item.workspace_id != manifest.scope.workspace_id or candidate.paper_id not in manifest.scope.paper_ids:
            raise ValueError("manifest candidate binding is outside selected scope")
    sources = {source.evidence.evidence_id: source for source in manifest.sources}
    if len(sources) != len(manifest.sources):
        raise ValueError("manifest contains duplicate canonical source identities")
    for source in manifest.sources:
        binding, evidence = source.binding, source.evidence
        if (source.workspace_id != manifest.scope.workspace_id or evidence.ownership.paper_id not in manifest.scope.paper_ids or
            source.workspace_id != evidence.ownership.workspace_id or (binding.evidence_id, binding.paper_id, binding.document_id, binding.pdf_sha256,
            binding.extraction_revision, binding.pipeline_version, binding.schema_version) != (
            evidence.evidence_id, evidence.ownership.paper_id, evidence.ownership.document_id,
            evidence.pdf_sha256, evidence.extraction_revision, evidence.pipeline_version, evidence.schema_version,
        ) or binding.snapshot_id != next((item.candidate.snapshot_id for item in manifest.candidate_bindings
                                         if item.candidate.evidence_id == binding.evidence_id), None)):
            raise ValueError("manifest source binding conflicts with canonical evidence")
        if binding.evidence_id not in binding_ids:
            raise ValueError("manifest source is absent from its candidate bindings")
    expected_bindings = set(manifest.candidate_priority) | {link.source_evidence_id for link in manifest.caption_links}
    if set(binding_ids) != expected_bindings:
        raise ValueError("manifest candidate bindings do not match selected candidates and caption context")
    evidence_by_id = {source.evidence.evidence_id: source.evidence for source in manifest.sources}
    seen_links: set[tuple[str, str]] = set()
    for link in manifest.caption_links:
        relationship = link.relationship
        pair = (link.source_evidence_id, link.target_evidence_id)
        source_evidence, target_evidence = evidence_by_id.get(pair[0]), evidence_by_id.get(pair[1])
        if pair in seen_links or (relationship.source_evidence_id, relationship.target_evidence_id) != pair:
            raise ValueError("manifest caption relationship identity is ambiguous")
        if relationship.validation != "accepted" or not relationship.application_confirmed:
            raise ValueError("manifest caption context is not accepted and application-confirmed")
        if pair[0] not in binding_ids or pair[1] not in binding_ids:
            raise ValueError("manifest caption context endpoint has no source binding")
        included = (pair[0] in evidence_by_id, pair[1] in evidence_by_id)
        if included[0] != included[1]:
            raise ValueError("manifest omitted required caption context membership")
        if included[0] and (not isinstance(source_evidence, TextEvidence) or
                            not isinstance(target_evidence, (TableEvidence, FigureEvidence))):
            raise ValueError("manifest caption context endpoints have invalid modalities")
        if included[0] and (
            source_evidence.ownership != target_evidence.ownership or
            (source_evidence.pdf_sha256, source_evidence.extraction_revision, source_evidence.pipeline_version,
             source_evidence.schema_version) !=
            (target_evidence.pdf_sha256, target_evidence.extraction_revision, target_evidence.pipeline_version,
             target_evidence.schema_version)
        ):
            raise ValueError("manifest caption endpoints do not share canonical source provenance")
        if included[0] and (source_evidence.extraction.status == "failed" or not source_evidence.original_text.strip()):
            raise ValueError("manifest caption context is unusable")
        seen_links.add(pair)
    alias_ids = [item.evidence_id for item in manifest.aliases]
    alias_names = [item.alias for item in manifest.aliases]
    if len(set(alias_ids)) != len(alias_ids) or len(set(alias_names)) != len(alias_names):
        raise ValueError("manifest aliases are ambiguous")
    if set(alias_ids) != set(sources):
        raise ValueError("manifest alias map does not cover exactly its canonical sources")
    expected_aliases = {evidence_id: f"e{index}" for index, evidence_id in enumerate(sorted(sources), start=1)}
    if {item.evidence_id: item.alias for item in manifest.aliases} != expected_aliases or tuple(
        (item.evidence_id, item.alias) for item in manifest.aliases
    ) != tuple((evidence_id, alias) for evidence_id, alias in expected_aliases.items()):
        raise ValueError("manifest aliases are not deterministic")
    seen_representations: set[tuple[str, str]] = set()
    ordered_representation_keys = []
    modality_order = {"text": 0, "table_cells": 1, "image": 2}
    content_bytes = 0
    for rep in manifest.representations:
        if rep.evidence_id not in sources or expected_aliases[rep.evidence_id] != rep.alias:
            raise ValueError("representation has an invalid source binding or alias")
        if _sha256(_representation_body(rep)) != rep.content_sha256:
            raise ValueError("representation content digest mismatch")
        item = sources[rep.evidence_id].evidence
        if (isinstance(item, TextEvidence) and rep.modality != "text") or (
            isinstance(item, FigureEvidence) and rep.modality != "image") or (
            isinstance(item, TableEvidence) and rep.modality not in {"table_cells", "image"}):
            raise ValueError("representation modality conflicts with canonical evidence")
        if rep.modality == "table_cells" and "parser_cells_unverified" not in rep.limitations:
            raise ValueError("parser-derived table cells must be marked unverified")
        if item.extraction.status == "failed":
            raise ValueError("failed evidence cannot appear in a prepared manifest")
        if not set(_limitations(item)).issubset(rep.limitations):
            raise ValueError("representation omits canonical extraction limitations")
        if isinstance(item, TextEvidence) and (rep.modality != "text" or rep.text != item.original_text):
            raise ValueError("text representation does not preserve canonical original text")
        if isinstance(item, TableEvidence):
            if rep.modality == "table_cells" and rep.table_cells != item.cells:
                raise ValueError("table representation does not preserve canonical cells")
            if rep.modality == "image" and (item.crop is None or
                (rep.asset_id, rep.media_type, rep.content_sha256) !=
                (item.crop.asset_id, item.crop.media_type, item.crop.content_sha256)):
                raise ValueError("table image does not match its canonical crop")
        if isinstance(item, FigureEvidence) and (item.crop is None or
            (rep.asset_id, rep.media_type, rep.content_sha256) !=
            (item.crop.asset_id, item.crop.media_type, item.crop.content_sha256)):
            raise ValueError("figure image does not match its canonical crop")
        identity = (rep.evidence_id, rep.modality)
        if identity in seen_representations:
            raise ValueError("duplicate representation")
        seen_representations.add(identity)
        ordered_representation_keys.append((rep.evidence_id, modality_order[rep.modality]))
        content_bytes += len(_representation_body(rep))
    if ordered_representation_keys != sorted(ordered_representation_keys):
        raise ValueError("manifest representations are not in deterministic order")
    if len(sources) > manifest.capacity_limits.max_evidence_objects:
        raise ValueError("manifest exceeds evidence-object capacity")
    if len(manifest.representations) > manifest.capacity_limits.max_representations:
        raise ValueError("manifest exceeds representation capacity")
    if content_bytes > manifest.capacity_limits.max_content_bytes:
        raise ValueError("manifest exceeds content-byte capacity")
    by_evidence: dict[str, list[ManifestRepresentation]] = {}
    for rep in manifest.representations:
        by_evidence.setdefault(rep.evidence_id, []).append(rep)
    for evidence_id, source in sources.items():
        item = source.evidence
        modalities = {rep.modality for rep in by_evidence.get(evidence_id, ())}
        if not modalities:
            raise ValueError("prepared source has no representation")
        if isinstance(item, FigureEvidence):
            expected_modalities = {"image"} if manifest.assembly_requirements.require_figure_crop else modalities
            if modalities != expected_modalities:
                raise ValueError("prepared manifest violates figure representation policy")
        if isinstance(item, TableEvidence):
            expected_modalities = ({"table_cells"} if manifest.assembly_requirements.table_mode == "cells" else
                                   {"image"} if manifest.assembly_requirements.table_mode == "crop" else
                                   {"table_cells", "image"})
            if modalities != expected_modalities:
                raise ValueError("prepared manifest violates table representation policy")
    candidate_binding_map = {item.candidate.evidence_id: item.candidate for item in manifest.candidate_bindings}
    if any(candidate_binding_map[source.evidence.evidence_id] != source.binding for source in manifest.sources):
        raise ValueError("manifest source binding is not the selected candidate binding")
    if any(candidate_binding_map[link.source_evidence_id].snapshot_id !=
           candidate_binding_map[link.target_evidence_id].snapshot_id for link in manifest.caption_links):
        raise ValueError("manifest caption endpoints belong to different snapshots")
    expected = compute_manifest_identity(manifest)
    if manifest.manifest_id != expected:
        raise ValueError("manifest identity hash mismatch")


def validate_prepared_manifest(manifest: PreparedEvidenceManifest) -> PreparedEvidenceManifest:
    """Revalidate even model-constructed or model-copied objects at a trust boundary."""
    return PreparedEvidenceManifest.model_validate(manifest.model_dump(mode="python"))


def validate_text_only_manifest(manifest: PreparedEvidenceManifest) -> PreparedEvidenceManifest:
    """Fail closed unless a prepared manifest contains only text and structured table cells."""
    manifest = validate_prepared_manifest(manifest)
    if any(isinstance(source.evidence, FigureEvidence) for source in manifest.sources):
        raise ValueError("text-only manifest cannot contain figure evidence")
    sources = {source.evidence.evidence_id: source.evidence for source in manifest.sources}
    modalities: dict[str, set[str]] = {}
    for representation in manifest.representations:
        if representation.modality not in {"text", "table_cells"}:
            raise ValueError("text-only manifest contains a visual representation")
        source = sources[representation.evidence_id]
        if isinstance(source, TableEvidence) and representation.modality != "table_cells":
            raise ValueError("text-only table evidence must use structured textual cells")
        modalities.setdefault(representation.evidence_id, set()).add(representation.modality)
    if any(isinstance(source, TableEvidence) and modalities.get(evidence_id) != {"table_cells"}
           for evidence_id, source in sources.items()):
        raise ValueError("text-only manifest table is missing eligible textual cells")
    return manifest


def compute_manifest_identity(manifest: PreparedEvidenceManifest) -> str:
    """Independently recompute the versioned deterministic identity from manifest contents."""
    payload = manifest.model_dump(mode="python", exclude={"manifest_id"})
    return hashlib.sha256(_json_bytes(payload)).hexdigest()


def _source_binding(source: ResolvedSource, evidence: CanonicalEvidence) -> EvidenceCandidate:
    return EvidenceCandidate(paper_id=evidence.ownership.paper_id, document_id=evidence.ownership.document_id,
        snapshot_id=source.snapshot_id, evidence_id=evidence.evidence_id, pdf_sha256=evidence.pdf_sha256,
        extraction_revision=evidence.extraction_revision, pipeline_version=evidence.pipeline_version,
        schema_version=evidence.schema_version)


def prepare_manifest(
    repository: LocalRepository,
    scope: ResearchScope,
    resolved: ResolvedSources,
    assembly: EvidenceAssembly,
    requirements: AssemblyRequirements,
    limits: CapacityLimits,
    *,
    include_figure_crop: bool = True,
) -> PreparedEvidenceManifest:
    """Validate assembled groups and admit whole evidence/context groups within explicit limits."""
    scope = ResearchScope.model_validate(scope.model_dump(mode="python"))
    resolved = ResolvedSources.model_validate(resolved.model_dump(mode="python"))
    requirements = AssemblyRequirements.model_validate(requirements.model_dump(mode="python"))
    limits = CapacityLimits.model_validate(limits.model_dump(mode="python"))
    authoritative = resolve_candidates(repository, scope, tuple(source.candidate for source in resolved.sources))
    if authoritative != resolved:
        raise ValueError("resolved sources or caption relationships differ from persisted canonical evidence")
    validate_assembly(authoritative, assembly, requirements, include_figure_crop=include_figure_crop)
    source_map: dict[str, tuple[ResolvedSource, CanonicalEvidence]] = {}
    for source in authoritative.sources:
        source_map[source.evidence.evidence_id] = (source, source.evidence)
        for caption in source.accepted_captions:
            source_map[caption.evidence_id] = (source, caption)
    assembly_map = {entry.evidence_id: entry for entry in assembly.evidence}
    # Accepted caption and visual target form one indivisible context group.
    parent = {evidence_id: evidence_id for evidence_id in assembly_map}
    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value
    for source in authoritative.sources:
        for caption in source.accepted_captions:
            if source.evidence.evidence_id in parent and caption.evidence_id in parent:
                parent[find(source.evidence.evidence_id)] = find(caption.evidence_id)
    groups: dict[str, list[str]] = {}
    for evidence_id in assembly_map:
        groups.setdefault(find(evidence_id), []).append(evidence_id)
    candidate_priority = tuple(source.evidence.evidence_id for source in authoritative.sources)
    priority = {evidence_id: index for index, evidence_id in enumerate(candidate_priority)}
    for source in authoritative.sources:
        for caption in source.accepted_captions:
            priority.setdefault(caption.evidence_id, priority[source.evidence.evidence_id])
    ordered_groups = sorted((sorted(group) for group in groups.values()),
        key=lambda group: (min(priority[evidence_id] for evidence_id in group), group[0]))
    kept: list[str] = []
    capacity_exclusions: list[str] = []
    used_reps = 0
    used_bytes = 0
    for group in ordered_groups:
        entries = [assembly_map[evidence_id] for evidence_id in group]
        if any(entry.exclusions for entry in entries):
            continue
        group_reps = sum(len(entry.representations) for entry in entries)
        group_bytes = sum(len(_representation_body(ManifestRepresentation(alias="tmp", evidence_id=entry.evidence_id,
            modality=rep.modality, content_sha256=rep.content_sha256, text=rep.text, table_cells=rep.table_cells,
            asset_id=rep.asset_id, media_type=rep.media_type, asset_bytes=rep.asset_bytes, limitations=rep.limitations)))
            for entry in entries for rep in entry.representations)
        reasons = []
        if len(kept) + len(group) > limits.max_evidence_objects:
            reasons.append("max_evidence_objects")
        if used_reps + group_reps > limits.max_representations:
            reasons.append("max_representations")
        if used_bytes + group_bytes > limits.max_content_bytes:
            reasons.append("max_content_bytes")
        if reasons:
            capacity_exclusions.extend(f"{evidence_id}:capacity_limit:{','.join(reasons)}" for evidence_id in group)
            continue
        kept.extend(group)
        used_reps += group_reps
        used_bytes += group_bytes
    kept.sort()
    aliases = {evidence_id: f"e{index}" for index, evidence_id in enumerate(kept, start=1)}
    sources = tuple(ManifestSource(workspace_id=authoritative.workspace_id, binding=_source_binding(*source_map[evidence_id]), evidence=source_map[evidence_id][1])
        for evidence_id in kept)
    reps = tuple(ManifestRepresentation(alias=aliases[evidence_id], evidence_id=evidence_id,
        modality=rep.modality, content_sha256=rep.content_sha256, text=rep.text, table_cells=rep.table_cells,
        asset_id=rep.asset_id, media_type=rep.media_type, asset_bytes=rep.asset_bytes, limitations=rep.limitations)
        for evidence_id in kept for rep in assembly_map[evidence_id].representations)
    alias_map = tuple(AliasMapping(alias=aliases[evidence_id], evidence_id=evidence_id) for evidence_id in kept)
    exclusions = list(assembly.exclusions)
    for group in ordered_groups:
        entries = [assembly_map[evidence_id] for evidence_id in group]
        if any(entry.exclusions for entry in entries):
            reasons = sorted({reason for entry in entries for reason in entry.exclusions})
            exclusions.extend(f"{evidence_id}:atomic_context_excluded:{','.join(reasons)}" for evidence_id in group)
    exclusions = tuple(dict.fromkeys(exclusions))
    candidate_bindings = {source.evidence.evidence_id: ManifestCandidateBinding(workspace_id=authoritative.workspace_id,
        candidate=source.candidate) for source in authoritative.sources}
    caption_links = {}
    for source in authoritative.sources:
        for relationship in source.caption_relationships:
            caption_links[(relationship.source_evidence_id, relationship.target_evidence_id)] = ManifestCaptionLink(
                source_evidence_id=relationship.source_evidence_id,
                target_evidence_id=relationship.target_evidence_id,
                relationship=relationship)
        for caption in source.accepted_captions:
            candidate_bindings.setdefault(caption.evidence_id, ManifestCandidateBinding(
                workspace_id=authoritative.workspace_id, candidate=_source_binding(source, caption)))
    provisional = dict(scope=scope, candidate_priority=candidate_priority,
        candidate_bindings=tuple(candidate_bindings[key] for key in sorted(candidate_bindings)),
        sources=sources, caption_links=tuple(caption_links[key] for key in sorted(caption_links)),
        aliases=alias_map, representations=reps, assembly_requirements=requirements,
        capacity_limits=limits, exclusions=exclusions, capacity_exclusions=tuple(capacity_exclusions), manifest_id="")
    digest = hashlib.sha256(_json_bytes(PreparedEvidenceManifest.model_construct(**provisional).model_dump(mode="python", exclude={"manifest_id"}))).hexdigest()
    manifest = PreparedEvidenceManifest(**(provisional | {"manifest_id": digest}))
    return validate_prepared_manifest(manifest)


def validate_assembly(resolved: ResolvedSources, assembly: EvidenceAssembly, requirements: AssemblyRequirements, *,
                      include_figure_crop: bool = True) -> None:
    """Check that assembled canonical objects and required modality groups match the resolved sources."""
    resolved = ResolvedSources.model_validate(resolved.model_dump(mode="python"))
    assembly = EvidenceAssembly.model_validate(assembly.model_dump(mode="python"))
    requirements = AssemblyRequirements.model_validate(requirements.model_dump(mode="python"))
    expected: dict[str, CanonicalEvidence] = {}
    for source in resolved.sources:
        candidate, item = source.candidate, source.evidence
        if candidate.paper_id not in resolved.paper_ids or source.snapshot_id != candidate.snapshot_id or source.modality != item.modality:
            raise ValueError("resolved source scope, snapshot or modality binding is invalid")
        if (candidate.evidence_id, candidate.paper_id, candidate.document_id, candidate.pdf_sha256,
            candidate.extraction_revision, candidate.pipeline_version, candidate.schema_version) != (
            item.evidence_id, item.ownership.paper_id, item.ownership.document_id, item.pdf_sha256,
            item.extraction_revision, item.pipeline_version, item.schema_version,
        ) or item.ownership.workspace_id != resolved.workspace_id:
            raise ValueError("resolved candidate does not bind to its canonical evidence")
        expected[source.evidence.evidence_id] = source.evidence
        relationship_keys = set()
        for caption in source.accepted_captions:
            if (caption.ownership.workspace_id, caption.ownership.paper_id, caption.ownership.document_id,
                caption.pdf_sha256, caption.extraction_revision, caption.pipeline_version, caption.schema_version) != (
                item.ownership.workspace_id, item.ownership.paper_id, item.ownership.document_id,
                item.pdf_sha256, item.extraction_revision, item.pipeline_version, item.schema_version,
            ) or not isinstance(item, (FigureEvidence, TableEvidence)):
                raise ValueError("accepted caption source binding is invalid")
            expected[caption.evidence_id] = caption
        for relationship in source.caption_relationships:
            pair = (relationship.source_evidence_id, relationship.target_evidence_id)
            if (relationship.validation != "accepted" or not relationship.application_confirmed or
                pair[1] != source.evidence.evidence_id or
                pair[0] not in {caption.evidence_id for caption in source.accepted_captions}):
                raise ValueError("resolved caption provenance is not an accepted persisted relationship")
            relationship_keys.add(pair)
        if relationship_keys != {(caption.evidence_id, source.evidence.evidence_id)
                                 for caption in source.accepted_captions}:
            raise ValueError("resolved caption relationship and caption objects do not match")
    actual = {entry.evidence_id: entry for entry in assembly.evidence}
    if len(actual) != len(assembly.evidence) or set(actual) != set(expected):
        raise ValueError("assembly does not match resolved canonical candidates")
    aliases = [entry.alias for entry in assembly.evidence]
    if len(set(aliases)) != len(aliases):
        raise ValueError("assembly aliases are ambiguous")
    for evidence_id, entry in actual.items():
        if entry.evidence != expected[evidence_id] or entry.evidence_id != entry.evidence.evidence_id:
            raise ValueError("assembly canonical source binding is invalid")
        item = entry.evidence
        modalities = [rep.modality for rep in entry.representations]
        if len(set(modalities)) != len(modalities):
            raise ValueError("assembly contains duplicate representations")
        for rep in entry.representations:
            body = ManifestRepresentation(alias=entry.alias, evidence_id=evidence_id, modality=rep.modality,
                content_sha256=rep.content_sha256, text=rep.text, table_cells=rep.table_cells,
                asset_id=rep.asset_id, media_type=rep.media_type, asset_bytes=rep.asset_bytes, limitations=rep.limitations)
            if _sha256(_representation_body(body)) != rep.content_sha256:
                raise ValueError("assembly representation content digest mismatch")
        if entry.exclusions:
            _validate_entry_exclusions(item, entry, requirements)
            continue
        actual_modalities = set(modalities)
        if isinstance(item, FigureEvidence) and not include_figure_crop:
            raise ValueError("figure evidence is outside the manifest representation policy")
        if isinstance(item, FigureEvidence) and requirements.require_figure_crop and actual_modalities != {"image"}:
            raise ValueError("required figure crop is missing")
        if isinstance(item, TableEvidence):
            required = ({"table_cells"} if requirements.table_mode == "cells" else
                        {"image"} if requirements.table_mode == "crop" else {"table_cells", "image"})
            if actual_modalities != required:
                raise ValueError("table representations do not exactly match the selected policy")


def _validate_entry_exclusions(item: CanonicalEvidence, entry: AssembledEvidence,
                               requirements: AssemblyRequirements) -> None:
    expected: set[str] = set()
    modalities = {rep.modality for rep in entry.representations}
    if item.extraction.status == "failed":
        expected.add("failed_extraction")
    elif isinstance(item, TextEvidence) and not item.original_text.strip():
        expected.add("unusable_evidence:empty_original_text")
    elif isinstance(item, TableEvidence):
        usable_cells = bool(item.cells) and any(cell.text.strip() for cell in item.cells)
        if requirements.table_mode in ("cells", "both") and not usable_cells:
            expected.add("unavailable_required_representation:table_cells")
        if requirements.table_mode in ("crop", "both") and item.crop is None:
            expected.add("unavailable_required_representation:table_crop")
        if not usable_cells and item.crop is None:
            expected.add("unusable_evidence:table_has_no_cells_or_crop")
    elif isinstance(item, FigureEvidence):
        if item.crop is None and requirements.require_figure_crop:
            expected.add("unavailable_required_representation:figure_crop")
        elif item.crop is None:
            expected.add("unusable_evidence:figure_has_no_crop")
    if not expected or set(entry.exclusions) != expected:
        raise ValueError("assembly exclusion is inconsistent with canonical evidence and requirements")
    if item.extraction.status != "failed":
        if isinstance(item, TextEvidence) and modalities:
            raise ValueError("unusable text evidence cannot also carry representations")
        if isinstance(item, FigureEvidence) and "image" in modalities:
            raise ValueError("missing figure crop cannot carry an image representation")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _limitations(evidence: CanonicalEvidence) -> tuple[str, ...]:
    limitations = []
    if evidence.extraction.status == "partial":
        limitations.append("partial_extraction")
    limitations.extend(f"extraction_issue:{issue.code}:{issue.message}" for issue in evidence.extraction.issues)
    return tuple(limitations)


def assemble_representations(
    repository: LocalRepository,
    resolved: ResolvedSources,
    requirements: AssemblyRequirements = AssemblyRequirements(),
    *,
    include_figure_crop: bool = True,
) -> EvidenceAssembly:
    """Assemble representations only for resolved candidates and their accepted captions."""
    resolved = ResolvedSources.model_validate(resolved.model_dump(mode="python"))
    requirements = AssemblyRequirements.model_validate(requirements.model_dump(mode="python"))
    objects: dict[str, tuple[CanonicalEvidence, str]] = {}
    for source in resolved.sources:
        objects[source.evidence.evidence_id] = (source.evidence, source.snapshot_id)
        for caption in source.accepted_captions:
            objects[caption.evidence_id] = (caption, source.snapshot_id)

    assembled: list[AssembledEvidence] = []
    global_exclusions: list[str] = []
    for ordinal, evidence_id in enumerate(sorted(objects), start=1):
        item, snapshot_id = objects[evidence_id]
        alias = f"e{ordinal}"
        reps: list[EvidenceRepresentation] = []
        excluded: list[str] = []
        limitations = _limitations(item)
        if item.extraction.status == "failed":
            excluded.append("failed_extraction")
        elif isinstance(item, TextEvidence):
            if item.original_text.strip():
                body = item.original_text.encode("utf-8")
                reps.append(EvidenceRepresentation(modality="text", text=item.original_text,
                    content_sha256=_sha256(body), limitations=limitations))
            else:
                excluded.append("unusable_evidence:empty_original_text")
        elif isinstance(item, TableEvidence):
            want_cells = requirements.table_mode in ("cells", "both")
            want_crop = requirements.table_mode in ("crop", "both")
            if want_cells:
                if item.cells and any(cell.text.strip() for cell in item.cells):
                    reps.append(EvidenceRepresentation(modality="table_cells", table_cells=item.cells,
                        content_sha256=_sha256(_json_bytes({"cells": [cell.model_dump(mode="json") for cell in item.cells]})),
                        limitations=limitations + ("parser_cells_unverified",)))
                else:
                    excluded.append("unavailable_required_representation:table_cells")
            if want_crop:
                if item.crop is not None:
                    path = repository.resolve_snapshot_asset(resolved.workspace_id, snapshot_id, item.crop)
                    data = path.read_bytes()
                    if _sha256(data) != item.crop.content_sha256:
                        raise ValueError("resolved crop content digest mismatch")
                    reps.append(EvidenceRepresentation(modality="image", content_sha256=item.crop.content_sha256,
                        asset_id=item.crop.asset_id, media_type=item.crop.media_type, asset_bytes=data,
                        limitations=limitations))
                else:
                    excluded.append("unavailable_required_representation:table_crop")
            if not item.cells or not any(cell.text.strip() for cell in item.cells):
                if item.crop is None:
                    excluded.append("unusable_evidence:table_has_no_cells_or_crop")
        elif isinstance(item, FigureEvidence):
            if not include_figure_crop:
                raise ValueError("figure evidence is excluded by the selected assembly policy")
            if item.crop is not None:
                path = repository.resolve_snapshot_asset(resolved.workspace_id, snapshot_id, item.crop)
                data = path.read_bytes()
                if _sha256(data) != item.crop.content_sha256:
                    raise ValueError("resolved crop content digest mismatch")
                reps.append(EvidenceRepresentation(modality="image", content_sha256=item.crop.content_sha256,
                    asset_id=item.crop.asset_id, media_type=item.crop.media_type, asset_bytes=data,
                    limitations=limitations))
            elif requirements.require_figure_crop:
                excluded.append("unavailable_required_representation:figure_crop")
            else:
                excluded.append("unusable_evidence:figure_has_no_crop")
        if excluded:
            global_exclusions.extend(f"{evidence_id}:{reason}" for reason in excluded)
        assembled.append(AssembledEvidence(alias=alias, evidence_id=evidence_id, evidence=item,
            representations=tuple(reps), exclusions=tuple(excluded)))
    return EvidenceAssembly(evidence=tuple(assembled), exclusions=tuple(global_exclusions))


def resolve_candidates(
    repository: LocalRepository,
    scope: ResearchScope,
    candidates: tuple[EvidenceCandidate, ...],
) -> ResolvedSources:
    """Resolve only named candidates against exact persisted snapshots; never trust caller evidence payloads."""
    scope = ResearchScope.model_validate(scope.model_dump(mode="python"))
    candidates = tuple(EvidenceCandidate.model_validate(candidate.model_dump(mode="python")) for candidate in candidates)
    if not candidates:
        raise ValueError("at least one explicit evidence candidate is required")
    if any(candidate.paper_id not in scope.paper_ids for candidate in candidates):
        raise ValueError("candidate paper is outside selected research scope")
    keys = [(candidate.snapshot_id, candidate.evidence_id) for candidate in candidates]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate evidence candidate")

    snapshots = {}
    resolved = []
    for candidate in candidates:
        completed = snapshots.get(candidate.snapshot_id)
        if completed is None:
            completed = repository.completed_snapshot(scope.workspace_id, candidate.snapshot_id)
            snapshots[candidate.snapshot_id] = completed
        snapshot = completed.snapshot
        if (snapshot.workspace_id, snapshot.document_id, snapshot.pdf_sha256, snapshot.extraction_revision,
            snapshot.pipeline_version, snapshot.schema_version) != (
            scope.workspace_id, candidate.document_id, candidate.pdf_sha256, candidate.extraction_revision,
            candidate.pipeline_version, candidate.schema_version,
        ):
            raise ValueError("candidate source identity does not match persisted snapshot")
        matches = [item for item in completed.collection.evidence if item.evidence_id == candidate.evidence_id]
        if len(matches) != 1:
            raise ValueError("candidate evidence is not present exactly once in persisted snapshot")
        item = matches[0]
        if (item.ownership.workspace_id, item.ownership.paper_id, item.ownership.document_id,
            item.pdf_sha256, item.extraction_revision, item.pipeline_version, item.schema_version) != (
            scope.workspace_id, candidate.paper_id, candidate.document_id, candidate.pdf_sha256,
            candidate.extraction_revision, candidate.pipeline_version, candidate.schema_version,
        ):
            raise ValueError("canonical evidence provenance does not match candidate identity")
        crop = getattr(item, "crop", None)
        if crop is not None:
            # This boundary checks workspace, exact snapshot ownership, path containment and digest.
            repository.resolve_snapshot_asset(scope.workspace_id, snapshot.snapshot_id, crop)
        captions = []
        accepted_relationships = []
        for relationship in completed.collection.relationships:
            if (relationship.validation != "accepted" or not relationship.application_confirmed or
                relationship.target_evidence_id != item.evidence_id or not isinstance(item, (FigureEvidence, TableEvidence))):
                continue
            caption = next((record for record in completed.collection.evidence
                            if record.evidence_id == relationship.source_evidence_id), None)
            if isinstance(caption, TextEvidence) and caption.extraction.status != "failed" and caption.original_text.strip():
                captions.append(caption)
                accepted_relationships.append(relationship)
        resolved.append(ResolvedSource(candidate=candidate, evidence=item, snapshot_id=snapshot.snapshot_id,
            modality=item.modality, accepted_captions=tuple(sorted(captions, key=lambda caption: caption.evidence_id)),
            caption_relationships=tuple(sorted(accepted_relationships,
                key=lambda relationship: (relationship.source_evidence_id, relationship.target_evidence_id)))))
    return ResolvedSources(workspace_id=scope.workspace_id, paper_ids=scope.paper_ids, sources=tuple(resolved))
