"""Scoped research retrieval over the existing Phase 5 embedding and retrieval boundary."""
from __future__ import annotations

import math
from typing import Literal, Protocol, Sequence

from pydantic import Field, TypeAdapter, model_validator

from scholarlens.core.models import ResolvedEvidenceHit
from scholarlens.core.research_evidence import (
    AssemblyRequirements,
    CapacityLimits,
    EvidenceCandidate,
    PreparedEvidenceManifest,
    ResolvedSources,
    ResearchScope,
    assemble_representations,
    prepare_manifest,
    resolve_candidates,
)
from scholarlens.core.retrieval import PreparedQueryVector, RankingPolicy
from scholarlens.core.evidence import CanonicalEvidence
from scholarlens.core.evidence import StrictRecord
from scholarlens.storage.repository import LocalRepository, StorageError


class ResearchIndexBinding(StrictRecord):
    """Caller-selected exact index and source snapshot identity for one selected paper."""

    workspace_id: str = Field(min_length=1)
    paper_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    snapshot_id: str = Field(pattern=r"^snap_[0-9a-f]{32}$")
    index_id: str = Field(min_length=1)
    config_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    pdf_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    extraction_revision: str = Field(min_length=1)
    pipeline_version: str = Field(min_length=1)
    schema_version: str = Field(min_length=1)


class ResearchRetrievalRequest(StrictRecord):
    scope: ResearchScope
    query_text: str = Field(min_length=1)
    index_bindings: tuple[ResearchIndexBinding, ...] = Field(min_length=1, max_length=5)
    top_k_per_paper: int = Field(default=5, ge=1)
    ranking_policy: RankingPolicy = RankingPolicy.QUERY_AWARE
    task_kind: Literal["general_qa", "single_paper", "structured_analysis", "cross_paper", "synthesis"] = "general_qa"

    @model_validator(mode="after")
    def valid_request_scope(self) -> "ResearchRetrievalRequest":
        if not self.query_text.strip():
            raise ValueError("research query must contain non-whitespace text")
        paper_order = tuple(binding.paper_id for binding in self.index_bindings)
        if paper_order != self.scope.paper_ids:
            raise ValueError("index bindings must match selected papers in caller priority order")
        if len({binding.index_id for binding in self.index_bindings}) != len(self.index_bindings):
            raise ValueError("each selected paper requires a distinct index identity")
        if len({binding.document_id for binding in self.index_bindings}) != len(self.index_bindings):
            raise ValueError("each selected paper requires a distinct document identity")
        if self.task_kind == "single_paper" and len(self.scope.paper_ids) != 1:
            raise ValueError("single_paper retrieval requires exactly one selected paper")
        return self


class ResearchRetrievedCandidate(StrictRecord):
    candidate_priority: int = Field(ge=1)
    retrieval_rank: int = Field(ge=1)
    cosine_similarity: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    candidate: EvidenceCandidate
    index_binding: ResearchIndexBinding


class ResearchRetrievalResult(StrictRecord):
    scope: ResearchScope
    query_text: str = Field(min_length=1)
    status: Literal["hits", "empty"]
    index_bindings: tuple[ResearchIndexBinding, ...]
    candidates: tuple[ResearchRetrievedCandidate, ...]

    @model_validator(mode="after")
    def consistent_result(self) -> "ResearchRetrievalResult":
        if tuple(binding.paper_id for binding in self.index_bindings) != self.scope.paper_ids:
            raise ValueError("result index bindings must match selected paper priority")
        if any(binding.workspace_id != self.scope.workspace_id for binding in self.index_bindings):
            raise ValueError("result index binding is outside workspace scope")
        if (self.status == "empty") != (not self.candidates):
            raise ValueError("retrieval status must distinguish empty results from candidate results")
        priorities = [item.candidate_priority for item in self.candidates]
        if priorities != list(range(1, len(priorities) + 1)):
            raise ValueError("candidate priorities must be a contiguous retrieval order")
        bindings = {binding.paper_id: binding for binding in self.index_bindings}
        for item in self.candidates:
            if item.candidate.paper_id not in bindings:
                raise ValueError("retrieval candidate is outside selected paper scope")
            if item.index_binding != bindings[item.candidate.paper_id]:
                raise ValueError("retrieval candidate index binding does not match selected source binding")
            if item.index_binding.workspace_id != self.scope.workspace_id:
                raise ValueError("retrieval candidate index is outside workspace scope")
            if item.candidate.document_id != item.index_binding.document_id:
                raise ValueError("retrieval candidate document does not match its index binding")
            if (item.candidate.snapshot_id, item.candidate.pdf_sha256, item.candidate.extraction_revision,
                item.candidate.pipeline_version, item.candidate.schema_version) != (
                item.index_binding.snapshot_id, item.index_binding.pdf_sha256,
                item.index_binding.extraction_revision, item.index_binding.pipeline_version,
                item.index_binding.schema_version,
            ):
                raise ValueError("retrieval candidate source identities do not match index binding")
        return self


class QueryCoverage(StrictRecord):
    query_key: str
    paper_id: str
    retrieved_count: int = Field(ge=0)
    status: Literal["hits", "empty"]

    @model_validator(mode="after")
    def consistent_count(self) -> "QueryCoverage":
        if (self.status == "empty") != (self.retrieved_count == 0):
            raise ValueError("coverage status must reflect retrieved candidate count")
        return self


class ResearchQueryRetrieval(StrictRecord):
    query_key: str
    query_text: str
    result: ResearchRetrievalResult

    @model_validator(mode="after")
    def query_text_is_bound(self) -> "ResearchQueryRetrieval":
        if self.result.query_text != self.query_text:
            raise ValueError("query result text does not match its orchestration binding")
        return self


class ResearchOrchestrationResult(StrictRecord):
    scope: ResearchScope
    task_kind: Literal["general_qa", "single_paper", "structured_analysis", "cross_paper", "synthesis"]
    query_results: tuple[ResearchQueryRetrieval, ...]
    coverage: tuple[QueryCoverage, ...]
    query_vector_count: int = Field(ge=0)

    @model_validator(mode="after")
    def coverage_is_complete(self) -> "ResearchOrchestrationResult":
        expected = {
            (query.query_key, paper_id)
            for query in self.query_results
            for paper_id in self.scope.paper_ids
        }
        actual = {(item.query_key, item.paper_id) for item in self.coverage}
        if actual != expected or len(actual) != len(self.coverage):
            raise ValueError("coverage diagnostics must contain one row per query and selected paper")
        if any(query.result.scope != self.scope for query in self.query_results):
            raise ValueError("query result scope differs from orchestration scope")
        expected_counts = {
            (query.query_key, paper_id): sum(candidate.candidate.paper_id == paper_id
                for candidate in query.result.candidates)
            for query in self.query_results for paper_id in self.scope.paper_ids
        }
        if any(item.retrieved_count != expected_counts[(item.query_key, item.paper_id)] for item in self.coverage):
            raise ValueError("coverage diagnostics do not match retrieved candidate counts")
        return self


class SupplementaryRetrievalPlan(StrictRecord):
    """One caller-bounded query that may run only for a matching explicit gap."""

    query_key: str
    query_text: str = Field(min_length=1)
    target_paper_ids: tuple[str, ...] = Field(min_length=1, max_length=5)
    trigger: Literal["retrieval_gap", "representation_gap"]
    required_representation: Literal["table_cells", "table_crop", "figure_crop"] | None = None
    ranking_policy: RankingPolicy = RankingPolicy.QUERY_AWARE
    max_candidates: int = Field(default=5, ge=1, le=25)

    @model_validator(mode="after")
    def valid_gap_kind(self) -> "SupplementaryRetrievalPlan":
        if not self.query_text.strip() or len(set(self.target_paper_ids)) != len(self.target_paper_ids):
            raise ValueError("supplementary query and paper scope must be nonblank and unique")
        if (self.trigger == "representation_gap") != (self.required_representation is not None):
            raise ValueError("representation gaps require an exact missing representation")
        return self


class SupplementaryRetrievalOutcome(StrictRecord):
    trigger: Literal["retrieval_gap", "representation_gap"]
    query_key: str
    status: Literal["not_triggered", "performed_empty", "performed_hits"]
    reasons: tuple[str, ...]
    candidate_ids: tuple[str, ...] = ()


class QueryPaperCandidatePool(StrictRecord):
    query_key: str
    paper_id: str
    evidence_ids: tuple[str, ...]


class ResearchPreparationResult(StrictRecord):
    status: Literal["prepared", "empty_retrieval"]
    manifest: PreparedEvidenceManifest | None
    initial_retrieval: ResearchOrchestrationResult
    supplementary_retrieval: ResearchQueryRetrieval | None
    supplementary_outcome: SupplementaryRetrievalOutcome | None
    query_candidate_pools: tuple[QueryPaperCandidatePool, ...]
    candidate_priority: tuple[str, ...]
    representation_exclusions: tuple[str, ...]
    capacity_exclusions: tuple[str, ...]

    @model_validator(mode="after")
    def bind_manifest_priority(self) -> "ResearchPreparationResult":
        if (self.status == "empty_retrieval") != (self.manifest is None):
            raise ValueError("preparation status and manifest presence disagree")
        if self.manifest is not None:
            if self.manifest.scope != self.initial_retrieval.scope:
                raise ValueError("prepared manifest and retrieval scope differ")
            if self.manifest.candidate_priority != self.candidate_priority:
                raise ValueError("manifest priority differs from integrated candidate order")
            if self.representation_exclusions != self.manifest.exclusions:
                raise ValueError("representation exclusions differ from prepared manifest")
            if self.capacity_exclusions != self.manifest.capacity_exclusions:
                raise ValueError("capacity exclusions differ from prepared manifest")
        if self.supplementary_outcome is None:
            if self.supplementary_retrieval is not None:
                raise ValueError("supplementary retrieval requires an outcome record")
        elif (self.supplementary_outcome.status == "not_triggered") != (self.supplementary_retrieval is None):
            raise ValueError("supplementary outcome and performed retrieval disagree")
        return self


class ResearchSearchBoundary(Protocol):
    """Existing LocalEmbeddingService-compatible search boundary, commonly supplied as a fake in tests."""

    @property
    def configuration_identity(self) -> str: ...

    def query(
        self,
        workspace_id: str,
        query_text: str,
        *,
        top_k: int = 5,
        paper_ids: Sequence[str] | None = None,
        index_id: str | None = None,
        ranking_policy: RankingPolicy | str = RankingPolicy.RAW_COSINE,
    ) -> tuple[ResolvedEvidenceHit, ...]: ...

    def validate_index_binding(self, binding: ResearchIndexBinding) -> None: ...

    def embed_query_vector(self, query_text: str) -> PreparedQueryVector: ...

    def query_with_vector(
        self, workspace_id: str, query_text: str, query_vector: PreparedQueryVector, *,
        top_k: int = 5, paper_ids: Sequence[str] | None = None,
        index_id: str | None = None, index_ids: Sequence[str] | None = None,
        ranking_policy: RankingPolicy | str = RankingPolicy.RAW_COSINE,
    ) -> tuple[ResolvedEvidenceHit, ...]: ...


class ResearchRetrievalIntegrityError(RuntimeError):
    """The selected index, source snapshot, or resolved hit failed identity validation."""


def _preflight_indexes(
    search: ResearchSearchBoundary,
    request: ResearchRetrievalRequest,
    *,
    expected_configuration_identity: str | None = None,
) -> str:
    """Shared exact-index validation; must finish before obtaining any query vector."""
    config_identity = search.configuration_identity
    if expected_configuration_identity is not None and config_identity != expected_configuration_identity:
        raise ResearchRetrievalIntegrityError("embedding configuration changed during research operation")
    for binding in request.index_bindings:
        if binding.workspace_id != request.scope.workspace_id or binding.paper_id not in request.scope.paper_ids:
            raise ResearchRetrievalIntegrityError("index binding is outside selected workspace or paper scope")
        if binding.config_id != config_identity:
            raise ResearchRetrievalIntegrityError("selected index configuration differs from active query embedder")
    for binding in request.index_bindings:
        try:
            search.validate_index_binding(binding)
        except (StorageError, ValueError) as exc:
            raise ResearchRetrievalIntegrityError("selected index failed persisted ownership, readiness, snapshot, configuration, or runtime validation") from exc
    return config_identity


def _validate_prepared_vector(
    vector: PreparedQueryVector, query_text: str, configuration_identity: str,
) -> None:
    try:
        checked = PreparedQueryVector.model_validate(vector.model_dump(mode="python"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ResearchRetrievalIntegrityError("query embedder returned an invalid prepared vector contract") from exc
    if checked.query_text != query_text:
        raise ResearchRetrievalIntegrityError("prepared query vector belongs to a different query")
    if checked.configuration_identity != configuration_identity:
        raise ResearchRetrievalIntegrityError("prepared query vector belongs to a different embedding configuration")


def _execute_query(
    repository: LocalRepository,
    search: ResearchSearchBoundary,
    request: ResearchRetrievalRequest,
    query_text: str,
    vector: PreparedQueryVector,
    *,
    global_mode: bool,
    global_ranking_policy: RankingPolicy | None = None,
) -> ResearchRetrievalResult:
    _validate_prepared_vector(vector, query_text, search.configuration_identity)
    pairs: list[tuple[ResearchIndexBinding, ResolvedEvidenceHit]] = []
    if global_mode:
        hits = search.query_with_vector(request.scope.workspace_id, query_text, vector,
            top_k=request.top_k_per_paper, paper_ids=request.scope.paper_ids,
            index_ids=tuple(binding.index_id for binding in request.index_bindings),
            ranking_policy=global_ranking_policy or RankingPolicy.QUERY_AWARE)
        by_paper = {binding.paper_id: binding for binding in request.index_bindings}
        for item in hits:
            binding = by_paper.get(item.evidence.ownership.paper_id)
            if binding is None:
                raise ResearchRetrievalIntegrityError("global retrieval returned a foreign paper")
            pairs.append((binding, item))
    else:
        for binding in request.index_bindings:
            hits = search.query_with_vector(request.scope.workspace_id, query_text, vector,
                top_k=request.top_k_per_paper, paper_ids=(binding.paper_id,), index_id=binding.index_id,
                ranking_policy=request.ranking_policy)
            pairs.extend((binding, item) for item in hits)
    return _adapt_hits(repository, request.scope, query_text, request.index_bindings, pairs,
        global_order=global_mode)


def retrieve_research_candidates(
    repository: LocalRepository,
    search: ResearchSearchBoundary,
    request: ResearchRetrievalRequest,
) -> ResearchRetrievalResult:
    """Compatibility entry point sharing exact-index preflight and retrieval adaptation."""
    request = ResearchRetrievalRequest.model_validate(request.model_dump(mode="python"))
    config_identity = _preflight_indexes(search, request)
    vector = search.embed_query_vector(request.query_text)
    _validate_prepared_vector(vector, request.query_text, config_identity)
    # Preserve 6A.2a semantics: this entry point retrieves independently per paper.
    hits = _execute_query(repository, search, request, request.query_text, vector, global_mode=False)
    return hits


def _adapt_hits(
    repository: LocalRepository,
    scope: ResearchScope,
    query_text: str,
    bindings: tuple[ResearchIndexBinding, ...],
    ordered_hits: Sequence[tuple[ResearchIndexBinding, ResolvedEvidenceHit]],
    *,
    global_order: bool = False,
) -> ResearchRetrievalResult:
    candidates: list[EvidenceCandidate] = []
    checked: list[tuple[ResearchIndexBinding, ResolvedEvidenceHit]] = []
    last_rank: dict[str, int] = {}
    seen: set[tuple[str, str]] = set()
    previous_global_rank = 0
    for binding, resolved in ordered_hits:
        try:
            evidence = TypeAdapter(CanonicalEvidence).validate_python(resolved.evidence.model_dump(mode="python"))
            hit = resolved.hit
            prior_rank = previous_global_rank if global_order else last_rank.get(binding.paper_id, 0)
            if (hit.rank != prior_rank + 1 or not math.isfinite(hit.cosine_similarity)
                    or not -1.0 <= hit.cosine_similarity <= 1.0 or hit.evidence_id != evidence.evidence_id):
                raise ValueError("invalid hit rank, score, or evidence identity")
            expected = (scope.workspace_id, binding.paper_id, binding.document_id, binding.pdf_sha256,
                binding.extraction_revision, binding.pipeline_version, binding.schema_version)
            actual = (evidence.ownership.workspace_id, evidence.ownership.paper_id, evidence.ownership.document_id,
                evidence.pdf_sha256, evidence.extraction_revision, evidence.pipeline_version, evidence.schema_version)
            if actual != expected or binding.paper_id not in scope.paper_ids:
                raise ValueError("hit conflicts with selected source binding")
            key = (binding.document_id, evidence.evidence_id)
            if key in seen:
                raise ValueError("duplicate canonical evidence in retrieval results")
            seen.add(key)
            last_rank[binding.paper_id] = hit.rank
            previous_global_rank = hit.rank
        except (AttributeError, TypeError, ValueError) as exc:
            raise ResearchRetrievalIntegrityError("retriever returned invalid or incompatible resolved evidence") from exc
        candidate = EvidenceCandidate(paper_id=binding.paper_id, document_id=binding.document_id,
            snapshot_id=binding.snapshot_id, evidence_id=evidence.evidence_id, pdf_sha256=evidence.pdf_sha256,
            extraction_revision=evidence.extraction_revision, pipeline_version=evidence.pipeline_version,
            schema_version=evidence.schema_version)
        candidates.append(candidate)
        checked.append((binding, ResolvedEvidenceHit(hit=hit, evidence=evidence)))
    if candidates:
        try:
            authoritative = resolve_candidates(repository, scope, tuple(candidates))
        except (StorageError, ValueError) as exc:
            raise ResearchRetrievalIntegrityError("retrieval hit did not resolve to authoritative persisted evidence") from exc
        if tuple(source.evidence.evidence_id for source in authoritative.sources) != tuple(c.evidence_id for c in candidates):
            raise ResearchRetrievalIntegrityError("authoritative resolution changed retrieval identity or order")
    items = tuple(ResearchRetrievedCandidate(candidate_priority=priority, retrieval_rank=hit.hit.rank,
        cosine_similarity=hit.hit.cosine_similarity, candidate=candidate, index_binding=binding)
        for priority, ((binding, hit), candidate) in enumerate(zip(checked, candidates), start=1))
    return ResearchRetrievalResult(scope=scope, query_text=query_text,
        status="hits" if items else "empty", index_bindings=bindings, candidates=items)


def orchestrate_research_retrieval(
    repository: LocalRepository,
    search: ResearchSearchBoundary,
    request: ResearchRetrievalRequest,
) -> ResearchOrchestrationResult:
    """Public task-aware retrieval entry point with operation-local vector caching."""
    return _run_research_orchestration(repository, search, request)[0]


def _query_specs(request: ResearchRetrievalRequest) -> tuple[tuple[str, str], ...]:
    from scholarlens.core.analysis import FIELD_DEFINITIONS

    if request.task_kind in ("general_qa", "single_paper"):
        return (("query", request.query_text),)
    if request.task_kind == "structured_analysis":
        return tuple((definition.name, definition.query) for definition in FIELD_DEFINITIONS)
    return ((request.task_kind, request.query_text),)


def _run_research_orchestration(
    repository: LocalRepository,
    search: ResearchSearchBoundary,
    request: ResearchRetrievalRequest,
) -> tuple[ResearchOrchestrationResult, dict[tuple[str, str], PreparedQueryVector]]:
    """Run bounded task-aware retrieval after exact persisted-index preflight."""
    request = ResearchRetrievalRequest.model_validate(request.model_dump(mode="python"))
    config_identity = _preflight_indexes(search, request)
    queries = _query_specs(request)

    vectors: dict[tuple[str, str], PreparedQueryVector] = {}
    query_results: list[ResearchQueryRetrieval] = []
    coverage: list[QueryCoverage] = []
    for query_key, query_text in queries:
        cache_key = (query_text, config_identity)
        if cache_key not in vectors:
            vector = search.embed_query_vector(query_text)
            _validate_prepared_vector(vector, query_text, config_identity)
            vectors[cache_key] = vector
        vector = vectors[cache_key]
        global_mode = request.task_kind == "general_qa"
        result = _execute_query(repository, search, request, query_text, vector, global_mode=global_mode)
        query_results.append(ResearchQueryRetrieval(query_key=query_key, query_text=query_text, result=result))
        counts = {paper_id: 0 for paper_id in request.scope.paper_ids}
        for item in result.candidates:
            counts[item.candidate.paper_id] += 1
        coverage.extend(QueryCoverage(query_key=query_key, paper_id=paper_id,
            retrieved_count=count, status="hits" if count else "empty") for paper_id, count in counts.items())
    return (ResearchOrchestrationResult(scope=request.scope, task_kind=request.task_kind,
        query_results=tuple(query_results), coverage=tuple(coverage), query_vector_count=len(vectors)), vectors)


def prepare_research_operation(
    repository: LocalRepository,
    search: ResearchSearchBoundary,
    request: ResearchRetrievalRequest,
    requirements: AssemblyRequirements,
    limits: CapacityLimits,
    *,
    supplementary_plan: SupplementaryRetrievalPlan | None = None,
) -> ResearchPreparationResult:
    """Integrate retrieval, optional one-pass supplementation and authoritative manifest preparation."""
    request = ResearchRetrievalRequest.model_validate(request.model_dump(mode="python"))
    if supplementary_plan is not None:
        supplementary_plan = SupplementaryRetrievalPlan.model_validate(
            supplementary_plan.model_dump(mode="python"))
        if not set(supplementary_plan.target_paper_ids).issubset(request.scope.paper_ids):
            raise ValueError("supplementary target papers are outside selected research scope")
        valid_query_keys = {key for key, _ in _query_specs(request)}
        if supplementary_plan.query_key not in valid_query_keys:
            raise ValueError("supplementary plan must target an existing initial retrieval query")

    initial, vectors = _run_research_orchestration(repository, search, request)
    operation_configuration_identity = request.index_bindings[0].config_id
    query_map = {item.query_key: item for item in initial.query_results}
    initial_candidates: list[EvidenceCandidate] = []
    initial_ids: set[str] = set()
    query_pools: list[QueryPaperCandidatePool] = []
    for query in initial.query_results:
        for paper_id in request.scope.paper_ids:
            ids = tuple(item.candidate.evidence_id for item in query.result.candidates
                        if item.candidate.paper_id == paper_id)
            query_pools.append(QueryPaperCandidatePool(query_key=query.query_key, paper_id=paper_id,
                evidence_ids=ids))
        for item in query.result.candidates:
            candidate = item.candidate
            prior = next((existing for existing in initial_candidates
                          if existing.evidence_id == candidate.evidence_id), None)
            if prior is not None and prior != candidate:
                raise ResearchRetrievalIntegrityError("duplicate evidence identity has conflicting source bindings")
            if candidate.evidence_id not in initial_ids:
                initial_candidates.append(candidate)
                initial_ids.add(candidate.evidence_id)

    initial_resolved: ResolvedSources | None = None
    initial_assembly = None
    if initial_candidates:
        initial_resolved = resolve_candidates(repository, request.scope, tuple(initial_candidates))
        initial_assembly = assemble_representations(repository, initial_resolved, requirements)

    supplementary_retrieval: ResearchQueryRetrieval | None = None
    supplementary_outcome: SupplementaryRetrievalOutcome | None = None
    supplementary_candidates: tuple[EvidenceCandidate, ...] = ()
    if supplementary_plan is not None:
        query_result = query_map[supplementary_plan.query_key]
        gaps: list[str] = []
        target_papers: list[str] = []
        if supplementary_plan.trigger == "retrieval_gap":
            coverage_by_paper = {item.paper_id: item for item in initial.coverage
                                 if item.query_key == supplementary_plan.query_key}
            for paper_id in supplementary_plan.target_paper_ids:
                coverage = coverage_by_paper[paper_id]
                if coverage.retrieved_count == 0:
                    target_papers.append(paper_id)
                    gaps.append(f"retrieval_gap:{supplementary_plan.query_key}:{paper_id}")
        else:
            if initial_assembly is not None:
                missing = f"unavailable_required_representation:{supplementary_plan.required_representation}"
                gap_candidate_ids = {entry.evidence_id for entry in initial_assembly.evidence
                                     if missing in entry.exclusions}
                for paper_id in supplementary_plan.target_paper_ids:
                    ids = {item.candidate.evidence_id for item in query_result.result.candidates
                           if item.candidate.paper_id == paper_id}
                    matching = sorted(ids.intersection(gap_candidate_ids))
                    if matching:
                        target_papers.append(paper_id)
                        gaps.extend(f"representation_gap:{supplementary_plan.required_representation}:{paper_id}:{eid}"
                                    for eid in matching)
        if target_papers:
            selected_bindings = tuple(binding for binding in request.index_bindings
                                      if binding.paper_id in target_papers)
            selected_scope = ResearchScope(workspace_id=request.scope.workspace_id,
                                           paper_ids=tuple(paper for paper in request.scope.paper_ids
                                                           if paper in target_papers))
            supplement_request = ResearchRetrievalRequest(
                scope=selected_scope,
                query_text=supplementary_plan.query_text,
                index_bindings=selected_bindings,
                top_k_per_paper=supplementary_plan.max_candidates,
                ranking_policy=supplementary_plan.ranking_policy,
                task_kind="cross_paper" if len(target_papers) > 1 else "single_paper",
            )
            _preflight_indexes(search, supplement_request,
                expected_configuration_identity=operation_configuration_identity)
            cache_key = (supplementary_plan.query_text, operation_configuration_identity)
            if cache_key not in vectors:
                vector = search.embed_query_vector(supplementary_plan.query_text)
                _validate_prepared_vector(vector, supplementary_plan.query_text, operation_configuration_identity)
                vectors[cache_key] = vector
            supplement_result = _execute_query(repository, search, supplement_request,
                supplementary_plan.query_text, vectors[cache_key], global_mode=True,
                global_ranking_policy=supplementary_plan.ranking_policy)
            supplementary_retrieval = ResearchQueryRetrieval(
                query_key=f"supplementary:{supplementary_plan.query_key}",
                query_text=supplementary_plan.query_text, result=supplement_result)
            supplementary_candidates = tuple(item.candidate for item in supplement_result.candidates)
            for paper_id in selected_scope.paper_ids:
                ids = tuple(item.candidate.evidence_id for item in supplement_result.candidates
                            if item.candidate.paper_id == paper_id)
                query_pools.append(QueryPaperCandidatePool(
                    query_key=supplementary_retrieval.query_key, paper_id=paper_id, evidence_ids=ids))
            supplementary_outcome = SupplementaryRetrievalOutcome(
                trigger=supplementary_plan.trigger, query_key=supplementary_plan.query_key,
                status="performed_hits" if supplementary_candidates else "performed_empty",
                reasons=tuple(gaps), candidate_ids=tuple(item.evidence_id for item in supplementary_candidates))
        else:
            supplementary_outcome = SupplementaryRetrievalOutcome(
                trigger=supplementary_plan.trigger, query_key=supplementary_plan.query_key,
                status="not_triggered", reasons=("requested_gap_not_observed",))

    candidates = list(initial_candidates)
    known = set(initial_ids)
    for candidate in supplementary_candidates:
        prior = next((existing for existing in candidates if existing.evidence_id == candidate.evidence_id), None)
        if prior is not None and prior != candidate:
            raise ResearchRetrievalIntegrityError("supplementary candidate conflicts with initial source binding")
        if candidate.evidence_id not in known:
            candidates.append(candidate)
            known.add(candidate.evidence_id)

    if not candidates:
        return ResearchPreparationResult(status="empty_retrieval", manifest=None,
            initial_retrieval=initial, supplementary_retrieval=supplementary_retrieval,
            supplementary_outcome=supplementary_outcome, query_candidate_pools=tuple(query_pools),
            candidate_priority=(), representation_exclusions=(), capacity_exclusions=())

    resolved = resolve_candidates(repository, request.scope, tuple(candidates))
    assembly = assemble_representations(repository, resolved, requirements)
    manifest = prepare_manifest(repository, request.scope, resolved, assembly, requirements, limits)
    return ResearchPreparationResult(
        status="prepared", manifest=manifest, initial_retrieval=initial,
        supplementary_retrieval=supplementary_retrieval, supplementary_outcome=supplementary_outcome,
        query_candidate_pools=tuple(query_pools),
        candidate_priority=manifest.candidate_priority,
        representation_exclusions=manifest.exclusions,
        capacity_exclusions=manifest.capacity_exclusions,
    )
