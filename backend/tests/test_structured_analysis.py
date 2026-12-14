import json

import pytest
from pydantic import ValidationError

from scholarlens.core.analysis import EXTRACTION_GROUPS
from scholarlens.core.inference import InferenceSettings
from scholarlens.core.research_evidence import (AssemblyRequirements, CapacityLimits, ResearchScope,
    assemble_representations, prepare_manifest, resolve_candidates)
from scholarlens.core.research_retrieval import (QueryCoverage, ResearchIndexBinding,
    ResearchOrchestrationResult, ResearchQueryRetrieval, ResearchRetrievedCandidate,
    ResearchRetrievalResult)
from scholarlens.core.structured_analysis import (
    AnalysisFieldResponse, AnalysisResponseError, group_identity, prepare_analysis_group,
    prepare_group_manifest, group_prompt,
    response_model, validate_analysis_response,
)
from scholarlens.core.inference import serialize_manifest_request
from scholarlens.core.analysis import FIELD_DEFINITIONS
from test_research_evidence_sources import _assembly_fixture, _manifest_fixture, _source


def _manifest(tmp_path):
    repo, scope, resolved, requirements, assembly = _manifest_fixture(tmp_path)
    return prepare_manifest(repo, scope, resolved, assembly, requirements,
        CapacityLimits(max_evidence_objects=5, max_representations=8, max_content_bytes=100_000))


def _field(status="extracted", *, aliases=("e1",), value="Accuracy was 91.2% (95% CI 88–94) on Dataset X."):
    return {"status": status, "findings": [] if status == "insufficient_evidence" else [{
        "value": value, "evidence_aliases": list(aliases),
        "scientific_conditions": ["five-fold cross-validation"],
        "relevant_limitations": ["single-site cohort"],
    }]}


def _response(group, aliases=("e1",)):
    return {definition.name: _field(aliases=aliases) for definition in group.fields}


def test_contract_covers_all_eleven_fields_and_prepares_all_modalities(tmp_path):
    manifest = _manifest(tmp_path)
    assert len({name for group in EXTRACTION_GROUPS for name in response_model(group).model_fields}) == 11
    assert {rep.modality for rep in manifest.representations} == {"text", "table_cells", "image"}
    settings = InferenceSettings(model_id="synthetic-model", temperature=0, max_completion_tokens=512,
        reasoning_effort="low")
    for group in EXTRACTION_GROUPS:
        result = prepare_analysis_group(manifest, group, settings, retrieval_identity="r" * 64,
            source_identity="s" * 64)
        assert result.status == "prepared"
        assert result.request.response_schema_json
        assert {part.kind for message in result.request.messages for part in message.content} >= {
            "prompt_text", "evidence_text", "evidence_table", "evidence_image"}


def test_multiple_findings_citations_conditions_and_provenance_are_resolved(tmp_path):
    manifest = _manifest(tmp_path)
    group = EXTRACTION_GROUPS[2]
    aliases = tuple(item.alias for item in manifest.aliases)
    payload = _response(group, aliases[:2])
    payload["key_results"]["findings"].append({
        "value": "The baseline scored 80.0%.", "evidence_aliases": [aliases[0]],
        "scientific_conditions": ["same test split"], "relevant_limitations": [],
    })
    result = validate_analysis_response(json.dumps(payload), manifest, group)
    findings = result.fields["key_results"].findings
    assert len(findings) == 2
    assert findings[0].value.startswith("Accuracy was 91.2%")
    assert findings[0].scientific_conditions == ("five-fold cross-validation",)
    assert findings[0].relevant_limitations == ("single-site cohort",)
    assert findings[0].semantic_status == "unverified"
    assert all(item.ownership.paper_id == "p" for item in findings[0].evidence)


@pytest.mark.parametrize("mutate", [
    lambda data, group: data.pop(group.fields[0].name),
    lambda data, group: data.update({"unexpected": _field()}),
    lambda data, group: data.update({group.fields[0].name: {"status": "extracted", "findings": "bad"}}),
])
def test_missing_unexpected_and_malformed_fields_fail_closed(tmp_path, mutate):
    group = EXTRACTION_GROUPS[0]
    payload = _response(group)
    mutate(payload, group)
    with pytest.raises(AnalysisResponseError):
        validate_analysis_response(json.dumps(payload), _manifest(tmp_path), group)


def test_duplicate_and_unknown_aliases_are_rejected(tmp_path):
    manifest = _manifest(tmp_path)
    group = EXTRACTION_GROUPS[0]
    payload = _response(group, ("e1", "e1"))
    with pytest.raises(AnalysisResponseError):
        validate_analysis_response(json.dumps(payload), manifest, group)
    payload = _response(group, ("not-a-real-alias",))
    with pytest.raises(AnalysisResponseError, match="unknown evidence alias"):
        validate_analysis_response(json.dumps(payload), manifest, group)


def test_insufficient_and_mixed_partial_states_are_distinct(tmp_path):
    manifest = _manifest(tmp_path)
    group = EXTRACTION_GROUPS[0]
    payload = {definition.name: _field("insufficient_evidence") for definition in group.fields}
    assert validate_analysis_response(json.dumps(payload), manifest, group).status == "insufficient_evidence"
    payload[group.fields[0].name] = _field("partial_evidence")
    assert validate_analysis_response(json.dumps(payload), manifest, group).status == "partial_evidence"
    payload[group.fields[0].name] = _field("extracted")
    payload[group.fields[1].name] = _field("insufficient_evidence")
    assert validate_analysis_response(json.dumps(payload), manifest, group).status == "partial_evidence"
    with pytest.raises(ValidationError):
        AnalysisFieldResponse(status="insufficient_evidence", findings=(_field()["findings"][0],))


def test_group_status_requires_uniform_fields_for_complete_statuses(tmp_path):
    manifest = _manifest(tmp_path)
    group = EXTRACTION_GROUPS[0]
    payload = {definition.name: _field("extracted") for definition in group.fields}
    assert validate_analysis_response(json.dumps(payload), manifest, group).status == "extracted"
    payload = {definition.name: _field("insufficient_evidence") for definition in group.fields}
    assert validate_analysis_response(json.dumps(payload), manifest, group).status == "insufficient_evidence"


def test_identities_are_deterministic_and_bind_request_settings_and_sources(tmp_path):
    manifest = _manifest(tmp_path)
    group = EXTRACTION_GROUPS[0]
    settings = InferenceSettings(model_id="synthetic-model", temperature=0, max_completion_tokens=512,
        reasoning_effort="low")
    request = prepare_analysis_group(manifest, group, settings, retrieval_identity="r" * 64,
        source_identity="s" * 64).request
    identity = group_identity(source_identity="s" * 64, retrieval_identity="r" * 64,
        manifest=manifest, group=group, request=request)
    assert identity == group_identity(source_identity="s" * 64, retrieval_identity="r" * 64,
        manifest=manifest, group=group, request=request)
    assert identity != group_identity(source_identity="t" * 64, retrieval_identity="r" * 64,
        manifest=manifest, group=group, request=request)
    assert identity != group_identity(source_identity="s" * 64, retrieval_identity="x" * 64,
        manifest=manifest, group=group, request=request)
    changed_settings = InferenceSettings(model_id="other-model", temperature=0, max_completion_tokens=512,
        reasoning_effort="low")
    changed_request = prepare_analysis_group(manifest, group, changed_settings,
        retrieval_identity="r" * 64, source_identity="s" * 64).request
    assert identity != group_identity(source_identity="s" * 64, retrieval_identity="r" * 64,
        manifest=manifest, group=group, request=changed_request)
    changed_manifest = _manifest_with_limits(tmp_path, CapacityLimits(max_evidence_objects=6,
        max_representations=9, max_content_bytes=110_000))
    with pytest.raises(ValueError, match="different evidence manifest"):
        group_identity(source_identity="s" * 64, retrieval_identity="r" * 64,
            manifest=changed_manifest, group=group, request=request)
    changed_manifest_request = prepare_analysis_group(changed_manifest, group, settings,
        retrieval_identity="r" * 64, source_identity="s" * 64).request
    assert identity != group_identity(source_identity="s" * 64, retrieval_identity="r" * 64,
        manifest=changed_manifest, group=group, request=changed_manifest_request)
    changed_prompt = serialize_manifest_request(manifest, selected_aliases=tuple(item.alias for item in manifest.aliases),
        prompt="changed prompt", settings=settings, response_schema=response_model(group).model_json_schema())
    with pytest.raises(ValueError, match="prompt"):
        group_identity(source_identity="s" * 64, retrieval_identity="r" * 64,
            manifest=manifest, group=group, request=changed_prompt)
    changed_schema = serialize_manifest_request(manifest, selected_aliases=tuple(item.alias for item in manifest.aliases),
        prompt=group_prompt(group), settings=settings, response_schema={"type": "object"})
    with pytest.raises(ValueError, match="schema"):
        group_identity(source_identity="s" * 64, retrieval_identity="r" * 64,
            manifest=manifest, group=group, request=changed_schema)
    other_group_request = prepare_analysis_group(manifest, EXTRACTION_GROUPS[1], settings,
        retrieval_identity="r" * 64, source_identity="s" * 64).request
    with pytest.raises(ValueError, match="schema"):
        group_identity(source_identity="s" * 64, retrieval_identity="r" * 64,
            manifest=manifest, group=group, request=other_group_request)


def test_multi_paper_manifest_is_rejected_for_independent_analysis(tmp_path):
    repo, _, _, _, candidate = _source(tmp_path)
    scope = ResearchScope(workspace_id="w", paper_ids=("p1", "p2"))
    resolved = resolve_candidates(repo, scope, (candidate(0), candidate(2)))
    requirements = AssemblyRequirements()
    assembly = assemble_representations(repo, resolved, requirements)
    manifest = prepare_manifest(repo, scope, resolved, assembly, requirements,
        CapacityLimits(max_evidence_objects=5, max_representations=8, max_content_bytes=100_000))
    with pytest.raises(AnalysisResponseError, match="cross-paper"):
        validate_analysis_response("{}", manifest, EXTRACTION_GROUPS[0])


def test_capacity_exclusion_is_reported_without_request(tmp_path):
    repo, scope, resolved, requirements, assembly = _manifest_fixture(tmp_path)
    manifest = prepare_manifest(repo, scope, resolved, assembly, requirements,
        CapacityLimits(max_evidence_objects=1, max_representations=1, max_content_bytes=32))
    assert manifest.capacity_exclusions
    settings = InferenceSettings(model_id="synthetic-model", temperature=0, max_completion_tokens=512,
        reasoning_effort="low")
    result = prepare_analysis_group(manifest, EXTRACTION_GROUPS[0], settings,
        retrieval_identity="r" * 64, source_identity="s" * 64)
    assert result.status == "capacity_limited"
    assert result.request is None


def _manifest_with_limits(tmp_path, limits):
    alternate = tmp_path / f"manifest-{limits.max_evidence_objects}-{limits.max_representations}-{limits.max_content_bytes}"
    alternate.mkdir(exist_ok=True)
    repo, scope, resolved, requirements, assembly = _manifest_fixture(alternate)
    return prepare_manifest(repo, scope, resolved, assembly, requirements, limits)


def _retrieval_for_candidates(scope, candidates_by_field):
    index_bindings = []
    for definition in FIELD_DEFINITIONS:
        candidates = candidates_by_field.get(definition.name, ())
        if candidates:
            first = candidates[0]
            index_bindings.append(ResearchIndexBinding(workspace_id=scope.workspace_id,
                paper_id=first.paper_id, document_id=first.document_id, snapshot_id=first.snapshot_id,
                index_id=f"index-{first.paper_id}", config_id="a" * 64, pdf_sha256=first.pdf_sha256,
                extraction_revision=first.extraction_revision, pipeline_version=first.pipeline_version,
                schema_version=first.schema_version))
    binding = index_bindings[0]
    queries = []
    coverage = []
    for definition in FIELD_DEFINITIONS:
        candidates = candidates_by_field.get(definition.name, ())
        ranked = tuple(ResearchRetrievedCandidate(candidate_priority=index + 1, retrieval_rank=index + 1,
            cosine_similarity=0.9 - index * 0.01, candidate=candidate, index_binding=binding)
            for index, candidate in enumerate(candidates))
        result = ResearchRetrievalResult(scope=scope, query_text=definition.query,
            status="hits" if ranked else "empty", index_bindings=(binding,), candidates=ranked)
        queries.append(ResearchQueryRetrieval(query_key=definition.name, query_text=definition.query, result=result))
        coverage.append(QueryCoverage(query_key=definition.name, paper_id=scope.paper_ids[0],
            retrieved_count=len(ranked), status="hits" if ranked else "empty"))
    return ResearchOrchestrationResult(scope=scope, task_kind="structured_analysis",
        query_results=tuple(queries), coverage=tuple(coverage), query_vector_count=11)


def test_group_manifests_use_scoped_hits_deduplicate_and_keep_accepted_caption(tmp_path):
    repo, _, _, candidates = _assembly_fixture(tmp_path)
    scope = ResearchScope(workspace_id="w", paper_ids=("p",))
    retrieval = _retrieval_for_candidates(scope, {
        "research_problem": (candidates[0],), "research_question": (candidates[0],),
        "methodology": (candidates[2],), "dataset": (candidates[1],),
        "evaluation_metrics": (candidates[2],),
    })
    limits = CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=100_000)
    requirements = AssemblyRequirements(table_mode="both")
    framing = prepare_group_manifest(repo, retrieval, "p", EXTRACTION_GROUPS[0], requirements, limits)
    technical = prepare_group_manifest(repo, retrieval, "p", EXTRACTION_GROUPS[1], requirements, limits)
    evaluation = prepare_group_manifest(repo, retrieval, "p", EXTRACTION_GROUPS[2], requirements, limits)
    assert framing.manifest_id == prepare_group_manifest(repo, retrieval, "p", EXTRACTION_GROUPS[0],
        requirements, limits).manifest_id
    assert framing.manifest_id != technical.manifest_id
    assert technical.manifest_id != evaluation.manifest_id
    assert len(framing.candidate_priority) == 1  # repeated retrieval hit deduplicated
    assert technical.caption_links
    assert {item.modality for item in technical.representations} == {"text", "table_cells", "image"}
