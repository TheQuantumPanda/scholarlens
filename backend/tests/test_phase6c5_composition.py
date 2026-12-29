"""Focused offline acceptance tests for Phase 6C.5c.2 Task 2A.1 composition."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from scholarlens.phase6c5_runner import ExperimentStore


@pytest.fixture(autouse=True)
def _isolate_composition_tests_from_txt01_gate(monkeypatch):
    monkeypatch.setattr(ExperimentStore, "has_valid_txt01_smoke_gate", lambda self, **_kwargs: True)

from scholarlens.core.accounting import AccountingPolicy, ModelCapabilityProfile
from scholarlens.core.analysis_workflow import BatchConsentGrant, PaperOperationReceipt
from scholarlens.core.evidence import (
    BoundingBox,
    CaptionRelationship,
    EvidenceCollection,
    ExtractionState,
    FigureEvidence,
    Ownership,
    PageGeometry,
    SourceRegion,
    TableCell,
    TableEvidence,
    TextEvidence,
    canonical_evidence_id,
)
from scholarlens.core.grounded_qa import GroundedQAConsentGrant
from scholarlens.core.grounded_synthesis import ASPECT_IDS, SynthesisConsentGrant
from scholarlens.core.relationship_workflow import RelationshipConsentGrant
from scholarlens.core.research_evidence import AssemblyRequirements, CapacityLimits
from scholarlens.core.research_retrieval import ResearchIndexBinding
from scholarlens.core.research_scheduler import ConsentConfirmation, ProviderRateLimit
from scholarlens.core.verification_workflow import VerificationConsentGrant
from scholarlens.embedding import LocalEmbeddingService
from scholarlens.phase6c5_composition import (
    APPROVED_LOCAL_QUOTA_CEILINGS,
    APPROVED_PILOT_CASE_ORDER,
    EVALUATION_MAX_COMPLETION_TOKENS,
    EVALUATION_MODEL_ID,
    EVALUATION_MULTIMODAL_POLICY,
    EVALUATION_TEMPERATURE,
    EVALUATION_TEXT_ONLY_POLICY,
    EVALUATION_TOP_K_PER_PAPER,
    EvaluationProviderConfiguration,
    PaperWorkspaceBinding,
    build_evaluation_registration,
    build_evaluation_scheduler,
    compose_multi_workspace_runtime,
    make_synthetic_pilot_budget,
    make_synthetic_qwen_configuration,
    select_pilot_cases,
)
from scholarlens.phase6c5_preparation import PAPER_GROUP, PreparationRoutingError
from scholarlens.phase6c5_runner import (
    ExperimentConfiguration,
    ExperimentRunner,
    ExperimentStore,
    FrozenBenchmark,
    TaskProjection,
    load_frozen_benchmark,
)
from scholarlens.storage.assets import AssetStore
from scholarlens.storage.database import SQLiteDatabase
from scholarlens.storage.repository import LocalRepository
from scholarlens.storage.retrieval import SQLiteEvidenceRetriever
from test_local_embedding import make_png, stage_crop
from test_research_orchestration import FakeEmbedder, _config


GROUP_WORKSPACES = {group: f"eval-group-{group.lower()}" for group in "ABCD"}
PILOT_PAPERS = ("P01", "P02", "P03", "P04", "P06", "P07", "P08")
ALL_PAPERS = ("P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08")
SECRET_MARKER = "EVALUATOR_SECRET_ONLY_DO_NOT_DISCLOSE"


class _EvaluationTestConsent:
    """Trusted test consent across A no-evidence, B/C generation, and D verification."""

    def __init__(self) -> None:
        self.bound: dict[str, ConsentConfirmation] = {}

    async def obtain_consent(self, authorization):
        if authorization.identity in self.bound:
            return self.bound.pop(authorization.identity)
        return ConsentConfirmation(
            authorization_identity=authorization.identity,
            receipt_id="eval-receipt-" + authorization.identity[:20],
        )

    async def confirm_exact_question(self, plan, authorization):
        receipt_id = "qa-receipt-" + authorization.identity[:20]
        self.bound[authorization.identity] = ConsentConfirmation(
            authorization_identity=authorization.identity,
            receipt_id=receipt_id,
        )
        return GroundedQAConsentGrant(
            plan_identity=plan.plan_identity,
            authorization_identity=authorization.identity,
            receipt_id=receipt_id,
            reserved_tokens=plan.accounting.total_token_reservation,
        )

    async def obtain_batch_confirmation(self, plan, authorizations, existing_operations):
        papers = tuple(auth.paper_ids[0] for auth in authorizations)
        new_budget = sum(auth.max_reserved_tokens for auth in authorizations)
        budget = new_budget + sum(item[2] for item in existing_operations)
        digest = hashlib.sha256(
            (plan.plan_identity + ":" + ",".join(auth.identity for auth in authorizations)).encode("utf-8")
        ).hexdigest()[:24]
        return BatchConsentGrant(
            plan_identity=plan.plan_identity,
            receipt_id="batch-receipt-" + digest,
            approved_paper_ids=papers,
            approved_reserved_tokens=budget,
            new_reserved_tokens=new_budget,
            authorization_identities=tuple(auth.identity for auth in authorizations),
            existing_operations=existing_operations,
        )

    async def bind_paper_receipt(self, grant, plan, authorization):
        receipt_id = "paper-receipt-" + authorization.identity[:20]
        self.bound[authorization.identity] = ConsentConfirmation(
            authorization_identity=authorization.identity,
            receipt_id=receipt_id,
        )
        return PaperOperationReceipt(
            plan_identity=plan.plan_identity,
            paper_id=authorization.paper_ids[0],
            authorization_identity=authorization.identity,
            receipt_id=receipt_id,
        )

    async def confirm_exact_synthesis(self, plan, authorization):
        receipt_id = "syn-receipt-" + authorization.identity[:20]
        self.bound[authorization.identity] = ConsentConfirmation(
            authorization_identity=authorization.identity,
            receipt_id=receipt_id,
        )
        return SynthesisConsentGrant(
            plan_identity=plan.plan_identity,
            authorization_identity=authorization.identity,
            receipt_id=receipt_id,
            reserved_tokens=plan.preparation.accounting.total_token_reservation,
        )

    async def confirm_exact_verification(self, plan, authorization):
        receipt_id = "clm-receipt-" + authorization.identity[:20]
        self.bound[authorization.identity] = ConsentConfirmation(
            authorization_identity=authorization.identity,
            receipt_id=receipt_id,
        )
        return VerificationConsentGrant(
            plan_identity=plan.plan_identity,
            authorization_identity=authorization.identity,
            receipt_id=receipt_id,
            reserved_tokens=plan.total_reserved_tokens,
            total_requests=plan.total_requests,
        )

    async def confirm_exact_relationship_verification(self, plan, authorization):
        receipt_id = "rel-receipt-" + authorization.identity[:20]
        self.bound[authorization.identity] = ConsentConfirmation(
            authorization_identity=authorization.identity,
            receipt_id=receipt_id,
        )
        return RelationshipConsentGrant(
            plan_identity=plan.plan_identity,
            authorization_identity=authorization.identity,
            receipt_id=receipt_id,
            reserved_tokens=plan.planned_reservation,
            total_requests=len(plan.batches),
        )


def _fake_qwen_handler(recorded_requests: list[dict], *, status_code: int = 200):
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        recorded_requests.append(payload)
        if status_code != 200:
            return httpx.Response(status_code, json={"error": {"code": "synthetic_error", "type": "server_error"}})
        schema_wrapper = payload.get("response_format", {}).get("json_schema", {})
        schema = schema_wrapper.get("schema", {})
        schema_name = schema_wrapper.get("name")
        props = schema.get("properties", {})
        prompt_parts = payload["messages"][0]["content"]
        prompt_text = "\n".join(part.get("text", "") for part in prompt_parts if part.get("type") == "text")
        all_text = json.dumps(payload, sort_keys=True)
        if schema_name == "scholarlens_evaluation":
            if "findings" in props:
                body = {
                    "findings": ["Evaluation plain-LLM finding."],
                    "conditions": ["Synthetic condition"],
                    "limitations": ["No retrieved evidence"],
                    "relationship_propositions": [],
                    "abstain": False,
                    "abstention_reason": None,
                }
            elif "research_framing" in props:
                fields_by_group = {
                    "research_framing": ("research_problem", "research_question", "research_gap", "contributions"),
                    "technical_approach": ("methodology", "dataset", "proposed_method"),
                    "evaluation_outcomes": ("evaluation_metrics", "key_results", "limitations", "future_work"),
                }
                body = {
                    group: {
                        name: {"value": None, "status": "insufficient_information", "conditions": [], "limitations": []}
                        for name in names
                    }
                    for group, names in fields_by_group.items()
                }
            else:
                paper_scope = json.loads(payload["messages"][1]["content"][0]["text"])["paper_scope"]
                body = {
                    aspect: {
                        "synthesis": "Synthetic plain synthesis.",
                        "per_paper_positions": [
                            {"paper_id": pid, "position": f"Position for {pid}.", "conditions": [], "limitations": []}
                            for pid in paper_scope
                        ],
                    }
                    for aspect in ASPECT_IDS
                }
        elif "decisions" in props and "relationship_alias" in json.dumps(schema):
            marker = "do not rewrite findings.\n"
            rel_items = json.loads(prompt_text.split(marker, 1)[1].split("\n", 1)[0])
            decisions = []
            for item in rel_items:
                ev_aliases = []
                for prem in item["premises"]:
                    ev_aliases.extend(prem["permitted_evidence"]["original"][:1])
                context = [
                    {
                        "dimension": dim,
                        "status": "comparable" if dim in ("task", "metric", "scope") else "unknown",
                        "reasoning": "Established from cited premise evidence." if dim in ("task", "metric", "scope") else "Not specified.",
                        "evidence_aliases": ev_aliases if dim in ("task", "metric", "scope") else [],
                    }
                    for dim in ("task", "dataset", "metric", "baseline", "method", "experimental_conditions", "scope")
                ]
                decisions.append(
                    {
                        "relationship_alias": item["relationship_alias"],
                        "verdict": "supported",
                        "justification": "Premises consistently support relationship.",
                        "evidence_aliases": ev_aliases,
                        "context": context,
                    }
                )
            body = {"decisions": decisions}
        elif "decisions" in props:
            marker = "Claims and evidence alias permissions (untrusted JSON): "
            claim_items = json.loads(prompt_text.split(marker, 1)[1].split("\n", 1)[0])
            decisions = []
            for item in claim_items:
                ev = item["permitted_evidence_aliases"][:1]
                decisions.append(
                    {
                        "claim_alias": item["claim_alias"],
                        "verdict": "supported",
                        "justification": f"Supported for {item['claim_alias']}.",
                        "evidence_aliases": ev,
                    }
                )
            body = {"decisions": decisions}
        elif any(field in props for field in ("research_problem", "methodology", "evaluation_metrics")):
            aliases = list(dict.fromkeys(re.findall(r"\b(e\d+)\b", prompt_text)))
            ev_alias = aliases[0]
            body = {
                field_name: (
                    {
                        "status": "extracted",
                        "findings": [
                            {
                                "value": f"Synthetic {field_name} value.",
                                "evidence_aliases": [ev_alias],
                                "scientific_conditions": ["Synthetic condition"],
                                "relevant_limitations": ["Synthetic limitation"],
                            }
                        ],
                    }
                    if idx == 0
                    else {"status": "insufficient_evidence", "findings": []}
                )
                for idx, field_name in enumerate(props)
            }
        elif "positions" in props:
            paper_aliases: dict[str, list[str]] = {}
            for part in prompt_parts:
                if part.get("type") == "text":
                    try:
                        parsed = json.loads(part["text"])
                    except ValueError:
                        continue
                    if isinstance(parsed, dict) and "alias" in parsed and "paper_ref" in parsed:
                        paper_aliases.setdefault(parsed["paper_ref"], []).append(parsed["alias"])
            ordered_refs = sorted(paper_aliases)
            positions = []
            finding_refs_by_paper: dict[str, str] = {}
            for aspect_id in ASPECT_IDS:
                for idx, p_ref in enumerate(ordered_refs):
                    if aspect_id == "evaluation_results":
                        f_ref = f"syn-{idx + 1}"
                        finding_refs_by_paper[p_ref] = f_ref
                        positions.append(
                            {
                                "aspect_id": aspect_id,
                                "paper_ref": p_ref,
                                "status": "findings",
                                "coverage_note": f"Synthetic position for {p_ref}.",
                                "findings": [
                                    {
                                        "finding_ref": f_ref,
                                        "text": f"Paper {p_ref} achieved 95% accuracy on synthetic task.",
                                        "evidence_aliases": [paper_aliases[p_ref][0]],
                                        "scientific_conditions": ["Synthetic split"],
                                        "relevant_limitations": ["Synthetic limitation"],
                                    }
                                ],
                            }
                        )
                    else:
                        positions.append(
                            {
                                "aspect_id": aspect_id,
                                "paper_ref": p_ref,
                                "status": "no_extracted_findings",
                                "coverage_note": "Not covered in synthetic fixture.",
                                "findings": [],
                            }
                        )
            relationships = []
            if len(ordered_refs) >= 2:
                relationships.append(
                    {
                        "relationship_ref": "syn-rel-1",
                        "kind": "agreement",
                        "scientific_scope": "Synthetic task agreement across participating papers.",
                        "text": "Participating papers agree on synthetic accuracy.",
                        "material_dimensions": ["task", "metric", "scope"],
                        "target_dimensions": [],
                        "premise_refs": [
                            finding_refs_by_paper[ordered_refs[0]],
                            finding_refs_by_paper[ordered_refs[1]],
                        ],
                    }
                )
            body = {"positions": positions, "relationships": relationships}
        else:
            m_refs = re.search(r"PAPER REFERENCES: (\{.*?\})\n", prompt_text)
            m_aliases = re.search(r"PAPERS WITH SUPPLIED EVIDENCE ALIASES: (\{.*?\})\n", prompt_text)
            paper_refs = json.loads(m_refs.group(1))
            supplied = json.loads(m_aliases.group(1))
            findings = [
                {
                    "finding_ref": f"f-{paper_id}",
                    "paper_ref": p_ref,
                    "text": f"Synthetic grounded finding from {paper_id}.",
                    "evidence_aliases": [supplied[paper_id][0]],
                    "scientific_conditions": ["Synthetic condition"],
                    "relevant_limitations": ["Synthetic limitation"],
                }
                for paper_id, p_ref in paper_refs.items()
            ]
            relationships = []
            if len(findings) >= 2:
                relationships.append(
                    {
                        "relationship_ref": "rel-1",
                        "kind": "agreement",
                        "text": "Papers show consistent results on the synthetic benchmark.",
                        "scientific_scope": "Synthetic multi-paper comparison",
                        "material_dimensions": ["task", "metric", "scope"],
                        "target_dimensions": [],
                        "premise_refs": [findings[0]["finding_ref"], findings[1]["finding_ref"]],
                    }
                )
            body = {"completeness": "complete", "findings": findings, "relationships": relationships}
        assert SECRET_MARKER not in all_text
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(body)}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
            },
        )

    return handler


def _build_synthetic_multi_workspace_corpus(tmp_path: Path, *, include_papers: tuple[str, ...] = PILOT_PAPERS):
    repo = LocalRepository(SQLiteDatabase(tmp_path / "eval_state.sqlite3"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    for ws in GROUP_WORKSPACES.values():
        repo.create_workspace(ws)

    retriever = SQLiteEvidenceRetriever(repo)
    multi_cfg = replace(_config(), evidence_representation=EVALUATION_MULTIMODAL_POLICY)
    text_cfg = replace(_config(), evidence_representation=EVALUATION_TEXT_ONLY_POLICY)
    multi_search = LocalEmbeddingService(repo, retriever, FakeEmbedder(multi_cfg))
    text_search = LocalEmbeddingService(repo, retriever, FakeEmbedder(text_cfg))

    manifest_papers = []
    paper_bindings: dict[str, PaperWorkspaceBinding] = {}
    png_bytes = make_png()

    for paper_id in ALL_PAPERS:
        pdf_bytes = f"%PDF-1.4\n% synthetic {paper_id}\n".encode("utf-8")
        pdf_sha = hashlib.sha256(pdf_bytes).hexdigest()
        manifest_papers.append(
            {
                "paper_id": paper_id,
                "physical_pdf_pages": 4,
                "expected_sha256": pdf_sha,
                "sha256": pdf_sha,
                "fingerprint_match": True,
                "expected_pages_match": True,
            }
        )
        if paper_id not in include_papers:
            continue
        workspace_id = GROUP_WORKSPACES[PAPER_GROUP[paper_id]]
        doc = repo.register_pdf(workspace_id, paper_id=paper_id, source_filename=f"{paper_id}.pdf", pdf_bytes=pdf_bytes)
        snap = repo.create_snapshot(
            workspace_id,
            doc.document_id,
            pdf_sha256=doc.pdf_sha256,
            extraction_revision="local-v1",
            pipeline_version="synthetic-pipe-v1",
            schema_version="1",
        )
        staged, crop_ref = stage_crop(repo, workspace_id, snap.snapshot_id, png_bytes)
        own = Ownership(workspace_id=workspace_id, paper_id=paper_id, document_id=doc.document_id)
        region = SourceRegion(
            geometry=PageGeometry(page_number=2, width_points=300, height_points=400),
            bbox=BoundingBox(x0=10, y0=10, x1=200, y1=180),
            boundary_accuracy="parser_detected",
        )
        text_vals = dict(
            modality="text",
            ownership=own,
            pdf_sha256=doc.pdf_sha256,
            extraction_revision="local-v1",
            pipeline_version="synthetic-pipe-v1",
            schema_version="1",
            page_number=2,
            regions=(region,),
            extraction=ExtractionState(status="complete"),
            original_text=f"Synthetic text passage for {paper_id} reporting metric accuracy 95%.",
            extraction_origin="synthetic",
        )
        text_ev = TextEvidence(
            evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256, "local-v1", text_vals),
            **text_vals,
        )
        cap_vals = dict(
            modality="text",
            ownership=own,
            pdf_sha256=doc.pdf_sha256,
            extraction_revision="local-v1",
            pipeline_version="synthetic-pipe-v1",
            schema_version="1",
            page_number=2,
            regions=(region,),
            extraction=ExtractionState(status="complete"),
            original_text=f"Figure 1 caption for {paper_id} showing model architecture diagram.",
            extraction_origin="synthetic",
        )
        cap_ev = TextEvidence(
            evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256, "local-v1", cap_vals),
            **cap_vals,
        )
        table_vals = dict(
            modality="table",
            ownership=own,
            pdf_sha256=doc.pdf_sha256,
            extraction_revision="local-v1",
            pipeline_version="synthetic-pipe-v1",
            schema_version="1",
            page_number=2,
            regions=(region,),
            extraction=ExtractionState(status="complete"),
            cells=(TableCell(row=0, column=0, text="Metric"), TableCell(row=0, column=1, text="0.95")),
            structure_state="complete",
            crop=crop_ref,
        )
        table_ev = TableEvidence(
            evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256, "local-v1", table_vals),
            **table_vals,
        )
        fig_vals = dict(
            modality="figure",
            ownership=own,
            pdf_sha256=doc.pdf_sha256,
            extraction_revision="local-v1",
            pipeline_version="synthetic-pipe-v1",
            schema_version="1",
            page_number=2,
            regions=(region,),
            extraction=ExtractionState(status="complete"),
            crop=crop_ref,
        )
        fig_ev = FigureEvidence(
            evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256, "local-v1", fig_vals),
            **fig_vals,
        )
        rel = CaptionRelationship(
            source_evidence_id=cap_ev.evidence_id,
            target_evidence_id=fig_ev.evidence_id,
            origin="parser",
            validation="accepted",
            application_confirmed=True,
        )
        repo.publish_snapshot(
            workspace_id,
            snap.snapshot_id,
            EvidenceCollection(evidence=(text_ev, cap_ev, table_ev, fig_ev), relationships=(rel,)),
            staged_assets=(staged,),
        )
        multi_idx = multi_search.index_document(workspace_id, doc.document_id, index_id=f"idx-multi-{paper_id}")
        text_idx = text_search.index_document(workspace_id, doc.document_id, index_id=f"idx-text-{paper_id}")
        common = dict(
            workspace_id=workspace_id,
            paper_id=paper_id,
            document_id=doc.document_id,
            snapshot_id=snap.snapshot_id,
            pdf_sha256=doc.pdf_sha256,
            extraction_revision="local-v1",
            pipeline_version="synthetic-pipe-v1",
            schema_version="1",
        )
        paper_bindings[paper_id] = PaperWorkspaceBinding(
            paper_id=paper_id,
            workspace_id=workspace_id,
            multimodal_binding=ResearchIndexBinding(
                **common, index_id=multi_idx.index_id, config_id=multi_search.configuration_identity
            ),
            text_only_binding=ResearchIndexBinding(
                **common, index_id=text_idx.index_id, config_id=text_search.configuration_identity
            ),
        )

    case_specs = (
        ("TXT-01", "text_qa", ["P01"], "A", "What accuracy is reported for P01?"),
        ("UNA-03", "unanswerable", ["P04"], "B", "What unrecorded hyperparameter was used in P04?"),
        ("TBL-03", "table_qa", ["P03"], "B", "What table metric is reported in P03?"),
        ("FIG-04", "figure_qa", ["P04"], "B", "What does the figure diagram show in P04?"),
        ("ANA-01", "structured_analysis", ["P02"], "A", "Extract structured profile for P02."),
        ("XQA-01", "cross_paper_qa", ["P01", "P02"], "A", "Compare accuracy across P01 and P02."),
        ("SYN-03", "research_synthesis", ["P06", "P07", "P08"], "D", "Synthesize accuracy findings across P06-P08."),
    )
    cases = []
    for case_id, category, scope, group, prompt in case_specs:
        item = {
            "case_id": case_id,
            "category": category,
            "paper_scope": scope,
            "group_assignment": group,
            "model_facing_input": {"task": prompt, "paper_scope": scope, "ground_truth_excluded": True},
            "atomic_required_findings": [{"secret": SECRET_MARKER}],
            "supporting_evidence_anchors": [{"secret": SECRET_MARKER}],
            "structured_relationship_annotations": None,
        }
        if category == "structured_analysis":
            item["structured_contract_mapping"] = {"required_fields": [SECRET_MARKER]}
        if category == "cross_paper_qa":
            item["scientific_relationship_annotations"] = {"secret": SECRET_MARKER}
        if category == "unanswerable":
            item["absence_audit"] = {"secret": SECRET_MARKER}
        cases.append(item)

    bench_root = tmp_path / "synthetic-bench"
    bench_root.mkdir()
    payloads = {
        "corpus_manifest.json": {"papers": manifest_papers},
        "benchmark_cases.json": {"cases": cases},
        "validation_report.md": "synthetic pilot validation",
    }
    fingerprints = {}
    for name, content in payloads.items():
        raw = content if isinstance(content, str) else json.dumps(content, sort_keys=True)
        (bench_root / name).write_text(raw, encoding="utf-8")
        fingerprints[name] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    (bench_root / "freeze_metadata.json").write_text(
        json.dumps({"benchmark_version": "synthetic-pilot-v1", "artifact_sha256": fingerprints}),
        encoding="utf-8",
    )
    benchmark = load_frozen_benchmark(
        bench_root,
        expected_version="synthetic-pilot-v1",
        expected_artifacts=fingerprints,
        expected_counts={
            "corpus_papers": 8,
            "research_groups": 3,
            "physical_pdf_pages": 32,
            "cases": 7,
            "atomic_findings": 7,
            "evidence_anchors": 7,
            "structured_analysis_field_annotations": 1,
            "relationship_annotations": 1,
            "absence_audits": 1,
        },
        expected_categories={cat: 1 for _, cat, *_ in case_specs},
    )
    return repo, benchmark, text_search, multi_search, paper_bindings


def test_explicit_qwen_configuration_ignores_env_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    config = make_synthetic_qwen_configuration(reasoning_effort="low", structured_output_mode="strict")
    assert config.model_id == EVALUATION_MODEL_ID == "qwen/qwen3.8-27b"
    assert config.generation_model_id == config.verification_model_id == "qwen/qwen3.8-27b"
    assert config.temperature == EVALUATION_TEMPERATURE == 0.2
    assert config.max_completion_tokens == EVALUATION_MAX_COMPLETION_TOKENS == 4096
    assert config.top_k_per_paper == EVALUATION_TOP_K_PER_PAPER == 5
    assert config.automatic_retries is False and config.max_retries == 0
    assert config.provider_fallback is False and config.sequential is True

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(500)))
    client, registration = build_evaluation_registration(config, http_client=http_client)
    assert client.config.model == "qwen/qwen3.8-27b"
    assert client.config.max_retries == 0
    assert registration.model_id == "qwen/qwen3.8-27b"
    assert registration.inference_settings.model_id == "qwen/qwen3.8-27b"
    assert registration.inference_settings.temperature == 0.2
    assert registration.inference_settings.max_completion_tokens == 4096
    exp_cfg = config.to_experiment_configuration()
    assert isinstance(exp_cfg, ExperimentConfiguration)
    assert exp_cfg.generation_model_identity == "qwen/qwen3.8-27b"
    assert exp_cfg.verification_model_identity == "qwen/qwen3.8-27b"
    assert exp_cfg.generation_temperature == 0.2
    assert exp_cfg.multimodal_representation_policy == "canonical-v1"
    assert exp_cfg.text_only_representation_policy == "canonical-text-only-v1"
    asyncio.run(client.aclose())


def test_missing_or_incompatible_capability_and_accounting_config_rejected():
    base = make_synthetic_qwen_configuration()
    base_profile = base.capability_profile
    base_policy = base.accounting_policy

    with pytest.raises(TypeError):
        EvaluationProviderConfiguration(  # type: ignore[call-arg]
            reasoning_effort="none",
            structured_output_mode="schema_aware",
            capability_profile=base_profile,
        )
    with pytest.raises(TypeError):
        EvaluationProviderConfiguration(  # type: ignore[call-arg]
            capability_profile=base_profile,
            accounting_policy=base_policy,
        )

    bad_configs = [
        dict(model_id="openai/gpt-oss-120b"),
        dict(generation_model_id="openai/gpt-oss-120b"),
        dict(verification_model_id="openai/gpt-oss-120b"),
        dict(temperature=0.0),
        dict(max_completion_tokens=2048),
        dict(top_k_per_paper=3),
        dict(sequential=False),
        dict(automatic_retries=True),
        dict(provider_fallback=True),
        dict(max_retries=1),
        dict(reasoning_effort="unsupported_effort"),
        dict(structured_output_mode="invalid_mode"),
        dict(capability_profile=base_profile.model_copy(update={"model_id": "openai/gpt-oss-120b"})),
        dict(capability_profile=base_profile.model_copy(update={"context_tokens": 131_073})),
        dict(capability_profile=base_profile.model_copy(update={"max_completion_tokens": 2048})),
        dict(capability_profile=base_profile.model_copy(update={"max_completion_tokens": 16_385})),
        dict(capability_profile=base_profile.model_copy(update={"supports_images": False})),
        dict(capability_profile=base_profile.model_copy(update={"max_images": 0})),
        dict(capability_profile=base_profile.model_copy(update={"max_image_bytes": 20 * 1024 * 1024 + 1})),
        dict(capability_profile=base_profile.model_copy(update={"max_payload_bytes": 20 * 1024 * 1024 + 1})),
        dict(capability_profile=base_profile.model_copy(update={"max_encoded_image_bytes": 0})),
        dict(accounting_policy=base_policy.model_copy(update={"visual_tokens_per_image": 0})),
    ]
    for overrides in bad_configs:
        kwargs = {
            "reasoning_effort": "none",
            "structured_output_mode": "schema_aware",
            "capability_profile": base_profile,
            "accounting_policy": base_policy,
            **overrides,
        }
        with pytest.raises(ValueError):
            EvaluationProviderConfiguration(**kwargs)


def test_synthetic_configuration_cannot_enable_live_dispatch(tmp_path):
    base = make_synthetic_qwen_configuration()
    with pytest.raises(PermissionError, match="live dispatch"):
        EvaluationProviderConfiguration(
            reasoning_effort="none",
            structured_output_mode="schema_aware",
            capability_profile=base.capability_profile,
            accounting_policy=base.accounting_policy,
            synthetic=True,
            allow_live_dispatch=True,
        )

    real_profile = base.capability_profile.model_copy(update={"profile_id": "prod-qwen", "version": "v1"})
    real_policy = base.accounting_policy.model_copy(update={"policy_id": "prod-qwen", "version": "v1"})
    with pytest.raises(PermissionError, match="live dispatch"):
        EvaluationProviderConfiguration(
            reasoning_effort="none",
            structured_output_mode="schema_aware",
            capability_profile=real_profile,
            accounting_policy=real_policy,
            synthetic=False,
            allow_live_dispatch=True,
        )
    with pytest.raises(ValueError, match="synthetic"):
        EvaluationProviderConfiguration(
            reasoning_effort="none",
            structured_output_mode="schema_aware",
            capability_profile=base.capability_profile,
            accounting_policy=real_policy,
            synthetic=False,
        )

    with pytest.raises(PermissionError, match="fake HTTP transport"):
        build_evaluation_registration(base, http_client=None)

    live_http = httpx.AsyncClient()
    try:
        with pytest.raises(PermissionError, match="fake HTTP transport"):
            build_evaluation_registration(base, http_client=live_http)
    finally:
        asyncio.run(live_http.aclose())

    fake_http = httpx.AsyncClient(transport=httpx.MockTransport(lambda _req: httpx.Response(500)))
    client, registration = build_evaluation_registration(base, http_client=fake_http)
    repo = LocalRepository(SQLiteDatabase(tmp_path / "db.sqlite3"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    try:
        with pytest.raises(PermissionError, match="live dispatch is disabled"):
            build_evaluation_scheduler(
                repository=repo,
                consent_provider=_EvaluationTestConsent(),
                provider_config=base,
                registration=registration,
                dispatch_enabled=True,
                http_client=None,
            )
    finally:
        asyncio.run(client.aclose())


def test_automatic_retries_and_fallback_are_disabled_during_execution(tmp_path):
    repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path)
    calls: list[dict] = []
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls, status_code=500)))
    config = make_synthetic_qwen_configuration()
    composed = compose_multi_workspace_runtime(
        experiment_id="retries-disabled",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=50_000),
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=http_client,
        dispatch_enabled=True,
    )
    assert set(composed.scheduler._registrations) == {composed.registration.configuration_identity}
    assert set(composed.scheduler._rate_limits) == {"groq"}
    assert composed.scheduler.provider_rate_limits("groq") == APPROVED_LOCAL_QUOTA_CEILINGS.rate_limits()

    pilot_cases = select_pilot_cases(benchmark)
    runner = ExperimentRunner(
        benchmark,
        ExperimentStore(
            tmp_path / "run",
            benchmark=benchmark,
            configuration=composed.experiment_configuration,
            experiment_id="retries-disabled",
        ),
        composed.boundary,
    )
    outcomes = asyncio.run(runner.run((pilot_cases[0],), ("A",)))
    assert len(calls) == 1
    assert outcomes[0]["state"] == "unknown"
    asyncio.run(composed.aclose())


def test_real_frozen_pilot_cases_resolve_to_approved_order_workspaces_and_scopes():
    frozen = load_frozen_benchmark("evaluation/phase6c5/final")
    pilot_cases = select_pilot_cases(frozen)
    expected = (
        ("TXT-01", GROUP_WORKSPACES["A"], ("P01",)),
        ("UNA-03", GROUP_WORKSPACES["B"], ("P04",)),
        ("TBL-03", GROUP_WORKSPACES["B"], ("P03",)),
        ("FIG-04", GROUP_WORKSPACES["B"], ("P04",)),
        ("ANA-01", GROUP_WORKSPACES["A"], ("P02",)),
        ("XQA-01", GROUP_WORKSPACES["A"], ("P01", "P02")),
        ("SYN-03", GROUP_WORKSPACES["D"], ("P06", "P07", "P08")),
    )
    assert tuple(case["case_id"] for case in pilot_cases) == APPROVED_PILOT_CASE_ORDER
    from scholarlens.phase6c5_preparation import route_case

    actual = tuple((case["case_id"], *route_case(case, GROUP_WORKSPACES)) for case in pilot_cases)
    assert actual == expected
    # P05 cases in group C are also routable at the routing layer, but remain unready without P05 bindings.
    p05_cases = [case for case in frozen.cases if "P05" in case["paper_scope"]]
    assert p05_cases
    for case in p05_cases:
        ws, scope = route_case(case, GROUP_WORKSPACES)
        assert ws == GROUP_WORKSPACES["C"]
        assert "P05" in scope


def test_incorrect_workspace_paper_source_snapshot_and_index_bindings_rejected(tmp_path):
    repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path)
    config = make_synthetic_qwen_configuration()
    calls: list[dict] = []

    def try_compose(custom_bindings, *, custom_text=None, custom_multi=None, custom_workspaces=None):
        http_client = httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls)))
        try:
            composed = compose_multi_workspace_runtime(
                experiment_id="bad-bindings",
                benchmark=benchmark,
                provider_config=config,
                pilot_budget=make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=50_000),
                repository=repo,
                consent_provider=_EvaluationTestConsent(),
                workspace_by_group=custom_workspaces or GROUP_WORKSPACES,
                paper_bindings=custom_bindings,
                text_only_search=custom_text or text_search,
                multimodal_search=custom_multi or multi_search,
                http_client=http_client,
                dispatch_enabled=True,
            )
            asyncio.run(composed.aclose())
        finally:
            asyncio.run(http_client.aclose())

    p01 = paper_bindings["P01"]

    # Wrong workspace for P01 (group B instead of group A)
    with pytest.raises(PreparationRoutingError, match="differs from routed"):
        try_compose(
            {
                **paper_bindings,
                "P01": PaperWorkspaceBinding(
                    paper_id="P01",
                    workspace_id=GROUP_WORKSPACES["B"],
                    multimodal_binding=p01.multimodal_binding.model_copy(update={"workspace_id": GROUP_WORKSPACES["B"]}),
                    text_only_binding=p01.text_only_binding.model_copy(update={"workspace_id": GROUP_WORKSPACES["B"]}),
                ),
            }
        )

    # Ambiguous workspace map
    with pytest.raises(PreparationRoutingError, match="mapping"):
        try_compose(paper_bindings, custom_workspaces={**GROUP_WORKSPACES, "C": GROUP_WORKSPACES["A"]})

    # Wrong source SHA vs frozen manifest
    with pytest.raises(ValueError, match="fingerprint"):
        try_compose(
            {
                **paper_bindings,
                "P01": PaperWorkspaceBinding(
                    paper_id="P01",
                    workspace_id=p01.workspace_id,
                    multimodal_binding=p01.multimodal_binding.model_copy(update={"pdf_sha256": "0" * 64}),
                    text_only_binding=p01.text_only_binding.model_copy(update={"pdf_sha256": "0" * 64}),
                ),
            }
        )

    # Wrong snapshot id
    with pytest.raises(Exception):
        try_compose(
            {
                **paper_bindings,
                "P01": PaperWorkspaceBinding(
                    paper_id="P01",
                    workspace_id=p01.workspace_id,
                    multimodal_binding=p01.multimodal_binding.model_copy(update={"snapshot_id": "snap_" + "f" * 32}),
                    text_only_binding=p01.text_only_binding.model_copy(update={"snapshot_id": "snap_" + "f" * 32}),
                ),
            }
        )

    # Swapped text-only and multimodal index bindings
    with pytest.raises(ValueError, match="config_id"):
        try_compose(
            {
                **paper_bindings,
                "P01": PaperWorkspaceBinding(
                    paper_id="P01",
                    workspace_id=p01.workspace_id,
                    multimodal_binding=p01.text_only_binding,
                    text_only_binding=p01.multimodal_binding,
                ),
            }
        )

    # Swapped search services (text-only passed as multimodal)
    with pytest.raises(ValueError, match="canonical-text-only-v1"):
        try_compose(paper_bindings, custom_text=multi_search, custom_multi=text_search)

    # Missing paper binding (e.g. P08 omitted) fails closed at preflight and prepare
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls)))
    partial_bindings = {k: v for k, v in paper_bindings.items() if k != "P08"}
    composed = compose_multi_workspace_runtime(
        experiment_id="missing-p08",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=50_000),
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=partial_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=http_client,
        dispatch_enabled=True,
    )
    syn_case = select_pilot_cases(benchmark)[-1]
    assert syn_case["case_id"] == "SYN-03"
    prereqs = composed.boundary.preflight(
        "SYN-03",
        TaskProjection(task_kind="research_synthesis", task_text="Synthesize.", paper_scope=("P06", "P07", "P08"), task_scope="scope"),
        "C",
    )
    assert any(item.state == "missing" for item in prereqs)
    # Tampered paper_scope in preflight and prepare is rejected
    bad_proj = TaskProjection(task_kind="qa", task_text="Tampered", paper_scope=("P02",), task_scope="scope")
    assert composed.boundary.preflight("TXT-01", bad_proj, "C")[0].state == "incompatible"
    with pytest.raises(PreparationRoutingError, match="disagrees with frozen routing"):
        composed.boundary.prepare("TXT-01", bad_proj, "C", None)
    asyncio.run(composed.aclose())


def test_multi_workspace_pilot_shares_scheduler_preserves_policies_and_c_parent_d_continuation(tmp_path):
    repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path)
    calls: list[dict] = []
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls)))
    config = make_synthetic_qwen_configuration(visual_tokens_per_image=64, text_chars_per_token=6, schema_chars_per_token=6)
    clock_now = [100.0]

    async def fast_sleep(seconds: float) -> None:
        clock_now[0] += max(0.0, seconds)

    pilot_budget = make_synthetic_pilot_budget(max_requests=200, max_reserved_tokens=2_000_000)
    composed = compose_multi_workspace_runtime(
        experiment_id="pilot-multi-ws",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=pilot_budget,
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=http_client,
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        sleep=fast_sleep,
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )

    # All 4 workspace boundaries share the exact same scheduler and registration identity
    boundaries = tuple(composed.workspace_boundaries.values())
    assert len(boundaries) == 4
    assert all(b.scheduler is composed.scheduler for b in boundaries)
    assert all(b.evaluation_scheduler is composed.scheduler for b in boundaries)
    assert all(b.evaluation_store is composed.evaluation_store for b in boundaries)
    reg_id = composed.registration.configuration_identity
    assert all(
        (b.evaluation_registration_identity, b.generation_configuration_identity, b.verification_configuration_identity)
        == (reg_id, reg_id, reg_id)
        for b in boundaries
    )
    assert text_search.configuration_identity != multi_search.configuration_identity

    pilot_cases = select_pilot_cases(benchmark)
    assert tuple(c["case_id"] for c in pilot_cases) == APPROVED_PILOT_CASE_ORDER
    for case in pilot_cases:
        ws, scope = composed.boundary.resolve_case(case["case_id"])
        assert composed.boundary.boundary_for_case(case["case_id"]).workspace_id == ws
        assert scope == tuple(case["paper_scope"])

    # Run all 7 pilot cases across A, B, C, D covering group A (TXT-01, ANA-01, XQA-01),
    # group B (UNA-03, TBL-03, FIG-04), and group D (SYN-03). Advance the synthetic
    # clock across cases so A's immediate minute-window check does not collide with
    # prior cases under the approved 7,200 tokens/minute ceiling.
    store = ExperimentStore(
        tmp_path / "run",
        benchmark=benchmark,
        configuration=composed.experiment_configuration,
        experiment_id="pilot-multi-ws",
    )
    runner = ExperimentRunner(benchmark, store, composed.boundary)
    outcomes = []
    for case in pilot_cases:
        clock_now[0] += 86_401.0
        outcomes.extend(asyncio.run(runner.run((case,), ("A", "B", "C", "D"))))
    outcomes = tuple(outcomes)
    assert len(outcomes) == 28
    bad_states = [
        (item["case_id"], item["configuration"], item["state"], item.get("limitations"))
        for item in outcomes
        if (item["state"] != "completed" if item["configuration"] != "D" else item["state"] not in {"completed", "partial"})
    ]
    assert not bad_states, bad_states

    # Verify every single provider request (A/B/C generation and D verification) used Qwen 3.8 27B at T=0.2, 4096
    assert len(calls) >= 21
    for payload in calls:
        assert payload["model"] == "qwen/qwen3.8-27b"
        assert payload["temperature"] == 0.2
        assert payload["max_completion_tokens"] == 4096
        assert payload["reasoning_format"] == "hidden"
        assert SECRET_MARKER not in json.dumps(payload, sort_keys=True)

    # Verify A has no evidence payloads, B has no image_url parts, and C multimodal figure/table cases carry image_url
    by_pair = {(item["case_id"], item["configuration"]): item for item in outcomes}
    fig_c_payloads = [
        p
        for p in calls
        if p.get("response_format", {}).get("json_schema", {}).get("name") == "scholarlens_response"
        and any("What does the figure diagram show in P04?" in json.dumps(part) for part in p["messages"][0]["content"])
    ]
    assert len(fig_c_payloads) == 2  # once for B, once for C
    b_fig_content, c_fig_content = fig_c_payloads[0]["messages"][0]["content"], fig_c_payloads[1]["messages"][0]["content"]
    assert all(part.get("type") != "image_url" for part in b_fig_content)
    assert any(part.get("type") == "image_url" for part in c_fig_content)

    # Verify exact C-parent continuation for D across QA, structured analysis, and synthesis
    for case_id in ("TXT-01", "UNA-03", "TBL-03", "FIG-04", "ANA-01", "XQA-01", "SYN-03"):
        c_row = by_pair[(case_id, "C")]
        d_row = by_pair[(case_id, "D")]
        assert d_row["parent_result_identity"] == c_row["result_identity"]
        assert d_row["response"].get("finalized") is not None or d_row["response"].get("finalized_result_id") is not None or d_row["response"].get("finalization") is not None

    # Verify multi-workspace scheduler restart recovery across Group A and Group B on one shared scheduler
    calls_before_resume = len(calls)
    asyncio.run(composed.aclose())
    restarted_http = httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls)))
    restarted = compose_multi_workspace_runtime(
        experiment_id="pilot-multi-ws",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=pilot_budget,
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=restarted_http,
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        sleep=fast_sleep,
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    a_ops = restarted.scheduler.recover_operations(GROUP_WORKSPACES["A"])
    b_ops = restarted.scheduler.recover_operations(GROUP_WORKSPACES["B"])
    d_ops = restarted.scheduler.recover_operations(GROUP_WORKSPACES["D"])
    assert a_ops and b_ops and d_ops
    assert set(a_ops).isdisjoint(b_ops)
    assert set(a_ops).isdisjoint(d_ops)
    assert set(b_ops).isdisjoint(d_ops)
    resumed = asyncio.run(ExperimentRunner(benchmark, store, restarted.boundary).run(pilot_cases, ("A", "B", "C", "D")))
    assert len(resumed) == 28
    assert len(calls) == calls_before_resume
    asyncio.run(restarted.aclose())


def test_default_quota_window_ceiling_enforced_across_workspaces(tmp_path):
    repo, benchmark, text_search, multi_search, paper_bindings = _build_synthetic_multi_workspace_corpus(tmp_path)
    calls: list[dict] = []
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_fake_qwen_handler(calls)))
    config = make_synthetic_qwen_configuration()
    clock_now = [100.0]
    composed = compose_multi_workspace_runtime(
        experiment_id="quota-window",
        benchmark=benchmark,
        provider_config=config,
        pilot_budget=make_synthetic_pilot_budget(max_requests=10, max_reserved_tokens=50_000),
        repository=repo,
        consent_provider=_EvaluationTestConsent(),
        workspace_by_group=GROUP_WORKSPACES,
        paper_bindings=paper_bindings,
        text_only_search=text_search,
        multimodal_search=multi_search,
        http_client=http_client,
        dispatch_enabled=True,
        clock=lambda: clock_now[0],
        utc_now=lambda: datetime.fromtimestamp(1_700_000_000 + clock_now[0], tz=timezone.utc),
    )
    store = ExperimentStore(
        tmp_path / "run",
        benchmark=benchmark,
        configuration=composed.experiment_configuration,
        experiment_id="quota-window",
    )
    runner = ExperimentRunner(benchmark, store, composed.boundary)
    pilot = select_pilot_cases(benchmark)
    # First A case (Group A) succeeds (~4,500 reserved tokens <= 7,200 tpm)
    first = asyncio.run(runner.run((pilot[0],), ("A",)))
    assert first[0]["state"] == "completed"
    # Second A case (Group B) within the same 60s window hits the 7,200 tpm ceiling
    from scholarlens.core.research_scheduler import QuotaError

    with pytest.raises(QuotaError, match="provider_quota_unavailable_for_evaluation"):
        asyncio.run(runner.run((pilot[1],), ("A",)))
    # After 61s, the 60s minute window resets and Group B succeeds
    clock_now[0] += 61.0
    second = asyncio.run(runner.run((pilot[1],), ("A",)))
    assert second[0]["state"] == "completed"
    asyncio.run(composed.aclose())
