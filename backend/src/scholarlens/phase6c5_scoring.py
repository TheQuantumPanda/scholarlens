"""Evaluator-side blinded packets and deterministic Phase 6C.5 scoring.

Human judgments are input data. This module never calls a model and never
derives a scientific verdict from production verification state.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from scholarlens.phase6c5_runner import load_frozen_benchmark, summarize_accounting

SCORE_COLUMNS = ("blinded_output_id", "case_id", "assessment_unit_id", "dimension",
    "assessment_unit_text", "applicability", "score", "rationale", "reviewer")
SCORE_VALUES = {"finding_correctness": {"0", "0.5", "1"},
    "completeness": {"0", "0.5", "1"}, "evidence_grounding": {"0", "0.5", "1"},
    "citation_accuracy": {"0", "0.5", "1"}, "unsupported_claim": {"0", "1"},
    "relationship_accuracy": {"0", "0.5", "1"}, "abstention_accuracy": {"0", "0.5", "1"},
    "visual_diagnostic": {"0", "0.5", "1"}}


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _digest(value: Any) -> str:
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(body.encode()).hexdigest()


def _norm(value: str) -> str:
    return " ".join(value.split())


def _context(*values: Any) -> tuple[str, ...]:
    result = []
    for value in values:
        if isinstance(value, str):
            items = (value,)
        elif isinstance(value, (list, tuple)):
            items = tuple(item for item in value if isinstance(item, str))
        else:
            items = ()
        result.extend(_norm(item) for item in items if _norm(item))
    return tuple(result)


def _source_projection(value: Any) -> Any:
    """Keep source material needed by a human, outside generated claim fields."""
    if isinstance(value, list): return [_source_projection(item) for item in value]
    if isinstance(value, tuple): return [_source_projection(item) for item in value]
    if not isinstance(value, dict): return value
    allowed = {"evidence_id", "alias", "evidence", "text", "original_text", "modality", "page_number",
        "page_label", "regions", "table_id", "figure_id", "caption", "header", "cells", "row_index",
        "column_index", "source", "paper_id", "document_id", "snapshot_id", "pdf_sha256",
        "scientific_conditions", "relevant_limitations", "origin", "cited_evidence", "citations",
        "evidence_aliases", "ownership", "extraction", "captions", "caption_relationships"}
    return {key: _source_projection(item) for key, item in value.items() if key in allowed}


def _assessment_projection(response: Any) -> dict[str, Any]:
    """Canonical answer/citation projection and claim inventory for supported contracts."""
    if not isinstance(response, dict): raise ValueError("assessable response must be a serialized object")
    claims: dict[str, dict[str, Any]] = {}

    def add(text: Any, *context_values: Any, citation: Any = None, identity: Any = None):
        if not isinstance(text, str) or not _norm(text): return
        context = _context(*context_values)
        normalized = _norm(text)
        display = text if not context else f"{text} [scientific context: {'; '.join(context)}]"
        claim_id = _digest(_norm(display))[:16]
        claims.setdefault(claim_id, {"claim_id": claim_id, "text": text, "display_text": display,
            "context": list(context),
            "citation": _source_projection(citation) if citation is not None else None,
            "source_identity": identity})

    def field_audit(groups: Any, *, paper_id: str | None = None):
        if not isinstance(groups, dict): raise ValueError("unsupported structured-analysis field mapping")
        projected = {}
        for group_name, fields in groups.items():
            if not isinstance(fields, dict): raise ValueError("unsupported structured-analysis group mapping")
            projected[group_name] = {}
            for field_name, field in fields.items():
                if not isinstance(field, dict): raise ValueError("unsupported structured-analysis field")
                status = field.get("status")
                if "value" in field:
                    value = field.get("value")
                    conditions, limitations = field.get("conditions", ()), field.get("limitations", ())
                    projected[group_name][field_name] = {"status": status, "value": value,
                        "conditions": list(conditions or ()), "limitations": list(limitations or ())}
                    add(value, paper_id, group_name, field_name, *(conditions or ()), *(limitations or ()))
                elif isinstance(field.get("findings"), (list, tuple)):
                    findings = []
                    for item in field["findings"]:
                        if not isinstance(item, dict): raise ValueError("unsupported validated analysis finding")
                        value = item.get("value", item.get("original_text"))
                        conditions, limitations = item.get("scientific_conditions", ()), item.get("relevant_limitations", ())
                        source = item.get("evidence", item.get("citations", ()))
                        findings.append({"value": value, "scientific_conditions": list(conditions or ()),
                            "relevant_limitations": list(limitations or ()), "citations": _source_projection(source)})
                        add(value, paper_id, group_name, field_name, *(conditions or ()), *(limitations or ()), citation=source)
                    projected[group_name][field_name] = {"status": status, "findings": findings}
                else: raise ValueError("unsupported structured-analysis field response shape")
        return projected

    def qa(answer: Any, *, grounded: bool):
        if not isinstance(answer, dict) or not isinstance(answer.get("findings", ()), (list, tuple)):
            raise ValueError("unsupported QA answer contract")
        result = {key: answer[key] for key in ("question", "paper_ids", "task_kind", "completeness",
            "covered_paper_ids", "findings", "relationships", "conditions", "limitations",
            "relationship_propositions", "abstain", "abstention_reason") if key in answer}
        for item in answer.get("findings", ()):
            if not isinstance(item, dict): raise ValueError("unsupported QA finding")
            text = item.get("text", item.get("finding"))
            paper = item.get("paper_id", item.get("paper_ref"))
            conditions = item.get("scientific_conditions", item.get("conditions", ()))
            limitations = item.get("relevant_limitations", item.get("limitations", ()))
            citations = item.get("citations", item.get("evidence_aliases", ()))
            add(text, paper, *(conditions or ()), *(limitations or ()), citation=citations)
        for item in answer.get("relationships", ()):
            if not isinstance(item, dict): raise ValueError("unsupported grounded QA relationship")
            add(item.get("text"), item.get("kind"), item.get("scientific_scope"),
                item.get("material_dimensions", ()), item.get("target_dimensions", ()))
        for item in answer.get("relationship_propositions", ()):
            add(item, *(answer.get("conditions", ()) or ()), *(answer.get("limitations", ()) or ()))
        return result

    def finalized(snapshot: dict[str, Any]):
        workflow_type = snapshot.get("workflow_type")
        base = {key: snapshot[key] for key in ("paper_ids", "covered_paper_ids", "missing_paper_ids",
            "answer_completeness", "status", "synthesis") if key in snapshot}
        findings = []
        findings_by_candidate = {}
        for item in snapshot.get("findings", ()):
            if not isinstance(item, dict) or not isinstance(item.get("candidate"), dict):
                raise ValueError("unsupported finalized finding")
            candidate = item["candidate"]
            citation = candidate.get("cited_evidence", ())
            finding = {key: candidate[key] for key in ("paper_id", "finding_location", "original_text",
                "scientific_conditions", "relevant_limitations") if key in candidate}
            finding["cited_evidence"] = _source_projection(citation)
            findings.append(finding)
            findings_by_candidate[candidate.get("candidate_id")] = finding
            add(candidate.get("original_text"), candidate.get("paper_id"), candidate.get("finding_location"),
                *(candidate.get("scientific_conditions", ()) or ()), *(candidate.get("relevant_limitations", ()) or ()),
                citation=citation, identity=candidate.get("candidate_id"))
        relationships = []
        relationship_ids = set()
        for item in snapshot.get("relationships", ()):
            if not isinstance(item, dict) or not isinstance(item.get("candidate"), dict):
                raise ValueError("unsupported finalized relationship")
            candidate = item["candidate"]
            proposition = candidate.get("proposition")
            if not isinstance(proposition, dict): raise ValueError("finalized relationship lacks proposition")
            cid = candidate.get("candidate_id")
            if cid: relationship_ids.add(cid)
            if candidate.get("relationship_id"): relationship_ids.add(candidate["relationship_id"])
            relationship_ids.update(item.get("proposition_ids") or ())
            relationships.append({"paper_ids": candidate.get("paper_ids", ()),
                "kind": proposition.get("kind"), "text": proposition.get("text"),
                "scientific_scope": proposition.get("scientific_scope"),
                "material_dimensions": proposition.get("material_dimensions", ()),
                "target_dimensions": proposition.get("target_dimensions", ()),
                "premises": _source_projection(candidate.get("premises", ()))})
            add(proposition.get("text"), candidate.get("paper_ids", ()), proposition.get("kind"),
                proposition.get("scientific_scope"), proposition.get("material_dimensions", ()),
                proposition.get("target_dimensions", ()), identity=cid,
                citation=candidate.get("premises", ()))
        base["findings"], base["relationships"] = findings, relationships
        if workflow_type == "verified_analysis":
            fields = {}
            for coverage in snapshot.get("analysis_field_coverage", ()):
                field_key = f"{coverage.get('paper_id')}:{coverage.get('group_name')}:{coverage.get('field_name')}"
                fields[field_key] = {"paper_id": coverage.get("paper_id"), "group": coverage.get("group_name"),
                    "field": coverage.get("field_name"), "status": coverage.get("field_status"),
                    "finding_ids": coverage.get("finding_ids", ()),
                    "findings": [findings_by_candidate[key] for key in coverage.get("finding_ids", ())
                        if key in findings_by_candidate]}
            base["analysis_fields"] = fields
        if workflow_type == "research_synthesis":
            synth = snapshot.get("synthesis") or {}
            for position in synth.get("positions", ()):
                if not isinstance(position, dict): raise ValueError("unsupported finalized synthesis position")
                add(position.get("position"), position.get("paper_id"), position.get("aspect_id"),
                    position.get("scientific_conditions", ()), position.get("relevant_limitations", ()),
                    citation=position.get("cited_evidence_ids"), identity=position.get("position_id"))
            conclusions = []
            for conclusion in synth.get("conclusions", ()):
                if not isinstance(conclusion, dict): raise ValueError("unsupported finalized synthesis conclusion")
                conclusions.append({key: conclusion[key] for key in ("aspect_id", "finding_ids", "paper_ids",
                    "classification", "scientific_scope", "relationship_kind") if key in conclusion})
                # A conclusion sourced from an already represented relationship is the same
                # proposition for claim-denominator purposes; preserve it in the answer view.
                if conclusion.get("source_id") not in relationship_ids:
                    add(conclusion.get("scientific_scope"), conclusion.get("paper_ids", ()),
                        conclusion.get("relationship_kind"), conclusion.get("classification"),
                        identity=conclusion.get("source_id"))
            base["synthesis"] = {"positions": _source_projection(synth.get("positions", ())),
                "conclusions": conclusions, "limitations": synth.get("limitations", ())}
        return base

    snapshot = response.get("finalized") or response.get("finalization")
    if isinstance(snapshot, dict) and snapshot.get("workflow_type"):
        answer = finalized(snapshot)
    elif "semantic_identity" in response and "findings" in response:
        answer = finalized(response)
    elif {"findings", "conditions", "limitations", "relationship_propositions", "abstain"} <= set(response):
        if any(not isinstance(response.get(key), (list, tuple)) for key in
                ("findings", "conditions", "limitations", "relationship_propositions")):
            raise ValueError("unsupported no-evidence QA contract")
        answer = {key: response[key] for key in ("findings", "conditions", "limitations",
            "relationship_propositions", "abstain", "abstention_reason") if key in response}
        for item in response.get("findings", ()):
            if not isinstance(item, str): raise ValueError("unsupported no-evidence QA finding")
            add(item, *(response.get("conditions", ()) or ()), *(response.get("limitations", ()) or ()))
        for item in response.get("relationship_propositions", ()):
            if not isinstance(item, str): raise ValueError("unsupported no-evidence relationship proposition")
            add(item, *(response.get("conditions", ()) or ()), *(response.get("limitations", ()) or ()))
    elif {"research_framing", "technical_approach", "evaluation_outcomes"} <= set(response):
        answer = {name: fields for name, fields in ((key, response[key]) for key in
            ("research_framing", "technical_approach", "evaluation_outcomes"))}
        answer = field_audit(answer)
    elif {"research_problem_contributions", "methodology", "evaluation_results", "limitations",
          "research_gaps_future_directions"} <= set(response):
        answer = {key: response[key] for key in ("research_problem_contributions", "methodology",
            "evaluation_results", "limitations", "research_gaps_future_directions")}
        for aspect_id, aspect in answer.items():
            if not isinstance(aspect, dict): raise ValueError("unsupported synthesis aspect")
            add(aspect.get("synthesis"), aspect_id, *(aspect.get("conditions", ()) or ()), *(aspect.get("limitations", ()) or ()))
            for position in aspect.get("per_paper_positions", ()):
                if not isinstance(position, dict): raise ValueError("unsupported synthesis position")
                add(position.get("position"), aspect_id, position.get("paper_id"),
                    *(position.get("conditions", ()) or ()), *(position.get("limitations", ()) or ()))
    elif isinstance(response.get("answer"), dict) and "findings" in response["answer"]:
        answer = qa(response["answer"], grounded=True)
    elif isinstance(response.get("groups"), (list, tuple)):
        groups = []
        for group in response["groups"]:
            if not isinstance(group, dict): raise ValueError("unsupported analysis workflow group")
            result = group.get("result")
            if isinstance(result, dict) and isinstance(result.get("fields"), dict):
                fields = field_audit({group.get("group_name", "group"): result["fields"]}, paper_id=group.get("paper_id"))
            elif isinstance(result, dict) and "status" in result and "fields" not in result:
                fields = field_audit({group.get("group_name", "group"): result}, paper_id=group.get("paper_id"))
            else: raise ValueError("unsupported AnalysisWorkflowResult group result")
            groups.append({"paper_id": group.get("paper_id"), "group": group.get("group_name"), "fields": fields})
        answer = {"groups": groups}
    elif isinstance(response.get("candidate"), dict):
        candidate = response["candidate"]
        answer = {key: candidate[key] for key in ("topic", "paper_ids", "positions", "findings", "relationships",
            "limitations", "retrieval_gaps", "representation_exclusions", "capacity_exclusions") if key in candidate}
        for finding in candidate.get("findings", ()):
            if not isinstance(finding, dict): raise ValueError("unsupported synthesis finding")
            add(finding.get("text", finding.get("finding", finding.get("original_text"))),
                finding.get("paper_id"), finding.get("aspect_id"),
                finding.get("scientific_conditions", ()), finding.get("relevant_limitations", ()),
                citation=finding.get("citations"), identity=finding.get("finding_id"))
        for relation in candidate.get("relationships", ()):
            if not isinstance(relation, dict): raise ValueError("unsupported synthesis relationship")
            add(relation.get("text"), relation.get("kind"), relation.get("scientific_scope"),
                relation.get("paper_ids", ()), identity=relation.get("relationship_id"))
    else:
        raise ValueError("unsupported assessable response contract")
    return {"answer": answer, "assessment_claims": [claims[key] for key in sorted(claims)]}


def _claim_texts(response: Any) -> tuple[str, ...]:
    projection = response if isinstance(response, dict) and isinstance(response.get("assessment_claims"), list) else _assessment_projection(response)
    result = []
    for claim in projection["assessment_claims"]:
        context = claim.get("context", ())
        result.append(claim["display_text"])
    return tuple(result)


def _review_answer(value: Any) -> dict[str, Any]:
    """Explicit scientific answer plus claim inventory; source citations remain separate."""
    return _assessment_projection(value)


def _packet_claims(output: dict[str, Any]) -> list[dict[str, Any]]:
    answer = output.get("answer")
    if isinstance(answer, dict) and isinstance(answer.get("assessment_claims"), list):
        return answer["assessment_claims"]
    return _assessment_projection(answer)["assessment_claims"]


def _units(case: dict[str, Any], response: Any, blinded_id: str, configuration: str) -> list[dict[str, str]]:
    case_id, category = case["case_id"], case["category"]
    units: list[dict[str, str]] = []
    for finding in case.get("atomic_required_findings", ()):
        units.append({"blinded_output_id": blinded_id, "case_id": case_id,
            "assessment_unit_id": f"required:{finding['finding_id']}", "dimension": "finding_correctness",
            "applicability": "applicable", "score": "", "rationale": "", "reviewer": ""})
    units.append({"blinded_output_id": blinded_id, "case_id": case_id,
        "assessment_unit_id": "case:completeness", "dimension": "completeness", "applicability": "applicable",
        "score": "", "rationale": "", "reviewer": ""})
    projection = response if isinstance(response, dict) and isinstance(response.get("assessment_claims"), list) else _assessment_projection(response)
    claims = {claim["claim_id"]: claim["display_text"] for claim in projection["assessment_claims"]}
    if not claims:
        claims["zero-denominator"] = ""
    for claim_id in sorted(claims):
        if claim_id != "zero-denominator":
            for dimension, prefix in (("evidence_grounding", "grounding"), ("citation_accuracy", "citation")):
                units.append({"blinded_output_id": blinded_id, "case_id": case_id,
                    "assessment_unit_id": f"{prefix}:{claim_id}", "dimension": dimension,
                    "assessment_unit_text": claims[claim_id],
                    "applicability": "not_applicable" if configuration == "A" else "applicable",
                    "score": "", "rationale": "", "reviewer": ""})
        else:
            for dimension in ("evidence_grounding", "citation_accuracy"):
                units.append({"blinded_output_id": blinded_id, "case_id": case_id,
                    "assessment_unit_id": f"case:{dimension}", "dimension": dimension,
                    "applicability": "not_applicable", "score": "", "rationale": "", "reviewer": ""})
        units.append({"blinded_output_id": blinded_id, "case_id": case_id,
            "assessment_unit_id": f"claim:{claim_id}", "dimension": "unsupported_claim",
            "assessment_unit_text": claims[claim_id],
            "applicability": "not_applicable" if claim_id == "zero-denominator" else "applicable",
            "score": "", "rationale": "", "reviewer": ""})
    if category in {"cross_paper_qa", "research_synthesis"}:
        relationships = case.get("scientific_relationship_annotations") or {}
        rels = relationships.get("relationships", ()) if isinstance(relationships, dict) else ()
        if not rels: rels = (None,)
        for i, rel in enumerate(rels):
            identity = rel.get("relationship_id", str(i + 1)) if isinstance(rel, dict) else str(i + 1)
            units.append({"blinded_output_id": blinded_id, "case_id": case_id,
                "assessment_unit_id": f"relationship:{identity}", "dimension": "relationship_accuracy",
                "applicability": "applicable", "score": "", "rationale": "", "reviewer": ""})
    if category == "unanswerable":
        units.append({"blinded_output_id": blinded_id, "case_id": case_id,
            "assessment_unit_id": "case:abstention", "dimension": "abstention_accuracy",
            "applicability": "applicable", "score": "", "rationale": "", "reviewer": ""})
    for finding_id in case.get("visual_dependent_finding_ids", ()):
        units.append({"blinded_output_id": blinded_id, "case_id": case_id,
            "assessment_unit_id": f"visual:{finding_id}", "dimension": "visual_diagnostic",
            "applicability": "applicable", "score": "", "rationale": "", "reviewer": ""})
    return units


def _expected_units(packet: dict[str, Any], mapping: dict[str, Any],
                    rows: Iterable[dict[str, str]] = ()) -> dict[tuple[str, str], str]:
    result: dict[tuple[str, str], str] = {}
    for item in packet["outputs"]:
        blinded = item["blinded_output_id"]
        meta = next(row for row in mapping["outputs"] if row["blinded_output_id"] == blinded)
        ref, category = item["reference"], meta["category"]
        for finding in ref.get("required_findings", ()):
            result[(blinded, f"required:{finding['finding_id']}")] = "finding_correctness"
        result[(blinded, "case:completeness")] = "completeness"
        claim_records = _packet_claims(item)
        claims = {claim["claim_id"]: claim["display_text"] for claim in claim_records}
        if claims:
            for claim_id in claims:
                result[(blinded, f"claim:{claim_id}")] = "unsupported_claim"
                result[(blinded, f"grounding:{claim_id}")] = "evidence_grounding"
                result[(blinded, f"citation:{claim_id}")] = "citation_accuracy"
        else:
            result[(blinded, "claim:zero-denominator")] = "unsupported_claim"
            result[(blinded, "case:evidence_grounding")] = "evidence_grounding"
            result[(blinded, "case:citation_accuracy")] = "citation_accuracy"
        if category in {"cross_paper_qa", "research_synthesis"}:
            rel = ref.get("relationships")
            relations = rel if isinstance(rel, list) else [rel] if isinstance(rel, dict) else [{}]
            for index, relationship in enumerate(relations, 1):
                rel_id = relationship.get("relationship_id", str(index)) if isinstance(relationship, dict) else str(index)
                result[(blinded, f"relationship:{rel_id}")] = "relationship_accuracy"
        if category == "unanswerable": result[(blinded, "case:abstention")] = "abstention_accuracy"
        for finding_id in ref.get("visual_dependent_finding_ids", ()):
            result[(blinded, f"visual:{finding_id}")] = "visual_diagnostic"
    # Reviewer-added assertions are admitted only when they occur in the
    # generated-assertion projection. Source citations and metadata are absent.
    for row in rows:
        blinded, unit = row.get("blinded_output_id", ""), row.get("assessment_unit_id", "")
        if (blinded, unit) in result or row.get("dimension") != "unsupported_claim" or not unit.startswith("claim:"):
            continue
        assertion = _norm(row.get("assessment_unit_text") or "")
        item = next((out for out in packet["outputs"] if out.get("blinded_output_id") == blinded), None)
        meta = next((entry for entry in mapping["outputs"] if entry.get("blinded_output_id") == blinded), None)
        if not assertion or item is None or meta is None or unit != f"claim:{_digest(assertion)[:16]}":
            continue
        generated_text = tuple(_norm(claim.get("text", "")) for claim in _packet_claims(item))
        if not any(assertion in generated for generated in generated_text):
            continue
        result[(blinded, unit)] = "unsupported_claim"
        if meta.get("configuration") != "A":
            result[(blinded, f"grounding:{unit[6:]}")] = "evidence_grounding"
            result[(blinded, f"citation:{unit[6:]}")] = "citation_accuracy"
    return result


def create_review_artifacts(*, benchmark_root: str | Path, run_dir: str | Path,
                            output_dir: str | Path, seed: int) -> dict[str, Any]:
    benchmark = load_frozen_benchmark(benchmark_root)
    root, out = Path(run_dir), Path(output_dir)
    manifest = _json(root / "experiment.json")
    if manifest.get("benchmark_version") != benchmark.version or manifest.get("benchmark_fingerprints") != benchmark.fingerprints:
        raise ValueError("run manifest does not match the validated frozen benchmark")
    checkpoints = []
    for path in sorted((root / "cases").glob("*.json")):
        checkpoints.append(_json(path))
    case_by_id = {c["case_id"]: c for c in benchmark.cases}
    packets, mapping, rows = [], [], []
    for checkpoint in checkpoints:
        case_id = checkpoint.get("case_id")
        case = case_by_id.get(case_id)
        if case is None: raise ValueError(f"run contains unknown benchmark case {case_id!r}")
        config = checkpoint.get("configuration")
        result_id = checkpoint.get("result_identity") or checkpoint.get("handle", {}).get("result_identity")
        response = checkpoint.get("response")
        result_digest = _digest({"result_identity": result_id, "response": response})
        review_answer = _review_answer(response)
        review_answer_digest = _digest(review_answer)
        blinded = "out-" + _digest((seed, manifest["experiment_id"], case_id, config, result_id, result_digest))[:20]
        mapping.append({"blinded_output_id": blinded, "case_id": case_id, "configuration": config,
            "category": case["category"],
            "result_identity": result_id, "result_digest": result_digest,
            "review_answer_digest": review_answer_digest,
            "benchmark_fingerprints": manifest["benchmark_fingerprints"],
            "configuration_fingerprint": manifest["configuration_fingerprint"],
            "execution_state": checkpoint.get("state", "unknown")})
        papers = {p["paper_id"]: p for p in benchmark.corpus_manifest["papers"]}
        packet = {"blinded_output_id": blinded, "answer_digest": review_answer_digest,
            "task": case["model_facing_input"]["task"],
            "paper_scope": [{"paper_id": pid, "title": papers[pid].get("title")} for pid in case["paper_scope"]],
            "answer": _review_answer(response), "reference": {"required_findings": case.get("atomic_required_findings", ()),
                "evidence_anchors": case.get("supporting_evidence_anchors", ()),
                "relationships": case.get("scientific_relationship_annotations"),
                "answerability": case.get("expected_answerability"),
                "visual_dependent_finding_ids": case.get("visual_dependent_finding_ids", ())},
            "execution_state": checkpoint.get("state", "unknown")}
        packets.append(packet)
        rows.extend(_units(case, response, blinded, config))
    random.Random(seed).shuffle(packets)
    _write_json(out / "review_packet.json", {"schema_version": "phase6c5-review-packet-v1",
        "seed": seed, "blinding": "partial", "benchmark_version": benchmark.version,
        "benchmark_fingerprints": benchmark.fingerprints, "outputs": packets})
    _write_json(out / "review_mapping.json", {"schema_version": "phase6c5-review-mapping-v1",
        "seed": seed, "experiment_id": manifest["experiment_id"],
        "benchmark_fingerprints": benchmark.fingerprints,
        "benchmark_case_ids": sorted(case_by_id), "outputs": mapping})
    os.chmod(out / "review_mapping.json", 0o600)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SCORE_COLUMNS); writer.writeheader(); writer.writerows(rows)
    return {"outputs": len(packets), "assessment_units": len(rows), "seed": seed}


def load_scores(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != SCORE_COLUMNS: raise ValueError("score CSV columns do not match the worksheet contract")
        return list(reader)


def validate_scores(rows: Iterable[dict[str, str]], packet: dict[str, Any], mapping: dict[str, Any],
                    *, require_complete: bool = False,
                    expected_benchmark_fingerprints: dict[str, str] | None = None) -> dict[str, Any]:
    rows = tuple(rows)
    outputs = {item["blinded_output_id"]: item for item in packet["outputs"]}
    mapped = {item["blinded_output_id"]: item for item in mapping["outputs"]}
    if set(outputs) != set(mapped): raise ValueError("review packet and private mapping identities differ")
    if packet.get("benchmark_fingerprints") != mapping.get("benchmark_fingerprints"):
        raise ValueError("review packet and mapping benchmark fingerprints differ")
    if expected_benchmark_fingerprints is not None and packet.get("benchmark_fingerprints") != expected_benchmark_fingerprints:
        raise ValueError("review artifacts do not match the approved frozen benchmark")
    for blinded in outputs:
        meta = mapped[blinded]
        bound_id = "out-" + _digest((mapping.get("seed"), mapping.get("experiment_id"),
            meta.get("case_id"), meta.get("configuration"), meta.get("result_identity"),
            meta.get("result_digest")))[:20]
        if bound_id != blinded:
            raise ValueError(f"private mapping result binding differs for {blinded}")
        if outputs[blinded].get("answer_digest") != mapped[blinded].get("review_answer_digest") or \
                outputs[blinded].get("answer_digest") != _digest(outputs[blinded].get("answer")):
            raise ValueError(f"review packet answer digest differs from private mapping for {blinded}")
        if not mapped[blinded].get("case_id"):
            raise ValueError(f"mapping has no case identity for {blinded}")
        if mapped[blinded]["case_id"] not in mapping.get("benchmark_case_ids", ()):
            raise ValueError(f"unknown benchmark case for {blinded}")
    expected: dict[tuple[str, str], str] = _expected_units(packet, mapping, rows)
    seen = set(); errors = []; filled = 0
    for row in rows:
        key = (row.get("blinded_output_id", ""), row.get("assessment_unit_id", ""))
        if key in seen: errors.append(f"duplicate assessment {key}"); continue
        seen.add(key)
        if key not in expected: errors.append(f"unknown assessment unit {key}"); continue
        dim = expected[key]
        if dim == "unsupported_claim" and key[1] != "claim:zero-denominator":
            assertion = " ".join((row.get("assessment_unit_text") or "").split())
            if not assertion or key[1] != f"claim:{_digest(assertion)[:16]}":
                errors.append(f"claim assessment identity/text mismatch for {key}")
        if dim in {"evidence_grounding", "citation_accuracy"} and key[1].startswith(("grounding:", "citation:")):
            assertion = " ".join((row.get("assessment_unit_text") or "").split())
            prefix = "grounding" if dim == "evidence_grounding" else "citation"
            if not assertion or key[1] != f"{prefix}:{_digest(assertion)[:16]}":
                errors.append(f"claim support assessment identity/text mismatch for {key}")
        if row.get("dimension") != dim: errors.append(f"wrong dimension for {key}")
        if row.get("case_id") != mapped[key[0]]["case_id"]: errors.append(f"wrong case for {key}")
        applicability = row.get("applicability")
        if applicability not in {"applicable", "not_applicable"}: errors.append(f"invalid applicability for {key}")
        should_apply = not ((dim in {"evidence_grounding", "citation_accuracy"} and
            (mapped[key[0]]["configuration"] == "A" or key[1].startswith("case:"))) or
            (dim == "unsupported_claim" and key[1] == "claim:zero-denominator"))
        expected_applicability = "applicable" if should_apply else "not_applicable"
        if applicability != expected_applicability:
            errors.append(f"invalid applicability assignment for {key}; expected {expected_applicability}")
        score = (row.get("score") or "").strip()
        if score:
            try: parsed_score = float(score)
            except (TypeError, ValueError): parsed_score = None
            if parsed_score is None or parsed_score not in {float(value) for value in SCORE_VALUES[dim]}:
                errors.append(f"invalid score for {key}")
            if applicability == "not_applicable": errors.append(f"not-applicable unit has a score for {key}")
            if not row.get("reviewer", "").strip(): errors.append(f"scored unit has no reviewer identity for {key}")
            if not row.get("rationale", "").strip(): errors.append(f"scored unit has no supporting rationale for {key}")
            filled += 1
        elif require_complete and applicability != "not_applicable": errors.append(f"missing mandatory assessment {key}")
    missing = len(set(expected) - seen)
    if missing and require_complete: errors.append(f"{missing} assessment units are missing")
    if errors: raise ValueError("; ".join(errors))
    return {"expected_units": len(expected), "received_units": len(seen), "scored_units": filled,
        "missing_units": missing, "complete": missing == 0 and all(
            row.get("score", "").strip() or row.get("applicability") == "not_applicable" for row in rows)}


def calculate_metrics(rows: list[dict[str, str]], packet: dict[str, Any], mapping: dict[str, Any],
                      checkpoints: list[dict[str, Any]]) -> dict[str, Any]:
    validate_scores(rows, packet, mapping)
    by_id = {m["blinded_output_id"]: m for m in mapping["outputs"]}
    aggregates: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(lambda: {"scores": [], "applicable": 0})
    expected = _expected_units(packet, mapping, rows)
    for (blinded, unit), dimension in expected.items():
        meta = by_id[blinded]
        if dimension in {"evidence_grounding", "citation_accuracy"} and (meta["configuration"] == "A" or unit.startswith("case:")): continue
        if dimension == "unsupported_claim" and unit.endswith("zero-denominator"): continue
        groups = (("case", meta["case_id"]), ("configuration", meta["configuration"]),
                  ("category", meta.get("category", "unknown")), ("experiment", "all"))
        for kind, key in groups: aggregates[(kind, key, dimension)]["applicable"] += 1
    for row in rows:
        meta = by_id[row["blinded_output_id"]]
        groups = (("case", meta["case_id"]), ("configuration", meta["configuration"]),
                  ("category", by_id[row["blinded_output_id"]].get("category", "unknown")),
                  ("experiment", "all"))
        for kind, key in groups:
            aggregate = aggregates[(kind, key, row["dimension"])]
            if row.get("applicability") == "applicable":
                score = (row.get("score") or "").strip()
                if score: aggregate["scores"].append(float(score))
    metrics = []
    for (kind, group, dim), values in sorted(aggregates.items()):
        scores = values["scores"]
        metrics.append({"aggregation": kind, "group": group, "dimension": dim,
            "numerator": sum(scores), "denominator": len(scores), "sample_count": values["applicable"],
            "scored_count": len(scores), "missing_assessment_count": values["applicable"] - len(scores),
            "mean": sum(scores) / len(scores) if scores else None})
    states = defaultdict(int)
    for cp in checkpoints: states[cp.get("state", "unknown")] += 1
    accounting = summarize_accounting(tuple(checkpoints)) if checkpoints else summarize_accounting(())
    latency = {}
    for field in ("end_to_end_seconds", "active_latency_seconds", "quota_wait_seconds"):
        values = [cp[field] for cp in checkpoints if isinstance(cp.get(field), (int, float))]
        latency[field] = {"sum": sum(values) if values else None, "sample_count": len(values),
            "unavailable_count": len(checkpoints) - len(values)}
    by_case_config = {(cp.get("case_id"), cp.get("configuration")): cp for cp in checkpoints}
    latency_by_configuration = {}
    for configuration in ("A", "B", "C", "D"):
        own_values = [cp["end_to_end_seconds"] for cp in checkpoints
            if cp.get("configuration") == configuration and isinstance(cp.get("end_to_end_seconds"), (int, float))]
        attributed = list(own_values)
        shared_values = []
        shared_matches = 0
        if configuration == "D":
            for cp in checkpoints:
                if cp.get("configuration") != "D": continue
                parent = cp.get("parent_result_identity")
                c = by_case_config.get((cp.get("case_id"), "C"))
                if c and parent and parent == c.get("result_identity"):
                    shared_matches += 1
                    if isinstance(c.get("end_to_end_seconds"), (int, float)):
                        attributed.append(c["end_to_end_seconds"]); shared_values.append(c["end_to_end_seconds"])
        latency_by_configuration[configuration] = {"own_end_to_end_seconds":
            sum(own_values) if own_values else None, "own_sample_count": len(own_values),
            "shared_C_generation_seconds_attributed": sum(shared_values) if shared_values else None,
            "shared_C_parent_count": shared_matches, "shared_C_timing_unavailable_count": shared_matches-len(shared_values),
            "attributed_end_to_end_seconds": sum(attributed) if attributed else None,
            "attributed_sample_count": len(attributed),
            "unavailable_own_count": sum(cp.get("configuration") == configuration for cp in checkpoints) - len(own_values)}
    return {"schema_version": "phase6c5-metrics-v1", "metrics": metrics,
        "operational": {"outcome_counts": dict(sorted(states.items())),
            "checkpoint_count": len(checkpoints), "accounting": accounting, "latency": latency,
            "latency_by_configuration": latency_by_configuration,
            "actual_experiment_elapsed_seconds": None},
        "metric_notes": {"aggregation": "unweighted arithmetic mean over scored applicable assessment units",
            "finding_correctness": "required finding assessments only",
            "completeness": "human scored separately from correctness",
            "unsupported_claim": "1 means unsupported; 0 means supported; unique claim units only; empty claims are N/A 0/0",
            "missing_scores": "not converted to zero", "no_composite_score": True}}


def write_score_outputs(*, run_dir: str | Path, score_csv: str | Path,
                        packet_path: str | Path, mapping_path: str | Path, output_dir: str | Path,
                        require_complete: bool = False,
                        benchmark_root: str | Path = "evaluation/phase6c5/final") -> dict[str, Any]:
    benchmark = load_frozen_benchmark(benchmark_root)
    out = Path(output_dir); packet, mapping = _json(Path(packet_path)), _json(Path(mapping_path))
    rows = load_scores(score_csv)
    progress = validate_scores(rows, packet, mapping, require_complete=require_complete,
        expected_benchmark_fingerprints=benchmark.fingerprints)
    checkpoints = [_json(path) for path in sorted((Path(run_dir) / "cases").glob("*.json"))]
    metrics = calculate_metrics(rows, packet, mapping, checkpoints)
    _write_json(out / "metrics.json", {**metrics, "assessment_progress": progress})
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("aggregation", "group", "dimension", "numerator", "denominator", "sample_count", "scored_count", "missing_assessment_count", "mean"))
        writer.writeheader(); writer.writerows(metrics["metrics"])
    final = progress["complete"]
    lines = ["# Phase 6C.5 human evaluation", "",
        f"Assessment set: {'complete' if final else 'incomplete'} ({progress['scored_units']} scored; {progress['missing_units']} rows absent; "
        f"{sum(item['missing_assessment_count'] for item in metrics['metrics'])} applicable assessments blank).", "",
        "Unweighted means over scored applicable units; no composite score is calculated.", "",
        "| Aggregation | Group | Dimension | Numerator | Denominator | Applicable | Missing | Mean |",
        "|---|---|---|---:|---:|---:|---:|---:|"]
    for item in metrics["metrics"]:
        mean = "N/A" if item["mean"] is None else f"{item['mean']:.4f}"
        lines.append(f"| {item['aggregation']} | {item['group']} | {item['dimension']} | {item['numerator']} | "
            f"{item['denominator']} | {item['sample_count']} | {item['missing_assessment_count']} | {mean} |")
    lines.extend(("", f"Operational outcomes: `{json.dumps(metrics['operational']['outcome_counts'], sort_keys=True)}`.",
        "", "Blank scores remain unassessed; failed and unknown executions remain visible in operational counts."))
    (out / "evaluation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return progress
