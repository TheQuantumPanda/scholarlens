"""Minimal Phase 6C.5b evaluation planning, isolation, and recovery boundary.

This module does not create provider clients. Execution requires an injected
adapter over the existing scheduler and research workflows.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Protocol

from scholarlens.core.evaluation_inference import EvaluationTaskContract


BENCHMARK_VERSION = "phase6c5-v1"
BENCHMARK_ARTIFACTS = {
    "corpus_manifest.json": "bda4874cba39cc7dab96fa29795d62945d19e87f25a69ef78f4946419ce7cfeb",
    "benchmark_cases.json": "c9677d5567ff5f10ecc663315a17f388e0bc0f07fe98ca61358ed0ac78103a43",
    "validation_report.md": "c1626be228454c7edc1e933832de681ba7999f67028535aa98867724e96c3d2b",
}
EXPECTED_COUNTS = {
    "corpus_papers": 8,
    "research_groups": 4,
    "physical_pdf_pages": 187,
    "cases": 40,
    "atomic_findings": 138,
    "evidence_anchors": 140,
    "structured_analysis_field_annotations": 44,
    "relationship_annotations": 10,
    "absence_audits": 6,
}
CATEGORY_COUNTS = {
    "text_qa": 8,
    "table_qa": 6,
    "figure_qa": 6,
    "cross_paper_qa": 6,
    "unanswerable": 6,
    "structured_analysis": 4,
    "research_synthesis": 4,
}
PILOT_CASE_IDS = ("TXT-01", "TBL-03", "FIG-04", "ANA-01", "XQA-01", "SYN-03", "UNA-03")
CONFIGURATIONS = ("A", "B", "C", "D")
TASK_KINDS = {
    "text_qa": ("qa", "single_paper"),
    "table_qa": ("qa", "single_paper"),
    "figure_qa": ("qa", "single_paper"),
    "cross_paper_qa": ("qa", "cross_paper"),
    "unanswerable": ("qa", "single_paper"),
    "structured_analysis": ("structured_analysis", "single_paper"),
    "research_synthesis": ("research_synthesis", "synthesis"),
}
TERMINAL_STATES = {"completed", "partial", "capacity_limited", "failed", "authorization_blocked", "unknown"}
EXECUTION_STATES = {"pending", *TERMINAL_STATES}


class BenchmarkIntegrityError(ValueError):
    pass


class ExperimentIdentityError(ValueError):
    pass


class ExecutionBoundaryError(RuntimeError):
    pass


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class FrozenBenchmark:
    root: Path
    version: str
    fingerprints: dict[str, str]
    cases: tuple[dict[str, Any], ...]
    corpus_manifest: dict[str, Any]
    inventory: dict[str, int]


def load_frozen_benchmark(root: str | Path, *, expected_version: str = BENCHMARK_VERSION,
                          expected_artifacts: dict[str, str] | None = None,
                          expected_counts: dict[str, int] | None = None,
                          expected_categories: dict[str, int] | None = None) -> FrozenBenchmark:
    """Load and fail closed against freeze metadata and expected inventory."""
    root = Path(root)
    expected_artifacts = BENCHMARK_ARTIFACTS if expected_artifacts is None else expected_artifacts
    expected_counts = EXPECTED_COUNTS if expected_counts is None else expected_counts
    expected_categories = CATEGORY_COUNTS if expected_categories is None else expected_categories
    metadata_path = root / "freeze_metadata.json"
    if not metadata_path.is_file():
        raise BenchmarkIntegrityError("freeze_metadata.json is missing")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        actual = {name: _sha256(root / name) for name in expected_artifacts}
        cases_doc = json.loads((root / "benchmark_cases.json").read_text(encoding="utf-8"))
        corpus = json.loads((root / "corpus_manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkIntegrityError(f"frozen benchmark artifact cannot be read: {type(exc).__name__}") from None
    if metadata.get("benchmark_version") != expected_version:
        raise BenchmarkIntegrityError("benchmark version differs from the approved freeze")
    if metadata.get("artifact_sha256") != expected_artifacts or actual != expected_artifacts:
        raise BenchmarkIntegrityError("frozen benchmark fingerprints differ from the approved freeze")
    if not isinstance(cases_doc, dict) or not isinstance(cases_doc.get("cases"), list):
        raise BenchmarkIntegrityError("benchmark case document has an unsupported shape")
    if not isinstance(corpus, dict) or not isinstance(corpus.get("papers"), list):
        raise BenchmarkIntegrityError("corpus manifest has an unsupported shape")
    cases = tuple(cases_doc["cases"])
    case_ids = [case.get("case_id") for case in cases if isinstance(case, dict)]
    if len(case_ids) != len(cases) or any(not isinstance(item, str) or not item for item in case_ids):
        raise BenchmarkIntegrityError("every benchmark case requires a case identity")
    if len(set(case_ids)) != len(case_ids):
        raise BenchmarkIntegrityError("benchmark case identities are not unique")
    papers = corpus["papers"]
    paper_ids = [paper.get("paper_id") for paper in papers if isinstance(paper, dict)]
    if len(paper_ids) != len(papers) or len(set(paper_ids)) != len(paper_ids):
        raise BenchmarkIntegrityError("corpus paper identities are invalid or duplicated")
    for paper in papers:
        expected_sha = paper.get("expected_sha256")
        if (not isinstance(expected_sha, str) or len(expected_sha) != 64 or
                paper.get("sha256") != expected_sha or paper.get("fingerprint_match") is not True or
                paper.get("expected_pages_match") is not True or
                int(paper.get("physical_pdf_pages", 0)) < 1):
            raise BenchmarkIntegrityError("corpus manifest paper fingerprint or page binding is invalid")
    paper_set = set(paper_ids)
    category_counts: dict[str, int] = {}
    finding_count = anchor_count = field_count = relationship_count = absence_count = 0
    groups: set[str] = set()
    for case in cases:
        category = case.get("category")
        if category not in TASK_KINDS:
            raise BenchmarkIntegrityError("benchmark case has an unsupported task category")
        category_counts[category] = category_counts.get(category, 0) + 1
        scope = case.get("paper_scope")
        model_input = case.get("model_facing_input")
        if (not isinstance(scope, list) or not scope or len(set(scope)) != len(scope) or
                not set(scope) <= paper_set or not isinstance(model_input, dict) or
                set(model_input) - {"task", "paper_scope", "ground_truth_excluded"} or
                not isinstance(model_input.get("task"), str) or not model_input["task"].strip() or
                model_input.get("paper_scope") != scope or model_input.get("ground_truth_excluded") is not True):
            raise BenchmarkIntegrityError("case model-facing task or paper scope failed allowlist validation")
        groups.add(str(case.get("group_assignment")))
        finding_count += len(case.get("atomic_required_findings", ()))
        anchor_count += len(case.get("supporting_evidence_anchors", ()))
        mapping = case.get("structured_contract_mapping")
        if isinstance(mapping, dict):
            field_count += len(mapping.get("required_fields", ()))
        relationship_count += int(isinstance(case.get("scientific_relationship_annotations"), dict))
        absence_count += int(isinstance(case.get("absence_audit"), dict))
    pages = sum(int(item.get("physical_pdf_pages", 0)) for item in papers)
    inventory = {
        "corpus_papers": len(papers), "research_groups": len(groups), "physical_pdf_pages": pages,
        "cases": len(cases), "atomic_findings": finding_count, "evidence_anchors": anchor_count,
        "structured_analysis_field_annotations": field_count,
        "relationship_annotations": relationship_count, "absence_audits": absence_count,
    }
    if inventory != expected_counts:
        raise BenchmarkIntegrityError("benchmark inventory differs from the approved frozen counts")
    if category_counts != expected_categories:
        raise BenchmarkIntegrityError("benchmark category allocation differs from the approved freeze")
    return FrozenBenchmark(root, expected_version, actual, cases, corpus, inventory)


@dataclass(frozen=True)
class TaskProjection:
    """Positive model-facing projection; never retains the benchmark case object."""
    task_kind: Literal["qa", "structured_analysis", "research_synthesis"]
    task_text: str
    paper_scope: tuple[str, ...]
    task_scope: str

    def no_evidence_contract(self) -> EvaluationTaskContract:
        return EvaluationTaskContract(kind=self.task_kind, task=self.task_text,
            paper_scope=self.paper_scope, task_scope=self.task_scope)


def project_task(case: dict[str, Any]) -> TaskProjection:
    category = case["category"]
    task_kind, _ = TASK_KINDS[category]
    model_input = case["model_facing_input"]
    scope = tuple(model_input["paper_scope"])
    # The category and all evaluator-only fields stay out of the task string.
    projection = TaskProjection(task_kind=task_kind, task_text=model_input["task"],
        paper_scope=scope, task_scope="Answer using only the supplied task and permitted paper scope.")
    if category == "research_synthesis" and len(scope) < 2:
        raise BenchmarkIntegrityError("synthesis task requires at least two scoped papers")
    return projection


@dataclass(frozen=True)
class ExperimentConfiguration:
    schema_version: str = "phase6c5-experiment-config-v1"
    benchmark_version: str = BENCHMARK_VERSION
    artifact_fingerprints: tuple[tuple[str, str], ...] = tuple(sorted(BENCHMARK_ARTIFACTS.items()))
    generation_model_identity: str | None = None
    verification_model_identity: str | None = None
    same_generation_and_verification_model: bool = True
    generation_temperature: float = 0.0
    per_workflow_output_limits: tuple[tuple[str, int | None], ...] = (
        ("qa", None), ("structured_analysis", None), ("research_synthesis", None))
    embedding_model_runtime_identity: str | None = None
    text_only_representation_policy: str = "canonical-text-only-v1"
    multimodal_representation_policy: str = "canonical-multimodal-v1"
    derived_index_configuration_identities: tuple[tuple[str, str | None], ...] = (("B", None), ("C/D", None))
    source_snapshot_identities: tuple[tuple[str, str | None], ...] = ()
    index_identities: tuple[tuple[str, str | None], ...] = ()
    retrieval_policy: str = "query_aware"
    top_k_per_paper: int = 5
    evidence_capacity_settings: tuple[tuple[str, int | None], ...] = (
        ("max_evidence_objects", None), ("max_representations", None), ("max_content_bytes", None))
    provider_capability_profile_identity: str | None = None
    accounting_profile_identity: str | None = None
    software_contract_versions: tuple[tuple[str, str], ...] = (
        ("qa", "grounded-qa-v2-scoped-response-v1"), ("analysis", "structured-analysis-v1"),
        ("synthesis", "grounded-synthesis-v1-scoped-response-v1"),
        ("cross_paper_qa", "cross-paper-qa-prompt-v2"),
        ("text_only", "canonical-text-only-v1"))
    repetition_count: int = 1
    sequential: bool = True
    automatic_retries: bool = False
    provider_fallback: bool = False
    transport_profile: Literal["injected", "synthetic"] = "injected"

    def __post_init__(self):
        if self.top_k_per_paper != 5 or self.repetition_count != 1 or not self.sequential:
            raise ValueError("initial evaluation policy requires top-k five, one repetition, and sequential execution")
        if self.automatic_retries or self.provider_fallback:
            raise ValueError("initial evaluation policy disables automatic retries and provider fallback")
        if self.same_generation_and_verification_model and (
                self.verification_model_identity != self.generation_model_identity):
            raise ValueError("generation and verification model identities must match the approved initial policy")

    @property
    def fingerprint(self) -> str:
        from dataclasses import asdict
        return hashlib.sha256(_canonical_json(asdict(self))).hexdigest()

    def to_json(self) -> dict[str, Any]:
        from dataclasses import asdict
        normalized = json.loads(_canonical_json(asdict(self)))
        return normalized | {"fingerprint": self.fingerprint}


@dataclass(frozen=True)
class PlannedOutcome:
    case_id: str
    category: str
    configuration: str
    task_kind: str
    task_scope: tuple[str, ...]
    dependency: str | None = None


def select_cases(benchmark: FrozenBenchmark, *, case_ids: tuple[str, ...] = (),
                 categories: tuple[str, ...] = ()) -> tuple[dict[str, Any], ...]:
    by_id = {case["case_id"]: case for case in benchmark.cases}
    unknown = set(case_ids) - set(by_id)
    unknown_categories = set(categories) - set(TASK_KINDS)
    if unknown or unknown_categories:
        raise ValueError("selection contains an unknown case ID or category")
    selected = tuple(case for case in benchmark.cases if
        (not case_ids or case["case_id"] in set(case_ids)) and
        (not categories or case["category"] in set(categories)))
    if not selected:
        raise ValueError("case selection is empty")
    return selected


def plan_outcomes(cases: tuple[dict[str, Any], ...], configurations: tuple[str, ...]) -> tuple[PlannedOutcome, ...]:
    if not configurations or len(set(configurations)) != len(configurations) or set(configurations) - set(CONFIGURATIONS):
        raise ValueError("configuration selection must contain unique A, B, C or D values")
    outcomes: list[PlannedOutcome] = []
    for case in cases:
        projection = project_task(case)
        for configuration in configurations:
            dependency = "C initial candidate" if configuration == "D" else None
            outcomes.append(PlannedOutcome(case["case_id"], case["category"], configuration,
                projection.task_kind, projection.paper_scope, dependency))
    return tuple(outcomes)


def initial_generation_paths(outcomes: tuple[PlannedOutcome, ...]) -> int:
    return sum(len({"A" if item.configuration == "A" else "B" if item.configuration == "B" else "CD"
                    for item in outcomes if item.case_id == case_id}) for case_id in
               dict.fromkeys(item.case_id for item in outcomes))


@dataclass(frozen=True)
class Prerequisite:
    name: str
    state: Literal["ready", "missing", "stale", "incompatible", "unknown"]
    identity: str | None = None
    detail: str | None = None


@dataclass(frozen=True)
class DurableExecutionHandle:
    operation_identities: tuple[str, ...]
    workflow_identity: str | None = None
    result_identity: str | None = None
    parent_result_identity: str | None = None
    metadata: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> "DurableExecutionHandle":
        return cls(operation_identities=tuple(value["operation_identities"]),
            workflow_identity=value.get("workflow_identity"), result_identity=value.get("result_identity"),
            parent_result_identity=value.get("parent_result_identity"),
            metadata=tuple(tuple(item) for item in value.get("metadata", ())))


@dataclass(frozen=True)
class ExecutionOutcome:
    state: Literal["completed", "partial", "capacity_limited", "failed", "authorization_blocked", "unknown"]
    handle: DurableExecutionHandle
    response: dict[str, Any] | None = None
    accounting: dict[str, Any] | None = None
    stage_outcomes: dict[str, Any] | None = None
    limitations: tuple[str, ...] = ()
    active_latency_seconds: float | None = None
    quota_wait_seconds: float | None = None
    end_to_end_seconds: float | None = None


class WorkflowExecutionBoundary(Protocol):
    """Adapter over existing A-D workflows; it must not implement a second scheduler.

    `prepare` is local/preflight-only. A must construct the evaluation-only
    no-evidence request and use ResearchInferenceScheduler.authorize_no_evidence
    and dispatch_no_evidence. B/C must call the grounded QA v2, structured
    analysis, and grounded synthesis workflows with policy-bound retrieval. D
    must use the corresponding verified workflow continuation entry points.
    `dispatch` and `reconcile` must use those existing scheduler/workflow and
    persistence interfaces. A durable handle is checkpointed before dispatch;
    reconcile must never redispatch unknown work.
    """
    def preflight(self, case_id: str, projection: TaskProjection, configuration: str,
                  parent_result_identity: str | None = None) -> tuple[Prerequisite, ...]: ...
    def prepare(self, case_id: str, projection: TaskProjection, configuration: str,
                parent_result_identity: str | None) -> DurableExecutionHandle: ...
    async def dispatch(self, handle: DurableExecutionHandle, *, configuration: str) -> ExecutionOutcome: ...
    async def reconcile(self, handle: DurableExecutionHandle, *, configuration: str) -> ExecutionOutcome: ...
    def validate_persisted_smoke_result(self, checkpoint: dict[str, Any]) -> bool: ...


class ExperimentStore:
    """Atomic local manifest/checkpoints with a process-exclusive lock directory."""
    def __init__(self, root: str | Path, *, benchmark: FrozenBenchmark,
                 configuration: ExperimentConfiguration, experiment_id: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.experiment_id = experiment_id
        self.checkpoint_dir = self.root / "cases"
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.manifest_path = self.root / "experiment.json"
        expected = {"schema_version": "phase6c5-experiment-v1", "experiment_id": experiment_id,
            "benchmark_version": benchmark.version, "benchmark_fingerprints": benchmark.fingerprints,
            "configuration": configuration.to_json(), "configuration_fingerprint": configuration.fingerprint}
        if self.manifest_path.exists():
            current = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if current != expected:
                raise ExperimentIdentityError("existing experiment benchmark or configuration identity differs")
        else:
            self._atomic_json(self.manifest_path, expected)

    @staticmethod
    def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, path)
            if os.name != "nt":
                directory_fd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    def checkpoint(self, case_id: str, configuration: str) -> Path:
        safe_case = "".join(ch for ch in case_id if ch.isalnum() or ch in "-_")
        return self.checkpoint_dir / f"{safe_case}--{configuration}.json"

    def load_checkpoint(self, case_id: str, configuration: str) -> dict[str, Any] | None:
        path = self.checkpoint(case_id, configuration)
        if not path.exists():
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        if (value.get("experiment_id") != self.experiment_id or value.get("case_id") != case_id or
                value.get("configuration") != configuration):
            raise ExperimentIdentityError("checkpoint identity does not match its location")
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if (value.get("benchmark_fingerprint") != hashlib.sha256(
                _canonical_json(manifest["benchmark_fingerprints"])).hexdigest() or
                value.get("configuration_fingerprint") != manifest["configuration_fingerprint"]):
            raise ExperimentIdentityError("checkpoint benchmark or configuration fingerprint differs")
        if value.get("state") not in EXECUTION_STATES:
            raise ExperimentIdentityError("checkpoint has an unsupported execution state")
        return value

    def save_checkpoint(self, payload: dict[str, Any]) -> None:
        if payload.get("state") not in EXECUTION_STATES:
            raise ValueError("unsupported checkpoint state")
        self._atomic_json(self.checkpoint(payload["case_id"], payload["configuration"]), payload)

    def list_checkpoints(self) -> tuple[dict[str, Any], ...]:
        results = []
        for path in sorted(self.checkpoint_dir.glob("*.json")):
            value = json.loads(path.read_text(encoding="utf-8"))
            if value.get("experiment_id") != self.experiment_id:
                raise ExperimentIdentityError("checkpoint belongs to a different experiment")
            results.append(value)
        return tuple(results)

    def persist_txt01_smoke_gate(self, records: tuple[dict[str, Any], ...], *,
                                 validate_persisted_result) -> dict[str, Any]:
        """Persist a gate only after all four exact smoke checkpoints pass durable validation."""
        if tuple((item.get("case_id"), item.get("configuration")) for item in records) != tuple(
                ("TXT-01", configuration) for configuration in ("A", "B", "C", "D")):
            raise ExperimentIdentityError("TXT-01 smoke gate requires A, B, C, D in order")
        if any(item.get("state") != "completed" or not item.get("result_identity") or
               not isinstance(item.get("response"), dict) or not item.get("handle") or
               not self._smoke_accounting_complete(item) or
               not validate_persisted_result(item) for item in records):
            raise ExperimentIdentityError("TXT-01 smoke results are incomplete or not durably valid")
        c_record, d_record = records[2], records[3]
        if (d_record.get("parent_result_identity") != c_record.get("result_identity") or
                d_record["handle"].get("parent_result_identity") != c_record.get("result_identity")):
            raise ExperimentIdentityError("TXT-01 D result is not bound to the persisted C result")
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        gate = {"schema_version": "phase6c5-txt01-smoke-gate-v1", "experiment_id": self.experiment_id,
            "benchmark_version": manifest["benchmark_version"],
            "benchmark_fingerprints": manifest["benchmark_fingerprints"],
            "configuration_fingerprint": manifest["configuration_fingerprint"],
            "model_identities": {"generation": manifest["configuration"].get("generation_model_identity"),
                "verification": manifest["configuration"].get("verification_model_identity")},
            "records": [{"configuration": item["configuration"], "result_identity": item["result_identity"],
                "operation_identities": item["handle"]["operation_identities"]} for item in records]}
        self._atomic_json(self.root / "txt01-smoke-gate.json", gate)
        return gate

    def has_valid_txt01_smoke_gate(self, *, validate_persisted_result) -> bool:
        path = self.root / "txt01-smoke-gate.json"
        if not path.is_file():
            return False
        try:
            gate = json.loads(path.read_text(encoding="utf-8"))
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if (gate.get("schema_version") != "phase6c5-txt01-smoke-gate-v1" or
                    gate.get("experiment_id") != self.experiment_id or
                    gate.get("benchmark_version") != manifest["benchmark_version"] or
                    gate.get("benchmark_fingerprints") != manifest["benchmark_fingerprints"] or
                    gate.get("configuration_fingerprint") != manifest["configuration_fingerprint"] or
                    gate.get("model_identities") != {"generation": manifest["configuration"].get("generation_model_identity"),
                        "verification": manifest["configuration"].get("verification_model_identity")} or
                    tuple(item.get("configuration") for item in gate.get("records", ())) != ("A", "B", "C", "D")):
                return False
            checkpoints = tuple(self.load_checkpoint("TXT-01", configuration)
                for configuration in ("A", "B", "C", "D"))
            if any(item is None or item.get("state") != "completed" or not validate_persisted_result(item)
                   for item in checkpoints):
                return False
            if (checkpoints[3].get("parent_result_identity") != checkpoints[2].get("result_identity") or
                    checkpoints[3]["handle"].get("parent_result_identity") != checkpoints[2].get("result_identity") or
                    any(not self._smoke_accounting_complete(item) for item in checkpoints)):
                return False
            expected = tuple((item["configuration"], item["result_identity"],
                item["handle"]["operation_identities"]) for item in checkpoints)
            actual = tuple((item.get("configuration"), item.get("result_identity"),
                item.get("operation_identities")) for item in gate["records"])
            return actual == expected
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return False

    @staticmethod
    def _smoke_accounting_complete(record: dict[str, Any]) -> bool:
        accounting = record.get("accounting")
        if not isinstance(accounting, dict) or not isinstance(accounting.get("attempts"), list):
            return False
        attempts = accounting["attempts"]
        if len(attempts) != accounting.get("request_count"):
            return False
        if record.get("configuration") == "D" and not attempts:
            return accounting.get("request_count") == 0 and accounting.get("reserved_tokens") == 0
        if not attempts:
            return False
        expected = "completed" if record.get("configuration") == "A" else "succeeded"
        if any(item.get("state") != expected or not item.get("attempt_identity") or
               isinstance(item.get("reserved_tokens"), bool) or not isinstance(item.get("reserved_tokens"), int) or
               item["reserved_tokens"] <= 0 for item in attempts):
            return False
        outcomes = record.get("stage_outcomes")
        return isinstance(outcomes, dict) and bool(outcomes)

    def locked(self):
        return _ExperimentLock(self.root / ".runner-lock")


class _ExperimentLock:
    def __init__(self, path: Path):
        self.path = path
        self.owned = False

    def __enter__(self):
        try:
            os.mkdir(self.path)
        except FileExistsError:
            raise PermissionError("experiment is already locked by another runner") from None
        (self.path / "owner.json").write_text(json.dumps({"pid": os.getpid(), "started": time.time()}),
            encoding="utf-8")
        self.owned = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.owned:
            try:
                (self.path / "owner.json").unlink(missing_ok=True)
                os.rmdir(self.path)
            finally:
                self.owned = False


class ExperimentRunner:
    def __init__(self, benchmark: FrozenBenchmark, store: ExperimentStore,
                 boundary: WorkflowExecutionBoundary):
        self.benchmark, self.store, self.boundary = benchmark, store, boundary
        binder = getattr(boundary, "bind_smoke_gate", None)
        if binder is not None:
            binder(store)

    async def run(self, cases: tuple[dict[str, Any], ...], configurations: tuple[str, ...]) -> tuple[dict[str, Any], ...]:
        selected_case_ids = tuple(case.get("case_id") for case in cases)
        smoke_order = ("A", "B", "C", "D")
        smoke_prefix = (selected_case_ids == ("TXT-01",) and len(configurations) <= len(smoke_order) and
            configurations == smoke_order[:len(configurations)])
        if selected_case_ids == ("TXT-01",) and not smoke_prefix:
            raise PermissionError("TXT-01 smoke execution must follow configurations A, B, C, D in order")
        is_smoke = smoke_prefix and bool(configurations)
        complete_smoke = is_smoke and configurations == smoke_order
        if not is_smoke and any(case.get("case_id") != "TXT-01" for case in cases):
            validator = getattr(self.boundary, "validate_persisted_smoke_result", None)
            if validator is None or not self.store.has_valid_txt01_smoke_gate(validate_persisted_result=validator):
                raise PermissionError("broader pilot execution is blocked until the persisted TXT-01 smoke gate passes")
        outcomes = []
        with self.store.locked():
            for case in cases:
                projection = project_task(case)
                for configuration in configurations:
                    existing = self.store.load_checkpoint(case["case_id"], configuration)
                    # Grounded partial results are terminal for B/C: reconciling
                    # them must never authorize a fresh initial generation. D may
                    # still reconcile an existing workflow's unfinished stages.
                    if existing and (existing["state"] in TERMINAL_STATES - {"partial"} or
                                     (existing["state"] == "partial" and configuration != "D")):
                        outcomes.append(existing)
                        if is_smoke and existing.get("state") != "completed":
                            return tuple(outcomes)
                        continue
                    if configuration == "D":
                        parent = self.store.load_checkpoint(case["case_id"], "C")
                        if (parent is None or parent.get("state") not in {"completed", "partial"} or
                                not parent.get("result_identity")):
                            blocked = self._checkpoint(case, configuration, "authorization_blocked",
                                limitations=("D requires an already persisted completed C parent; C is never dispatched implicitly",))
                            outcomes.append(blocked)
                            continue
                        parent_id = parent["result_identity"]
                    else:
                        parent_id = None
                    prerequisites = self.boundary.preflight(case["case_id"], projection, configuration, parent_id)
                    if existing and existing.get("handle"):
                        prior_records = existing.get("prerequisite_records")
                        if prior_records is None or _prerequisite_identity(prior_records) != _prerequisite_identity(
                                [item.__dict__ for item in prerequisites]):
                            failed = self._checkpoint(case, configuration, "failed", handle=existing["handle"],
                                parent_result_identity=existing.get("parent_result_identity"),
                                stage="resume_blocked", limitations=(
                                    "source, snapshot, index, model or accounting prerequisite identity changed",),
                                prerequisite_records=[item.__dict__ for item in prerequisites])
                            self.store.save_checkpoint(failed)
                            outcomes.append(failed)
                            continue
                    if any(item.state != "ready" for item in prerequisites) and not (existing and existing.get("handle")):
                        state = ("capacity_limited" if any("capacity" in item.name for item in prerequisites) else
                                 "authorization_blocked" if any("authorization" in item.name for item in prerequisites) else
                                 "failed")
                        blocked = self._checkpoint(case, configuration, state,
                            limitations=tuple(f"{item.name}:{item.state}" for item in prerequisites if item.state != "ready"),
                            prerequisite_records=[item.__dict__ for item in prerequisites])
                        outcomes.append(blocked)
                        if is_smoke:
                            return tuple(outcomes)
                        continue
                    if existing and existing.get("handle"):
                        handle = DurableExecutionHandle.from_json(existing["handle"])
                        event = "reconcile"
                    else:
                        handle = self.boundary.prepare(case["case_id"], projection, configuration, parent_id)
                        if configuration == "D" and handle.parent_result_identity != parent_id:
                            raise ExecutionBoundaryError("D adapter did not bind C's exact persisted result")
                        prepared = self._checkpoint(case, configuration, "pending", handle=handle.__dict__,
                            parent_result_identity=parent_id,
                            prerequisite_records=[item.__dict__ for item in prerequisites])
                        self.store.save_checkpoint(prepared)
                        event = "dispatch"
                    running = self._checkpoint(case, configuration, "pending", handle=handle.__dict__,
                        parent_result_identity=parent_id, stage="dispatching",
                        prerequisite_records=[item.__dict__ for item in prerequisites])
                    self.store.save_checkpoint(running)
                    # Any saved handle is reconciled on resume. The adapter owns durable
                    # operation recovery and must preserve unknown remote outcomes.
                    outcome = (await self.boundary.reconcile(handle, configuration=configuration)
                               if event == "reconcile" else
                               await self.boundary.dispatch(handle, configuration=configuration))
                    record = self._checkpoint(case, configuration, outcome.state, handle=outcome.handle.__dict__,
                        parent_result_identity=parent_id, result_identity=outcome.handle.result_identity,
                        accounting=outcome.accounting, stage_outcomes=outcome.stage_outcomes,
                        response=outcome.response,
                        limitations=outcome.limitations, active_latency_seconds=outcome.active_latency_seconds,
                        prerequisite_records=[item.__dict__ for item in prerequisites],
                        quota_wait_seconds=outcome.quota_wait_seconds,
                        end_to_end_seconds=outcome.end_to_end_seconds, stage="finished")
                    self.store.save_checkpoint(record)
                    outcomes.append(record)
                    if is_smoke and record["state"] != "completed":
                        return tuple(outcomes)
            if complete_smoke and len(outcomes) == 4:
                validator = getattr(self.boundary, "validate_persisted_smoke_result", None)
                if validator is None:
                    raise ExperimentIdentityError("runtime cannot validate persisted TXT-01 smoke results")
                self.store.persist_txt01_smoke_gate(tuple(outcomes), validate_persisted_result=validator)
        return tuple(outcomes)

    def _checkpoint(self, case: dict[str, Any], configuration: str, state: str, **extra) -> dict[str, Any]:
        manifest = json.loads(self.store.manifest_path.read_text(encoding="utf-8"))
        return {"schema_version": "phase6c5-case-checkpoint-v1", "experiment_id": self.store.experiment_id,
            "benchmark_fingerprint": hashlib.sha256(_canonical_json(self.benchmark.fingerprints)).hexdigest(),
            "configuration_fingerprint": manifest["configuration_fingerprint"],
            "case_id": case["case_id"], "category": case["category"], "configuration": configuration,
            "state": state, "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra}


def _prerequisite_identity(records: list[dict[str, Any]]) -> str:
    normalized = sorted((item.get("name"), item.get("state"), item.get("identity")) for item in records)
    return hashlib.sha256(_canonical_json(normalized)).hexdigest()


def _format_plan(benchmark: FrozenBenchmark, outcomes: tuple[PlannedOutcome, ...]) -> dict[str, Any]:
    return {"benchmark_version": benchmark.version, "benchmark_fingerprints": benchmark.fingerprints,
        "inventory": benchmark.inventory, "selected_cases": len({item.case_id for item in outcomes}),
        "configuration_outcomes": len(outcomes), "initial_case_level_generation_paths": initial_generation_paths(outcomes),
        "outcomes": [item.__dict__ for item in outcomes],
        "live_dispatch_enabled": False,
        "note": "Generation-path counts are case-level paths, not provider API request estimates."}


class _CLIPlanningBoundary:
    def preflight(self, case_id, projection, configuration, parent_result_identity=None):
        return ()
    def prepare(self, case_id, projection, configuration, parent_result_identity):
        raise ExecutionBoundaryError("no scheduler-backed execution adapter is configured")
    async def dispatch(self, handle, *, configuration):
        raise ExecutionBoundaryError("no scheduler-backed execution adapter is configured")
    async def reconcile(self, handle, *, configuration):
        raise ExecutionBoundaryError("no scheduler-backed execution adapter is configured")


class SyntheticWorkflowBoundary:
    """Deterministic fake transport for runner lifecycle checks; never calls a provider."""
    def preflight(self, case_id, projection, configuration, parent_result_identity=None):
        return (Prerequisite("synthetic_execution_adapter", "ready", identity="synthetic-boundary-v1"),)

    def prepare(self, case_id, projection, configuration, parent_result_identity):
        return DurableExecutionHandle(operation_identities=(f"synthetic:{case_id}:{configuration}",),
            result_identity=f"synthetic-result:{case_id}:C" if configuration == "C" else None,
            parent_result_identity=parent_result_identity,
            metadata=(("transport", "synthetic"), ("task_kind", projection.task_kind)))

    async def dispatch(self, handle, *, configuration):
        return self._outcome(handle, configuration)

    async def reconcile(self, handle, *, configuration):
        return self._outcome(handle, configuration)

    @staticmethod
    def _outcome(handle, configuration):
        return ExecutionOutcome(state="completed", handle=handle,
            response={"synthetic": True, "configuration": configuration},
            stage_outcomes={"execution_mode": "synthetic", "provider_called": False},
            accounting={"events": []}, limitations=("synthetic runner lifecycle only; no scientific result",))


def _parse_csv(value: str | None) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip()) if value else ()


def summarize_accounting(checkpoints: tuple[dict[str, Any], ...]) -> dict[str, Any]:
    """Deduplicate durable event identities and keep unavailable usage explicit."""
    events: dict[str, dict[str, Any]] = {}
    for checkpoint in checkpoints:
        accounting = checkpoint.get("accounting") or {}
        for event in accounting.get("events", ()):
            identity = event.get("event_identity")
            if not isinstance(identity, str) or not identity:
                raise ValueError("accounting event is missing its durable identity")
            prior = events.get(identity)
            if prior is not None and prior != event:
                raise ValueError("duplicate accounting event identity has conflicting values")
            events[identity] = event
    reported_in = reported_out = estimated_in = estimated_out = 0
    unknown_usage_events = 0
    request_count = 0
    for event in events.values():
        request_count += int(event.get("request_count", 0))
        status = event.get("usage_status", "unavailable")
        if status == "reported":
            reported_in += int(event.get("input_tokens", 0))
            reported_out += int(event.get("output_tokens", 0))
        elif status == "estimated":
            estimated_in += int(event.get("input_tokens", 0))
            estimated_out += int(event.get("output_tokens", 0))
        elif status == "unavailable":
            unknown_usage_events += 1
        else:
            raise ValueError("accounting event has an unsupported usage status")
    return {"unique_actual_events": len(events), "request_count": request_count,
        "provider_reported_input_tokens": reported_in, "provider_reported_output_tokens": reported_out,
        "estimated_input_tokens": estimated_in, "estimated_output_tokens": estimated_out,
        "unavailable_usage_event_count": unknown_usage_events,
        "configuration_attribution": _configuration_attribution(checkpoints)}


def _configuration_attribution(checkpoints: tuple[dict[str, Any], ...]) -> dict[str, dict[str, Any]]:
    by_case: dict[str, dict[str, dict[str, Any]]] = {}
    all_events: dict[str, dict[str, Any]] = {}
    for checkpoint in checkpoints:
        for event in (checkpoint.get("accounting") or {}).get("events", ()):
            all_events[event["event_identity"]] = event
        by_case.setdefault(checkpoint.get("case_id", ""), {})[checkpoint.get("configuration", "")] = checkpoint
    attributed: dict[str, dict[str, Any]] = {item: {"event_identities": set()} for item in CONFIGURATIONS}
    for configurations in by_case.values():
        for configuration, checkpoint in configurations.items():
            if configuration not in attributed:
                continue
            for event in (checkpoint.get("accounting") or {}).get("events", ()):
                attributed[configuration]["event_identities"].add(event["event_identity"])
        d = configurations.get("D")
        c = configurations.get("C")
        if d and c and d.get("parent_result_identity") == c.get("result_identity"):
            for event in (c.get("accounting") or {}).get("events", ()):
                attributed["D"]["event_identities"].add(event["event_identity"])
    for configuration, value in attributed.items():
        event_ids = value["event_identities"]
        events = [all_events[event_id] for event_id in event_ids]
        value["request_count"] = sum(int(event.get("request_count", 0)) for event in events)
        value["provider_reported_input_tokens"] = sum(int(event.get("input_tokens", 0))
            for event in events if event.get("usage_status") == "reported")
        value["provider_reported_output_tokens"] = sum(int(event.get("output_tokens", 0))
            for event in events if event.get("usage_status") == "reported")
        value["estimated_input_tokens"] = sum(int(event.get("input_tokens", 0))
            for event in events if event.get("usage_status") == "estimated")
        value["estimated_output_tokens"] = sum(int(event.get("output_tokens", 0))
            for event in events if event.get("usage_status") == "estimated")
        value["unavailable_usage_event_count"] = sum(event.get("usage_status", "unavailable") == "unavailable"
            for event in events)
        value["event_identities"] = sorted(event_ids)
    return attributed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline Phase 6C.5b experiment planner and state inspector")
    parser.add_argument("command", choices=("validate", "plan", "status", "run"))
    parser.add_argument("--benchmark", type=Path, default=Path("evaluation/phase6c5/final"))
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--category", action="append", default=[])
    parser.add_argument("--configurations", default="A,B,C,D")
    parser.add_argument("--experiment-id", default="phase6c5-plan")
    parser.add_argument("--run-dir", type=Path, default=Path("evaluation/runs/phase6c5-plan"))
    parser.add_argument("--synthetic", action="store_true", help="run a deterministic fake lifecycle with no provider")
    args = parser.parse_args(argv)
    try:
        benchmark = load_frozen_benchmark(args.benchmark)
        if args.command == "validate":
            print(json.dumps({"valid": True, "version": benchmark.version, "inventory": benchmark.inventory,
                "fingerprints": benchmark.fingerprints}, sort_keys=True, indent=2))
            return 0
        configurations = _parse_csv(args.configurations)
        case_ids = tuple(item for value in args.case for item in _parse_csv(value))
        categories = tuple(item for value in args.category for item in _parse_csv(value))
        cases = select_cases(benchmark, case_ids=case_ids, categories=categories)
        planned = plan_outcomes(cases, configurations)
        if args.command == "plan":
            print(json.dumps(_format_plan(benchmark, planned), sort_keys=True, indent=2))
            return 0
        if args.command == "run" and not args.synthetic:
            raise ExecutionBoundaryError("live dispatch is disabled; use an injected authorized adapter or --synthetic")
        if args.command == "status" and not (args.run_dir / "experiment.json").is_file():
            print(json.dumps({"experiment_id": args.experiment_id, "found": False, "checkpoints": []},
                sort_keys=True, indent=2))
            return 0
        store = ExperimentStore(args.run_dir, benchmark=benchmark,
            configuration=replace(ExperimentConfiguration(),
                transport_profile="synthetic" if args.synthetic else "injected"),
            experiment_id=args.experiment_id)
        if args.command == "status":
            checkpoints = store.list_checkpoints()
            checkpoint_summaries = [{"case_id": item.get("case_id"),
                "configuration": item.get("configuration"), "state": item.get("state"),
                "stage": item.get("stage"), "operation_identities": (item.get("handle") or {}).get(
                    "operation_identities", []), "result_identity": item.get("result_identity"),
                "parent_result_identity": item.get("parent_result_identity"),
                "limitations": item.get("limitations", ())} for item in checkpoints]
            print(json.dumps({"experiment_id": args.experiment_id, "configuration_fingerprint":
                store.manifest_path and json.loads(store.manifest_path.read_text(encoding="utf-8"))["configuration_fingerprint"],
                "checkpoints": checkpoint_summaries,
                "accounting": summarize_accounting(checkpoints)}, sort_keys=True, indent=2))
            return 0
        if args.command == "run":
            runner = ExperimentRunner(benchmark, store, SyntheticWorkflowBoundary())
            outcomes = asyncio.run(runner.run(cases, configurations))
            print(json.dumps({"experiment_id": args.experiment_id, "execution_mode": "synthetic",
                "provider_called": False, "outcome_count": len(outcomes),
                "states": {state: sum(item["state"] == state for item in outcomes)
                    for state in sorted({item["state"] for item in outcomes})},
                "accounting": summarize_accounting(store.list_checkpoints())}, sort_keys=True, indent=2))
            return 0
    except (ValueError, OSError, BenchmarkIntegrityError, ExperimentIdentityError, ExecutionBoundaryError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by CLI smoke checks
    raise SystemExit(main())
