"""Isolated subprocess adapter for local Qwen3-VL-Embedding inference."""
from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from scholarlens.core.retrieval import EmbeddingConfiguration, EmbeddingInput, EmbeddingOutput
from scholarlens.embedding.errors import (
    EmbeddingInputValidationError,
    EmbeddingResourceError,
    EmbeddingRuntimeError,
)
from scholarlens.embedding.planning import DEFAULT_MAX_TEXT_CHARS, POLICY_VERSION

DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-Embedding-2B"
DEFAULT_REVISION = "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"
DEFAULT_SAFETENSORS_SHA256 = "c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1"
DEFAULT_QUERY_INSTRUCTION = "Retrieve relevant text passages or document page images that answer the query."
DEFAULT_DOC_INSTRUCTION = "Represent the user's input."
IMPLEMENTATION_VERSION = "qwen3-vl-embedding-for-embedding-nf4-fp32norm-v1"
_WORKER_SCRIPT = Path(__file__).with_name("qwen_worker.py")
MAX_REQUEST_BYTES = 2 * 1024 * 1024
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_STDERR_LINES = 200
MAX_STDERR_LINE_BYTES = 4096
MAX_STDERR_LINE_CHARS = 1000
REQUIRED_ASSETS = ("config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja", "model.safetensors")
REQUIRED_PACKAGES = ("torch", "torchvision", "transformers", "accelerate", "bitsandbytes", "qwen-vl-utils", "numpy", "pillow")


def _read_proc_rss_bytes(pid: int) -> int | None:
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.exists():
        return None
    try:
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) * 1024
    except OSError:
        return None
    return None


def _validate_vector(values: Sequence[float], dimension: int, normalized: bool) -> tuple[float, ...]:
    if len(values) != dimension:
        raise EmbeddingRuntimeError(f"expected vector dimension {dimension}, got {len(values)}")
    parsed = tuple(float(v) for v in values)
    if not all(math.isfinite(v) for v in parsed):
        raise EmbeddingRuntimeError("embedding worker returned nonfinite values")
    norm = math.sqrt(sum(v * v for v in parsed))
    if norm == 0 or not math.isfinite(norm):
        raise EmbeddingRuntimeError("embedding worker returned zero-norm vector")
    if normalized and abs(norm - 1.0) > 1e-5:
        raise EmbeddingRuntimeError(f"embedding vector norm {norm} deviates from unit length")
    return parsed


@dataclass(frozen=True)
class QwenRuntimeConfig:
    """Explicit local Qwen runtime configuration with no hardcoded user paths."""

    python_executable: Path
    model_dir: Path
    device: Literal["cuda", "cpu"] = "cuda"
    model_id: str = DEFAULT_MODEL_ID
    revision: str = DEFAULT_REVISION
    model_safetensors_sha256: str = DEFAULT_SAFETENSORS_SHA256
    quantization: str = "bnb-nf4-double"
    compute_dtype: str | None = None
    attn_implementation: str = "sdpa"
    dimension: int = 2048
    normalized: bool = True
    min_pixels: int = 4096
    max_pixels: int | None = None
    max_length: int = 8192
    max_batch_size: int = 4
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS
    max_image_bytes: int = 20 * 1024 * 1024
    cpu_threads: int = 4
    query_instruction: str = DEFAULT_QUERY_INSTRUCTION
    doc_instruction: str = DEFAULT_DOC_INSTRUCTION
    evidence_representation: str = POLICY_VERSION
    startup_timeout_s: float = 120.0
    request_timeout_s: float = 300.0
    max_rss_bytes: int | None = None
    expected_packages: Mapping[str, str] | None = field(default=None)

    def __post_init__(self) -> None:
        if self.device not in ("cuda", "cpu"):
            raise ValueError(f"unsupported device: {self.device}")
        if self.compute_dtype is not None:
            expected_dtype = "bfloat16" if self.device == "cuda" else "float32"
            if self.compute_dtype != expected_dtype:
                raise ValueError(f"device {self.device} requires compute_dtype={expected_dtype}")
        if self.quantization != "bnb-nf4-double":
            raise ValueError(f"unsupported quantization mode: {self.quantization}")
        if self.attn_implementation != "sdpa":
            raise ValueError(f"unsupported attention implementation: {self.attn_implementation}")
        if self.dimension != 2048:
            raise ValueError("Qwen3-VL-Embedding-2B output dimension must be 2048")
        if self.min_pixels < 1024 or self.resolved_max_pixels < self.min_pixels:
            raise ValueError("invalid pixel bounds")
        if self.max_length < 1 or self.max_batch_size < 1 or self.max_text_chars < 1 or self.max_image_bytes < 1:
            raise ValueError("input bounds and batch size must be positive")
        if self.cpu_threads < 1:
            raise ValueError("cpu_threads must be positive")
        if self.startup_timeout_s <= 0 or self.request_timeout_s <= 0:
            raise ValueError("timeouts must be positive")
        if self.max_rss_bytes is not None and self.max_rss_bytes < 1:
            raise ValueError("max_rss_bytes must be positive")
        if len(self.model_safetensors_sha256) != 64 or any(
            c not in "0123456789abcdef" for c in self.model_safetensors_sha256
        ):
            raise ValueError("model_safetensors_sha256 must be lowercase SHA-256")
        if not self.query_instruction.strip() or not self.doc_instruction.strip():
            raise ValueError("query and document instructions must be non-empty")

    @property
    def resolved_compute_dtype(self) -> str:
        return self.compute_dtype or ("bfloat16" if self.device == "cuda" else "float32")

    @property
    def resolved_max_pixels(self) -> int:
        if self.max_pixels is not None:
            return self.max_pixels
        return 524288 if self.device == "cuda" else 262144


class QwenEmbeddingAdapter:
    """Lazy, isolated-worker Qwen3-VL-Embedding adapter implementing MultimodalEmbedder."""

    def __init__(
        self,
        config: QwenRuntimeConfig,
        *,
        worker_script: Path | None = None,
    ) -> None:
        self.config = config
        self._worker_script = worker_script or _WORKER_SCRIPT
        self._process: subprocess.Popen[bytes] | None = None
        self._stdout_queue: queue.Queue[str | None] | None = None
        self._protocol_error: str | None = None
        self._stderr_lines: list[str] = []
        self._runtime_manifest: dict[str, Any] | None = None
        self._resolved_configuration: EmbeddingConfiguration | None = None
        self._lock = threading.Lock()

    def __enter__(self) -> QwenEmbeddingAdapter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def configuration(self) -> EmbeddingConfiguration:
        if self._resolved_configuration is None:
            raise EmbeddingRuntimeError("embedding configuration is not verified until worker initialization")
        return self._resolved_configuration

    @property
    def recorded_configuration(self) -> EmbeddingConfiguration:
        """Requested settings only; this identity is never used for runtime-bound vectors."""
        return self._make_configuration(self.config.model_safetensors_sha256)

    def _make_configuration(self, asset_identity: str) -> EmbeddingConfiguration:
        preprocessing = (
            f"min_pixels={self.config.min_pixels},"
            f"max_pixels={self.config.resolved_max_pixels},"
            f"max_length={self.config.max_length},"
            "patch=16,truncation=False,padding=right"
        )
        instruction = json.dumps(
            {"document": self.config.doc_instruction, "query": self.config.query_instruction},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return EmbeddingConfiguration(
            model_id=self.config.model_id,
            revision=self.config.revision,
            runtime=f"qwen-worker|{self.config.attn_implementation}|verified={asset_identity}",
            implementation_version=IMPLEMENTATION_VERSION,
            device=self.config.device,
            quantization=self.config.quantization,
            compute_dtype=self.config.resolved_compute_dtype,
            dimension=self.config.dimension,
            normalized=self.config.normalized,
            preprocessing=preprocessing,
            instruction=instruction,
            pooling="last-attended-token-fp32-l2",
            evidence_representation=self.config.evidence_representation,
        )

    @property
    def runtime_manifest(self) -> dict[str, Any]:
        if self._runtime_manifest is None:
            raise EmbeddingRuntimeError("embedding worker has not been initialized")
        return dict(self._runtime_manifest)

    def ensure_ready(self) -> dict[str, Any]:
        with self._lock:
            return self._ensure_ready_locked()

    def embed_inputs(self, inputs: Sequence[EmbeddingInput]) -> tuple[EmbeddingOutput, ...]:
        if not inputs:
            return ()
        for item in inputs:
            self._validate_input(item)

        with self._lock:
            self._ensure_ready_locked()
            outputs: list[EmbeddingOutput] = []
            step = self.config.max_batch_size
            for start in range(0, len(inputs), step):
                batch = inputs[start : start + step]
                payload_items = [
                    {
                        "identifier": f"{item.evidence_id}:{item.representation_id}:{item.input_sha256}",
                        "text": item.text,
                        "image_path": item.image_path,
                        "image_sha256": item.image_sha256,
                    }
                    for item in batch
                ]
                response = self._request_locked(
                    {"op": "embed", "instruction": self.config.doc_instruction, "items": payload_items},
                    timeout_s=self.config.request_timeout_s,
                )
                returned = response.get("outputs")
                if not isinstance(returned, list) or len(returned) != len(batch):
                    self._terminate_locked(graceful=False)
                    raise EmbeddingRuntimeError("embedding worker returned mismatched batch count")
                for item, result in zip(batch, returned):
                    expected_id = f"{item.evidence_id}:{item.representation_id}:{item.input_sha256}"
                    if not isinstance(result, dict) or result.get("identifier") != expected_id:
                        self._terminate_locked(graceful=False)
                        raise EmbeddingRuntimeError("embedding worker output identity or order mismatch")
                    raw_vector = result.get("vector")
                    if not isinstance(raw_vector, list):
                        self._terminate_locked(graceful=False)
                        raise EmbeddingRuntimeError("embedding worker returned malformed vector")
                    try:
                        vector = _validate_vector(raw_vector, self.config.dimension, self.config.normalized)
                    except (ValueError, TypeError, EmbeddingRuntimeError):
                        self._terminate_locked(graceful=False)
                        raise
                    outputs.append(
                        EmbeddingOutput(
                            evidence_id=item.evidence_id,
                            representation_id=item.representation_id,
                            input_sha256=item.input_sha256,
                            vector=vector,
                        )
                    )
            return tuple(outputs)

    def embed_query(self, query: str) -> tuple[float, ...]:
        if not isinstance(query, str) or not query.strip():
            raise EmbeddingInputValidationError("query text must be non-empty")
        if len(query) > self.config.max_text_chars:
            raise EmbeddingInputValidationError(f"query exceeds max_text_chars={self.config.max_text_chars}")

        with self._lock:
            self._ensure_ready_locked()
            response = self._request_locked(
                {
                    "op": "embed",
                    "instruction": self.config.query_instruction,
                    "items": [{"identifier": "query", "text": query, "image_path": None, "image_sha256": None}],
                },
                timeout_s=self.config.request_timeout_s,
            )
            returned = response.get("outputs")
            if not isinstance(returned, list) or len(returned) != 1 or not isinstance(returned[0], dict) or returned[0].get("identifier") != "query" or not isinstance(returned[0].get("vector"), list):
                self._terminate_locked(graceful=False)
                raise EmbeddingRuntimeError("embedding worker returned malformed query vector")
            try:
                return _validate_vector(returned[0]["vector"], self.config.dimension, self.config.normalized)
            except (ValueError, TypeError, EmbeddingRuntimeError):
                self._terminate_locked(graceful=False)
                raise

    def close(self) -> None:
        with self._lock:
            self._terminate_locked(graceful=True)

    def _validate_input(self, item: EmbeddingInput) -> None:
        if item.text is not None and len(item.text) > self.config.max_text_chars:
            raise EmbeddingInputValidationError(
                f"evidence {item.evidence_id} exceeds max_text_chars={self.config.max_text_chars}"
            )
        if item.image_path is not None:
            path = Path(item.image_path)
            if not path.is_file():
                raise EmbeddingInputValidationError(f"missing verified image asset: {item.image_path}")
            size = path.stat().st_size
            if size <= 0 or size > self.config.max_image_bytes:
                raise EmbeddingInputValidationError(f"image size {size} exceeds bounds")
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != item.image_sha256:
                raise EmbeddingInputValidationError("image asset digest mismatch")

    def _ensure_ready_locked(self) -> dict[str, Any]:
        if self._process is not None and self._process.poll() is None and self._runtime_manifest is not None:
            return dict(self._runtime_manifest)

        self._terminate_locked(graceful=False)
        python_path = Path(self.config.python_executable)
        model_path = Path(self.config.model_dir)
        if not python_path.is_file():
            raise EmbeddingRuntimeError(f"configured embedding python executable not found: {python_path}")
        if not model_path.is_dir():
            raise EmbeddingRuntimeError(f"configured local model directory not found: {model_path}")
        if not self._worker_script.is_file():
            raise EmbeddingRuntimeError(f"embedding worker script not found: {self._worker_script}")

        inherited = ("PATH", "HOME", "TMPDIR", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "CUDA_HOME", "HF_HOME", "XDG_CACHE_HOME", "SYSTEMROOT", "WINDIR")
        env = {name: os.environ[name] for name in inherited if name in os.environ}
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
        # Transformers 5.27 may otherwise try to resolve optional Hub kernels.
        # The approved local runtime uses the installed PyTorch implementations.
        env["USE_HUB_KERNELS"] = "NO"
        env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        env["TQDM_DISABLE"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        if self.config.device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["OMP_NUM_THREADS"] = str(self.config.cpu_threads)
            env["MKL_NUM_THREADS"] = str(self.config.cpu_threads)

        cmd = [
            str(python_path),
            "-B",
            str(self._worker_script),
            "--model-dir",
            str(model_path),
            "--device",
            self.config.device,
            "--compute-dtype",
            self.config.resolved_compute_dtype,
            "--expected-safetensors-sha256",
            self.config.model_safetensors_sha256,
            "--min-pixels",
            str(self.config.min_pixels),
            "--max-pixels",
            str(self.config.resolved_max_pixels),
            "--max-length",
            str(self.config.max_length),
            "--max-batch-size",
            str(self.config.max_batch_size),
            "--max-text-chars",
            str(self.config.max_text_chars),
            "--max-image-bytes",
            str(self.config.max_image_bytes),
            "--cpu-threads",
            str(self.config.cpu_threads),
        ]

        self._stderr_lines = []
        self._stdout_queue = queue.Queue(maxsize=2)
        self._protocol_error = None
        popen_kwargs: dict[str, Any] = {"start_new_session": True} if os.name == "posix" else {}
        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=env,
            **popen_kwargs,
        )
        threading.Thread(target=self._pump_stdout, args=(self._process.stdout, self._stdout_queue), daemon=True).start()
        threading.Thread(target=self._pump_stderr, args=(self._process.stderr, self._stderr_lines), daemon=True).start()

        try:
            hello = self._read_response_locked(timeout_s=self.config.startup_timeout_s)
            if hello.get("ready") is not True:
                raise EmbeddingRuntimeError("embedding worker failed startup handshake")
            init_resp = self._request_locked({"op": "init"}, timeout_s=self.config.startup_timeout_s)
            manifest = init_resp.get("manifest")
            if not isinstance(manifest, dict):
                raise EmbeddingRuntimeError("embedding worker did not return runtime manifest")
            self._verify_manifest(manifest)
            identity_data = {"packages": manifest["packages"], "assets": manifest["asset_sha256"],
                             "recipe_id": manifest["recipe_id"], "pooling": manifest["pooling"]}
            digest = hashlib.sha256(json.dumps(identity_data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            resolved = self._make_configuration(digest)
            if self._resolved_configuration is not None and self._resolved_configuration.identity != resolved.identity:
                raise EmbeddingRuntimeError("embedding worker restarted with incompatible runtime identity")
            self._resolved_configuration = resolved
            self._runtime_manifest = manifest
            return dict(manifest)
        except Exception:
            self._terminate_locked(graceful=False)
            raise

    def _pump_stdout(self, stream: Any, target: queue.Queue[str | None]) -> None:
        def fail(message: str) -> None:
            if self._stdout_queue is target:
                self._protocol_error = message
        try:
            pending = bytearray()
            while True:
                chunk = os.read(stream.fileno(), 8192)
                if not chunk:
                    break
                pending.extend(chunk)
                if len(pending) > MAX_RESPONSE_BYTES and b"\n" not in pending:
                    fail("embedding worker response exceeds size limit")
                    break
                while b"\n" in pending:
                    line, _, remainder = pending.partition(b"\n")
                    pending = bytearray(remainder)
                    if len(line) > MAX_RESPONSE_BYTES:
                        fail("embedding worker response exceeds size limit")
                        return
                    try:
                        target.put_nowait(line.decode("utf-8"))
                    except (queue.Full, UnicodeError):
                        fail("embedding worker stdout overflow or invalid UTF-8")
                        return
            if pending:
                fail("embedding worker returned incomplete response")
        except (OSError, ValueError):
            pass
        finally:
            try:
                target.put_nowait(None)
            except queue.Full:
                fail("embedding worker stdout overflow")

    @staticmethod
    def _pump_stderr(stream: Any, target: list[str]) -> None:
        current = bytearray()
        discarding = False
        try:
            fd = stream.fileno()
            while True:
                chunk = os.read(fd, 8192)
                if not chunk:
                    break
                view = chunk
                while view:
                    newline = view.find(b"\n")
                    if newline == -1:
                        if len(target) < MAX_STDERR_LINES and not discarding:
                            room = MAX_STDERR_LINE_BYTES - len(current)
                            if room > 0:
                                current.extend(view[:room])
                            if len(view) > room or len(current) >= MAX_STDERR_LINE_BYTES:
                                discarding = True
                        break
                    part = view[:newline]
                    if len(target) < MAX_STDERR_LINES:
                        if not discarding:
                            room = MAX_STDERR_LINE_BYTES - len(current)
                            if room > 0:
                                current.extend(part[:room])
                        target.append(current.decode("utf-8", errors="replace").rstrip()[:MAX_STDERR_LINE_CHARS])
                    current.clear()
                    discarding = False
                    view = view[newline + 1 :]
            if current and len(target) < MAX_STDERR_LINES:
                target.append(current.decode("utf-8", errors="replace").rstrip()[:MAX_STDERR_LINE_CHARS])
        except (OSError, ValueError):
            pass

    def _request_locked(self, payload: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
        if self._process is None or self._process.stdin is None or self._process.poll() is not None:
            raise EmbeddingRuntimeError("embedding worker process is not running")
        encoded = (json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
        if len(encoded) > MAX_REQUEST_BYTES:
            raise EmbeddingInputValidationError("embedding request exceeds size limit")
        stdin = self._process.stdin
        deadline = time.monotonic() + timeout_s
        result: queue.Queue[BaseException | None] = queue.Queue(maxsize=1)
        def write_request() -> None:
            try:
                view = memoryview(encoded)
                sent = 0
                while sent < len(view):
                    written = stdin.write(view[sent:])
                    if written is None or written <= 0:
                        raise OSError("short write to embedding worker stdin")
                    sent += written
                result.put_nowait(None)
            except BaseException as exc:
                result.put_nowait(exc)
        threading.Thread(target=write_request, daemon=True).start()
        try:
            write_result = result.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty:
            self._terminate_locked(graceful=False)
            raise EmbeddingResourceError(f"embedding worker timed out after {timeout_s:.1f}s")
        if write_result is not None:
            self._terminate_locked(graceful=False)
            raise EmbeddingRuntimeError(f"failed writing to embedding worker: {write_result}") from write_result
        return self._read_response_locked(timeout_s=timeout_s, deadline=deadline, allow_input_error=payload.get("op") == "embed")

    def _read_response_locked(self, *, timeout_s: float, deadline: float | None = None, allow_input_error: bool = False) -> dict[str, Any]:
        assert self._process is not None and self._stdout_queue is not None
        deadline = deadline if deadline is not None else time.monotonic() + timeout_s
        while True:
            if self._protocol_error is not None:
                detail = self._protocol_error
                self._terminate_locked(graceful=False)
                raise EmbeddingRuntimeError(detail)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._terminate_locked(graceful=False)
                raise EmbeddingResourceError(f"embedding worker timed out after {timeout_s:.1f}s")
            if self.config.max_rss_bytes is not None:
                rss = _read_proc_rss_bytes(self._process.pid)
                if rss is not None and rss > self.config.max_rss_bytes:
                    self._terminate_locked(graceful=False)
                    raise EmbeddingResourceError(
                        f"embedding worker exceeded RSS limit ({rss} > {self.config.max_rss_bytes} bytes)"
                    )
            try:
                line = self._stdout_queue.get(timeout=min(0.2, remaining))
            except queue.Empty:
                if self._process.poll() is not None:
                    returncode = self._process.returncode
                    detail = "; ".join(self._stderr_lines[-5:])
                    self._terminate_locked(graceful=False)
                    raise EmbeddingRuntimeError(
                        f"embedding worker exited unexpectedly (code={returncode}): {detail}"
                    )
                continue
            if line is None:
                detail = "; ".join(self._stderr_lines[-5:])
                self._terminate_locked(graceful=False)
                raise EmbeddingRuntimeError(f"embedding worker closed stdout unexpectedly: {detail}")
            try:
                response = json.loads(line)
            except ValueError as exc:
                self._terminate_locked(graceful=False)
                raise EmbeddingRuntimeError("embedding worker returned malformed JSON") from exc
            if not isinstance(response, dict):
                self._terminate_locked(graceful=False)
                raise EmbeddingRuntimeError("embedding worker response must be a JSON object")
            if response.get("ok") is not True:
                if response.get("ok") is not False:
                    self._terminate_locked(graceful=False)
                    raise EmbeddingRuntimeError("embedding worker returned malformed status")
                err_type = response.get("error_type", "RuntimeError")
                err_msg = response.get("error", "unknown worker error")
                if not isinstance(err_type, str) or not isinstance(err_msg, str):
                    self._terminate_locked(graceful=False)
                    raise EmbeddingRuntimeError("embedding worker returned malformed error")
                if err_type == "ValueError" and allow_input_error:
                    raise EmbeddingInputValidationError(err_msg)
                self._terminate_locked(graceful=False)
                raise EmbeddingRuntimeError(f"{err_type}: {err_msg}")
            return response

    def _verify_manifest(self, manifest: dict[str, Any]) -> None:
        expected_placement = ["cuda:0"] if self.config.device == "cuda" else ["cpu"]
        checks = (
            manifest.get("model_type") == "qwen3_vl",
            manifest.get("hidden_size") == self.config.dimension,
            manifest.get("model_safetensors_sha256") == self.config.model_safetensors_sha256,
            manifest.get("device") == self.config.device,
            manifest.get("device_placement") == expected_placement,
            manifest.get("quantization") == self.config.quantization,
            int(manifest.get("quantized_linear_modules", 0)) > 0,
            int(manifest.get("ordinary_linear_modules", -1)) == 0,
            manifest.get("compute_dtype") == self.config.resolved_compute_dtype,
            manifest.get("attn_implementation") == self.config.attn_implementation,
            manifest.get("padding_side") == "right",
            manifest.get("min_pixels") == self.config.min_pixels,
            manifest.get("max_pixels") == self.config.resolved_max_pixels,
            manifest.get("max_length") == self.config.max_length,
            manifest.get("truncation") is False,
            manifest.get("recipe_id") == "qwen3-vl-embedding-2b-nf4-fp32norm-v1",
            manifest.get("pooling") == "last_attention_mask_1_fp32_l2",
            isinstance(manifest.get("packages"), dict) and all(
                isinstance(manifest["packages"].get(name), str) and manifest["packages"][name]
                for name in REQUIRED_PACKAGES
            ),
            isinstance(manifest.get("asset_sha256"), dict) and all(
                isinstance(manifest["asset_sha256"].get(name), str)
                and len(manifest["asset_sha256"][name]) == 64
                and all(c in "0123456789abcdef" for c in manifest["asset_sha256"][name])
                for name in REQUIRED_ASSETS
            ),
        )
        if not all(checks):
            raise EmbeddingRuntimeError(f"embedding runtime verification failed: {manifest}")
        if self.config.expected_packages is not None:
            actual_packages = manifest["packages"]
            for pkg, expected_ver in self.config.expected_packages.items():
                if actual_packages.get(pkg) != expected_ver:
                    raise EmbeddingRuntimeError(
                        f"package {pkg} mismatch: expected {expected_ver}, got {actual_packages.get(pkg)}"
                    )

    def _terminate_locked(self, *, graceful: bool) -> None:
        proc = self._process
        if proc is None:
            return
        group_id = proc.pid if os.name == "posix" else None
        try:
            if graceful and proc.poll() is None and proc.stdin is not None:
                done: queue.Queue[bool] = queue.Queue(maxsize=1)
                def shutdown_write() -> None:
                    try:
                        proc.stdin.write(b'{"op":"shutdown"}\n')
                        done.put_nowait(True)
                    except (OSError, ValueError):
                        done.put_nowait(False)
                threading.Thread(target=shutdown_write, daemon=True).start()
                try:
                    if done.get(timeout=1.0):
                        proc.wait(timeout=2.0)
                except (queue.Empty, subprocess.TimeoutExpired):
                    pass
            if proc.poll() is None:
                if os.name == "posix":
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    if os.name == "posix":
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    else:
                        proc.kill()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
            if group_id is not None:
                try:
                    os.killpg(group_id, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except (OSError, ValueError):
                        pass
            self._process = None
            self._stdout_queue = None
            self._runtime_manifest = None
