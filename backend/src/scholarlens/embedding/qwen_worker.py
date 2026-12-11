"""Isolated standalone worker process for local Qwen3-VL-Embedding inference.

This module intentionally avoids importing ``scholarlens`` so it can execute
inside an isolated Python environment containing the pinned ML dependencies.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata as metadata
import json
import os
import sys
import unicodedata
from pathlib import Path
from typing import Any

# Route any library stdout noise to stderr; keep original stdout exclusively for JSON-lines IPC.
_PROTO_FD = os.dup(sys.stdout.fileno())
_PROTO_OUT = os.fdopen(_PROTO_FD, "w", encoding="utf-8", buffering=1)
sys.stdout = sys.stderr

REQUIRED_SNAPSHOT_FILES = (
    "config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "chat_template.jinja",
    "model.safetensors",
)
TRACKED_PACKAGES = (
    "torch",
    "torchvision",
    "transformers",
    "accelerate",
    "bitsandbytes",
    "qwen-vl-utils",
    "numpy",
    "pillow",
)


def _send(payload: dict[str, Any]) -> None:
    _PROTO_OUT.write(json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _format_instruction(instruction: str) -> str:
    stripped = instruction.strip()
    if not stripped:
        raise ValueError("instruction must be non-empty")
    if not unicodedata.category(stripped[-1]).startswith("P"):
        stripped += "."
    return stripped


class _QwenRuntime:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.model_dir = Path(args.model_dir).resolve(strict=True)
        for name in REQUIRED_SNAPSHOT_FILES:
            candidate = self.model_dir / name
            if not candidate.is_file():
                raise RuntimeError(f"missing required snapshot file: {name}")

        self.asset_sha256 = {name: _sha256_file(self.model_dir / name) for name in REQUIRED_SNAPSHOT_FILES}
        actual_sha = self.asset_sha256["model.safetensors"]
        if actual_sha != args.expected_safetensors_sha256:
            raise RuntimeError(
                f"model.safetensors digest mismatch: expected {args.expected_safetensors_sha256}, got {actual_sha}"
            )
        self.model_sha256 = actual_sha

        import numpy as np
        import torch
        import torch.nn.functional as F
        from bitsandbytes.nn import Linear4bit
        from PIL import Image
        from qwen_vl_utils.vision_process import process_vision_info
        from transformers import BitsAndBytesConfig
        from transformers.modeling_outputs import ModelOutput
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            Qwen3VLConfig,
            Qwen3VLModel,
            Qwen3VLPreTrainedModel,
        )
        from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

        if args.device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable; refusing CPU fallback")
            if args.compute_dtype != "bfloat16":
                raise RuntimeError(f"CUDA runtime requires bfloat16 compute_dtype, got {args.compute_dtype}")
            torch_dtype = torch.bfloat16
            device_map: dict[str, int | str] = {"": 0}
        elif args.device == "cpu":
            if torch.cuda.is_available():
                raise RuntimeError("CPU runtime requires CUDA to be disabled")
            if args.compute_dtype != "float32":
                raise RuntimeError(f"CPU runtime requires float32 compute_dtype, got {args.compute_dtype}")
            torch.set_num_threads(args.cpu_threads)
            torch_dtype = torch.float32
            device_map = {"": "cpu"}
        else:
            raise RuntimeError(f"unsupported device: {args.device}")

        class Qwen3VLForEmbedding(Qwen3VLPreTrainedModel):
            _checkpoint_conversion_mapping = {}
            accepts_loss_kwargs = False
            config_class = Qwen3VLConfig

            def __init__(self, config: Any) -> None:
                super().__init__(config)
                self.model = Qwen3VLModel(config)
                self.post_init()

            def forward(self, **kwargs: Any) -> ModelOutput:
                return self.model(**kwargs)

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        self.processor = Qwen3VLProcessor.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            trust_remote_code=False,
            padding_side="right",
        )
        self.model, loading_info = Qwen3VLForEmbedding.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            trust_remote_code=False,
            quantization_config=bnb_config,
            device_map=device_map,
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        self.model.eval()

        missing_keys = sorted(loading_info.get("missing_keys", ()))
        unexpected_keys = sorted(loading_info.get("unexpected_keys", ()))
        if missing_keys or unexpected_keys:
            raise RuntimeError(
                f"checkpoint key mismatch: missing={missing_keys}, unexpected={unexpected_keys}"
            )

        quantized_modules = sum(isinstance(m, Linear4bit) for m in self.model.modules())
        ordinary_modules = sum(
            isinstance(m, torch.nn.Linear) and not isinstance(m, Linear4bit) for m in self.model.modules()
        )
        if not getattr(self.model, "is_loaded_in_4bit", False) or quantized_modules == 0 or ordinary_modules != 0:
            raise RuntimeError(
                f"NF4 quantization validation failed: quantized={quantized_modules}, ordinary={ordinary_modules}"
            )

        placement = sorted({str(p.device) for p in self.model.parameters()})
        expected_prefix = "cuda:0" if args.device == "cuda" else "cpu"
        if not placement or not all(d == expected_prefix for d in placement):
            raise RuntimeError(f"unexpected parameter placement {placement} (expected {expected_prefix})")

        if self.model.config.model_type != "qwen3_vl" or int(self.model.config.text_config.hidden_size) != 2048:
            raise RuntimeError("unexpected Qwen model config or hidden size")
        if self.processor.tokenizer.padding_side != "right":
            raise RuntimeError(f"unexpected padding_side: {self.processor.tokenizer.padding_side}")

        self._torch = torch
        self._F = F
        self._np = np
        self._Image = Image
        self._process_vision_info = process_vision_info

        self.manifest: dict[str, Any] = {
            "recipe_id": "qwen3-vl-embedding-2b-nf4-fp32norm-v1",
            "model_type": self.model.config.model_type,
            "hidden_size": int(self.model.config.text_config.hidden_size),
            "model_safetensors_sha256": self.model_sha256,
            "asset_sha256": self.asset_sha256,
            "device": args.device,
            "device_placement": placement,
            "quantization": "bnb-nf4-double",
            "quantized_linear_modules": int(quantized_modules),
            "ordinary_linear_modules": int(ordinary_modules),
            "compute_dtype": args.compute_dtype,
            "attn_implementation": "sdpa",
            "padding_side": self.processor.tokenizer.padding_side,
            "min_pixels": args.min_pixels,
            "max_pixels": args.max_pixels,
            "max_length": args.max_length,
            "truncation": False,
            "pooling": "last_attention_mask_1_fp32_l2",
            "packages": {pkg: metadata.version(pkg) for pkg in TRACKED_PACKAGES},
        }

    def embed(self, items: list[dict[str, Any]], instruction: str) -> tuple[list[list[float]], int]:
        if not items or len(items) > self.args.max_batch_size:
            raise ValueError(f"batch size {len(items)} outside [1, {self.args.max_batch_size}]")
        formatted_instruction = _format_instruction(instruction)
        conversations: list[list[dict[str, Any]]] = []
        opened_images: list[Any] = []
        try:
            for item in items:
                text = item.get("text")
                image_path = item.get("image_path")
                image_sha256 = item.get("image_sha256")
                if text is not None:
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("text input must be a non-empty string")
                    if len(text) > self.args.max_text_chars:
                        raise ValueError(f"text exceeds max_text_chars={self.args.max_text_chars}")

                content: list[dict[str, Any]] = []
                if image_path is not None:
                    path = Path(image_path)
                    if not path.is_file():
                        raise ValueError(f"image file does not exist: {image_path}")
                    size = path.stat().st_size
                    if size <= 0 or size > self.args.max_image_bytes:
                        raise ValueError(f"image file size {size} exceeds bounds")
                    if not image_sha256 or _sha256_file(path) != image_sha256:
                        raise ValueError("image file digest mismatch")
                    with self._Image.open(path) as source_image:
                        picture = source_image.convert("RGB")
                        picture.load()
                    opened_images.append(picture)
                    content.append(
                        {
                            "type": "image",
                            "image": picture,
                            "min_pixels": self.args.min_pixels,
                            "max_pixels": self.args.max_pixels,
                        }
                    )
                if text is not None:
                    content.append({"type": "text", "text": text})
                if not content:
                    raise ValueError("embedding item must contain text or image")
                conversations.append(
                    [
                        {"role": "system", "content": [{"type": "text", "text": formatted_instruction}]},
                        {"role": "user", "content": content},
                    ]
                )

            prompts = self.processor.apply_chat_template(
                conversations, add_generation_prompt=True, tokenize=False
            )
            images, video_inputs, video_kwargs = self._process_vision_info(
                conversations,
                image_patch_size=16,
                return_video_metadata=True,
                return_video_kwargs=True,
            )
            if video_inputs is not None:
                raise ValueError("unexpected video inputs in canonical evidence worker")
            inputs = self.processor(
                text=prompts,
                images=images,
                videos=None,
                truncation=False,
                padding=True,
                do_resize=False,
                return_tensors="pt",
                **video_kwargs,
            )
            lengths = [int(x) for x in inputs["attention_mask"].sum(dim=1).tolist()]
            max_seq = max(lengths)
            if max_seq > self.args.max_length:
                raise ValueError(f"tokenized sequence length {max_seq} exceeds {self.args.max_length}; refusing truncation")

            placement = next(self.model.parameters()).device
            tensor_inputs = {
                key: value.to(placement) if isinstance(value, self._torch.Tensor) else value
                for key, value in inputs.items()
            }
            with self._torch.inference_mode():
                outputs = self.model(**tensor_inputs)
                mask = tensor_inputs["attention_mask"]
                col = mask.shape[1] - 1 - mask.flip(dims=[1]).int().argmax(dim=1)
                pooled = outputs.last_hidden_state[
                    self._torch.arange(len(conversations), device=placement), col
                ]
                vectors = self._F.normalize(pooled.float(), p=2, dim=-1).cpu().numpy().astype(self._np.float32)

            if vectors.shape != (len(conversations), 2048):
                raise RuntimeError(f"unexpected output shape {vectors.shape}")
            if not bool(self._np.isfinite(vectors).all()):
                raise RuntimeError("nonfinite model output")
            norms = self._np.linalg.norm(vectors, axis=1)
            if not bool(self._np.all(self._np.abs(norms - 1.0) <= 1e-5)):
                raise RuntimeError(f"output norm out of tolerance: {norms.tolist()}")
            return vectors.tolist(), max_seq
        finally:
            for picture in opened_images:
                picture.close()

    def close(self) -> None:
        torch = self._torch
        del self.model
        del self.processor
        gc.collect()
        if self.args.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--device", required=True, choices=("cuda", "cpu"))
    parser.add_argument("--compute-dtype", required=True, choices=("bfloat16", "float32"))
    parser.add_argument("--expected-safetensors-sha256", required=True)
    parser.add_argument("--min-pixels", type=int, required=True)
    parser.add_argument("--max-pixels", type=int, required=True)
    parser.add_argument("--max-length", type=int, required=True)
    parser.add_argument("--max-batch-size", type=int, required=True)
    parser.add_argument("--max-text-chars", type=int, required=True)
    parser.add_argument("--max-image-bytes", type=int, required=True)
    parser.add_argument("--cpu-threads", type=int, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    runtime: _QwenRuntime | None = None
    _send({"ok": True, "ready": True})
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            op = request.get("op")
            if op == "init":
                if runtime is None:
                    runtime = _QwenRuntime(args)
                _send({"ok": True, "manifest": runtime.manifest})
            elif op == "embed":
                if runtime is None:
                    runtime = _QwenRuntime(args)
                items = request["items"]
                identifiers = [item["identifier"] for item in items]
                if any(not isinstance(value, str) or not value for value in identifiers) or len(set(identifiers)) != len(identifiers):
                    raise ValueError("embedding identifiers must be unique non-empty strings")
                vectors, max_seq = runtime.embed(items, request["instruction"])
                _send({"ok": True, "outputs": [
                    {"identifier": identifier, "vector": vector}
                    for identifier, vector in zip(identifiers, vectors)
                ], "max_sequence_length": max_seq})
            elif op == "shutdown":
                if runtime is not None:
                    runtime.close()
                    runtime = None
                _send({"ok": True})
                return 0
            else:
                _send({"ok": False, "error_type": "ValueError", "error": f"unsupported op: {op}"})
        except Exception as exc:
            _send({"ok": False, "error_type": type(exc).__name__, "error": str(exc)})
    if runtime is not None:
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
