"""Embedding backends for ScholarLens (default BGE text and experimental Qwen3-VL)."""

from __future__ import annotations

import io
import math
import os
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

DEFAULT_EMBEDDING_BACKEND: Literal["bge"] = "bge"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_DIMS = 384

QWEN_VL_EMBEDDING_MODEL = "Qwen/Qwen3-VL-Embedding-2B"
QWEN_VL_MODEL_REVISION = "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"
QWEN_VL_EMBEDDING_DIMS = 2048
QWEN_VL_IMAGE_FACTOR = 32
QWEN_VL_MIN_PIXELS = 4 * QWEN_VL_IMAGE_FACTOR * QWEN_VL_IMAGE_FACTOR
QWEN_VL_DEFAULT_MAX_PIXELS = 512 * QWEN_VL_IMAGE_FACTOR * QWEN_VL_IMAGE_FACTOR
QWEN_VL_MAX_LENGTH = 8192
DEFAULT_QWEN_QUERY_INSTRUCTION = (
    "Retrieve relevant text passages or document page images that answer the query."
)
DEFAULT_QWEN_DOC_INSTRUCTION = "Represent the user's input."


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class MultimodalEmbedder(Embedder, Protocol):
    def embed_images(
        self,
        images: Sequence[bytes | Any],
        captions: Sequence[str] | None = None,
    ) -> list[list[float]]: ...


@dataclass(frozen=True)
class EmbeddingConfig:
    """Explicit embedding backend configuration separated from UI and retrieval logic."""

    backend: Literal["bge", "qwen"] = "bge"
    model_name: str = DEFAULT_EMBEDDING_MODEL
    revision: str | None = None
    quantization: Literal["auto", "4bit", "bf16", "cpu"] = "auto"
    min_pixels: int = QWEN_VL_MIN_PIXELS
    max_pixels: int = QWEN_VL_DEFAULT_MAX_PIXELS
    max_length: int = QWEN_VL_MAX_LENGTH
    query_instruction: str = DEFAULT_QWEN_QUERY_INSTRUCTION
    doc_instruction: str = DEFAULT_QWEN_DOC_INSTRUCTION
    text_batch_size: int = 4

    def __post_init__(self) -> None:
        if self.backend not in {"bge", "qwen"}:
            raise ValueError("Embedding backend must be 'bge' or 'qwen'")
        if self.quantization not in {"auto", "4bit", "bf16", "cpu"}:
            raise ValueError("Qwen quantization must be 'auto', '4bit', 'bf16', or 'cpu'")
        if self.min_pixels < 1 or self.max_pixels < self.min_pixels:
            raise ValueError("Invalid pixel bounds for visual embeddings")
        if self.max_length < 16 or self.text_batch_size < 1:
            raise ValueError("Invalid sequence length or batch size for embeddings")

    @classmethod
    def from_env(cls, backend: str | None = None) -> EmbeddingConfig:
        selected = (
            backend or os.environ.get("SCHOLARLENS_EMBEDDING_BACKEND", DEFAULT_EMBEDDING_BACKEND)
        ).strip().lower()
        if selected == "bge":
            return cls(
                backend="bge",
                model_name=os.environ.get("SCHOLARLENS_BGE_MODEL", DEFAULT_EMBEDDING_MODEL),
                revision=None,
            )
        if selected == "qwen":
            quant = os.environ.get("SCHOLARLENS_QWEN_QUANTIZATION", "auto").strip().lower()
            max_pixels = int(
                os.environ.get("SCHOLARLENS_QWEN_MAX_PIXELS", str(QWEN_VL_DEFAULT_MAX_PIXELS))
            )
            revision = os.environ.get("SCHOLARLENS_QWEN_REVISION", QWEN_VL_MODEL_REVISION).strip() or None
            return cls(
                backend="qwen",
                model_name=os.environ.get("SCHOLARLENS_QWEN_MODEL", QWEN_VL_EMBEDDING_MODEL),
                revision=revision,
                quantization=quant,  # type: ignore[arg-type]
                max_pixels=max_pixels,
            )
        raise ValueError("SCHOLARLENS_EMBEDDING_BACKEND must be 'bge' or 'qwen'")


class SentenceTransformerEmbedder:
    """Small adapter around Sentence Transformers for document and query embeddings."""

    backend_name = "bge"
    embedding_dimensions = DEFAULT_EMBEDDING_DIMS

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.revision: str | None = None
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(list(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        values = vectors.tolist() if hasattr(vectors, "tolist") else vectors
        return [[float(value) for value in vector] for vector in values]


def _ensure_instruction_punctuation(instruction: str) -> str:
    cleaned = instruction.strip()
    if cleaned and not unicodedata.category(cleaned[-1]).startswith("P"):
        return cleaned + "."
    return cleaned


def _validate_vectors(vectors: list[list[float]], expected_dims: int) -> list[list[float]]:
    for vector in vectors:
        if len(vector) != expected_dims:
            raise ValueError(f"Expected {expected_dims}-d embedding, got {len(vector)}")
        if not all(math.isfinite(val) for val in vector):
            raise ValueError("Embedding contains non-finite values")
    return vectors


def _resolve_qwen_runtime(quantization: str) -> Literal["4bit", "bf16", "cpu"]:
    import torch

    if quantization == "cpu" or not torch.cuda.is_available():
        return "cpu"
    if quantization in {"4bit", "bf16"}:
        return quantization  # type: ignore[return-value]
    try:
        free_bytes, _ = torch.cuda.mem_get_info()
    except Exception:
        free_bytes = 0
    # 6 GiB laptop GPUs (~4.6 GiB free) fit 4-bit NF4 (~1.6 GiB) comfortably,
    # whereas bf16 weights + activations require ~4.2+ GiB.
    if free_bytes < 8 * (1024**3):
        return "4bit"
    return "bf16"


class Qwen3VLEmbedder:
    """Experimental multimodal embedder wrapping Qwen/Qwen3-VL-Embedding-2B."""

    backend_name = "qwen"
    embedding_dimensions = QWEN_VL_EMBEDDING_DIMS

    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        self.config = config or EmbeddingConfig.from_env("qwen")
        if self.config.backend != "qwen":
            raise ValueError("Qwen3VLEmbedder requires a 'qwen' EmbeddingConfig")
        self.model_name = self.config.model_name
        self.requested_revision = self.config.revision

        try:
            import torch
            from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel
            from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Experimental Qwen3-VL dependencies are missing. "
                "Install with: uv sync --extra qwen"
            ) from exc

        runtime_mode = _resolve_qwen_runtime(self.config.quantization)
        self.quantization_mode = runtime_mode

        processor_kwargs: dict[str, Any] = {"padding_side": "right"}
        model_kwargs: dict[str, Any] = {}
        if self.config.revision:
            processor_kwargs["revision"] = self.config.revision
            model_kwargs["revision"] = self.config.revision

        self._processor = Qwen3VLProcessor.from_pretrained(
            self.config.model_name, **processor_kwargs,
        )

        if runtime_mode == "4bit":
            from transformers import BitsAndBytesConfig

            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            self._model = Qwen3VLModel.from_pretrained(
                self.config.model_name,
                quantization_config=bnb_cfg,
                device_map={"": 0},
                attn_implementation="sdpa",
                **model_kwargs,
            )
            self.device_label = "cuda (4-bit NF4)"
        elif runtime_mode == "bf16":
            self._model = Qwen3VLModel.from_pretrained(
                self.config.model_name,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                **model_kwargs,
            ).to("cuda")
            self.device_label = "cuda (bfloat16)"
        else:
            self._model = Qwen3VLModel.from_pretrained(
                self.config.model_name,
                dtype=torch.float32,
                **model_kwargs,
            )
            self.device_label = "cpu (float32)"

        self._model.eval()
        self.resolved_revision = getattr(self._model.config, "_commit_hash", None) or self.config.revision

    def embed_query(self, text: str) -> list[float]:
        conversations = [
            self._format_input(
                text=text,
                instruction=self.config.query_instruction,
            )
        ]
        return self._encode_conversations(conversations)[0]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []
        vectors: list[list[float]] = []
        step = self.config.text_batch_size
        for start in range(0, len(items), step):
            batch = items[start:start + step]
            conversations = [
                self._format_input(text=txt, instruction=self.config.doc_instruction)
                for txt in batch
            ]
            vectors.extend(self._encode_conversations(conversations))
        return vectors

    def embed_images(
        self,
        images: Sequence[bytes | Any],
        captions: Sequence[str] | None = None,
    ) -> list[list[float]]:
        if captions is not None and len(captions) != len(images):
            raise ValueError("captions length must match images length")
        if not images:
            return []
        from PIL import Image

        vectors: list[list[float]] = []
        for idx, raw_image in enumerate(images):
            if isinstance(raw_image, (bytes, bytearray)):
                pil_img = Image.open(io.BytesIO(raw_image)).convert("RGB")
            else:
                pil_img = raw_image.convert("RGB") if hasattr(raw_image, "convert") else raw_image
            caption = captions[idx] if captions is not None else None
            conv = self._format_input(
                text=caption,
                image=pil_img,
                instruction=self.config.doc_instruction,
            )
            vectors.extend(self._encode_conversations([conv]))
        return vectors

    def _format_input(
        self,
        *,
        text: str | None = None,
        image: Any | None = None,
        instruction: str | None = None,
    ) -> list[dict[str, Any]]:
        inst = _ensure_instruction_punctuation(instruction or self.config.doc_instruction)
        content: list[dict[str, Any]] = []
        if image is not None:
            content.append({
                "type": "image",
                "image": image,
                "min_pixels": self.config.min_pixels,
                "max_pixels": self.config.max_pixels,
            })
        if text is not None:
            content.append({"type": "text", "text": text})
        if not content:
            content.append({"type": "text", "text": "NULL"})
        return [
            {"role": "system", "content": [{"type": "text", "text": inst}]},
            {"role": "user", "content": content},
        ]

    def _encode_conversations(self, conversations: list[list[dict[str, Any]]]) -> list[list[float]]:
        import torch
        import torch.nn.functional as F
        from qwen_vl_utils.vision_process import process_vision_info

        prompt_texts = self._processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=False,
        )
        images, _, video_kwargs = process_vision_info(
            conversations,
            image_patch_size=16,
            return_video_metadata=True,
            return_video_kwargs=True,
        )
        inputs = self._processor(
            text=prompt_texts,
            images=images,
            videos=None,
            truncation=True,
            max_length=self.config.max_length,
            padding=True,
            do_resize=False,
            return_tensors="pt",
            **video_kwargs,
        )
        device = next(self._model.parameters()).device
        inputs = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in inputs.items()
        }
        with torch.no_grad():
            outputs = self._model(**inputs)
            attention_mask = inputs["attention_mask"]
            flipped = attention_mask.flip(dims=[1])
            last_one = flipped.argmax(dim=1)
            col = attention_mask.shape[1] - last_one - 1
            row = torch.arange(outputs.last_hidden_state.shape[0], device=device)
            pooled = outputs.last_hidden_state[row, col]
            normalized = F.normalize(pooled.float(), p=2, dim=-1)
        vectors = [[float(v) for v in row_vec] for row_vec in normalized.cpu().tolist()]
        return _validate_vectors(vectors, self.embedding_dimensions)


def create_embedder(config: EmbeddingConfig | None = None) -> SentenceTransformerEmbedder | Qwen3VLEmbedder:
    """Instantiate the configured embedding backend."""
    resolved = config or EmbeddingConfig.from_env()
    if resolved.backend == "bge":
        return SentenceTransformerEmbedder(resolved.model_name)
    return Qwen3VLEmbedder(resolved)