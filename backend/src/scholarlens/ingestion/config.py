"""Logical extraction identity and locally verified model artifacts."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path


class LocalRuntimeError(RuntimeError):
    """The configured offline runtime or an artifact is unavailable."""


class ModelIntegrityError(LocalRuntimeError):
    """A required local model is missing or has unexpected content."""


@dataclass(frozen=True)
class ModelArtifact:
    relative_path: str
    revision: str
    sha256: str

    def __post_init__(self) -> None:
        path = Path(self.relative_path)
        if path.is_absolute() or not path.parts or any(part in (".", "..") for part in path.parts):
            raise ValueError("model artifact path must be a safe relative path")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256):
            raise ValueError("model artifact requires lowercase SHA-256")


_LAYOUT_MODEL = ModelArtifact("docling-project--docling-layout-heron/model.safetensors", "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "00333a43451945aaf89db8ca9c0a17e75d1537c17db60fdb91aa95f4c7929e0c")
_TABLE_MODEL = ModelArtifact("docling-project--docling-models/model_artifacts/tableformer/accurate/tableformer_accurate.safetensors", "fc0f2d45e2218ea24bce5045f58a389aed16dc23", "2a7d6c924b3cd12fb99a09280ca9c33a89c5d60b93253617d2e088c1a40374d9")
_MODEL_CONFIGS = (
    ModelArtifact("docling-project--docling-layout-heron/config.json", _LAYOUT_MODEL.revision,
                  "fdea30805ce2f5666b147fca941dcdd27ad468e27d6ed21902207d3da056a97d"),
    ModelArtifact("docling-project--docling-layout-heron/preprocessor_config.json", _LAYOUT_MODEL.revision,
                  "cd38cd59999e7a95d68e487fbe5132df3d4e5c32a0836add57e6126ba0c4eaf1"),
    ModelArtifact("docling-project--docling-models/model_artifacts/tableformer/accurate/tm_config.json",
                  _TABLE_MODEL.revision, "984e122ceb8ccf84d84c9d2882f6f2302a44b4f1e577babd6289892c36f3cffd"),
)
RAPID_OCR_MODELS = (
    ModelArtifact("RapidOcr/PP-OCRv6_det_small.onnx", "phase4b-small-en", "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f"),
    ModelArtifact("RapidOcr/PP-OCRv6_rec_small.onnx", "phase4b-small-en", "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884"),
    ModelArtifact("RapidOcr/ch_ppocr_mobile_v2.0_cls_mobile.onnx", "phase4b-small-en", "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c"),
)

_RAPID_OCR_CONFIG = ModelArtifact("rapidocr/config.yaml", "3.10.1",
    "9254b799ce02f41f4f1825fae9b800ccd5c49281ab6b3af57cded4d9d0d021ae")

_CPU_PACKAGES = (
    ("docling-core", "2.110.0"), ("docling-parse", "7.29.0"), ("docling-ibm-models", "4.0.5"),
    ("pypdfium2", "5.15.2"), ("torch", "2.9.1+cpu"), ("torchvision", "0.24.1+cpu"),
    ("transformers", "5.27.0"), ("huggingface-hub", "2.6.0"), ("safetensors", "0.8.0"),
    ("numpy", "2.4.6"), ("pillow", "13.0.0"), ("scipy", "1.17.1"), ("rtree", "1.4.1"),
    ("pandas", "3.1.2"), ("pydantic", "2.14.4"), ("pydantic-core", "2.50.5"),
    ("pydantic-settings", "2.16.4"), ("pyyaml", "6.0.4"), ("opencv-python-headless", "5.1.0.95"),
)
_OCR_PACKAGES = (
    ("rapidocr", _RAPID_OCR_CONFIG.revision), ("onnxruntime", "1.32.0"),
    ("omegaconf", "2.4.0"),
    ("pyclipper", "1.4.0"), ("shapely", "2.2.0"),
)


def _fingerprint(identity: dict) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def _verify_artifact(path: Path, artifact: ModelArtifact) -> None:
    try:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise ModelIntegrityError(f"model artifact unavailable: {artifact.relative_path}") from exc
    if digest != artifact.sha256:
        raise ModelIntegrityError(f"model artifact digest mismatch: {artifact.relative_path}")


@dataclass(frozen=True)
class ExtractionConfig:
    parser_version: str = "2.156.0"
    pymupdf_version: str = "1.28.2"
    pipeline_version: str = "local-docling-slim-2.156.0"
    extraction_revision: str = "local-v1"
    schema_version: str = "1"
    layout_model: ModelArtifact = _LAYOUT_MODEL
    table_model: ModelArtifact = _TABLE_MODEL
    ocr_enabled: bool = False
    ocr_models: tuple[ModelArtifact, ...] = ()
    render_dpi: int = 200
    threads: int = 8
    table_mode: str = "accurate"
    cell_matching: bool = True
    backend: str = "threaded_docling_parse"
    coordinate_convention: str = "pdf_points_top_left_unrotated_crop_local"
    model_root: Path | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.render_dpi <= 0 or self.threads <= 0:
            raise ValueError("render DPI and CPU thread count must be positive")
        if self.table_mode != "accurate" or self.coordinate_convention != "pdf_points_top_left_unrotated_crop_local":
            raise ValueError("unsupported extraction configuration")
        if self.backend != "threaded_docling_parse" or self.parser_version != "2.156.0":
            raise ValueError("unsupported Docling parser or PDF backend")
        if self.layout_model != _LAYOUT_MODEL or self.table_model != _TABLE_MODEL:
            raise ModelIntegrityError("only the pinned Heron and accurate TableFormer artifacts are supported")
        if self.ocr_models != (RAPID_OCR_MODELS if self.ocr_enabled else ()):
            raise ModelIntegrityError("OCR model identities must match the pinned OCR selection")
        if not all((self.pipeline_version, self.extraction_revision, self.schema_version)):
            raise ValueError("extraction identities must be nonempty")

    @property
    def model_artifacts(self) -> tuple[ModelArtifact, ...]:
        return (self.layout_model, self.table_model, *_MODEL_CONFIGS, *self.ocr_models)

    @property
    def runtime_manifest(self) -> dict:
        packages = (("docling-slim", self.parser_version), ("pymupdf", self.pymupdf_version), *_CPU_PACKAGES)
        return {
            "packages": dict((*packages, *_OCR_PACKAGES) if self.ocr_enabled else packages),
            "artifacts": [asdict(artifact) for artifact in self.model_artifacts],
            "pipeline": "StandardPdfPipeline",
            "backend": self.backend,
            "device": "cpu",
            "threads": self.threads,
            "layout": {"preset": "layout_heron_default", "engine": "transformers", "compile_model": False},
            "table_mode": self.table_mode,
            "cell_matching": self.cell_matching,
            "ocr": {
                "backend": "onnxruntime", "language": "en", "size": "small",
                "character_dictionary": "embedded_onnx_metadata",
                "config": asdict(_RAPID_OCR_CONFIG),
            } if self.ocr_enabled else None,
            "remote_services": False,
            "external_plugins": False,
            "enrichment": False,
        }

    @property
    def runtime_fingerprint(self) -> str:
        return _fingerprint(self.runtime_manifest)

    @property
    def fingerprint(self) -> str:
        logical = asdict(self)
        logical.pop("model_root")
        logical["runtime"] = self.runtime_manifest
        return _fingerprint(logical)

    @property
    def pipeline_identity(self) -> str:
        """Snapshot identity includes the full extraction configuration digest."""
        return f"{self.pipeline_version}:{self.fingerprint}"

    def verify_models(self) -> Path:
        if self.model_root is None:
            raise ModelIntegrityError("explicit local model root is required")
        try:
            root = self.model_root.resolve(strict=True)
        except OSError as exc:
            raise ModelIntegrityError("configured model root is unavailable") from exc
        for artifact in self.model_artifacts:
            candidate = root / artifact.relative_path
            components = (candidate, *candidate.parents)
            if any(part.is_symlink() for part in components if root in part.parents):
                raise ModelIntegrityError(f"model artifact contains a symlink: {artifact.relative_path}")
            _verify_artifact(candidate, artifact)

        # The pinned loaders can otherwise select alternative local files.
        layout_dir = (root / self.layout_model.relative_path).parent
        allowed_layout = {"model.safetensors", "config.json", "preprocessor_config.json",
                          ".cache", ".gitattributes", "README.md", "docling_heron_400.png"}
        if any(path.name not in allowed_layout for path in layout_dir.iterdir()):
            raise ModelIntegrityError("unexpected file in the Heron model directory")
        table_path = root / self.table_model.relative_path
        if set(table_path.parent.glob("tableformer_*.safetensors")) != {table_path}:
            raise ModelIntegrityError("unexpected weights in the accurate TableFormer directory")
        return root

    def verify_parser_runtime(self) -> None:
        for name, expected in self.runtime_manifest["packages"].items():
            try:
                actual = metadata.version(name)
            except metadata.PackageNotFoundError as exc:
                raise LocalRuntimeError(f"required local runtime package unavailable: {name}") from exc
            if actual != expected:
                raise LocalRuntimeError(f"{name} version mismatch: expected {expected}, found {actual}")
        self.verify_pdf_runtime()
        if self.ocr_enabled:
            config_path = metadata.distribution("rapidocr").locate_file(_RAPID_OCR_CONFIG.relative_path)
            from rapidocr.main import DEFAULT_CFG_PATH

            if Path(config_path).resolve() != DEFAULT_CFG_PATH.resolve():
                raise LocalRuntimeError("RapidOCR config path differs from the installed distribution")
            _verify_artifact(DEFAULT_CFG_PATH, _RAPID_OCR_CONFIG)

    def verify_pdf_runtime(self) -> None:
        import pymupdf
        if pymupdf.VersionBind != self.pymupdf_version:
            raise LocalRuntimeError(f"PyMuPDF version mismatch: expected {self.pymupdf_version}, found {pymupdf.VersionBind}")
