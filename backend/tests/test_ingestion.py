"""Offline ingestion boundary tests with real PDFs and scoped storage."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as N

import pymupdf
import pytest

from scholarlens.ingestion import (ExtractionConfig, IncompatibleExtractionContext,
    InvalidSourceDocument, InvalidSourceRegion, LocalDoclingAdapter, LocalRuntimeError, ModelArtifact, ModelIntegrityError,
    ParserConversion, ParserDiagnostic, ParserFailure,
    RAPID_OCR_MODELS, native_passages, normalize, open_source, render_source_crop)
from scholarlens.ingestion.pdf import docling_region
from scholarlens.storage import AssetStore, LocalRepository, SQLiteDatabase


def _pdf(*, blank=False, raster=False, repeated=False, rotation=0, crop=False):
    pdf = pymupdf.open()
    page = pdf.new_page(width=200, height=200)
    if not blank:
        if raster:
            image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), 0)
            image.clear_with(255)
            page.insert_image(pymupdf.Rect(20, 20, 60, 60), pixmap=image)
        else:
            page.insert_text((40, 50), "Table 2 caption")
            if repeated:
                page.insert_text((40, 90), "Table 2 caption")
            page.draw_rect(pymupdf.Rect(80, 110, 120, 150), color=(1, 0, 0), fill=(1, 0, 0))
    if crop:
        page.set_cropbox(pymupdf.Rect(20, 20, 180, 180))
    if rotation:
        page.set_rotation(rotation)
    data = pdf.tobytes()
    pdf.close()
    return data


def _repo(tmp_path, data=None):
    repo = LocalRepository(SQLiteDatabase(tmp_path / "data.sqlite"), AssetStore(tmp_path / "files"))
    repo.initialize()
    repo.create_workspace("w")
    data = data or _pdf()
    document = repo.register_pdf("w", paper_id="paper", source_filename="original.pdf", pdf_bytes=data)
    config = ExtractionConfig()
    snapshot = repo.create_snapshot("w", document.document_id, pdf_sha256=document.pdf_sha256,
        extraction_revision=config.extraction_revision, pipeline_version=config.pipeline_identity)
    return repo, document, data, config, snapshot


def _parser(data, config, *, visual=None, captions=(), cells=(), bad_region=False):
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page = pdf[0]
        height = page.rect.height
        native_box = page.get_text("blocks")[0][:4] if page.get_text("blocks") else (10, 10, 60, 30)
    caption_box = N(l=native_box[0], t=native_box[1], r=native_box[2], b=native_box[3], coord_origin="TOPLEFT")
    caption = N(label=N(value="text"), text="Table 2 caption", prov=[N(page_no=1, bbox=caption_box)], self_ref="#/texts/0")
    texts = [caption]
    tables, pictures = [], []
    if visual:
        box = N(l=-1 if bad_region else 60, t=90, r=130, b=160, coord_origin="TOPLEFT")
        item = N(label=N(value="table" if visual == "table" else "picture"), text="", prov=[N(page_no=1, bbox=box)],
            self_ref="#/tables/0" if visual == "table" else "#/pictures/0", captions=list(captions),
            data=N(table_cells=list(cells)))
        (tables if visual == "table" else pictures).append(item)
    items = texts + tables + pictures
    doc = N(pages={1: N(size=N(height=height))}, texts=texts, tables=tables, pictures=pictures,
        iterate_items=lambda with_groups: iter((item, 0) for item in items), export_to_dict=lambda: {"pages": {"1": {}}})
    return ParserConversion(hashlib.sha256(data).hexdigest(), config.fingerprint,
                            config.runtime_fingerprint, "success", (), doc)


def test_source_validation_and_exact_native_text(tmp_path):
    repo, document, data, _, _ = _repo(tmp_path)
    with open_source(document, data) as pdf:
        passages, coverage = native_passages(pdf)
    assert passages[0].original_text == "Table 2 caption\n"
    assert passages[0].page_number == 1
    assert coverage[0].native_passages == 1
    with pytest.raises(InvalidSourceDocument, match="fingerprint"):
        open_source(document, data + b"altered")
    from scholarlens.core.provenance import SourceDocument
    malformed = SourceDocument.from_pdf(workspace_id="w", paper_id="p", document_id="d", source_filename="x.pdf", pdf_bytes=b"garbage")
    with pytest.raises(InvalidSourceDocument, match="malformed"):
        open_source(malformed, b"garbage")


@pytest.mark.parametrize("blank,raster,expected", [(True, False, "blank"), (False, True, "raster_only")])
def test_empty_page_coverage(tmp_path, blank, raster, expected):
    data = _pdf(blank=blank, raster=raster)
    _, document, _, _, _ = _repo(tmp_path, data)
    with open_source(document, data) as pdf:
        passages, coverage = native_passages(pdf)
    assert not passages
    assert getattr(coverage[0], expected)


def test_repeated_passages_keep_distinct_source_position(tmp_path):
    data = _pdf(repeated=True)
    _, document, _, _, _ = _repo(tmp_path, data)
    with open_source(document, data) as pdf:
        passages, _ = native_passages(pdf)
    assert [p.original_text for p in passages] == ["Table 2 caption\n"] * 2
    assert [p.reading_order for p in passages] == [0, 1]
    assert passages[0].region.bbox != passages[1].region.bbox


def test_config_identity_and_model_fail_closed(tmp_path):
    c = ExtractionConfig(model_root=tmp_path)
    assert c.fingerprint == ExtractionConfig(model_root=Path("/other/host")).fingerprint
    for changed in (replace(c, pymupdf_version="1.28.3"), replace(c, render_dpi=300),
                    replace(c, ocr_enabled=True, ocr_models=RAPID_OCR_MODELS)):
        assert changed.fingerprint != c.fingerprint
        assert changed.pipeline_identity != c.pipeline_identity
    with pytest.raises(ModelIntegrityError, match="unavailable"):
        c.verify_models()
    with pytest.raises(ModelIntegrityError):
        LocalDoclingAdapter(c).convert(b"%PDF-1.4", "x.pdf")
    with pytest.raises(LocalRuntimeError, match="PyMuPDF version mismatch"):
        replace(c, pymupdf_version="0.0").verify_pdf_runtime()


def test_ordinary_import_does_not_load_docling_or_torch():
    subprocess.run([sys.executable, "-c",
        "import sys; import scholarlens.ingestion; "
        "assert not {'docling', 'torch', 'rapidocr', 'onnxruntime'} & sys.modules.keys()"],
        check=True)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("origin", ["TOPLEFT", "BOTTOMLEFT"])
def test_geometry_and_pixel_crop(rotation, origin):
    data = _pdf(rotation=rotation, crop=True)
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page = pdf[0]
        source = pymupdf.Rect(60, 90, 100, 130)
        display = source * page.rotation_matrix if rotation else source
        box = N(l=display.x0, r=display.x1,
            t=display.y0 if origin == "TOPLEFT" else page.rect.height - display.y0,
            b=display.y1 if origin == "TOPLEFT" else page.rect.height - display.y1)
        region = docling_region(box, origin, page.rect.height, page)
        assert max(abs(a-b) for a, b in zip((region.bbox.x0, region.bbox.y0, region.bbox.x1, region.bbox.y1), source)) < 0.01
        image = render_source_crop(page, region, 72)
        pix = pymupdf.Pixmap(image)
        assert pix.width == 40 and pix.height == 40
        assert pix.pixel(20, 20)[:3] == (255, 0, 0)


@pytest.mark.parametrize("box", [N(l=-1,t=2,r=10,b=20), N(l=1,t=2,r=500,b=20),
    N(l=1,t=20,r=10,b=2), N(l=float("nan"),t=2,r=10,b=20)])
def test_invalid_regions(box):
    with pymupdf.open(stream=_pdf(), filetype="pdf") as pdf:
        with pytest.raises(InvalidSourceRegion):
            docling_region(box, "TOPLEFT", pdf[0].rect.height, pdf[0])


def test_table_figure_captions_and_snapshot_scoped_assets(tmp_path):
    repo, document, data, config, snapshot = _repo(tmp_path)
    cell = N(start_row_offset_idx=0, start_col_offset_idx=0, text="5", row_span=1, col_span=1, column_header=True)
    parsed = _parser(data, config, visual="table", captions=(N(cref="#/texts/0"),), cells=(cell,))
    result = normalize(document, data, snapshot, config, parsed, repo)
    assert result.conversion_status == "success"
    assert result.parser_diagnostics == ()
    assert [e.modality for e in result.collection.evidence] == ["text", "table"]
    native = result.collection.evidence[0]
    assert native.extraction_origin == "pymupdf_native"
    assert native.extraction.status == "complete"
    assert native.pdf_sha256 == document.pdf_sha256
    assert native.original_text == "Table 2 caption\n"
    assert result.collection.evidence[1].cells[0].text == "5"
    assert result.collection.relationships[0].validation == "unresolved"
    assert result.collection.relationships[0].application_confirmed is False
    assert {a.role for a in result.staged_assets} == {"visual_crop", "parser_artifact"}
    assert all(a.snapshot_id == snapshot.snapshot_id for a in result.staged_assets)
    assert result.collection.evidence[1].crop == next(a.reference for a in result.staged_assets if a.role == "visual_crop")
    repo.publish_snapshot("w", snapshot.snapshot_id, result.collection, staged_assets=result.staged_assets)
    assert len(repo.latest_completed("w", document.document_id).collection.relationships) == 1


def test_missing_caption_endpoint_and_partial_geometry(tmp_path):
    repo, document, data, config, snapshot = _repo(tmp_path)
    result = normalize(document, data, snapshot, config,
        _parser(data, config, visual="figure", captions=(N(cref="#/missing"),), bad_region=True), repo)
    assert not result.collection.relationships
    assert result.collection.evidence[-1].extraction.status == "partial"
    assert result.collection.evidence[-1].crop is None
    assert any(x.startswith("unresolved_caption_ref:") for x in result.diagnostics)


def test_incompatible_snapshot_context_rejected_before_staging(tmp_path):
    repo, document, data, config, snapshot = _repo(tmp_path)
    with pytest.raises(IncompatibleExtractionContext):
        normalize(document, data, snapshot, replace(config, render_dpi=300), _parser(data, config), repo)
    assert repo.recover("w").staging_files == ()


def test_encrypted_pdf_is_rejected(tmp_path):
    plain = _pdf()
    with pymupdf.open(stream=plain, filetype="pdf") as pdf:
        encrypted = pdf.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="secret")
    _, document, _, _, _ = _repo(tmp_path, encrypted)
    with pytest.raises(InvalidSourceDocument, match="encrypted"):
        open_source(document, encrypted)


def test_overlapping_table_cells_are_partial(tmp_path):
    repo, document, data, config, snapshot = _repo(tmp_path)
    cell = N(start_row_offset_idx=0, start_col_offset_idx=0, text="5", row_span=1, col_span=1)
    parsed = _parser(data, config, visual="table", cells=(cell, cell))
    result = normalize(document, data, snapshot, config, parsed, repo)
    table = result.collection.evidence[-1]
    assert table.extraction.status == "partial"
    assert table.structure_state == "incomplete"
    assert len(table.cells) == 1
    assert any(x.startswith("overlapping_table_cell:") for x in result.diagnostics)


def test_explicit_ocr_is_partial_and_not_native(tmp_path):
    data = _pdf(raster=True)
    repo, document, _, _, _ = _repo(tmp_path, data)
    config = ExtractionConfig(ocr_enabled=True, ocr_models=RAPID_OCR_MODELS)
    snapshot = repo.create_snapshot("w", document.document_id, pdf_sha256=document.pdf_sha256,
        extraction_revision=config.extraction_revision, pipeline_version=config.pipeline_identity)
    result = normalize(document, data, snapshot, config, _parser(data, config), repo)
    assert len(result.collection.evidence) == 1
    text = result.collection.evidence[0]
    assert text.extraction_origin == "docling_rapidocr_transcription"
    assert text.extraction.status == "partial"


def test_parser_failure_and_stage_failure_do_not_publish(tmp_path):
    repo, document, data, config, snapshot = _repo(tmp_path)
    class BrokenStager:
        def stage_snapshot_asset(self, *_args, **_kwargs):
            raise OSError("disk full")
    with pytest.raises(OSError, match="disk full"):
        normalize(document, data, snapshot, config, _parser(data, config, visual="figure"), BrokenStager())
    with pytest.raises(Exception):
        repo.latest_completed("w", document.document_id)


def test_resnet_style_table_caption_to_figure_stays_unresolved(tmp_path):
    repo, document, data, config, snapshot = _repo(tmp_path)
    parsed = _parser(data, config, visual="figure", captions=(N(cref="#/texts/0"),))
    result = normalize(document, data, snapshot, config, parsed, repo)
    relationship, = result.collection.relationships
    assert relationship.caption_label == "Table 2"
    assert result.collection.evidence[-1].modality == "figure"
    assert relationship.validation == "unresolved"
    assert not relationship.application_confirmed


def test_section_header_requires_exact_native_region_match(tmp_path):
    repo, document, data, config, snapshot = _repo(tmp_path)
    parsed = _parser(data, config)
    parsed.document.texts[0].label.value = "section_header"
    result = normalize(document, data, snapshot, config, parsed, repo)
    assert result.collection.evidence[0].section == "Table 2 caption"
    parsed.document.texts[0].text = "Different parser heading"
    result = normalize(document, data, snapshot, config, parsed, repo)
    assert result.collection.evidence[0].section is None


class NoStaging:
    def stage_snapshot_asset(self, *_args, **_kwargs):
        pytest.fail("incompatible parser result reached asset staging")


def test_parser_result_cannot_cross_identically_shaped_pdfs(tmp_path):
    data_a = _pdf()
    repo, document, data_b, config, snapshot = _repo(tmp_path, _pdf(repeated=True))
    source_a = repo.register_pdf("w", paper_id="other", source_filename="original.pdf", pdf_bytes=data_a)
    assert source_a.source_filename == document.source_filename
    with pymupdf.open(stream=data_a) as first, pymupdf.open(stream=data_b) as second:
        assert len(first) == len(second)
        assert first[0].rect == second[0].rect
    parsed = _parser(data_a, config, visual="table")
    with pytest.raises(IncompatibleExtractionContext, match="source-byte binding"):
        normalize(document, data_b, snapshot, config, parsed, NoStaging())


@pytest.mark.parametrize("binding", [None, "", "not-a-sha256", "0" * 64])
def test_missing_or_invalid_parser_binding_is_rejected(tmp_path, binding):
    _, document, data, config, snapshot = _repo(tmp_path)
    parsed = _parser(data, config, visual="table")
    if binding is None:
        parsed = N(document=parsed.document, status="success")
    else:
        parsed = replace(parsed, source_sha256=binding)
    with pytest.raises(IncompatibleExtractionContext, match="source-byte binding"):
        normalize(document, data, snapshot, config, parsed, NoStaging())


def test_parser_binding_requires_actual_pdf_bytes(tmp_path):
    _, document, data, config, snapshot = _repo(tmp_path)
    parsed = _parser(data, config, visual="table")
    with pytest.raises(InvalidSourceDocument, match="fingerprint"):
        normalize(document, data + b"changed", snapshot, config, parsed, NoStaging())


@pytest.mark.parametrize("mismatch", ["configuration", "runtime"])
def test_parser_result_requires_matching_full_configuration_and_runtime(tmp_path, mismatch):
    _, document, data, config, snapshot = _repo(tmp_path)
    parsed = _parser(data, config, visual="table")
    if mismatch == "configuration":
        other = replace(config, render_dpi=72).fingerprint
        parsed = replace(parsed, configuration_fingerprint=parsed.configuration_fingerprint[:16] + other[16:])
    else:
        parsed = replace(parsed, runtime_fingerprint=replace(config, threads=1).runtime_fingerprint)
    with pytest.raises(IncompatibleExtractionContext, match="configuration or runtime"):
        normalize(document, data, snapshot, config, parsed, NoStaging())


@pytest.mark.parametrize(("status", "page"), [
    ("partial_success", 1), ("partial_success", None), ("failure", 1),
    ("unknown", None), ("skipped", None), ("SUCCESS", None),
])
def test_non_success_conversion_preserves_disposition_without_staging(tmp_path, status, page):
    _, document, data, config, snapshot = _repo(tmp_path)
    diagnostic = ParserDiagnostic("pipeline", "pdf", "page 1 failed", "unknown", page)
    parsed = replace(_parser(data, config, visual="table"), status=status, diagnostics=(diagnostic,))
    with pytest.raises(ParserFailure, match=status) as caught:
        normalize(document, data, snapshot, config, parsed, NoStaging())
    assert caught.value.status == status
    assert caught.value.diagnostics == (diagnostic,)
    with open_source(document, data) as pdf:
        passages, _ = native_passages(pdf)
    assert passages[0].page_number == 1
    assert passages[0].original_text == "Table 2 caption\n"


def test_success_without_document_cannot_stage(tmp_path):
    _, document, data, config, snapshot = _repo(tmp_path)
    parsed = replace(_parser(data, config), document=None)
    with pytest.raises(ParserFailure, match="missing_document"):
        normalize(document, data, snapshot, config, parsed, NoStaging())


def test_artifact_identity_cannot_describe_a_different_layout_model(tmp_path):
    config = ExtractionConfig(model_root=tmp_path)
    candidate = tmp_path / "config.json"
    candidate.write_bytes(b'{"model_type":"rt_detr_v2"}')
    substitute = ModelArtifact(candidate.name, config.layout_model.revision,
                               hashlib.sha256(candidate.read_bytes()).hexdigest())
    with pytest.raises(ModelIntegrityError, match="pinned Heron"):
        replace(config, layout_model=substitute)
    with pytest.raises(ModelIntegrityError, match="pinned Heron"):
        replace(config, layout_model=replace(config.layout_model, revision="different"))
    with pytest.raises(ModelIntegrityError, match="pinned OCR"):
        replace(config, ocr_models=RAPID_OCR_MODELS)
    with pytest.raises(ModelIntegrityError, match="pinned OCR"):
        replace(config, ocr_enabled=True, ocr_models=tuple(reversed(RAPID_OCR_MODELS)))


@pytest.mark.parametrize("setting", [{"backend": "other"}, {"table_mode": "fast"}, {"parser_version": "2.156.1"}])
def test_unsupported_parser_settings_are_rejected(setting):
    with pytest.raises(ValueError, match="unsupported"):
        ExtractionConfig(**setting)


def test_required_runtime_artifact_integrity_and_relocation(tmp_path, monkeypatch):
    from scholarlens.ingestion import config as module

    config = ExtractionConfig(ocr_enabled=True, ocr_models=RAPID_OCR_MODELS, model_root=tmp_path / "models")
    pinned = []
    for artifact in config.model_artifacts:
        data = artifact.relative_path.encode()
        path = config.model_root / artifact.relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        pinned.append(replace(artifact, sha256=hashlib.sha256(data).hexdigest()))
    # Use miniature pinned artifacts with the same paths and real integrity checks.
    monkeypatch.setattr(module, "_LAYOUT_MODEL", pinned[0])
    monkeypatch.setattr(module, "_TABLE_MODEL", pinned[1])
    monkeypatch.setattr(module, "_MODEL_CONFIGS", tuple(pinned[2:5]))
    monkeypatch.setattr(module, "RAPID_OCR_MODELS", tuple(pinned[5:]))
    config = replace(config, layout_model=pinned[0], table_model=pinned[1], ocr_models=tuple(pinned[5:]))
    assert config.verify_models() == config.model_root
    for artifact in pinned:
        path = config.model_root / artifact.relative_path
        data = path.read_bytes()
        path.unlink()
        with pytest.raises(ModelIntegrityError, match="unavailable"):
            config.verify_models()
        path.write_bytes(b"tampered")
        with pytest.raises(ModelIntegrityError, match="digest mismatch"):
            config.verify_models()
        path.write_bytes(data)
    extra = (config.model_root / config.table_model.relative_path).with_name("tableformer_other.safetensors")
    extra.touch()
    with pytest.raises(ModelIntegrityError, match="unexpected weights"):
        config.verify_models()
    extra.unlink()
    moved = replace(config, model_root=config.model_root.rename(tmp_path / "relocated"))
    assert moved.verify_models() == moved.model_root
    assert moved.fingerprint == config.fingerprint
    assert moved.runtime_fingerprint == config.runtime_fingerprint


def test_parser_runtime_version_mismatch_fails_closed(monkeypatch):
    from scholarlens.ingestion import config as module

    runtime = ExtractionConfig()
    packages = runtime.runtime_manifest["packages"]
    monkeypatch.setattr(module.metadata, "version", lambda name: "other" if name == "docling-parse" else packages[name])
    with pytest.raises(LocalRuntimeError, match="docling-parse version mismatch"):
        runtime.verify_parser_runtime()


def test_ocr_options_use_verified_paths_for_each_role(tmp_path, monkeypatch):
    from scholarlens.ingestion.docling_adapter import _rapid_ocr_options

    monkeypatch.setitem(sys.modules, "docling.datamodel.pipeline_options", N(RapidOcrOptions=N))
    config = ExtractionConfig(ocr_enabled=True, ocr_models=RAPID_OCR_MODELS, model_root=tmp_path)
    options = _rapid_ocr_options(config, tmp_path)
    detection, recognition, classification = (tmp_path / item.relative_path for item in RAPID_OCR_MODELS)
    assert options.det_model_path == str(detection)
    assert options.rec_model_path == str(recognition)
    assert options.cls_model_path == str(classification)
    assert (options.backend, options.lang, options.model_size) == ("onnxruntime", ["en"], "small")


def test_adapter_binds_bytes_read_by_the_converter(tmp_path, monkeypatch):
    config = ExtractionConfig()
    adapter = LocalDoclingAdapter(config)
    monkeypatch.setitem(sys.modules, "docling.datamodel.base_models", N(DocumentStream=N))
    monkeypatch.setattr(ExtractionConfig, "verify_models", lambda self: tmp_path)
    monkeypatch.setattr(ExtractionConfig, "verify_parser_runtime", lambda self: None)
    submitted = []
    payload = object()

    class Converter:
        def convert(self, stream, *, raises_on_error):
            assert raises_on_error is False
            submitted.append(stream.stream.read())
            diagnostic = N(component_type=N(value="pipeline"), module_name="pdf",
                           error_message="failed", category=N(value="unknown"), page_no=1)
            return N(status=N(value="partial_success"), errors=[diagnostic], document=payload)

    monkeypatch.setattr(adapter, "_get_converter", lambda root: Converter())
    data = _pdf()
    converted = adapter.convert(data, "original.pdf")
    assert submitted == [data]
    assert converted.source_sha256 == hashlib.sha256(submitted[0]).hexdigest()
    assert converted.configuration_fingerprint == config.fingerprint
    assert converted.runtime_fingerprint == config.runtime_fingerprint
    assert converted.status == "partial_success"
    assert converted.diagnostics == (ParserDiagnostic("pipeline", "pdf", "failed", "unknown", 1),)
    assert converted.document is payload

class CountingParser:
    def __init__(self, config, *, visual="table", status="success"):
        self.config = config
        self.visual = visual
        self.status = status
        self.calls = 0

    def convert(self, pdf_bytes, filename):
        self.calls += 1
        parsed = _parser(pdf_bytes, self.config, visual=self.visual)
        return replace(parsed, status=self.status)


def _service(tmp_path, config=None, parser=None):
    from scholarlens.ingestion import IngestionService

    repo = LocalRepository(SQLiteDatabase(tmp_path / "data.sqlite"), AssetStore(tmp_path / "files"))
    repo.initialize()
    repo.create_workspace("w")
    config = config or ExtractionConfig()
    return IngestionService(repo, config, parser)


def test_service_publish_restart_reuse_and_reextract(tmp_path):
    config = ExtractionConfig()
    parser = CountingParser(config)
    service = _service(tmp_path, config, parser)
    data = _pdf()
    first = service.import_pdf("w", "same.pdf", data)
    assert not first.reused and parser.calls == 1
    assert first.snapshot.status == "completed"
    assert first.manifest.conversion_status == "success"
    assert first.manifest.modality_counts == {"text": 1, "table": 1}
    assert service.repository.read_source_pdf("w", first.document.document_id) == data
    crop = first.collection.evidence[-1].crop
    crop_bytes = service.repository.get_asset("w", crop.asset_id)
    restarted = _service(tmp_path, config, N(convert=lambda *_: pytest.fail("parser invoked on cache hit")))
    reused = restarted.extract("w", first.document.document_id)
    assert reused.reused and reused.snapshot.snapshot_id == first.snapshot.snapshot_id
    assert reused.collection == first.collection
    assert restarted.repository.get_asset("w", crop.asset_id) == crop_bytes
    new = service.extract("w", first.document.document_id, force=True)
    assert parser.calls == 2 and new.snapshot.snapshot_id != first.snapshot.snapshot_id
    assert new.collection.evidence[0].evidence_id == first.collection.evidence[0].evidence_id
    assert service.repository.get_snapshot("w", first.snapshot.snapshot_id).status == "completed"


def test_service_config_selection_and_prior_compatible_snapshot(tmp_path):
    base = ExtractionConfig()
    first = _service(tmp_path, base, CountingParser(base)).import_pdf("w", "x.pdf", _pdf())
    different = replace(base, render_dpi=72)
    other_parser = CountingParser(different)
    second = _service(tmp_path, different, other_parser).extract("w", first.document.document_id)
    assert other_parser.calls == 1 and second.snapshot.snapshot_id != first.snapshot.snapshot_id
    older = _service(tmp_path, base, N(convert=lambda *_: pytest.fail("parser invoked"))).restore("w", first.document.document_id)
    assert older.snapshot.snapshot_id == first.snapshot.snapshot_id
    assert older.manifest.configuration_fingerprint == base.fingerprint


def test_service_duplicate_filename_workspace_limit_and_invalid_source(tmp_path):
    from scholarlens.ingestion import InvalidSourceDocument
    from scholarlens.storage import DocumentLimitExceeded

    config = ExtractionConfig()
    service = _service(tmp_path, config, CountingParser(config, visual=None))
    with pytest.raises(InvalidSourceDocument):
        service.import_pdf("w", "bad.pdf", b"garbage")
    with pymupdf.open(stream=_pdf(), filetype="pdf") as pdf:
        encrypted = pdf.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="secret")
    with pytest.raises(InvalidSourceDocument):
        service.import_pdf("w", "secret.pdf", encrypted)
    assert service.repository.list_documents("w") == ()
    outputs = []
    for index in range(5):
        pdf = pymupdf.open()
        page = pdf.new_page(width=200, height=200)
        page.insert_text((40, 50), f"Paper {index}")
        data = pdf.tobytes()
        pdf.close()
        outputs.append(service.import_pdf("w", "same.pdf", data))
    assert len({item.document.paper_id for item in outputs}) == 5
    assert len({item.document.document_id for item in outputs}) == 5
    assert all(item.document.source_filename == "same.pdf" for item in outputs)
    with pytest.raises(DocumentLimitExceeded):
        service.import_pdf("w", "sixth.pdf", _pdf())
    duplicate = service.import_pdf("w", "another.pdf", service.repository.read_source_pdf("w", outputs[0].document.document_id))
    assert duplicate.reused and duplicate.document == outputs[0].document
    service.repository.create_workspace("other")
    foreign = service.import_pdf("other", "same.pdf", service.repository.read_source_pdf("w", outputs[0].document.document_id))
    assert foreign.document.document_id != outputs[0].document.document_id


def test_service_partial_failure_preserves_completed_and_restart_recovery(tmp_path):
    from scholarlens.ingestion import IngestionFailure
    from scholarlens.storage import SnapshotStateError

    config = ExtractionConfig()
    parser = CountingParser(config)
    service = _service(tmp_path, config, parser)
    completed = service.import_pdf("w", "x.pdf", _pdf())
    parser.status = "partial_success"
    with pytest.raises(IngestionFailure) as caught:
        service.extract("w", completed.document.document_id, force=True)
    assert caught.value.category == "ParserFailure"
    assert caught.value.snapshot.status == "failed"
    assert service.restore("w", completed.document.document_id).snapshot.snapshot_id == completed.snapshot.snapshot_id
    pending = service.repository.create_snapshot("w", completed.document.document_id,
        pdf_sha256=completed.document.pdf_sha256, extraction_revision=config.extraction_revision,
        pipeline_version=config.pipeline_identity)
    with pytest.raises(SnapshotStateError, match="quiesced"):
        service.recover_interrupted("w", writers_quiesced=False)
    report = _service(tmp_path, config).recover_interrupted("w", writers_quiesced=True)
    assert report.failed_snapshots == (pending.snapshot_id,)
    assert service.repository.get_snapshot("w", pending.snapshot_id).status == "failed"
    assert service.restore("w", completed.document.document_id).snapshot.status == "completed"


def test_service_batch_failure_then_retry_reuses_completed(tmp_path):
    from scholarlens.ingestion import BatchItem

    config = ExtractionConfig()
    parser = CountingParser(config)
    service = _service(tmp_path, config, parser)
    good = BatchItem("a.pdf", _pdf())
    bad = BatchItem("bad.pdf", b"invalid")
    second = BatchItem("b.pdf", _pdf(repeated=True))
    outcomes = service.import_many("w", (good, bad, second))
    assert [item.error is None for item in outcomes] == [True, False, True]
    assert parser.calls == 2
    retry = service.import_many("w", (good, second))
    assert parser.calls == 2
    assert all(item.result.reused for item in retry)


def test_service_missing_or_corrupt_metadata_and_crop_fail_closed(tmp_path):
    from scholarlens.storage import AssetIntegrityError, PersistenceValidationError

    config = ExtractionConfig()
    service = _service(tmp_path, config, CountingParser(config))
    outcome = service.import_pdf("w", "x.pdf", _pdf())
    asset, _ = service.repository.snapshot_artifact("w", outcome.snapshot.snapshot_id, "extraction_manifest")
    path = service.repository.assets.resolve_relative(asset.relative_path)
    original = path.read_bytes()
    path.write_bytes(b"corrupt")
    with pytest.raises(AssetIntegrityError):
        service.restore("w", outcome.document.document_id)
    path.write_bytes(original)
    crop = outcome.collection.evidence[-1].crop
    with service.repository.database.connection() as connection:
        row = connection.execute("SELECT relative_path FROM assets WHERE asset_id=?", (crop.asset_id,)).fetchone()
    crop_path = service.repository.assets.resolve_relative(row["relative_path"])
    crop_path.write_bytes(b"corrupt")
    with pytest.raises(AssetIntegrityError):
        service.restore("w", outcome.document.document_id)


def test_service_empty_and_unbound_parser_results_fail_without_publication(tmp_path):
    from scholarlens.ingestion import IngestionFailure

    config = ExtractionConfig()
    class EmptyParser:
        def convert(self, data, filename):
            parsed = _parser(_pdf(blank=True), config)
            parsed.document.texts = []
            parsed.document.iterate_items = lambda with_groups: iter(())
            return replace(parsed, source_sha256=hashlib.sha256(data).hexdigest())
    service = _service(tmp_path, config, EmptyParser())
    with pytest.raises(IngestionFailure) as caught:
        service.import_pdf("w", "blank.pdf", _pdf(blank=True))
    assert caught.value.category == "UnusableExtraction"
    assert caught.value.snapshot.status == "failed"
    assert service.repository.list_documents("w")
    document_id = caught.value.document.document_id
    with pytest.raises(IngestionFailure) as caught:
        _service(tmp_path, config, N(convert=lambda data, name: replace(_parser(data, config), source_sha256="0" * 64))).extract(
            "w", document_id, force=True)
    assert caught.value.category == "IncompatibleExtractionContext"


def test_service_publication_failure_after_placement_and_after_commit(tmp_path, monkeypatch):
    from scholarlens.ingestion import IngestionFailure

    config = ExtractionConfig()
    parser = CountingParser(config)
    service = _service(tmp_path, config, parser)
    real_publish = service.repository.publish_snapshot
    def before_commit(workspace_id, snapshot_id, collection, *, staged_assets):
        first = staged_assets[0]
        service.repository.assets.place(first)
        raise OSError("database unavailable")
    monkeypatch.setattr(service.repository, "publish_snapshot", before_commit)
    with pytest.raises(IngestionFailure) as caught:
        service.import_pdf("w", "x.pdf", _pdf())
    assert caught.value.category == "OSError" and caught.value.snapshot.status == "failed"
    recovery = service.repository.recover("w")
    assert recovery.orphaned_files
    assert not recovery.staging_files
    monkeypatch.setattr(service.repository, "publish_snapshot", real_publish)
    completed = service.extract("w", caught.value.document.document_id)
    assert completed.snapshot.status == "completed"
    def after_commit(*args, **kwargs):
        real_publish(*args, **kwargs)
        raise OSError("response lost after commit")
    monkeypatch.setattr(service.repository, "publish_snapshot", after_commit)
    recovered = service.extract("w", completed.document.document_id, force=True)
    assert recovered.snapshot.status == "completed"
    assert service.repository.get_snapshot("w", completed.snapshot.snapshot_id).status == "completed"


def test_service_registered_source_and_required_parser_integrity(tmp_path):
    from scholarlens.storage import AssetIntegrityError, PersistenceValidationError

    config = ExtractionConfig()
    service = _service(tmp_path, config, CountingParser(config))
    completed = service.import_pdf("w", "x.pdf", _pdf())
    with service.repository.database.connection() as connection:
        source = connection.execute("SELECT relative_path FROM assets WHERE owner_document_id=?",
                                    (completed.document.document_id,)).fetchone()
    source_path = service.repository.assets.resolve_relative(source["relative_path"])
    original = source_path.read_bytes()
    source_path.write_bytes(b"altered")
    with pytest.raises(AssetIntegrityError):
        service.restore("w", completed.document.document_id)
    source_path.write_bytes(original)
    parser_asset, _ = service.repository.snapshot_artifact("w", completed.snapshot.snapshot_id, "parser_artifact")
    parser_path = service.repository.assets.resolve_relative(parser_asset.relative_path)
    parser_path.write_bytes(b"altered")
    with pytest.raises(AssetIntegrityError):
        service.restore("w", completed.document.document_id)


def test_service_staging_failure_fails_owned_snapshot_and_preserves_source(tmp_path, monkeypatch):
    from scholarlens.ingestion import IngestionFailure

    config = ExtractionConfig()
    service = _service(tmp_path, config, CountingParser(config))
    original = service.repository.stage_snapshot_asset
    def fail_crop(*args, **kwargs):
        if kwargs.get("role") == "visual_crop":
            raise OSError("staging unavailable")
        return original(*args, **kwargs)
    monkeypatch.setattr(service.repository, "stage_snapshot_asset", fail_crop)
    source = _pdf()
    with pytest.raises(IngestionFailure) as caught:
        service.import_pdf("w", "x.pdf", source)
    assert caught.value.category == "OSError" and caught.value.snapshot.status == "failed"
    assert service.repository.read_source_pdf("w", caught.value.document.document_id) == source
    assert service.repository.recover("w").staging_files == ()


def test_service_missing_required_manifest_fails_closed(tmp_path):
    from scholarlens.storage import AssetIntegrityError

    config = ExtractionConfig()
    service = _service(tmp_path, config, CountingParser(config))
    outcome = service.import_pdf("w", "x.pdf", _pdf())
    manifest, _ = service.repository.snapshot_artifact("w", outcome.snapshot.snapshot_id, "extraction_manifest")
    path = service.repository.assets.resolve_relative(manifest.relative_path)
    path.unlink()
    with pytest.raises(AssetIntegrityError):
        service.restore("w", outcome.document.document_id)


def test_recovery_cleans_failed_snapshot_staging_idempotently(tmp_path):
    from scholarlens.ingestion import IngestionService
    config = ExtractionConfig()
    service = _service(tmp_path, config)
    document = service.repository.register_pdf("w", paper_id="p", source_filename="x.pdf", pdf_bytes=_pdf())
    snapshot = service.repository.create_snapshot("w", document.document_id, pdf_sha256=document.pdf_sha256,
        extraction_revision=config.extraction_revision, pipeline_version=config.pipeline_identity)
    staged = service.repository.stage_snapshot_asset("w", snapshot.snapshot_id, b"parser bytes",
        role="parser_artifact", media_type="application/json")
    service.repository.fail_snapshot("w", snapshot.snapshot_id, "cleanup interrupted")
    assert service.repository.assets.resolve_relative(staged.staging_path).exists()
    service.recover_interrupted("w", writers_quiesced=True)
    assert not service.repository.assets.resolve_relative(staged.staging_path).exists()
    assert service.recover_interrupted("w", writers_quiesced=True).failed_snapshots == ()


@pytest.mark.parametrize("visual", ["figure", "table"])
def test_service_rejects_unusable_partial_visual_without_source(tmp_path, visual):
    from scholarlens.ingestion import IngestionFailure

    config = ExtractionConfig()
    data = _pdf(blank=True)

    class Parser:
        def convert(self, source, filename):
            parsed = _parser(source, config, visual=visual, bad_region=True)
            parsed.document.texts = []
            parsed.document.iterate_items = lambda with_groups: iter(
                (item, 0) for item in parsed.document.tables + parsed.document.pictures
            )
            if visual == "table":
                parsed.document.tables[0].data.table_cells = []
            return parsed

    service = _service(tmp_path, config, Parser())
    with pytest.raises(IngestionFailure) as caught:
        service.import_pdf("w", "blank.pdf", data)
    assert caught.value.category == "UnusableExtraction"
    assert caught.value.snapshot.status == "failed"
    assert service.repository.read_source_pdf("w", caught.value.document.document_id) == data
    assert service.repository.recover("w").staging_files == ()


def test_service_rejects_whitespace_table_cells_without_visual_source(tmp_path):
    from scholarlens.ingestion import IngestionFailure

    config = ExtractionConfig()
    cell = N(start_row_offset_idx=0, start_col_offset_idx=0, text="   ", row_span=1, col_span=1)

    class Parser:
        def convert(self, source, filename):
            parsed = _parser(source, config, visual="table", cells=(cell,), bad_region=True)
            parsed.document.texts = []
            parsed.document.iterate_items = lambda with_groups: iter((item, 0) for item in parsed.document.tables)
            return parsed

    service = _service(tmp_path, config, Parser())
    with pytest.raises(IngestionFailure) as caught:
        service.import_pdf("w", "blank.pdf", _pdf(blank=True))
    assert caught.value.category == "UnusableExtraction"
    assert caught.value.snapshot.status == "failed"


@pytest.mark.parametrize("visual", ["figure", "table"])
def test_service_accepts_meaningful_partial_visual(tmp_path, visual):
    from scholarlens.ingestion.service import _has_usable_evidence

    config = ExtractionConfig()
    data = _pdf(blank=True)
    cell = N(start_row_offset_idx=0, start_col_offset_idx=0, text="meaningful", row_span=1, col_span=1)
    parsed = _parser(data, config, visual=visual, cells=(cell,) if visual == "table" else ())
    parsed.document.texts = []
    items = parsed.document.tables + parsed.document.pictures
    item = items[0]
    item.prov.append(N(page_no=1, bbox=N(l=-1, t=90, r=130, b=160, coord_origin="TOPLEFT")))
    parsed.document.iterate_items = lambda with_groups: iter((entry, 0) for entry in items)

    outcome = _service(tmp_path, config, N(convert=lambda *_: parsed)).import_pdf("w", "blank.pdf", data)
    assert len(outcome.collection.evidence) == 1
    evidence = outcome.collection.evidence[0]
    assert evidence.extraction.status == "partial"
    assert evidence.crop is not None
    assert len(evidence.regions) == 1
    assert _has_usable_evidence(outcome.collection) is True


def test_service_accepts_partial_visual_and_preserves_unusable_record_with_text(tmp_path):
    from scholarlens.ingestion import IngestionService
    from scholarlens.ingestion.service import _has_usable_evidence
    from scholarlens.core.evidence import EvidenceCollection

    config = ExtractionConfig()
    data = _pdf()
    parsed = _parser(data, config, visual="figure", bad_region=True)
    service = _service(tmp_path, config, N(convert=lambda *_: parsed))
    outcome = service.import_pdf("w", "paper.pdf", data)
    visual = next(item for item in outcome.collection.evidence if item.modality == "figure")
    text = next(item for item in outcome.collection.evidence if item.modality == "text")
    assert visual.extraction.status == "partial"
    assert visual.crop is None
    assert visual.regions == ()
    assert any(issue.code == "invalid_or_missing_region" for issue in visual.extraction.issues)
    assert _has_usable_evidence(EvidenceCollection(evidence=(visual,))) is False
    assert _has_usable_evidence(EvidenceCollection(evidence=(text, visual))) is True
    assert text in outcome.collection.evidence and visual in outcome.collection.evidence


def test_service_restore_rejects_completed_collection_with_only_unusable_visual(tmp_path):
    from scholarlens.core.evidence import TableEvidence
    from scholarlens.ingestion.service import _has_usable_evidence
    from scholarlens.core.evidence import EvidenceCollection
    from scholarlens.ingestion.normalization import _evidence

    config = ExtractionConfig()
    data = _pdf(blank=True)
    cell = N(start_row_offset_idx=0, start_col_offset_idx=0, text="meaningful", row_span=1, col_span=1)
    parsed = _parser(data, config, visual="table", cells=(cell,), bad_region=True)
    parsed.document.texts = []
    parsed.document.iterate_items = lambda with_groups: iter((item, 0) for item in parsed.document.tables)
    service = _service(tmp_path, config, N(convert=lambda *_: parsed))
    outcome = service.import_pdf("w", "paper.pdf", data)
    visual = outcome.collection.evidence[0]
    assert _has_usable_evidence(outcome.collection) is True
    payload = visual.model_dump(mode="python", exclude={"evidence_id"})
    payload["cells"][0]["text"] = "   "
    unusable = _evidence(TableEvidence, payload)
    collection = EvidenceCollection(evidence=(unusable,))
    assert _has_usable_evidence(collection) is False
    with pytest.raises(Exception, match="completed extraction has no usable evidence"):
        service._restore(outcome.document, N(snapshot=outcome.snapshot, collection=collection))
