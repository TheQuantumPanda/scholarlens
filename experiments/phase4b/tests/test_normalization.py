import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest


ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("phase4b", ROOT / "experiments/phase4b/run_phase4b.py")
phase4b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase4b)


def test_docling_bottom_left_origin_converts_using_display_height():
    r = phase4b.bbox_to_display_rect({"l": 10, "t": 90, "r": 30, "b": 70}, 100, "BOTTOMLEFT")
    assert tuple(r) == (10, 10, 30, 30)


def test_docling_top_left_origin_preserves_coordinates():
    r = phase4b.bbox_to_display_rect({"l": 10, "t": 20, "r": 30, "b": 40}, 100, "TOPLEFT")
    assert tuple(r) == (10, 20, 30, 40)


@pytest.mark.parametrize("box", [
    {"l": 1, "t": 2, "r": 1, "b": 4},
    {"l": 1, "t": 4, "r": 3, "b": 2},
    {"l": float("nan"), "t": 2, "r": 3, "b": 4},
    {"l": 1, "t": 2, "r": float("inf"), "b": 4},
    {"l": 1, "t": 2, "r": 3},
])
def test_invalid_bbox_rejected(box):
    with pytest.raises(ValueError):
        phase4b.bbox_to_display_rect(box, 100, "TOPLEFT")


def test_rotated_cropped_page_maps_docling_display_box_to_source_box():
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 100), "coordinate marker")
    page.set_cropbox(pymupdf.Rect(36, 36, 576, 756))
    page.set_rotation(90)
    # Known source bbox is in unrotated cropped-page coordinates.
    source_rect = pymupdf.Rect(36, 51.1, 208.1, 67.6)
    display_rect = source_rect * page.rotation_matrix
    # Construct the saved Docling BottomLeft bbox from its displayed top-left rectangle.
    raw = {"l": display_rect.x0, "t": page.rect.height-display_rect.y0,
           "r": display_rect.x1, "b": page.rect.height-display_rect.y1}
    actual_display = phase4b.bbox_to_display_rect(raw, page.rect.height, "BOTTOMLEFT")
    actual_source = phase4b.display_rect_to_source(actual_display, page)
    assert max(abs(a-b) for a,b in zip(actual_source, source_rect)) < 0.05


def test_nonzero_crop_origin_is_not_added_twice_on_unrotated_page():
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=200)
    page.set_cropbox(pymupdf.Rect(20, 30, 180, 190))
    box = pymupdf.Rect(30, 40, 60, 70)
    mapped = phase4b.display_rect_to_source(box, page)
    assert tuple(mapped) == tuple(box)


def test_crop_box_offset_uses_crop_local_render_coordinates():
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=200)
    page.draw_rect(pymupdf.Rect(50, 60, 80, 90), color=(1, 0, 0), fill=(1, 0, 0))
    page.set_cropbox(pymupdf.Rect(20, 30, 180, 190))
    # PyMuPDF's cropped page coordinates subtract the cropbox origin.
    pix = phase4b.render_region(page, [30, 30, 60, 60], dpi=72)
    assert pix.width == 30 and pix.height == 30
    assert pix.pixel(15, 15)[:3] == (255, 0, 0)


def test_rotated_crop_maps_source_rect_to_rendered_display_clip():
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    page.draw_rect(pymupdf.Rect(40, 50, 80, 90), color=(1, 0, 0), fill=(1, 0, 0))
    page.set_cropbox(pymupdf.Rect(20, 20, 250, 180))
    page.set_rotation(90)
    # The same shape is now at crop-local unrotated [20,30,60,70].
    pix = phase4b.render_region(page, [20, 30, 60, 70], dpi=72)
    assert pix.width == 40 and pix.height == 40
    assert pix.pixel(20, 20)[:3] == (255, 0, 0)


def test_crop_pixels_match_original_source_region():
    doc = pymupdf.open()
    page = doc.new_page(width=100, height=100)
    page.draw_rect(pymupdf.Rect(20, 20, 60, 60), color=(1, 0, 0), fill=(1, 0, 0))
    crop = phase4b.render_region(page, [20, 20, 60, 60], dpi=72)
    center = crop.pixel(20, 20)
    assert center[:3] == (255, 0, 0)
    assert crop.width == 40 and crop.height == 40


def test_out_of_bounds_crop_fails_closed():
    doc = pymupdf.open()
    page = doc.new_page(width=100, height=100)
    with pytest.raises(ValueError, match="out_of_source_bounds"):
        phase4b.render_region(page, [-1, 2, 20, 30])


def test_missing_or_invalid_provenance_is_partial_not_complete(tmp_path):
    doc = pymupdf.open(); page = doc.new_page(width=100, height=100); page.insert_text((10, 20), "text")
    item = SimpleNamespace(label=SimpleNamespace(value="text"), text="text", prov=[])
    fake_doc = SimpleNamespace(pages={}, texts=[item], tables=[], pictures=[], iterate_items=lambda with_groups: iter([(item, 0)]))
    result = SimpleNamespace(document=fake_doc, status="success", errors=[])
    normalized = phase4b.normalize(result, "p", "p.pdf", _write_source_pdf(tmp_path, doc), tmp_path / "crops")
    assert normalized["evidence"][0]["state"] == "partial"
    assert normalized["evidence"][0]["page_number"] is None


def test_mixed_valid_and_invalid_provenance_is_partial(tmp_path):
    doc = pymupdf.open(); page = doc.new_page(width=100, height=100); page.insert_text((10, 20), "mixed regions")
    valid = SimpleNamespace(page_no=1, bbox=SimpleNamespace(l=10, t=80, r=50, b=60, coord_origin="BOTTOMLEFT"))
    invalid = SimpleNamespace(page_no=1, bbox=SimpleNamespace(l=10, t=80, r=50, b=60, coord_origin="UNKNOWN"))
    item = SimpleNamespace(label=SimpleNamespace(value="text"), text="mixed regions", prov=[valid, invalid])
    fake_doc = SimpleNamespace(pages={1:SimpleNamespace(size=SimpleNamespace(width=100, height=100))}, texts=[item], tables=[], pictures=[],
                               iterate_items=lambda with_groups: iter([(item, 0)]))
    result = SimpleNamespace(document=fake_doc, status="success", errors=[])
    normalized = phase4b.normalize(result, "p", "p.pdf", _write_source_pdf(tmp_path, doc), tmp_path / "crops")
    evidence = normalized["evidence"][0]
    assert [region["valid"] for region in evidence["regions"]] == [True, False]
    assert evidence["state"] == "partial"


def test_empty_picture_with_missing_bbox_is_retained_as_partial(tmp_path):
    doc=pymupdf.open();page=doc.new_page(width=100,height=100)
    item=SimpleNamespace(self_ref="#/pictures/0",label=SimpleNamespace(value="picture"),text="",prov=[SimpleNamespace(page_no=1,bbox=None)],children=[],captions=[])
    fake_doc=SimpleNamespace(pages={1:SimpleNamespace(size=SimpleNamespace(width=100,height=100))},texts=[],tables=[],pictures=[item],
                             iterate_items=lambda with_groups:iter([(item,0)]))
    result=SimpleNamespace(document=fake_doc,status="success",errors=[])
    normalized=phase4b.normalize(result,"p","p.pdf",_write_source_pdf(tmp_path,doc),tmp_path/"crops")
    assert len(normalized["evidence"])==1
    assert normalized["evidence"][0]["state"]=="partial"
    assert normalized["evidence"][0]["regions"][0]["provenance_error"]=="missing_bbox"


def _write_source_pdf(tmp_path, doc):
    path = tmp_path / "source.pdf"
    doc.save(path)
    doc.close()
    return path


def test_caption_child_relationship_resolves_only_real_references(tmp_path):
    doc = pymupdf.open(); page = doc.new_page(width=100, height=100); page.insert_text((10, 20), "caption")
    prov = [SimpleNamespace(page_no=1, bbox=SimpleNamespace(l=10, t=80, r=50, b=60, coord_origin="BOTTOMLEFT"))]
    child = SimpleNamespace(self_ref="#/texts/0", label=SimpleNamespace(value="caption"), text="Figure 1 caption", prov=prov, children=[], captions=[])
    figure = SimpleNamespace(self_ref="#/pictures/0", label=SimpleNamespace(value="picture"), text="", prov=prov,
                             children=[], captions=[{"$ref":"#/texts/0"}], references=[])
    fake_doc = SimpleNamespace(pages={1:SimpleNamespace(size=SimpleNamespace(width=100,height=100))}, texts=[child], tables=[], pictures=[figure],
                               iterate_items=lambda with_groups: iter([(figure,0),(child,1)]))
    result = SimpleNamespace(document=fake_doc,status="success",errors=[])
    normalized = phase4b.normalize(result,"p","p.pdf",_write_source_pdf(tmp_path,doc),tmp_path/"crops")
    fig = next(e for e in normalized["evidence"] if e["kind"]=="picture")
    assert fig["caption_associations"] == [{"evidence_id":next(e["evidence_id"] for e in normalized["evidence"] if e["text"]=="Figure 1 caption"),"text":"Figure 1 caption"}]


def test_nonempty_output_run_is_protected(tmp_path):
    target=tmp_path/"run-existing";target.mkdir();(target/"sentinel").write_text("keep")
    with pytest.raises(FileExistsError, match="refusing_to_overwrite_nonempty"):
        phase4b.run(target)
    assert (target/"sentinel").read_text()=="keep"
