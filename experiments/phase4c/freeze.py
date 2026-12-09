"""Freeze the source checked Phase 4C corpus before any embedding run."""

import hashlib
import json
import unicodedata
from pathlib import Path

import pymupdf


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "artifacts/phase4b/run-001/papers"
REPLAY = ROOT / "artifacts/phase4b/evaluation-v2/run-005-normalized-r4/warm/normalized"
GROUND = json.loads((ROOT / "experiments/phase4b/ground_truth_v2.json").read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).split())


def main():
    documents = {}
    pdfs = {}
    for name, expected in GROUND["corpus"].items():
        path = SOURCE / name
        assert digest(path) == expected["sha256"]
        pdf = pymupdf.open(path)
        assert len(pdf) == expected["pages"]
        pdfs[name] = pdf
        documents[name] = {
            "paper_id": name[:-4], "sha256": expected["sha256"],
            "pages": expected["pages"], "source_path": str(path.relative_to(ROOT)),
        }

    objects = []

    def append(name, page, kind, text, region, asset=None, caption=None, note=""):
        object_id = f"{name[:-4]}:p{page}:{kind}:" + hashlib.sha256(
            (name + str(page) + kind + text).encode()
        ).hexdigest()[:12]
        item = {
            "id": object_id, "paper_id": name[:-4], "source_filename": name,
            "document_sha256": documents[name]["sha256"], "page": page,
            "kind": kind, "original_text": text,
            "source_region_pt": [round(float(v), 3) for v in region],
            "representation_provenance": "manual source review of original PDF",
            "source_note": note,
        }
        if asset:
            item.update(asset_path=str(asset.relative_to(ROOT)), asset_sha256=digest(asset),
                        associated_caption=caption)
        objects.append(item)

    selected = ([GROUND["text_passages"][i] for i in (0, 4, 10, 19)]
                + GROUND["text_passages"][20:25]
                + GROUND["text_passages"][28:35]
                + GROUND["text_passages"][36:])
    assert len(selected) == 24
    for item in selected:
        name, page, text = item["paper"], item["page"], item["text"]
        source_page = pdfs[name][page - 1]
        assert normalized(text) in normalized(source_page.get_text()), (name, page, text)
        rectangles = source_page.search_for(text)
        assert rectangles, (name, page, text)
        rectangle = rectangles[0]
        for other in rectangles[1:]:
            rectangle |= other
        append(name, page, "text", text, rectangle, note="Exact source anchor from corrected Phase 4B manifest")

    visual_targets = [
        ("control-synthetic.pdf", 1, "table", "table1", "Condition | Value; A | 17.5 mm; B | 21.0 mm"),
        ("unet-v1.pdf", 6, "table", "table1", "Table 1 EM segmentation ranking: u-net rank 1, warping error 0.000353, Rand error 0.0382, pixel error 0.0611"),
        ("resnet-cvpr2016.pdf", 5, "table", "table2", "Table 2 ImageNet top-1 error, 10-crop testing: 34-layer plain 28.54%, ResNet 25.03%"),
        ("docling-techreport-v5.pdf", 5, "table", "table1", "Table 1 Docling runtime, Apple M3 Max, 4 threads: native 177 s and 1.27 pages/s; pypdfium 103 s and 2.18 pages/s"),
        ("unet-v1.pdf", 2, "figure", "picture1", "U-Net Figure 1: contracting and expansive paths with copied feature maps"),
        ("unet-v1.pdf", 3, "figure", "picture1", "U-Net Figure 2: overlap-tile segmentation with mirrored border input"),
        ("unet-v1.pdf", 5, "figure", "picture1", "U-Net Figure 3: HeLa DIC image, segmentation overlay, mask and loss-weight map"),
        ("unet-v1.pdf", 7, "figure", "picture1", "U-Net Figure 4: ISBI cell tracking examples and segmentation results"),
        ("resnet-cvpr2016.pdf", 2, "figure", "picture1", "ResNet Figure 2: residual learning building block with shortcut connection"),
        ("docling-techreport-v5.pdf", 3, "figure", "picture1", "Docling Figure 1: default document processing pipeline"),
    ]
    table_tokens = {
        "control-synthetic.pdf": ("17.5 mm", "21.0 mm"),
        "unet-v1.pdf": ("0.000353", "0.0382"),
        "resnet-cvpr2016.pdf": ("28.54", "25.03", "Table 2"),
        "docling-techreport-v5.pdf": ("177 s", "1.27", "2.18"),
    }
    for name, page, kind, stem, text in visual_targets:
        replay = json.loads((REPLAY / f"{name[:-4]}.json").read_text())
        evidence = next(e for e in replay["evidence"] if e["page_number"] == page
                        and f":{stem}:" in e["evidence_id"])
        assert evidence["kind"] == ("picture" if kind == "figure" else "table")
        assert evidence["regions"] and evidence["regions"][0]["valid"]
        asset = ROOT / evidence["asset_path"]
        assert asset.is_file()
        page_text = normalized(pdfs[name][page - 1].get_text())
        if kind == "table":
            for token in table_tokens[name]:
                assert token in page_text, (name, page, token)
        caption = (evidence["caption_associations"][0]["text"]
                   if evidence["caption_associations"] else None)
        note = ("Table values manually transcribed from original PDF; parser output quarantined"
                if kind == "table" else
                "Source caption and complete crop reviewed in Phase 4B closeout")
        if name == "resnet-cvpr2016.pdf" and kind == "table":
            note += "; corrects Phase 4B Table 1/Table 2 mismatch"
        append(name, page, kind, text, evidence["regions"][0]["rect_pt"],
               asset, caption, note)

    assert len(objects) == 34 and len({item["id"] for item in objects}) == 34
    manifest = {
        "manifest_id": "phase4c1-source-corpus-v1", "frozen_before_embedding": True,
        "source_authority": "Original PDFs with verified SHA-256; synthetic control is fictional",
        "source_basis": "Phase 4B corrected manifest and replay; crops reviewed in Phase 4B closeout",
        "documents": documents, "objects": objects,
        "quarantine": [
            "U-Net page 6 merged or shifted parser table cells",
            "Phase 4B section labels are not verified headings",
            "Model-predicted crop boxes fail strict geometry tolerance",
        ],
    }
    target = Path(__file__).with_name("corpus_manifest.json")
    assert not target.exists(), "Frozen corpus must not be overwritten"
    target.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(target, len(objects))


if __name__ == "__main__":
    main()
