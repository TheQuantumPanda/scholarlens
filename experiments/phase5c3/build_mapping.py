"""Build an explicit, fail-closed mapping for the retrospective Phase 5C.3 audit.

This tool never writes run-001. It maps pinned evidence identities from the
retrospective judgment file and validates exact page/object/content evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend/src"))

from scholarlens.core.evidence import FigureEvidence, TableEvidence, TextEvidence  # noqa: E402
from scholarlens.storage import AssetStore, LocalRepository, SQLiteDatabase  # noqa: E402

DEFAULT_WORKSPACE = ROOT / "artifacts/phase5c3/run-001/workspace"
DEFAULT_JUDGMENTS = Path(__file__).resolve().parent / "retrospective_judgments.json"


def table_has_cells(evidence: TableEvidence, required_cells: dict[tuple[int, int], str]) -> bool:
    """Require every expected value in its exact row/column coordinate."""
    cells = {(cell.row, cell.column): " ".join(cell.text.split()) for cell in evidence.cells}
    return all(cells.get((row, column)) == " ".join(value.split()) for (row, column), value in required_cells.items())


def figure_matches_object(
    evidence: FigureEvidence,
    *,
    page: int,
    bbox: tuple[float, float, float, float],
    tolerance_points: float = 0.75,
) -> bool:
    """Match a figure by its source region and crop, never by page alone."""
    if evidence.page_number != page or evidence.crop is None:
        return False
    if len(evidence.regions) != 1:
        return False
    region = evidence.regions[0]
    if region.geometry_state != "valid" or region.geometry is None or region.bbox is None:
        return False
    if region.geometry.page_number != page:
        return False
    actual = (region.bbox.x0, region.bbox.y0, region.bbox.x1, region.bbox.y1)
    return all(abs(left - right) <= tolerance_points for left, right in zip(actual, bbox, strict=True))


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_candidate(
    evidence: Any,
    *,
    workspace_dir: Path,
    selector: dict[str, Any],
) -> dict[str, Any]:
    """Return separate source-object and extracted-content states for one ID."""
    page = selector.get("page")
    modality = selector.get("modality")
    if evidence.page_number != page or evidence.modality != modality:
        return {"status": "candidate_page_object_mismatch", "reason": "identity, page or modality mismatch"}

    if isinstance(evidence, TextEvidence):
        text = " ".join(evidence.original_text.split())
        terms = selector.get("text_contains", [])
        if evidence.extraction.status != "complete" or not all(term.casefold() in text.casefold() for term in terms):
            return {"status": "incorrect_or_incomplete_extraction", "reason": "required exact text facts not present"}
        return {"status": "extracted_correct", "source_object": "verified_by_canonical_page_and_identity"}

    if isinstance(evidence, TableEvidence):
        cells = {(cell.row, cell.column): " ".join(cell.text.split()) for cell in evidence.cells}
        exact_cells = {
            (int(item["row"]), int(item["column"])): item["value"]
            for item in selector.get("required_cells", [])
        }
        cells_correct = (
            table_has_cells(evidence, exact_cells)
            if exact_cells and not selector.get("textual_mapping_invalid")
            else False
        )
        crop_ok = False
        crop_sha = None
        if evidence.crop is not None:
            crop_path = workspace_dir / "assets" / "assets" / "3aa07becaa36407f83ebde957b7f3d56" / evidence.crop.asset_id[:11] / f"{evidence.crop.asset_id}.png"
            # Resolve by ID beneath the existing asset tree; do not initialize or mutate AssetStore.
            candidates = list((workspace_dir / "assets").glob(f"assets/*/{evidence.crop.asset_id[:10]}/{evidence.crop.asset_id}.*"))
            if len(candidates) == 1 and candidates[0].is_file():
                crop_path = candidates[0]
                crop_sha = _sha256(crop_path)
                crop_ok = crop_sha == evidence.crop.content_sha256
        if cells_correct and evidence.extraction.status == "complete":
            return {"status": "extracted_correct", "source_object": "verified_table_cells", "crop_sha256": crop_sha}
        if crop_ok:
            return {
                "status": "verified_source_object",
                "extraction_status": "incorrect_or_incomplete_extraction",
                "reason": "source crop is intact but required row/column cells are missing or misassociated",
                "crop_sha256": crop_sha,
            }
        return {"status": "incorrect_or_incomplete_extraction", "reason": "neither exact cells nor a verified source crop support the mapping"}

    if isinstance(evidence, FigureEvidence):
        bbox = tuple(float(value) for value in selector.get("bbox", []))
        if len(bbox) != 4 or not figure_matches_object(evidence, page=page, bbox=bbox):
            return {"status": "candidate_page_object_mismatch", "reason": "figure source region does not match the expected object"}
        candidates = list((workspace_dir / "assets").glob(f"assets/*/{evidence.crop.asset_id[:10]}/{evidence.crop.asset_id}.*"))
        if len(candidates) != 1 or _sha256(candidates[0]) != evidence.crop.content_sha256:
            return {"status": "missing_evidence", "reason": "figure crop missing or fingerprint mismatch"}
        return {"status": "extracted_correct", "source_object": "verified_exact_region_and_crop", "crop_sha256": evidence.crop.content_sha256}

    return {"status": "unverified_mapping", "reason": "unsupported canonical evidence type"}


def build_mapping(workspace_dir: Path, judgments_path: Path = DEFAULT_JUDGMENTS) -> dict[str, Any]:
    judgments = json.loads(judgments_path.read_text(encoding="utf-8"))
    repo = LocalRepository(SQLiteDatabase(workspace_dir / "state.sqlite3"), AssetStore(workspace_dir / "assets"))
    documents = {doc.paper_id: doc for doc in repo.list_documents("eval-5paper")}
    collections = {
        paper_id: repo.latest_completed("eval-5paper", doc.document_id).collection
        for paper_id, doc in documents.items()
    }
    by_id = {
        paper_id: {item.evidence_id: item for item in collection.evidence}
        for paper_id, collection in collections.items()
    }

    selectors = _selectors()
    questions = []
    for question in judgments["questions"]:
        source_groups = []
        group_statuses = []
        for group in question["groups"]:
            ids = []
            candidate_results = []
            for evidence_id in group["alternatives"]:
                selector = selectors.get(evidence_id)
                if selector is None:
                    candidate_results.append({"evidence_id": evidence_id, "status": "unverified_mapping", "reason": "no explicit source selector"})
                    continue
                evidence = by_id.get(selector["paper_id"], {}).get(evidence_id)
                if evidence is None:
                    candidate_results.append({"evidence_id": evidence_id, "status": "missing_evidence"})
                    continue
                result = verify_candidate(evidence, workspace_dir=workspace_dir, selector=selector)
                candidate_results.append({"evidence_id": evidence_id, **result})
                if result["status"] in {"extracted_correct", "verified_source_object"}:
                    ids.append(evidence_id)

            source_groups.append({"label": group["label"], "evidence_ids": list(dict.fromkeys(ids))})
            group_statuses.append({
                "label": group["label"],
                "status": "verified_relevant_source_object" if ids else "missing_or_unverified_evidence",
                "alternatives": candidate_results,
            })

        groups_by_rep = {}
        for rep in ("T", "V", "C"):
            groups_by_rep[rep] = [
                {"label": group["label"], "evidence_ids": [
                    eid for eid in group["evidence_ids"]
                    if not (rep == "T" and eid in _TEXT_UNVERIFIED_TABLE_IDS)
                    and not (rep == "T" and eid in _FIGURE_IDS)
                ]}
                for group in source_groups
            ]

        questions.append({
            "id": question["id"],
            "required_group_count": len(source_groups),
            "groups": source_groups,
            "groups_by_representation": groups_by_rep,
            "group_details": group_statuses,
            "mapping_status": "verified_relevant_source_object" if all(g["evidence_ids"] for g in source_groups) else "missing_or_unverified_evidence",
            "rationale": question["rationale"],
        })

    return {
        "mapping_version": "phase5c3-retrospective-source-audit-v1",
        "audit_id": judgments["audit_id"],
        "independent_or_held_out": False,
        "judgment_semantics": judgments["judgment_semantics"],
        "questions": questions,
    }


def _selectors() -> dict[str, dict[str, Any]]:
    """Audited expected source identities and exact table coordinates."""
    ids = {
        "ev_44b70f467a6049ea563d45d97f936123bae7e474b1e35687a4a58f32b2cb0b21": ("attention-v7", 3, "text", ["N = 6 identical layers"]),
        "ev_b30700e50e0375c28ecec4e9938cd3a7f361415933b9e9ea9c36570e3e9d1561": ("attention-v7", 5, "text", ["h = 8 parallel attention layers", "dk = dv = dmodel/h = 64"]),
        "ev_22622207f5db3e7cc8703ae6faa2ab1630ad562959741437ad026aef30ab4b55": ("resnet-cvpr2016", 1, "text", ["152 layers", "3.57% error"]),
        "ev_81fe48ebf74d8e7cf136b13de38e4ffec0a05dcfa8a373298eaf4a66caa7eacb": ("unet-v1", 4, "text", ["23 convolutional layers", "double the number of feature channels"]),
        "ev_0e61493cc5df79e18071d809112a383a0fb6e9bf3ec439cfe5431dffb1aecf51": ("docling-techreport-v5", 3, "text", ["qpdf", "docling-parse", "pypdfium"]),
        "ev_24bf14cce3ae78895a8d9c970558becc806d5954fd78a208607a20ee40905b0c": ("control-synthetic", 1, "text", ["Control passage 05: value 5 equals 5.0 mm."]),
        "ev_9c090ed1d81d8625ab2352551b6dc35ffbf01a67473b5d30d31b440ec253babe": ("resnet-cvpr2016", 2, "text", ["F(x)+x"]),
        "ev_a505fcd4c258ce95e2ed6c7125424459adb5a798ff65efb62298e9c96bb728cc": ("resnet-cvpr2016", 2, "text", ["shortcut connections", "F(x)+x"]),
        "ev_86097502695778ff06056277ebefc755229aaed06eb383a5752616a00751ef14": ("attention-v7", 8, "text", ["3.5 days on 8 P100 GPUs"]),
        "ev_de9e364ae9f09d86fe05b668add5190254ecf3dae04e6bf47870214b63e0b165": ("attention-v7", 3, "text", ["N = 6", "dmodel = 512", "residual connection", "LayerNorm(x + Sublayer(x))"]),
    }
    for eid, (paper, page, modality, terms) in ids.items():
        ids[eid] = {"paper_id": paper, "page": page, "modality": modality, "text_contains": terms}

    table_specs = {
        "ev_3f008b4afc67e6a4fff6edd06134809b63e27f5bb224ec2bab00e76628141902": ("attention-v7", 6, {(1,0):"Self-Attention", (1,1):"O(n2 · d)", (1,3):"O(1)", (2,0):"Recurrent", (2,1):"O(n · d2 )", (2,3):"O(n)"}),
        "ev_3307cf02384878ccfc346010c835a1c7e55cf14ab342249bbfe83ec70f5b38ee": ("attention-v7", 8, {(11,0):"Transformer (big)", (11,1):"28.4", (11,2):"41.8", (11,3):"2.3 · 1019"}),
        "ev_eed2c1696d449f31c916274e616f19486217ea37b56d3ab7ddeebf56282d3f5b": ("resnet-cvpr2016", 5, {(0,2):"18-layer", (0,3):"34-layer", (1,0):"18 layers", (1,1):"27.94", (1,2):"27.88", (2,0):"34 layers", (2,1):"28.54", (2,2):"25.03"}),
        "ev_a80678b78dab884401c15a069d6ee5e9cc7d1a591f11af62714f988e75fe1d1a": ("unet-v1", 7, {(0,0):"Name", (0,1):"PhC-U373", (0,2):"DIC-HeLa", (5,0):"u-net (2015)", (5,1):"0.9203", (5,2):"0.7756"}),
        "ev_3a2e1be2a72b6b738468cd124e55b190c582e0676315f07be0f1272b6dfc0c1a": ("docling-techreport-v5", 5, {(2,0):"Apple M3 Max", (2,1):"4 16", (2,2):"177 s 167 s", (2,4):"6.20 GB", (2,5):"103 s 92 s", (2,7):"2.56 GB"}),
        "ev_393f4d319efb215ce03e9e9adb39a0d60e3b43434d20a2d634a50b534b75923b": ("control-synthetic", 1, {(1,0):"A", (1,1):"17.5 mm", (2,0):"B", (2,1):"21.0 mm"}),
        "ev_b7a31f078519efc67e8853c3a04e5b706d90b47cac4dc67b9861ac46d1080224": ("unet-v1", 6, {(1,2):"0.000005 0.000353", (1,3):"0.0021 0.0382"}),
        "ev_c435d12ecea7b0041c6d81e448bcc67647c60f4dc21e351dab696c9cf920cb1c": ("resnet-cvpr2016", 6, {(0,0):"model", (0,1):"top-1 err.", (8,0):"ResNet-50", (8,1):"22.85", (9,0):"ResNet-101", (9,1):"21.75"}),
    }
    for eid, (paper, page, cells) in table_specs.items():
        ids[eid] = {"paper_id": paper, "page": page, "modality": "table", "required_cells": [
            {"row": row, "column": column, "value": value} for (row, column), value in cells.items()
        ]}

    # Source-object coordinates were compared with the cited PDF pages and the
    # retained crops. Coordinates are PDF points in canonical top-left space.
    figure_specs = {
        "ev_40cd11e1ec2e2a7ca8c3b9bdf9e1dafc773db4aa870ed0af89e049fb8263b7ce": ("attention-v7", 3, (195.7202,72.7591,416.1884,394.0929)),
        "ev_e9380cd5221c363e751c1a19a5ba983d473c0d4a7e706bdd2a8511b588d0f6b6": ("attention-v7", 4, (174.1492,93.7430,239.5031,219.3951)),
        "ev_39dcfde1b34a021f91953c6bf11ec0c5c8360b806b2d4b396e367c16ca58faaa": ("attention-v7", 4, (346.6100,71.0231,466.9016,238.1749)),
        "ev_e5c0290dc41fab6a5557db22d8eaffd81a4aacda1d939529972878f163c2c553": ("resnet-cvpr2016", 2, (97.2410,79.6223,232.1310,153.9631)),
        "ev_94b6d132887d88b1eda3fa369815b31809bc79dbbfd82e6eea2dde17c14e818f": ("unet-v1", 2, (135.6893,99.0332,473.0787,337.2587)),
        "ev_ce51e311af98d14445678cb241665d5ff72ac975d1bd7d32fdc7c499bbd6b936": ("docling-techreport-v5", 3, (109.7452,72.5401,502.2402,210.2647)),
        "ev_cf897cecf5c140bd1e7ea87960c8359e308aad2a857f29d71469ff77abee2682": ("unet-v1", 5, (141.3831,114.7467,472.8449,187.7443)),
        "ev_9deb7331b4c4580913a32eb89139d41861447e2cfd80fd977e3d5418bcbe4e0e": ("unet-v1", 7, (135.8877,114.5684,479.3762,187.6248)),
        "ev_be898565b3b587ad9a47e9f3e3a6471cc7f8657c00ecb69b9a4f2e40eb4cc1d2": ("control-synthetic", 1, (59.4185,289.3793,270.0037,430.3396)),
        "ev_3f58d627fc87fb58017df04ab5efe1475e8ab4b40decb70d98a9367b158dd891": ("control-synthetic", 1, (309.3844,288.9988,520.5045,430.6283)),
    }
    for eid, (paper, page, bbox) in figure_specs.items():
        ids[eid] = {"paper_id": paper, "page": page, "modality": "figure", "bbox": bbox}

    ids["ev_3a2e1be2a72b6b738468cd124e55b190c582e0676315f07be0f1272b6dfc0c1a"]["textual_mapping_invalid"] = True

    # The DocLayNet table has a complete source crop, but the canonical grid
    # flattens category lines into cells. This selector intentionally requires
    # the crop-backed table object and reports its cell extraction separately.
    ids["ev_1e568134bebe51eda2f1447700a5e9dad8f0c5aa45e41eb17a7f67a10baa7e85"] = {
        "paper_id": "docling-techreport-v5", "page": 8, "modality": "table", "required_cells": [], "textual_mapping_invalid": True
    }
    # Figure-only alternatives used in CP01 are already covered above.
    return ids


_TEXT_UNVERIFIED_TABLE_IDS = {
    "ev_3a2e1be2a72b6b738468cd124e55b190c582e0676315f07be0f1272b6dfc0c1a",
    "ev_1e568134bebe51eda2f1447700a5e9dad8f0c5aa45e41eb17a7f67a10baa7e85",
}
_FIGURE_IDS = {
    "ev_40cd11e1ec2e2a7ca8c3b9bdf9e1dafc773db4aa870ed0af89e049fb8263b7ce",
    "ev_e9380cd5221c363e751c1a19a5ba983d473c0d4a7e706bdd2a8511b588d0f6b6",
    "ev_39dcfde1b34a021f91953c6bf11ec0c5c8360b806b2d4b396e367c16ca58faaa",
    "ev_e5c0290dc41fab6a5557db22d8eaffd81a4aacda1d939529972878f163c2c553",
    "ev_94b6d132887d88b1eda3fa369815b31809bc79dbbfd82e6eea2dde17c14e818f",
    "ev_ce51e311af98d14445678cb241665d5ff72ac975d1bd7d32fdc7c499bbd6b936",
    "ev_cf897cecf5c140bd1e7ea87960c8359e308aad2a857f29d71469ff77abee2682",
    "ev_9deb7331b4c4580913a32eb89139d41861447e2cfd80fd977e3d5418bcbe4e0e",
    "ev_be898565b3b587ad9a47e9f3e3a6471cc7f8657c00ecb69b9a4f2e40eb4cc1d2",
    "ev_3f58d627fc87fb58017df04ab5efe1475e8ab4b40decb70d98a9367b158dd891",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--judgments", type=Path, default=DEFAULT_JUDGMENTS)
    parser.add_argument("--output", type=Path, required=True, help="new output path; run-001 is never an allowed destination")
    args = parser.parse_args()
    output = args.output.resolve()
    historical = (ROOT / "artifacts/phase5c3/run-001").resolve()
    if output == historical or historical in output.parents:
        raise SystemExit("refusing to write mapping beneath immutable run-001")
    mapping = build_mapping(args.workspace, args.judgments)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "questions": len(mapping["questions"]), "status": "written"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
