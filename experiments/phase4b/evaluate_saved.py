from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def norm_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def evaluate_run(run_dir: Path, manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    results = {"manifest_id": manifest["manifest_id"], "run": str(run_dir), "papers": {}}
    for filename, expected in manifest["corpus"].items():
        paper_id = Path(filename).stem
        docling_path = run_dir / "warm/raw" / f"{paper_id}.docling.json"
        baseline_path = run_dir / "warm/raw" / f"{paper_id}.pymupdf.json"
        if not docling_path.exists() or not baseline_path.exists():
            continue
        docling = json.loads(docling_path.read_text())
        baseline = json.loads(baseline_path.read_text())
        texts = docling.get("texts", [])
        doc_text = norm_text(" ".join(x.get("text", "") for x in texts))
        baseline_text = norm_text(" ".join(x.get("text", "") for x in baseline))
        passage_rows = [x for x in manifest["text_passages"] if x["paper"] == filename]
        doc_page_text={int(n):[] for n in docling.get("pages",{})}
        for item in texts:
            for prov in item.get("prov",[]) or []:
                doc_page_text.setdefault(int(prov["page_no"]),[]).append(item.get("text",""))
        doc_by_page={n:norm_text(" ".join(parts)) for n,parts in doc_page_text.items()}
        baseline_by_page={int(b.get("page_number",-1)):norm_text(b.get("text","")) for b in baseline}
        def page_score(pages):
            return sum(norm_text(p["text"]) in pages.get(p["page"],"") for p in passage_rows),len(passage_rows)
        passage_doc=page_score(doc_by_page)
        passage_base=page_score(baseline_by_page)
        attrib=passage_doc
        critical=[(p["critical"],norm_text(p["critical"]) in doc_by_page.get(p["page"],"")) for p in passage_rows if p.get("critical")]
        results["papers"][paper_id] = {
            "docling_passages": {"correct": passage_doc[0], "total": passage_doc[1]},
            "pymupdf_passages": {"correct": passage_base[0], "total": passage_base[1]},
            "docling_page_attribution": {"correct": attrib[0], "total": attrib[1]},
            "critical_values": {"correct": sum(ok for _, ok in critical), "total": len(critical), "missed": [v for v, ok in critical if not ok]},
        }
    section_scores = []
    for association in manifest.get("section_associations", []):
        p = Path(association["paper"]).stem
        f = run_dir / "warm/raw" / f"{p}.docling.json"
        if not f.exists():
            continue
        raw = json.loads(f.read_text())
        page = association["page"]
        items = [x for x in raw.get("texts", []) if any(int(v.get("page_no", 0)) == page for v in x.get("prov", []) or [])]
        target_i = next((i for i,x in enumerate(items) if norm_text(association["passage"]) in norm_text(x.get("text", ""))), None)
        marker = f"Section: {association['section']}"
        latest = None
        if target_i is not None:
            for i,x in enumerate(items[:target_i+1]):
                pos=norm_text(x.get("text", "")).find(marker)
                if pos >= 0:
                    latest=(i,pos)
        target_pos=norm_text(items[target_i].get("text", "")).find(norm_text(association["passage"])) if target_i is not None else -1
        correct=latest is not None and target_i is not None and (latest[0] < target_i or latest[1] < target_pos)
        section_scores.append({"paper":association["paper"],"passage":association["passage"],"section":association["section"],"correct":correct,"total":1})
    results["sections"] = {"correct":sum(x["correct"] for x in section_scores),"total":len(section_scores),"details":section_scores}
    critical_results=[]
    for target in manifest.get("critical_values",[]):
        p=Path(target["paper"]).stem; docpath=run_dir/"warm/raw"/f"{p}.docling.json"; basepath=run_dir/"warm/raw"/f"{p}.pymupdf.json"
        if not docpath.exists() or not basepath.exists(): continue
        raw=json.loads(docpath.read_text()); base=json.loads(basepath.read_text()); page=target["page"]; value=norm_text(target["value"])
        doc_parts=[]
        for item in raw.get("texts",[]):
            if any(int(v.get("page_no",0))==page for v in item.get("prov",[]) or []): doc_parts.append(item.get("text",""))
        for table in raw.get("tables",[]):
            if any(int(v.get("page_no",0))==page for v in table.get("prov",[]) or []):
                doc_parts.extend(c.get("text","") for c in table.get("data",{}).get("table_cells",[]))
        b=next((norm_text(x.get("text","")) for x in base if int(x.get("page_number",-1))==page),"")
        doc_value=value in norm_text(" ".join(doc_parts)); base_value=value in b
        critical_results.append({"paper":target["paper"],"page":page,"value":target["value"],"docling":doc_value,"pymupdf":base_value})
    results["critical_values"]={"docling_correct":sum(x["docling"] for x in critical_results),"baseline_correct":sum(x["pymupdf"] for x in critical_results),"total":len(critical_results),"details":critical_results}
    # The detailed cell sample is scored independently from source text strings.
    cells = []
    for target in manifest.get("table_cell_sample", []):
        p = Path(target["paper"]).stem
        dpath = run_dir / "warm/raw" / f"{p}.docling.json"
        if not dpath.exists():
            continue
        raw = json.loads(dpath.read_text())
        candidates = [t for t in raw.get("tables", []) if any(int(v.get("page_no", 0)) == target["page"] for v in t.get("prov", []) or [])]
        actual = [c for t in candidates for c in t.get("data", {}).get("table_cells", [])]
        found = next((c for c in actual if int(c.get("start_row_offset_idx", -1)) == target["row"] and
                      int(c.get("start_col_offset_idx", -1)) == target["column"]), None)
        correct = bool(found and norm_text(found.get("text", "")) == norm_text(target["value"]))
        cells.append({"paper":p,"page":target["page"],"row":target["row"],"column":target["column"],
                      "expected":target["value"],"actual":found.get("text") if found else None,"correct":correct})
    results["table_cells"] = {"correct": sum(x["correct"] for x in cells), "total": len(cells), "details": cells}
    table_detections=[]
    for target in manifest.get("tables",[]):
        p=Path(target["paper"]).stem; f=run_dir/"warm/raw"/f"{p}.docling.json"
        if not f.exists(): continue
        raw=json.loads(f.read_text())
        found=[t for t in raw.get("tables",[]) if any(int(v.get("page_no",0))==target["page"] for v in t.get("prov",[]) or [])]
        table_detections.append({"paper":target["paper"],"page":target["page"],"detected":bool(found)})
    results["tables"]={"detected":sum(x["detected"] for x in table_detections),"total":len(table_detections),"details":table_detections}
    figure_rows=[]
    caption_rows=[]
    for figure in manifest.get("figures", []):
        p=Path(figure["paper"]).stem; f=run_dir/"warm/raw"/f"{p}.docling.json"
        if not f.exists(): continue
        raw=json.loads(f.read_text())
        objs=[x for x in raw.get("pictures",[]) if any(int(v.get("page_no",0))==figure["page"] for v in x.get("prov",[]) or [])]
        normalized_path=run_dir/"warm/normalized"/f"{p}.json"
        normalized=json.loads(normalized_path.read_text()) if normalized_path.exists() else {"evidence":[]}
        crops=[e for e in normalized["evidence"] if e["kind"]=="picture" and e.get("page_number")==figure["page"] and e.get("asset_path") and (ROOT/e["asset_path"]).is_file()]
        figure_rows.append({"paper":figure["paper"],"page":figure["page"],"detected":bool(objs),"crop_exists":bool(crops)})
        expected_prefix=figure["caption"]
        resolved=[]
        text_by_ref={x.get("self_ref"):x for x in raw.get("texts",[])}
        for obj in objs:
            for ref in obj.get("captions",[]) or []:
                target=text_by_ref.get(ref.get("$ref"))
                if target: resolved.append(norm_text(target.get("text","")))
        caption_rows.append({"paper":figure["paper"],"page":figure["page"],"expected":expected_prefix,"correct":any(expected_prefix in text for text in resolved),"refs":resolved})
    results["figures"]={"detected":sum(x["detected"] for x in figure_rows),"total":len(figure_rows),"crops_present":sum(x["crop_exists"] for x in figure_rows),"details":figure_rows}
    # Every frozen relationship is checked against Docling's explicit caption refs.
    table_caption_rows=[]
    for target in manifest.get("caption_relationships",[]):
        if "figure_paper" in target:
            paper=target["figure_paper"]; page=target["figure_page"]; prefix=target["caption_prefix"]; collection="pictures"
        else:
            paper=target["table_paper"]; page=target["table_page"]; prefix=target["caption_prefix"]; collection="tables"
        p=Path(paper).stem; f=run_dir/"warm/raw"/f"{p}.docling.json"
        if not f.exists(): continue
        raw=json.loads(f.read_text()); text_by_ref={x.get("self_ref"):x for x in raw.get("texts",[])}
        objs=[x for x in raw.get(collection,[]) if any(int(v.get("page_no",0))==page for v in x.get("prov",[]) or [])]
        resolved=[]
        for obj in objs:
            for ref in obj.get("captions",[]) or []:
                item=text_by_ref.get(ref.get("$ref"))
                if item: resolved.append(norm_text(item.get("text","")))
        table_caption_rows.append({"paper":paper,"page":page,"expected":prefix,"correct":any(prefix in text for text in resolved),"resolved":resolved})
    all_caption_rows=table_caption_rows
    results["captions"]={"correct":sum(x["correct"] for x in all_caption_rows),"total":len(all_caption_rows),"details":all_caption_rows}
    # Reading-order pair judgments use only source-anchored text spans and page.
    orders = []
    for pair in manifest.get("reading_order", []):
        p = Path(pair["paper"]).stem
        f = run_dir / "warm/raw" / f"{p}.docling.json"
        if not f.exists():
            continue
        raw = json.loads(f.read_text())
        items = raw.get("texts", [])
        before = next(((i, norm_text(x.get("text", "")).find(norm_text(pair["before"]))) for i, x in enumerate(items)
                       if norm_text(pair["before"]) in norm_text(x.get("text", "")) and any(int(v.get("page_no", 0)) == pair["page"] for v in x.get("prov", []) or [])), None)
        after = next(((i, norm_text(x.get("text", "")).find(norm_text(pair["after"]))) for i, x in enumerate(items)
                      if norm_text(pair["after"]) in norm_text(x.get("text", "")) and any(int(v.get("page_no", 0)) == pair["page"] for v in x.get("prov", []) or [])), None)
        correct = before is not None and after is not None and (before[0] < after[0] or (before[0] == after[0] and before[1] < after[1]))
        orders.append({"paper":p,"before":pair["before"],"after":pair["after"],"correct":correct})
    results["reading_order"] = {"correct": sum(x["correct"] for x in orders), "total": len(orders), "details": orders}
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "experiments/phase4b/ground_truth_v2.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_run(args.run, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
