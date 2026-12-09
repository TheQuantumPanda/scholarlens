"""Replay only saved Docling JSON through the current normalizer; no model inference."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from docling_core.types.doc.document import DoclingDocument

from run_phase4b import ROOT, normalize


def replay(input_run: Path, output_run: Path, paper_dir: Path) -> dict:
    input_run=input_run.resolve(); output_run=output_run.resolve(); paper_dir=paper_dir.resolve()
    try: output_run.relative_to((ROOT/"artifacts/phase4b").resolve())
    except ValueError as exc: raise ValueError("replay_output_must_be_under_artifacts_phase4b") from exc
    if output_run.exists() and any(output_run.iterdir()): raise FileExistsError(f"refusing_to_overwrite_nonempty_replay:{output_run}")
    count=0
    for raw_path in sorted((input_run/"warm/raw").glob("*.docling.json")):
        paper_id=raw_path.name.removesuffix(".docling.json")
        source=paper_dir/f"{paper_id}.pdf"
        if not source.is_file(): continue
        document=DoclingDocument.model_validate(json.loads(raw_path.read_text()))
        result=SimpleNamespace(document=document,status="saved-output-replay",errors=[])
        out=output_run/"warm"; crops=out/"crops"; normalized_dir=out/"normalized"
        crops.mkdir(parents=True,exist_ok=True); normalized_dir.mkdir(parents=True,exist_ok=True)
        normalized=normalize(result,paper_id,source.name,source,crops)
        (normalized_dir/f"{paper_id}.json").write_text(json.dumps(normalized,indent=2,ensure_ascii=False)+"\n")
        count+=1
    return {"input_run":str(input_run),"output_run":str(output_run),"documents_replayed":count}


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--input-run",type=Path,required=True)
    parser.add_argument("--output-run",type=Path,required=True)
    parser.add_argument("--papers",type=Path,default=ROOT/"artifacts/phase4b/run-001/papers")
    args=parser.parse_args()
    print(json.dumps(replay(args.input_run,args.output_run,args.papers),indent=2))
