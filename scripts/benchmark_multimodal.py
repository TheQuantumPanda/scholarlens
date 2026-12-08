"""Reproducible benchmark for comparing BGE text vs Qwen3-VL multimodal retrieval and optional Groq VQA.

Supply local PDFs via CLI arguments at runtime; no private filenames, secrets,
or machine-specific paths are hardcoded in this script.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

from scholarlens.chunking import chunk_pages
from scholarlens.embeddings import (
    EmbeddingConfig,
    Qwen3VLEmbedder,
    SentenceTransformerEmbedder,
)
from scholarlens.generation import GroqConfig, generate_multimodal_answer
from scholarlens.pdf import extract_pdf_pages, render_pdf_page_image, render_pdf_pages
from scholarlens.retrieval import MultimodalRetriever, SemanticRetriever


def _collect_pdfs(paths: list[str]) -> list[Path]:
    pdfs: list[Path] = []
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_dir():
            pdfs.extend(sorted(path.glob("*.pdf")))
        elif path.is_file() and path.suffix.lower() == ".pdf":
            pdfs.append(path)
    return pdfs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark BGE-small vs Qwen3-VL-Embedding-2B on local PDFs.",
    )
    parser.add_argument(
        "pdfs",
        nargs="+",
        help="PDF file paths or directories containing PDFs to index.",
    )
    parser.add_argument(
        "--query",
        action="append",
        dest="queries",
        default=[],
        help="Query string to evaluate (can be passed multiple times).",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Results per query (default: 5).")
    parser.add_argument("--dpi", type=int, default=120, help="Page render DPI for indexing.")
    parser.add_argument(
        "--with-groq-vqa",
        action="store_true",
        help="Also run Groq multimodal answer generation on retrieved hits.",
    )
    args = parser.parse_args()

    pdf_paths = _collect_pdfs(args.pdfs)
    if not pdf_paths:
        raise SystemExit("No PDF files found in supplied paths.")
    queries = args.queries or ["Summarize the main experimental results and figures."]

    pdf_bytes_map: dict[str, bytes] = {}
    pages = []
    visuals = []
    t_extract0 = time.perf_counter()
    for idx, pdf_path in enumerate(pdf_paths, start=1):
        paper_id = f"paper-{idx}"
        raw_bytes = pdf_path.read_bytes()
        pdf_bytes_map[paper_id] = raw_bytes
        pages.extend(extract_pdf_pages(raw_bytes, pdf_path.name, paper_id=paper_id))
        visuals.extend(
            render_pdf_pages(raw_bytes, pdf_path.name, paper_id=paper_id, dpi=args.dpi, max_dimension=1400),
        )
    chunks = chunk_pages(pages)
    print(
        f"Corpus: {len(pdf_paths)} PDFs | {len(pages)} pages | "
        f"{len(chunks)} text chunks | {len(visuals)} rendered pages "
        f"({time.perf_counter() - t_extract0:.2f}s)",
    )

    t_bge0 = time.perf_counter()
    bge = SentenceTransformerEmbedder()
    bge_retriever = SemanticRetriever(bge)
    bge_retriever.index_chunks(chunks)
    print(f"\nBGE-small indexed in {time.perf_counter() - t_bge0:.2f}s")
    for query in queries:
        t0 = time.perf_counter()
        hits = bge_retriever.query(query, top_k=args.top_k)
        summary = [(h.paper_id, f"p{h.page_number}", round(h.distance, 4)) for h in hits]
        print(f"  [BGE] {query!r} ({(time.perf_counter() - t0)*1000:.1f}ms) -> {summary}")
    del bge_retriever, bge
    gc.collect()

    t_qwen0 = time.perf_counter()
    qwen = Qwen3VLEmbedder(EmbeddingConfig.from_env("qwen"))
    qwen_retriever = MultimodalRetriever(qwen)
    qwen_retriever.index_multimodal(chunks, visuals)
    print(f"\nQwen3-VL-2B indexed in {time.perf_counter() - t_qwen0:.2f}s")

    groq_cfg = GroqConfig.from_env() if args.with_groq_vqa else None
    for query in queries:
        t0 = time.perf_counter()
        hits = qwen_retriever.query(query, top_k=args.top_k)
        summary = [
            (h.content_type, h.paper_id, f"p{h.page_number}", round(h.distance, 4))
            for h in hits
        ]
        print(f"  [Qwen] {query!r} ({(time.perf_counter() - t0)*1000:.1f}ms) -> {summary}")
        if groq_cfg is not None:
            text_hits = [h for h in hits if h.content_type == "text"]
            vis_hits = [h for h in hits if h.content_type == "page_image"]
            gen = generate_multimodal_answer(
                query,
                text_hits,
                vis_hits,
                config=groq_cfg,
                visual_image_resolver=lambda r: render_pdf_page_image(
                    pdf_bytes_map[r.paper_id], r.page_number, dpi=180, max_dimension=1800,
                ),
            )
            print(f"    [Groq VQA used_vision={gen.used_vision}] {gen.answer[:240]}...")


if __name__ == "__main__":
    main()
