import csv
import io
import json
import unicodedata
import unittest
from dataclasses import replace
from io import BytesIO
from unittest.mock import patch

import openpyxl
import pymupdf
from streamlit.testing.v1 import AppTest

from scholarlens.analysis import ALL_FIELD_NAMES, EXTRACTION_GROUPS
from scholarlens.comparison import build_comparison_matrix
from scholarlens.cross_paper import (
    CrossPaperGenerationResult,
    CrossPaperPool,
    CrossPaperResponse,
    ComparisonAspect,
    EvidenceRef,
    INSUFFICIENT_COMPARISON,
    PaperCandidates,
    PaperSide,
)
from scholarlens.export import (
    SessionExportBundle,
    export_comparison_matrix_csv,
    export_comparison_matrix_markdown,
    export_comparison_matrix_pdf,
    export_comparison_matrix_xlsx,
    export_cross_paper_csv,
    export_cross_paper_markdown,
    export_cross_paper_pdf,
    export_evidence_csv,
    export_evidence_markdown,
    export_indexed_passages_csv,
    export_paper_analysis_markdown,
    export_paper_analysis_pdf,
    export_qa_answer_markdown,
    export_qa_answer_pdf,
    export_session_report_markdown,
    export_session_report_pdf,
    export_synthesis_csv,
    export_synthesis_markdown,
    export_synthesis_pdf,
    safe_filename,
)
from scholarlens.generation import GenerationResult, INSUFFICIENT_EVIDENCE
from scholarlens.models import (
    AnalysisEvidence,
    AnalysisField,
    AnalysisStatus,
    AnalysisTiming,
    GroupTiming,
    PageText,
    PaperAnalysis,
    RetrievalResult,
    TextChunk,
)
from scholarlens.synthesis import (
    Classification,
    PaperPosition,
    SynthesisFinding,
    SynthesisResult,
)
from scholarlens.verification import VerificationDecision, VerificationStatus


def _make_result(
    paper_id: str = "paper-1",
    filename: str = "alpha_study.pdf",
    page: int = 3,
    chunk_id: str = "chunk-3-1",
    text: str = "Accuracy reached 94.2% ± 0.3% (p ≤ 1.2 × 10⁻⁴) with α = 0.05 and H₂O baseline.",
    distance: float = 0.142857,
    rank: int = 1,
) -> RetrievalResult:
    return RetrievalResult(
        rank=rank,
        paper_id=paper_id,
        source_filename=filename,
        page_number=page,
        chunk_id=chunk_id,
        text=text,
        distance=distance,
    )


def _make_analysis(
    paper_id: str = "paper-1",
    filename: str = "alpha_study.pdf",
    *,
    all_insufficient: bool = False,
    long_text: bool = False,
) -> PaperAnalysis:
    res = _make_result(paper_id=paper_id, filename=filename)
    fields: dict[str, AnalysisField] = {}
    for idx, field_name in enumerate(sorted(ALL_FIELD_NAMES)):
        if all_insufficient or (idx % 5 == 4):
            fields[field_name] = AnalysisField(AnalysisStatus.INSUFFICIENT_EVIDENCE, None, ())
        else:
            val = (
                f"{field_name}: $100 cost, α=0.05, 1.23e-4 error, =raw_prefix. "
                + ("Detailed experimental protocol and statistical evidence. " * (18 if long_text else 1))
            )
            fields[field_name] = AnalysisField(
                AnalysisStatus.SUPPORTED,
                val.strip(),
                (AnalysisEvidence("E1", res),),
            )
    timing = None if all_insufficient else AnalysisTiming(
        retrieval_seconds=0.4,
        generation_seconds=1.8,
        group_timings=(
            GroupTiming("research_framing", 0.6, 1),
            GroupTiming("technical_approach", 0.6, 1),
            GroupTiming("evaluation_outcomes", 0.6, 1),
        ),
    )
    return PaperAnalysis(
        paper_id=paper_id,
        model=None if all_insufficient else "qwen3:4b",
        provider=None if all_insufficient else "ollama",
        timing=timing,
        **fields,
    )


def _read_pdf_text(pdf_bytes: bytes) -> tuple[int, str, list[pymupdf.Rect]]:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    text = unicodedata.normalize("NFKC", "\n".join(page.get_text() for page in doc))
    rects = [page.rect for page in doc]
    return len(doc), text, rects


class ExportUtilityTests(unittest.TestCase):
    def test_safe_filename_sanitizes_cross_platform_hazards(self) -> None:
        self.assertEqual(safe_filename("../../etc/passwd:test?", "PDF"), "etc-passwd-test.pdf")
        self.assertEqual(safe_filename("CON", "csv"), "export-CON.csv")
        self.assertEqual(safe_filename("   ...   ", "md"), "scholarlens-export.md")
        long_name = safe_filename("a" * 120, "xlsx", max_length=40)
        self.assertTrue(long_name.endswith(".xlsx"))
        self.assertLessEqual(len(long_name), 45)

    def test_paper_analysis_exports_markdown_and_pdf_with_unicode_and_citations(self) -> None:
        analysis = _make_analysis(long_text=True)
        md = export_paper_analysis_markdown(analysis, source_filename="alpha_study.pdf")
        self.assertIn("# Paper Analysis: alpha_study.pdf", md)
        self.assertIn("`E1`" if False else "[E1]", md)
        self.assertIn("Page 3", md)
        self.assertIn("chunk-3-1", md)
        self.assertIn("α=0.05", md)
        self.assertIn("1.23e-4", md)
        self.assertIn("10⁻⁴", md)
        self.assertIn("Insufficient evidence", md)

        pdf = export_paper_analysis_pdf(analysis, source_filename="alpha_study.pdf")
        pages, text, rects = _read_pdf_text(pdf)
        self.assertGreaterEqual(pages, 2)
        self.assertLess(rects[0].width, rects[0].height)
        for group in EXTRACTION_GROUPS:
            self.assertIn(group.display_name, text)
        self.assertIn("alpha_study.pdf", text)
        self.assertIn("1.23e-4", text)
        self.assertIn("Page 3", text)
        self.assertIn(f"Page 1 of {pages}", text)

    def test_paper_analysis_all_insufficient_never_fabricates_content(self) -> None:
        analysis = _make_analysis(all_insufficient=True)
        md = export_paper_analysis_markdown(analysis, source_filename="empty_paper.pdf")
        self.assertIn("No model call (no evidence)", md)
        self.assertEqual(md.count("INSUFFICIENT_EVIDENCE"), 11)
        pdf = export_paper_analysis_pdf(analysis, source_filename="empty_paper.pdf")
        pages, text, _ = _read_pdf_text(pdf)
        self.assertGreaterEqual(pages, 1)
        self.assertIn("empty_paper.pdf", text)

    def test_comparison_matrix_csv_xlsx_pdf_large_and_small(self) -> None:
        analyses = [
            _make_analysis(f"p{i}", f"paper_{i}.pdf", long_text=(i == 1))
            for i in range(1, 6)
        ]
        # Add an unbroken long token to test wrapping and prevent horizontal PDF overflow
        long_token = "X" * 120
        analyses[0] = replace(
            analyses[0],
            key_results=AnalysisField(
                AnalysisStatus.SUPPORTED,
                f"Metric = 99.1% ($100) {long_token} 3.14 × 10⁻⁴",
                (AnalysisEvidence("E1", _make_result("p1", "paper_1.pdf", 7, "c-long")),),
            ),
        )
        names = {f"p{i}": f"paper_{i}.pdf" for i in range(1, 6)}
        matrix = build_comparison_matrix(analyses, names)

        # CSV checks (no \$ UI escaping, UTF-8-SIG, citations preserved)
        csv_bytes = export_comparison_matrix_csv(matrix)
        rows = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
        self.assertEqual(len(rows), 12)
        self.assertEqual(rows[0][0], "Field")
        self.assertEqual(len(rows[0]), 1 + 5 * 2)
        key_row = next(r for r in rows[1:] if r[0] == "Key results")
        self.assertIn("99.1% ($100)", key_row[1])
        self.assertNotIn(r"\$100", key_row[1])
        self.assertIn("E1 (paper_1.pdf, p. 7, c-long)", key_row[2])

        # XLSX checks (2 sheets, literal string preservation, Unicode, page numbers)
        xlsx_bytes = export_comparison_matrix_xlsx(matrix)
        wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), data_only=False)
        self.assertEqual(wb.sheetnames, ["Comparison Matrix", "Evidence & Citations"])
        ws_m = wb["Comparison Matrix"]
        self.assertEqual(ws_m.max_row, 12)
        self.assertEqual(ws_m.max_column, 6)
        ws_ev = wb["Evidence & Citations"]
        self.assertGreater(ws_ev.max_row, 12)
        found_c_long = False
        for row in ws_ev.iter_rows(min_row=2, values_only=True):
            if row[8] == "c-long":
                found_c_long = True
                self.assertEqual(row[7], 7)
                self.assertIn("3.14 × 10⁻⁴", row[4])
        self.assertTrue(found_c_long)

        # PDF checks (landscape, multi-page, wraps long tokens, includes provenance)
        pdf_bytes = export_comparison_matrix_pdf(matrix)
        pages, pdf_text, rects = _read_pdf_text(pdf_bytes)
        self.assertGreaterEqual(pages, 2)
        self.assertGreater(rects[0].width, rects[0].height)
        self.assertIn("99.1% ($100)", pdf_text)
        self.assertIn("c-long", pdf_text)
        self.assertIn("Field-by-field evidence & citations", pdf_text)

        # Markdown check
        md = export_comparison_matrix_markdown(matrix)
        self.assertIn("| Field | paper_1.pdf (p1)", md)
        self.assertIn("3.14 × 10⁻⁴", md)

    def test_single_qa_answer_and_evidence_exports(self) -> None:
        r1 = _make_result("p1", "one.pdf", 2, "c1", "Text <script>alert(1)</script> α ± 0.1", 0.11, 1)
        r2 = _make_result("p2", "two.pdf", 5, "c2", "Result = 2.5e-6", 0.25, 2)
        qa = GenerationResult(
            question="What is the accuracy?",
            answer="## Summary\n- Accuracy is **94.2%** [E1]\n- Secondary metric `2.5e-6` [E2]\n\n| Metric | Value |\n| --- | --- |\n| F1 | 0.91 |",
            model="qwen/qwen3.8-27b",
            provider="groq",
            evidence=(r1, r2),
        )
        md = export_qa_answer_markdown(qa)
        self.assertIn("What is the accuracy?", md)
        self.assertIn("[E1]", md)
        self.assertIn("**Page**: 2", md)

        pdf = export_qa_answer_pdf(qa)
        pages, text, _ = _read_pdf_text(pdf)
        self.assertGreaterEqual(pages, 1)
        self.assertIn("Accuracy is 94.2% [E1]", text)
        self.assertIn("<script>alert(1)</script>", text)
        self.assertIn("F1", text)
        self.assertIn("0.91", text)

        ev_csv = export_evidence_csv([
            r1,
            r2,
            _make_result("p3", "three.pdf", 1, "c3", "=CMD('calc')", 0.3, 3),
            _make_result("p4", "four.pdf", 1, "c4", "-0.0045", 0.4, 4),
        ])
        ev_rows = list(csv.reader(io.StringIO(ev_csv.decode("utf-8-sig"))))
        self.assertEqual(len(ev_rows), 5)
        self.assertEqual(ev_rows[1][0], "E1")
        self.assertEqual(ev_rows[2][5], "5")
        self.assertEqual(ev_rows[3][8], "'=CMD('calc')")
        self.assertEqual(ev_rows[4][8], "-0.0045")

        empty_qa = GenerationResult("Q?", INSUFFICIENT_EVIDENCE, None, None, ())
        empty_pdf = export_qa_answer_pdf(empty_qa)
        _, empty_text, _ = _read_pdf_text(empty_pdf)
        self.assertIn(INSUFFICIENT_EVIDENCE, empty_text)

    def test_cross_paper_and_consensus_synthesis_exports(self) -> None:
        r1 = _make_result("p1", "one.pdf", 4, "c1", "Method A uses 10⁻³ lr.", 0.1, 1)
        r2 = _make_result("p2", "two.pdf", 8, "c2", "Method B uses SGD with μ = 0.9.", 0.2, 1)
        pool = CrossPaperPool(
            question="Compare optimizers",
            papers=(
                PaperCandidates("p1", (r1,), filtered_candidate_count=1),
                PaperCandidates("p2", (r2,), filtered_candidate_count=0),
            ),
            evidence=(r1, r2),
        )
        response = CrossPaperResponse(aspects=[
            ComparisonAspect(
                aspect="Optimizer",
                sides=[
                    PaperSide(paper_id="P1", claim="Uses 10⁻³ lr.", evidence=[EvidenceRef(evidence_id="E1", anchor=None)]),
                    PaperSide(paper_id="P2", claim="Uses SGD with μ = 0.9.", evidence=[EvidenceRef(evidence_id="E2", anchor=None)]),
                ],
            )
        ])
        decisions = (
            VerificationDecision(
                claim_key="0:p1",
                status=VerificationStatus.SUPPORTED,
                reason="Supported.",
            ),
            VerificationDecision(
                claim_key="0:p2",
                status=VerificationStatus.UNSUPPORTED,
                reason="Not supported.",
            ),
        )
        cp_result = CrossPaperGenerationResult(
            question="Compare optimizers",
            answer="Optimizer\n\nPaper one.pdf \\(p1\\): Uses 10⁻³ lr. [E1]\n\nThe claim for Paper two.pdf \\(p2\\) was withheld.",
            model="qwen3:4b",
            provider="ollama",
            evidence=(r1, r2),
            response=response,
            decisions=decisions,
        )
        cp_md = export_cross_paper_markdown(cp_result, pool)
        self.assertIn("Paper Positions and Verification", cp_md)
        self.assertIn("`UNSUPPORTED`", cp_md)
        cp_pdf = export_cross_paper_pdf(cp_result, pool)
        _, cp_text, _ = _read_pdf_text(cp_pdf)
        self.assertIn("Paper one.pdf (p1):", cp_text)
        self.assertNotIn(r"\(p1\)", cp_text)
        self.assertIn("UNSUPPORTED", cp_text)
        cp_csv = export_cross_paper_csv(cp_result, pool)
        cp_rows = list(csv.reader(io.StringIO(cp_csv.decode("utf-8-sig"))))
        self.assertEqual(len(cp_rows), 3)

        # Consensus & disagreement synthesis
        syn = SynthesisResult(
            pool=pool,
            findings=(
                SynthesisFinding(
                    aspect="Optimizer",
                    classification=Classification.POTENTIAL_DISAGREEMENT,
                    summary="Selected papers report different findings on this topic.",
                    positions=(
                        PaperPosition("p1", "one.pdf", "Uses 10⁻³ lr.", ("E1",), VerificationStatus.SUPPORTED),
                        PaperPosition("p2", "two.pdf", "Uses SGD with μ = 0.9.", ("E2",), VerificationStatus.SUPPORTED),
                    ),
                    context_note="Reported contexts may differ in: dataset.",
                ),
            ),
            provider="ollama",
            model="qwen3:4b",
        )
        syn_md = export_synthesis_markdown(syn)
        self.assertIn("Potential disagreement · Optimizer", syn_md)
        self.assertIn("Reported contexts may differ in: dataset.", syn_md)
        syn_pdf = export_synthesis_pdf(syn)
        _, syn_text, _ = _read_pdf_text(syn_pdf)
        self.assertIn("Potential disagreement", syn_text)
        self.assertIn("Page 8", syn_text)
        syn_csv = export_synthesis_csv(syn)
        syn_rows = list(csv.reader(io.StringIO(syn_csv.decode("utf-8-sig"))))
        self.assertEqual(len(syn_rows), 3)

    def test_session_bundle_empty_and_populated(self) -> None:
        empty_bundle = SessionExportBundle()
        self.assertFalse(empty_bundle.has_generated_outputs())
        with self.assertRaises(ValueError):
            export_session_report_markdown(empty_bundle)
        with self.assertRaises(ValueError):
            export_session_report_pdf(empty_bundle)

        chunks = [TextChunk("p1", "one.pdf", 1, "c1", "Sample chunk α")]
        csv_passages = export_indexed_passages_csv(chunks)
        p_rows = list(csv.reader(io.StringIO(csv_passages.decode("utf-8-sig"))))
        self.assertEqual(len(p_rows), 2)
        self.assertEqual(p_rows[1][4], "Sample chunk α")

        a1 = _make_analysis("p1", "one.pdf")
        a2 = _make_analysis("p2", "two.pdf")
        matrix = build_comparison_matrix([a1, a2], {"p1": "one.pdf", "p2": "two.pdf"})
        bundle = SessionExportBundle(
            pages=[PageText("p1", "one.pdf", 1, "text"), PageText("p2", "two.pdf", 1, "text")],
            chunks=chunks,
            paper_analyses=[a1, a2],
            comparison_matrix=matrix,
            qa_result=GenerationResult("Q", "Ans [E1]", "qwen3:4b", "ollama", (_make_result("p1", "one.pdf"),)),
        )
        self.assertTrue(bundle.has_generated_outputs())
        md = export_session_report_markdown(bundle)
        self.assertIn("# ScholarLens Session Research Report", md)
        self.assertIn("Paper Analysis: one.pdf", md)
        self.assertIn("Comparative Synthesis Matrix", md)
        pdf = export_session_report_pdf(bundle)
        pages, text, rects = _read_pdf_text(pdf)
        self.assertGreaterEqual(pages, 2)
        self.assertGreater(rects[0].width, rects[0].height)
        self.assertIn("ScholarLens session research report", text)


class AppExportUITests(unittest.TestCase):
    def _run_app_with_two_papers(self) -> tuple[AppTest, object]:
        results = [RetrievalResult(1, "paper-1", "paper.pdf", 1, "chunk-1", "Evidence α 10⁻⁴", 0.2)]
        other_res = replace(results[0], paper_id="other-2", source_filename="other.pdf", chunk_id="other-chunk-1")
        upload1 = type("U", (), {"name": "paper.pdf", "getvalue": lambda self: b"pdf1"})()
        upload2 = type("U", (), {"name": "other.pdf", "getvalue": lambda self: b"pdf2"})()

        def script() -> None:
            from scholarlens.app import main
            main()

        active_paper = {"id": None}

        def query_paper(paper_id, _query, **_kwargs):
            active_paper["id"] = paper_id
            return [other_res] if paper_id == "other-2" else results

        def fake_http(*args, **kwargs):
            payload = json.loads(args[0].data)
            if "format" in payload and isinstance(payload["format"], dict):
                req = payload["format"].get("required", [])
                if req:
                    resp = {
                        field: {"status": "supported", "value": f"{field} value", "evidence_ids": ["E1"]}
                        for field in req
                    }
                    return BytesIO(json.dumps({"done": True, "message": {"content": json.dumps(resp)}}).encode())
            return BytesIO(b'{"done": true, "message": {"content": "Answer [E1]"}}')

        env_patch = patch.dict("os.environ", {"SCHOLARLENS_LLM_PROVIDER": "ollama"})
        up_patch = patch("scholarlens.app.st.file_uploader", return_value=[upload1, upload2])
        ext_patch = patch(
            "scholarlens.app.extract_pdf_pages",
            side_effect=lambda data, source_filename, paper_id: [PageText(paper_id, source_filename, 1, "Evidence")],
        )
        emb_patch = patch("scholarlens.app._load_embedder")
        ret_patch = patch("scholarlens.app.SemanticRetriever")
        http_patch = patch("scholarlens.generation.urlopen", side_effect=fake_http)

        started = [p.start() for p in (env_patch, up_patch, ext_patch, emb_patch, ret_patch, http_patch)]
        for p in (env_patch, up_patch, ext_patch, emb_patch, ret_patch, http_patch):
            self.addCleanup(p.stop)

        retriever_inst = started[4].return_value
        retriever_inst.query.return_value = results
        retriever_inst.query_paper.side_effect = query_paper

        app = AppTest.from_function(script).run()
        return app, started[5]

    def test_overview_disables_session_report_before_generation_and_enables_after(self) -> None:
        app, _ = self._run_app_with_two_papers()
        self.assertFalse(app.exception)
        # In Overview right after indexing: passages CSV enabled, session report disabled
        self.assertFalse(app.get_by_key("overview-export-passages-csv").disabled)
        self.assertTrue(app.get_by_key("overview-export-session-pdf").disabled)
        self.assertTrue(app.get_by_key("overview-export-session-md").disabled)

        # Run a Paper analysis
        app.radio(key="workspace-section").set_value("Paper analysis").run()
        next(b for b in app.button if b.label == "Analyze selected paper").click().run()
        self.assertFalse(app.exception)
        dl_pdf = app.get_by_key("analysis-export-pdf")
        dl_md = app.get_by_key("analysis-export-md")
        self.assertFalse(dl_pdf.disabled)
        self.assertFalse(dl_md.disabled)
        self.assertTrue(dl_pdf.proto.ignore_rerun)
        self.assertTrue(dl_pdf.proto.deferred_file_id)

        # Switch paper (which clears analysis_result) -> analysis export hidden, but Overview still exports cached analysis!
        app.selectbox(key="analysis-paper").select("other-2").run()
        with self.assertRaises(KeyError):
            app.get_by_key("analysis-export-pdf")
        app.radio(key="workspace-section").set_value("Overview").run()
        self.assertFalse(app.get_by_key("overview-export-session-pdf").disabled)
        self.assertFalse(app.get_by_key("overview-export-session-md").disabled)

    def test_comparison_and_qa_export_controls_exist_only_with_content(self) -> None:
        app, _ = self._run_app_with_two_papers()

        # Ask papers: retrieve only -> evidence export present, answer export absent
        app.radio(key="workspace-section").set_value("Ask papers").run()
        with self.assertRaises(KeyError):
            app.get_by_key("qa-export-pdf")
        app.text_input(key="single-query").set_value("What is shown?").run()
        next(b for b in app.button if b.label == "Retrieve evidence").click().run()
        self.assertFalse(app.get_by_key("single-retrieval-export-csv").disabled)
        with self.assertRaises(KeyError):
            app.get_by_key("qa-export-pdf")

        # Generate answer -> answer export present
        next(b for b in app.button if b.label == "Generate answer").click().run()
        self.assertFalse(app.get_by_key("qa-export-pdf").disabled)
        self.assertFalse(app.get_by_key("qa-export-md").disabled)

        # Comparison: analyze and build matrix -> XLSX, CSV, PDF export present
        app.radio(key="workspace-section").set_value("Comparison").run()
        with self.assertRaises(KeyError):
            app.get_by_key("comparison-export-xlsx")
        app.multiselect(key="comparison-paper-selection").set_value(["paper-1", "other-2"]).run()
        next(b for b in app.button if b.label == "Analyze selected papers").click().run()
        next(b for b in app.button if b.label == "Build / show comparison matrix").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.get_by_key("comparison-export-xlsx").disabled)
        self.assertFalse(app.get_by_key("comparison-export-csv").disabled)
        self.assertFalse(app.get_by_key("comparison-export-pdf").disabled)

        # Cross-paper Q&A: export controls appear only after synthesis
        app.radio(key="workspace-section").set_value("Ask papers").run()
        with self.assertRaises(KeyError):
            app.get_by_key("cross-paper-export-pdf")
        app.multiselect(key="cross-paper-selection").set_value(["paper-1", "other-2"]).run()
        app.text_input(key="cross-paper-question").set_value("Compare methods").run()
        cp_json = json.dumps({
            "aspects": [{
                "aspect": "Methods",
                "sides": [
                    {"paper_id": "P1", "claim": "Uses method A", "evidence": [{"evidence_id": "E1", "anchor": None}]},
                    {"paper_id": "P2", "claim": "Uses method B", "evidence": [{"evidence_id": "E2", "anchor": None}]},
                ],
            }]
        })
        with patch("scholarlens.cross_paper.generate_chat", return_value=cp_json), patch(
            "scholarlens.cross_paper.verify_claims",
            side_effect=lambda claims, cfg, **kw: {
                c.claim_key: VerificationDecision(
                    claim_key=c.claim_key,
                    status=VerificationStatus.SUPPORTED,
                    reason="Verified.",
                )
                for c in claims
            },
        ):
            next(b for b in app.button if b.label == "Ask across selected papers").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.get_by_key("cross-paper-export-pdf").disabled)
        self.assertFalse(app.get_by_key("cross-paper-export-md").disabled)
        self.assertFalse(app.get_by_key("cross-paper-export-csv").disabled)
        self.assertFalse(app.get_by_key("cross-paper-evidence-export-csv").disabled)

        # Consensus & disagreement: export controls appear only after synthesis
        app.radio(key="workspace-section").set_value("Consensus & disagreement").run()
        with self.assertRaises(KeyError):
            app.get_by_key("synthesis-export-pdf")
        app.multiselect(key="synthesis-paper-selection").set_value(["paper-1", "other-2"]).run()
        app.text_input(key="synthesis-topic").set_value("Compare methods").run()
        syn_json = json.dumps({
            "findings": [{
                "aspect": "Methods",
                "classification": "CONSENSUS",
                "context_differences": [],
                "sides": [
                    {"paper_id": "P1", "claim": "Method A", "evidence": [{"evidence_id": "E1", "anchor": None}]},
                    {"paper_id": "P2", "claim": "Method A", "evidence": [{"evidence_id": "E2", "anchor": None}]},
                ],
            }]
        })
        with patch("scholarlens.synthesis.generate_chat", return_value=syn_json), patch(
            "scholarlens.synthesis.verify_claims",
            side_effect=lambda claims, cfg, **kw: {
                c.claim_key: VerificationDecision(
                    claim_key=c.claim_key,
                    status=VerificationStatus.SUPPORTED,
                    reason="Verified.",
                )
                for c in claims
            },
        ):
            next(b for b in app.button if b.label == "Analyze consensus & disagreement").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.get_by_key("synthesis-export-pdf").disabled)
        self.assertFalse(app.get_by_key("synthesis-export-md").disabled)
        self.assertFalse(app.get_by_key("synthesis-export-csv").disabled)


if __name__ == "__main__":
    unittest.main()
