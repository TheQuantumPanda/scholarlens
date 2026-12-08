from __future__ import annotations

import json
import unittest
from io import BytesIO
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from scholarlens.export import export_qa_answer_pdf
from scholarlens.generation import MultimodalGenerationResult
from scholarlens.models import PageText, RetrievalResult
from scholarlens.ui import (
    escape_currency_dollars,
    normalize_markdown_for_display,
    normalize_markdown_tables,
)


def _app_script() -> None:
    from scholarlens.app import main

    main()


class MarkdownTableNormalizationTests(unittest.TestCase):
    def test_adds_blank_lines_normalizes_separators_and_cleans_br_tags(self) -> None:
        raw = (
            "Summary below:\n"
            "| Metric | Value | Notes |\n"
            "-|-:|:-:\n"
            "| Accuracy | 92.5% | First line<br>Second line [E1] [V1] |\n"
            "| Alpha | α = 0.05 | 1.23 × 10⁻⁴ ± 0.01 |\n"
            "Following paragraph."
        )
        normalized = normalize_markdown_tables(raw)
        lines = normalized.splitlines()
        self.assertEqual(lines[0], "Summary below:")
        self.assertEqual(lines[1], "")
        self.assertEqual(lines[2], "| Metric | Value | Notes |")
        self.assertEqual(lines[3], "| --- | ---: | :---: |")
        self.assertIn("First line; Second line [E1] [V1]", lines[4])
        self.assertNotIn("<br>", normalized)
        self.assertIn("α = 0.05", normalized)
        self.assertIn("1.23 × 10⁻⁴ ± 0.01", normalized)
        self.assertEqual(lines[6], "")
        self.assertEqual(lines[7], "Following paragraph.")

    def test_normalizes_jagged_rows_and_preserves_escaped_pipes(self) -> None:
        raw = (
            "| A | B | C |\n"
            "| --- | --- | --- |\n"
            "| only_a |\n"
            r"| x \| y | 10 | 20 | extra |"
        )
        normalized = normalize_markdown_tables(raw)
        lines = normalized.splitlines()
        self.assertEqual(lines[2], "| only_a |  |  |")
        self.assertEqual(lines[3], r"| x \| y | 10 | 20 extra |")

    def test_preserves_code_fences_and_malformed_prose_without_separator(self) -> None:
        raw = (
            "Regular prose with | pipe | symbols.\n\n"
            "```markdown\n"
            "| Keep | Unchanged |\n"
            "-|-\n"
            "| 1 | 2<br>3 |\n"
            "```\n"
        )
        self.assertEqual(normalize_markdown_tables(raw), raw)

    def test_plain_responses_without_tables_are_unchanged(self) -> None:
        plain = "No structured table here, only citation [E1] and α ≤ 0.05."
        self.assertEqual(normalize_markdown_for_display(plain), plain)


class CurrencyDollarEscapingTests(unittest.TestCase):
    def test_escapes_currency_ranges_while_preserving_math_and_code(self) -> None:
        raw = (
            "Hardware cost is $100 to $200 (mean $150.25), while `price=$50` stays code.\n"
            "Significant at $\\alpha = 0.05$ and p < 0.001.\n"
            "Already escaped \\$300 remains single-escaped.\n"
            "```\n"
            "cost = $999\n"
            "```\n"
        )
        escaped = escape_currency_dollars(raw)
        self.assertIn(r"\$100 to \$200 (mean \$150.25)", escaped)
        self.assertIn("`price=$50`", escaped)
        self.assertIn(r"$\alpha = 0.05$", escaped)
        self.assertIn(r"\$300 remains single-escaped.", escaped)
        self.assertIn("cost = $999", escaped)

    def test_combined_display_normalizer_handles_tables_with_currency_and_citations(self) -> None:
        raw = (
            "Costs:\n"
            "| Plan | Cost | Note |\n"
            "-|-|-\n"
            "| Base | $100 to $200 | p ≤ 1.2 × 10⁻⁴<br>Confirmed [E1] [V2] |"
        )
        out = normalize_markdown_for_display(raw)
        self.assertIn(r"| Base | \$100 to \$200 | p ≤ 1.2 × 10⁻⁴; Confirmed [E1] [V2] |", out)


class QATableExportAndAppRenderTests(unittest.TestCase):
    def test_export_qa_answer_pdf_handles_compact_table_without_literal_backslashes(self) -> None:
        generated = MultimodalGenerationResult(
            question="Compare model costs and F1 scores",
            answer=(
                "Results:\n"
                "| Model | Cost | F1 |\n"
                "-|-|-\n"
                "| NetA | $100 to $200 | 92.5%<br>α=0.05 [E1] [V1] |"
            ),
            provider="groq",
            model="qwen/qwen3.8-27b",
            evidence=(RetrievalResult(1, "p1", "paper.pdf", 5, "c1", "Table I F1 92.5%", 0.1),),
            visual_evidence=(RetrievalResult(2, "p1", "paper.pdf", 5, "v1", "[Rendered PDF page 5]", 0.12, content_type="page_image"),),
            used_vision=True,
        )
        pdf_bytes = export_qa_answer_pdf(generated)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))

    def test_app_renders_normalized_qa_table_without_exception(self) -> None:
        answer_md = (
            "Summary:\n"
            "| Metric | Result | Cost |\n"
            "-|-|-\n"
            "| Validation F1 | 92.5% ± 0.3%<br>p < 0.001 [E1] | $100 to $200 |"
        )
        payload = json.dumps({"done": True, "message": {"content": answer_md}}).encode("utf-8")
        upload = Mock(name="upload")
        upload.name = "paper.pdf"
        upload.getvalue.return_value = b"fake pdf"
        result = RetrievalResult(1, "paper", "paper.pdf", 5, "chunk-1", "F1 92.5%", 0.1)

        with (
            patch.dict("os.environ", {"SCHOLARLENS_LLM_PROVIDER": "ollama"}),
            patch("scholarlens.app.st.file_uploader", return_value=[upload]),
            patch(
                "scholarlens.app.extract_pdf_pages",
                return_value=[PageText("paper", "paper.pdf", 5, "F1 92.5%")],
            ),
            patch("scholarlens.app._load_embedder"),
            patch("scholarlens.app.SemanticRetriever") as retriever_cls,
            patch("scholarlens.generation.urlopen", side_effect=lambda *a, **kw: BytesIO(payload)),
        ):
            retriever_cls.return_value.query.return_value = [result]
            app = AppTest.from_function(_app_script).run()
            app.radio(key="workspace-section").set_value("Ask papers").run()
            app.text_input(key="single-query").set_value("What is the F1 score?").run()
            next(b for b in app.button if b.label == "Ask question").click().run()
            self.assertFalse(app.exception)
            rendered = "\n".join(m.value for m in app.markdown)
            self.assertIn(r"\$100 to \$200", rendered)
            self.assertIn("92.5% ± 0.3%; p < 0.001 [E1]", rendered)
            self.assertIn("| --- | --- | --- |", rendered)
            self.assertNotIn("<br>", rendered)


if __name__ == "__main__":
    unittest.main()
