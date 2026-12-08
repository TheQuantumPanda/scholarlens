import json
import unittest
from io import BytesIO
from unittest.mock import patch

import pymupdf
from streamlit.testing.v1 import AppTest

from scholarlens.embeddings import EmbeddingConfig
from scholarlens.export import export_qa_answer_markdown, export_qa_answer_pdf
from scholarlens.generation import (
    GenerationError,
    GenerationResult,
    GroqConfig,
    OllamaConfig,
    build_multimodal_messages,
    generate_multimodal_answer,
)
from scholarlens.models import PageVisual, RetrievalResult, TextChunk
from scholarlens.pdf import render_pdf_page_image, render_pdf_pages
from scholarlens.retrieval import MultimodalRetriever, SemanticRetriever


def _make_sample_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page1 = doc.new_page(width=600, height=800)
    page1.insert_text((72, 72), "Introduction to Transformer Attention Mechanisms.")
    page2 = doc.new_page(width=600, height=800)
    page2.insert_text((72, 72), "Figure 2: System Architecture Diagram and Accuracy Table.")
    page2.draw_rect(pymupdf.Rect(72, 120, 420, 320), color=(0.1, 0.3, 0.7), width=2)
    return doc.tobytes()


class _FakeMultimodalEmbedder:
    backend_name = "qwen"
    model_name = "Qwen/Qwen3-VL-Embedding-2B"
    resolved_revision = "test-rev"
    embedding_dimensions = 4

    def embed_documents(self, texts):
        return [[0.9, 0.1, 0.0, 0.0] if "Transformer" in t else [0.1, 0.9, 0.0, 0.0] for t in texts]

    def embed_images(self, images, captions=None):
        out = []
        for idx, _ in enumerate(images):
            if idx == 1:
                out.append([0.0, 0.1, 0.99, 0.0])  # page 2 visual diagram vector
            else:
                out.append([0.6, 0.0, 0.2, 0.0])
        return out

    def embed_query(self, text):
        if "diagram" in text.lower() or "figure" in text.lower():
            return [0.0, 0.1, 0.99, 0.0]
        return [0.9, 0.1, 0.0, 0.0]


class _FakeBGEEmbedder:
    backend_name = "bge"
    embedding_dimensions = 3

    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]


class MultimodalUnitTests(unittest.TestCase):
    def test_embedding_config_defaults_and_env_overrides(self) -> None:
        cfg = EmbeddingConfig.from_env()
        self.assertEqual(cfg.backend, "bge")
        with patch.dict(
            "os.environ",
            {
                "SCHOLARLENS_EMBEDDING_BACKEND": "qwen",
                "SCHOLARLENS_QWEN_QUANTIZATION": "4bit",
                "SCHOLARLENS_QWEN_MAX_PIXELS": "262144",
            },
        ):
            q_cfg = EmbeddingConfig.from_env()
            self.assertEqual(q_cfg.backend, "qwen")
            self.assertEqual(q_cfg.quantization, "4bit")
            self.assertEqual(q_cfg.max_pixels, 262144)

    def test_render_pdf_pages_and_single_vqa_page_preserve_provenance(self) -> None:
        pdf_bytes = _make_sample_pdf_bytes()
        visuals = render_pdf_pages(
            pdf_bytes, "demo.pdf", paper_id="demo-1", dpi=120, max_dimension=400,
        )
        self.assertEqual(len(visuals), 2)
        self.assertEqual(visuals[0].visual_id, "demo-1:visual:p1")
        self.assertEqual(visuals[1].page_number, 2)
        self.assertEqual(visuals[1].source_filename, "demo.pdf")
        self.assertLessEqual(max(visuals[0].width, visuals[0].height), 400)
        self.assertTrue(visuals[0].image_bytes.startswith(b"\x89PNG"))

        hi_res = render_pdf_page_image(pdf_bytes, 2, dpi=180, max_dimension=1800)
        self.assertTrue(hi_res.startswith(b"\x89PNG"))
        self.assertGreater(len(hi_res), len(visuals[1].image_bytes))

    def test_multimodal_retriever_rejects_bge_and_isolates_text_vs_visual(self) -> None:
        with self.assertRaises(ValueError):
            MultimodalRetriever(_FakeBGEEmbedder())  # type: ignore[arg-type]

        embedder = _FakeMultimodalEmbedder()
        retriever = MultimodalRetriever(embedder)
        chunks = [
            TextChunk("p1", "demo.pdf", 1, "c1", "Transformer attention equations."),
            TextChunk("p1", "demo.pdf", 2, "c2", "Experimental benchmark summary."),
        ]
        visuals = render_pdf_pages(_make_sample_pdf_bytes(), "demo.pdf", paper_id="p1", dpi=72)
        added_t, added_v = retriever.index_multimodal(chunks, visuals)
        self.assertEqual((added_t, added_v), (2, 2))
        self.assertEqual(retriever.index_multimodal(chunks, visuals), (0, 0))
        self.assertEqual(retriever.counts(), {"total": 4, "text": 2, "page_image": 2})

        vis_results = retriever.query("architecture diagram figure", top_k=3)
        self.assertTrue(any(r.content_type == "page_image" and r.page_number == 2 for r in vis_results))
        self.assertTrue(any(r.content_type == "text" for r in vis_results))

        raw_results = retriever.query("architecture diagram figure", top_k=3, balance_modalities=False)
        self.assertEqual(raw_results[0].content_type, "page_image")
        self.assertEqual(raw_results[0].page_number, 2)
        self.assertIsNotNone(raw_results[0].image_bytes)

        scoped = retriever.query_paper("p1", "architecture diagram figure", top_k=4)
        self.assertTrue(all(r.content_type == "text" for r in scoped))
        self.assertEqual(len(scoped), 2)

    def test_groq_multimodal_messages_and_generation_cap_two_images_and_export(self) -> None:
        png = render_pdf_page_image(_make_sample_pdf_bytes(), 2, dpi=120)
        text_r = RetrievalResult(1, "p1", "demo.pdf", 1, "c1", "Transformer attention.", 0.1)
        vis_r1 = RetrievalResult(2, "p1", "demo.pdf", 2, "p1:visual:p2", "Page 2", 0.2, "page_image", png)
        vis_r2 = RetrievalResult(3, "p1", "demo.pdf", 1, "p1:visual:p1", "Page 1", 0.3, "page_image", png)
        vis_r3 = RetrievalResult(4, "p1", "demo.pdf", 3, "p1:visual:p3", "Page 3", 0.4, "page_image", png)

        messages, used = build_multimodal_messages("Explain Fig 2", [text_r], [vis_r1, vis_r2, vis_r3])
        self.assertEqual(len(used), 2)
        content = messages[1]["content"]
        image_parts = [part for part in content if part["type"] == "image_url"]
        self.assertEqual(len(image_parts), 2)
        self.assertTrue(image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertIn("[V1]", content[0]["text"])
        self.assertIn("[E1]", content[0]["text"])

        cfg = GroqConfig(api_key="test-key", model="qwen/qwen3.8-27b")
        with patch(
            "scholarlens.generation.urlopen",
            return_value=BytesIO(
                json.dumps({"choices": [{"message": {"content": "Box diagram [V1] and text [E1]."}}]}).encode()
            ),
        ) as mock_urlopen:
            gen = generate_multimodal_answer("Explain Fig 2", [text_r], [vis_r1, vis_r2, vis_r3], config=cfg)
        self.assertTrue(gen.used_vision)
        self.assertEqual(len(gen.visual_evidence), 2)
        self.assertIsNone(gen.vision_fallback_reason)
        sent_payload = json.loads(mock_urlopen.call_args.args[0].data)
        self.assertEqual(len([p for p in sent_payload["messages"][1]["content"] if p["type"] == "image_url"]), 2)

        # Export preserves visual citations and unverified-visual notice
        md = export_qa_answer_markdown(gen)
        self.assertIn("[V1]", md)
        self.assertIn("not independently verified", md)
        pdf = export_qa_answer_pdf(gen)
        with pymupdf.open(stream=pdf, filetype="pdf") as doc:
            pdf_text = "\n".join(p.get_text() for p in doc)
        self.assertIn("Visual evidence sources", pdf_text)
        self.assertIn("[V1]", pdf_text)

    def test_ollama_never_sends_images_and_groq_falls_back_to_text_on_vision_error(self) -> None:
        png = render_pdf_page_image(_make_sample_pdf_bytes(), 2, dpi=120)
        text_r = RetrievalResult(1, "p1", "demo.pdf", 1, "c1", "Transformer attention.", 0.1)
        vis_r = RetrievalResult(2, "p1", "demo.pdf", 2, "p1:visual:p2", "Page 2", 0.2, "page_image", png)

        ollama_cfg = OllamaConfig()
        with patch(
            "scholarlens.generation.urlopen",
            return_value=BytesIO(b'{"done": true, "message": {"content": "Text-only [E1]."}}'),
        ) as mock_ollama:
            gen = generate_multimodal_answer("Explain", [text_r], [vis_r], config=ollama_cfg)
        self.assertFalse(gen.used_vision)
        self.assertIn("Ollama", gen.vision_fallback_reason or "")
        sent_ollama = json.loads(mock_ollama.call_args.args[0].data)
        self.assertIsInstance(sent_ollama["messages"][1]["content"], str)

        with self.assertRaises(GenerationError):
            generate_multimodal_answer("Explain", [], [vis_r], config=ollama_cfg)

        # Groq unreadable/vision error falls back to text-only when text exists
        groq_cfg = GroqConfig(api_key="test-key", model="qwen/qwen3.8-27b")
        bad_vis = RetrievalResult(2, "p1", "demo.pdf", 2, "p1:visual:p2", "Page 2", 0.2, "page_image", b"not-an-image")
        with patch(
            "scholarlens.generation.urlopen",
            return_value=BytesIO(json.dumps({"choices": [{"message": {"content": "Fallback [E1]."}}]}).encode()),
        ):
            fallback_gen = generate_multimodal_answer("Explain", [text_r], [bad_vis], config=groq_cfg)
        self.assertFalse(fallback_gen.used_vision)
        self.assertIn("Fallback [E1].", fallback_gen.answer)
        self.assertIn("could not be read as PNG or JPEG", fallback_gen.vision_fallback_reason or "")


class MultimodalAppUITests(unittest.TestCase):
    def test_non_destructive_switching_privacy_opt_in_and_groq_vqa(self) -> None:
        pdf_bytes = _make_sample_pdf_bytes()
        upload = type("U", (), {"name": "demo.pdf", "getvalue": lambda self: pdf_bytes})()

        def script() -> None:
            from scholarlens.app import main
            main()

        def fake_http(request, **kwargs):
            payload = json.loads(request.data)
            if "api.groq.com" in request.full_url:
                user_content = payload["messages"][1]["content"]
                if isinstance(user_content, list):
                    return BytesIO(
                        json.dumps({"choices": [{"message": {"content": "Diagram answer [V1] and text [E1]."}}]}).encode()
                    )
                return BytesIO(
                    json.dumps({"choices": [{"message": {"content": "Groq text-only answer [E1]."}}]}).encode()
                )
            return BytesIO(b'{"done": true, "message": {"content": "Ollama text answer [E1]."}}')

        with (
            patch.dict("os.environ", {"SCHOLARLENS_LLM_PROVIDER": "ollama", "GROQ_API_KEY": "fake-groq-key"}),
            patch("scholarlens.app.st.file_uploader", return_value=[upload]),
            patch("scholarlens.app._load_embedder", return_value=_FakeBGEEmbedder()),
            patch("scholarlens.app._load_qwen_embedder", return_value=_FakeMultimodalEmbedder()),
            patch("scholarlens.generation.urlopen", side_effect=fake_http) as mock_http,
        ):
            app = AppTest.from_function(script).run()
            self.assertFalse(app.exception)
            original_bge_ret = app.session_state["retriever"]
            self.assertIsNotNone(original_bge_ret)

            # Switch to Qwen -> BGE index preserved
            app.selectbox(key="embedding-backend").select("qwen").run()
            self.assertFalse(app.exception)
            self.assertIs(app.session_state["retriever"], original_bge_ret)
            self.assertIsNone(app.session_state["qwen_retriever"])

            next(b for b in app.button if b.label == "Build experimental Qwen multimodal index").click().run()
            self.assertFalse(app.exception)
            self.assertIsNotNone(app.session_state["qwen_retriever"])

            # Ollama local-only: no Groq VQA checkbox, images stay local
            app.radio(key="workspace-section").set_value("Ask papers").run()
            with self.assertRaises(KeyError):
                app.get_by_key("enable-groq-vqa")
            app.text_input(key="single-query").set_value("Show architecture diagram figure").run()
            next(b for b in app.button if b.label == "Ask question").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(getattr(app.session_state["generation_result"], "used_vision", False))
            self.assertTrue(any("text-only generation path" in info.value for info in app.info))

            # Switch to Groq -> privacy opt-in defaults to False (no silent image transmission!)
            app.selectbox(key="llm-provider").select("groq").run()
            vqa_toggle = app.checkbox(key="enable-groq-vqa")
            self.assertFalse(vqa_toggle.value)

            # Opt in to Groq visual Q&A -> sends high-res page image and marks [V#] unverified notice
            vqa_toggle.check().run()
            app.text_input(key="single-query").set_value("Show architecture diagram figure").run()
            next(b for b in app.button if b.label == "Ask question").click().run()
            self.assertFalse(app.exception)
            gen = app.session_state["generation_result"]
            self.assertTrue(gen.used_vision)
            self.assertEqual(len(gen.visual_evidence), 2)
            self.assertIn("[V1]", gen.answer)
            self.assertTrue(any("not independently verified" in w.value for w in app.warning))
            last_req_payload = json.loads(mock_http.call_args.args[0].data)
            self.assertIsInstance(last_req_payload["messages"][1]["content"], list)

            # Switch back to BGE -> original BGE index preserved
            app.selectbox(key="embedding-backend").select("bge").run()
            self.assertFalse(app.exception)
            self.assertIs(app.session_state["retriever"], original_bge_ret)


if __name__ == "__main__":
    unittest.main()
