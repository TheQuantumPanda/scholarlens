import asyncio
import json
import unittest
from dataclasses import asdict
from unittest.mock import patch
from scholarlens.core.cross_paper import CrossPaperPool, PaperCandidates, generate_cross_paper_answer as async_generate_cross_paper_answer, INSUFFICIENT_COMPARISON
from scholarlens.core.generation import GenerationError
from scholarlens.core.models import RetrievalResult

def cross_generate_chat(*args, **kwargs):
    raise AssertionError("Generation was not patched")

def verify_generate_chat(*args, **kwargs):
    raise AssertionError("Verification was not patched")

class OllamaConfig:
    provider_id = "fixture"
    model_id = "test"
    def __init__(self, model="test"):
        self.model_id = model
    async def generate(self, messages, *, response_schema=None):
        if "aspects" in response_schema["properties"]:
            return cross_generate_chat(messages, self, response_schema=response_schema)
        return verify_generate_chat(messages, self, response_schema=response_schema)

def generate_cross_paper_answer(pool, config):
    return asyncio.run(async_generate_cross_paper_answer(pool, config))

def verdicts(*pairs):
    return json.dumps({"results": [
        {"claim_key": key, "status": status, "reason": "Evidence review."}
        for key, status in pairs
    ]})

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.records = tuple(RetrievalResult(1, paper, f"{paper}.pdf", index,
                                             f"{paper}-chunk", f"Evidence from {paper}.", .1)
                             for index, paper in enumerate("abc", 1))
        self.pool = CrossPaperPool("Compare", tuple(PaperCandidates(paper, (record,))
                                               for paper, record in zip("abc", self.records)), self.records)
        self.response = {"aspects": [{"aspect": "Methods", "sides": [
            {"paper_id": f"P{index}", "claim": f"Claim from {paper}.", "evidence": [
                {"evidence_id": f"E{index}", "anchor": None}]}
            for index, paper in enumerate("abc", 1)
        ]}]}
        self.config = OllamaConfig(model="test")

    def generate(self, statuses):
        raw = json.dumps(self.response)
        decisions = verdicts(*[(f"0:{paper}", statuses[paper]) for paper in "abc"])
        with patch("test_verification_pipeline.cross_generate_chat", return_value=raw) as generation, \
             patch("test_verification_pipeline.verify_generate_chat", return_value=decisions) as verifier:
            result = generate_cross_paper_answer(self.pool, self.config)
        generation.assert_called_once()
        verifier.assert_called_once()
        return result

    def test_supported_rendering_preserves_provenance(self):
        before = asdict(self.pool)
        result = self.generate({paper: "SUPPORTED" for paper in "abc"})
        self.assertIn("Claim from a. [E1]", result.answer)
        self.assertIn("Claim from b. [E2]", result.answer)
        self.assertIn("Claim from c. [E3]", result.answer)
        self.assertIs(result.evidence, self.pool.evidence)
        self.assertEqual(asdict(self.pool), before)

    def test_unsupported_claim_is_suppressed_without_a_supporting_citation(self):
        result = self.generate({"a": "SUPPORTED", "b": "SUPPORTED", "c": "UNSUPPORTED"})
        self.assertIn("Claim from a. [E1]", result.answer)
        self.assertIn("Claim from b. [E2]", result.answer)
        self.assertIn("claim for Paper c.pdf \\(c\\) was withheld", result.answer)
        self.assertNotIn("Claim from c.", result.answer)
        self.assertNotIn("[E3]", result.answer)

    def test_insufficient_claim_uses_scoped_message(self):
        result = self.generate({"a": "SUPPORTED", "b": "SUPPORTED", "c": "INSUFFICIENT_EVIDENCE"})
        self.assertIn("evidence for Paper c.pdf \\(c\\) is insufficient", result.answer)
        self.assertNotIn("Claim from c.", result.answer)

    def test_no_aspect_with_two_supported_claims_uses_fallback(self):
        result = self.generate({"a": "SUPPORTED", "b": "UNSUPPORTED", "c": "INSUFFICIENT_EVIDENCE"})
        self.assertEqual(result.answer, INSUFFICIENT_COMPARISON)

    def test_generation_abstention_skips_verifier_request(self):
        self.response["aspects"] = []
        with patch("test_verification_pipeline.cross_generate_chat", return_value=json.dumps(self.response)), \
             patch("test_verification_pipeline.verify_generate_chat") as verifier:
            result = generate_cross_paper_answer(self.pool, self.config)
        self.assertEqual(result.answer, INSUFFICIENT_COMPARISON)
        verifier.assert_not_called()

    def test_structural_validation_precedes_verifier_and_missing_citations_fail(self):
        self.response["aspects"][0]["sides"][0]["evidence"] = []
        with patch("test_verification_pipeline.cross_generate_chat", return_value=json.dumps(self.response)), \
             patch("test_verification_pipeline.verify_generate_chat") as verifier:
            with self.assertRaisesRegex(GenerationError, "structured-response validation error"):
                generate_cross_paper_answer(self.pool, self.config)
        verifier.assert_not_called()

    def test_wrong_paper_evidence_never_reaches_verifier(self):
        self.response["aspects"][0]["sides"][0]["evidence"][0]["evidence_id"] = "E2"
        with patch("test_verification_pipeline.cross_generate_chat", return_value=json.dumps(self.response)), \
             patch("test_verification_pipeline.verify_generate_chat") as verifier:
            with self.assertRaisesRegex(GenerationError, "structured-response validation error"):
                generate_cross_paper_answer(self.pool, self.config)
        verifier.assert_not_called()

    def test_verifier_failure_withholds_answer_and_raw_output(self):
        with patch("test_verification_pipeline.cross_generate_chat", return_value=json.dumps(self.response)), \
             patch("test_verification_pipeline.verify_generate_chat", return_value="PRIVATE RAW OUTPUT"):
            with self.assertRaises(GenerationError) as caught:
                generate_cross_paper_answer(self.pool, self.config)
        self.assertEqual(str(caught.exception), "Could not verify this answer.")

    def test_verifier_cannot_add_a_claim_or_replace_provenance(self):
        response = {"results": [
            {"claim_key": f"0:{paper}", "status": "SUPPORTED", "reason": "Good",
             "paper_id": "foreign", "claim": "Invented", "evidence_id": "E999"}
            for paper in "abc"
        ]}
        before = asdict(self.pool)
        with patch("test_verification_pipeline.cross_generate_chat", return_value=json.dumps(self.response)), \
             patch("test_verification_pipeline.verify_generate_chat", return_value=json.dumps(response)):
            with self.assertRaisesRegex(GenerationError, "Could not verify this answer"):
                generate_cross_paper_answer(self.pool, self.config)
        self.assertEqual(asdict(self.pool), before)

