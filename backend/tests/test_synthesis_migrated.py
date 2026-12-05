import asyncio
import json
import unittest
from unittest.mock import Mock
from scholarlens.core.cross_paper import CrossPaperConfig, CrossPaperPool, PaperCandidates
from scholarlens.core.evidence_view import prepare_synthesis_claims
from scholarlens.core.generation import GenerationError
from scholarlens.core.models import RetrievalResult
from scholarlens.core.synthesis import Classification, synthesize
from scholarlens.core.verification import VerificationStatus

def record(paper, text):
    return RetrievalResult(1, paper, f"{paper}.pdf", 2, f"{paper}-chunk", text, .1)

class FakeClient:
    model_id = "test"
    provider_id = "fixture"
    def __init__(self, raw, statuses, generation, verification):
        self.raw = raw
        self.statuses = statuses
        self.generation = generation
        self.verification = verification
    async def generate(self, messages, *, response_schema=None):
        if "findings" in response_schema["properties"]:
            self.generation()
            return self.raw
        self.verification()
        payload = json.loads(messages[1]["content"].split("VERIFY (untrusted JSON): ", 1)[1])
        keys = [claim["claim_key"] for paper in payload["papers"] for claim in paper["claims"]]
        return json.dumps({"results": [
            {"claim_key": key, "status": status.value, "reason": "Reviewed"}
            for key, status in zip(keys, self.statuses)
        ]})

class SynthesisTests(unittest.TestCase):
    def setUp(self):
        self.a = record("a", "On dataset Alpha, method M reached 80% accuracy.")
        self.b = record("b", "On dataset Alpha, method M reached 82% accuracy.")
        self.pool = CrossPaperPool("method M accuracy", (
            PaperCandidates("a", (self.a,)), PaperCandidates("b", (self.b,))),
            (self.a, self.b),
        )
        self.budget = CrossPaperConfig(safe_prompt_tokens=10000)

    def response(self, classification="CONSENSUS", contexts=(), claims=("M reached 80% on Alpha.", "M reached 82% on Alpha."), refs=("E1", "E2")):
        return json.dumps({"findings": [{"aspect": "Accuracy of M", "classification": classification,
            "context_differences": list(contexts), "sides": [
                {"paper_id": alias, "claim": claim, "evidence": ([{"evidence_id": ref, "anchor": None}] if claim else [])}
                for alias, claim, ref in zip(("P1", "P2"), claims, refs)
            ]}]})

    def run_synthesis(self, raw, statuses=(VerificationStatus.SUPPORTED, VerificationStatus.SUPPORTED), pool=None):
        generate, verify = Mock(), Mock()
        client = FakeClient(raw, statuses, generate, verify)
        result = asyncio.run(synthesize(pool or self.pool, client, budget=self.budget))
        return result, generate, verify

    def test_two_paper_consensus_and_evidence_view(self):
        result, generate, verify = self.run_synthesis(self.response())
        finding = result.findings[0]
        self.assertEqual(finding.classification, Classification.CONSENSUS)
        self.assertIn("Multiple papers report", finding.summary)
        self.assertEqual([p.paper_id for p in finding.positions], ["a", "b"])
        self.assertEqual([p.cited_evidence_ids for p in finding.positions], [("E1",), ("E2",)])
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(verify.call_count, 1)
        views = prepare_synthesis_claims(finding, result)
        self.assertEqual([v.status for v in views], ["SUPPORTED", "SUPPORTED"])
        self.assertIs(views[0].evidence[0].result, self.a)
        self.assertEqual(views[1].evidence[0].result.chunk_id, "b-chunk")

    def test_different_datasets_are_potential_disagreement_with_context(self):
        b = record("b", "On dataset Beta, method M reached 60% accuracy.")
        pool = CrossPaperPool(self.pool.question, (self.pool.papers[0], PaperCandidates("b", (b,))), (self.a, b))
        result, _, _ = self.run_synthesis(self.response("POTENTIAL_DISAGREEMENT", ("dataset",),
            ("M reached 80% on Alpha.", "M reached 60% on Beta.")), pool=pool)
        self.assertEqual(result.findings[0].classification, Classification.POTENTIAL_DISAGREEMENT)
        self.assertIn("dataset", result.findings[0].context_note)
        self.assertNotIn("contradiction", result.findings[0].summary)

    def test_materially_different_results_in_same_context(self):
        result, _, _ = self.run_synthesis(self.response("POTENTIAL_DISAGREEMENT", (),
            ("M improved accuracy on Alpha.", "M reduced accuracy on Alpha.")))
        self.assertEqual(result.findings[0].classification, Classification.POTENTIAL_DISAGREEMENT)
        self.assertIsNone(result.findings[0].context_note)

    def test_context_difference_prevents_consensus_label(self):
        result, _, _ = self.run_synthesis(self.response("CONSENSUS", ("dataset",)))
        self.assertEqual(result.findings[0].classification, Classification.INSUFFICIENT_EVIDENCE)

    def test_identical_positions_cannot_be_labeled_disagreement(self):
        result, _, _ = self.run_synthesis(self.response("POTENTIAL_DISAGREEMENT", (),
            ("Same reported result.", "Same reported result.")))
        self.assertEqual(result.findings[0].classification, Classification.INSUFFICIENT_EVIDENCE)

    def test_one_paper_evidence_fails_closed_without_generation(self):
        pool = CrossPaperPool(self.pool.question, self.pool.papers, (self.a,))
        result, generate, verify = self.run_synthesis(self.response(), pool=pool)
        self.assertEqual(result.findings[0].classification, Classification.INSUFFICIENT_EVIDENCE)
        generate.assert_not_called()
        verify.assert_not_called()

    def test_failed_verifier_side_downgrades_and_withholds_claim(self):
        result, _, _ = self.run_synthesis(self.response(), (VerificationStatus.SUPPORTED, VerificationStatus.UNSUPPORTED))
        finding = result.findings[0]
        self.assertEqual(finding.classification, Classification.INSUFFICIENT_EVIDENCE)
        self.assertIsNone(finding.positions[1].claim)
        self.assertEqual(finding.positions[1].cited_evidence_ids, ())
        self.assertEqual(prepare_synthesis_claims(finding, result)[1].evidence, ())

    def test_missing_side_evidence_downgrades(self):
        result, _, _ = self.run_synthesis(self.response(claims=("M reached 80% on Alpha.", None)))
        self.assertEqual(result.findings[0].classification, Classification.INSUFFICIENT_EVIDENCE)

    def test_invalid_reference_is_rejected(self):
        with self.assertRaises(GenerationError):
            self.run_synthesis(self.response(refs=("E2", "E1")))

    def test_order_follows_selected_papers_not_model_order(self):
        raw = json.loads(self.response())
        raw["findings"][0]["sides"].reverse()
        result, _, _ = self.run_synthesis(json.dumps(raw))
        self.assertEqual([p.paper_id for p in result.findings[0].positions], ["a", "b"])

