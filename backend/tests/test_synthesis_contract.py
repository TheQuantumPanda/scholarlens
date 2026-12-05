import json
import unittest
from scholarlens.core.cross_paper import CrossPaperPool, PaperCandidates
from scholarlens.core.generation import GenerationError
from scholarlens.core.models import RetrievalResult
from scholarlens.core.synthesis import _validate

def record(paper, text):
    return RetrievalResult(1, paper, f"{paper}.pdf", 2, f"{paper}-chunk", text, .1)

class SynthesisOutputContractTests(unittest.TestCase):
    """The live failure's recorded structure; its raw wording was not retained."""

    def setUp(self):
        records = tuple(record(paper, f"Passage from {paper}.") for paper in "abc")
        self.pool = CrossPaperPool("Retrieval quality", tuple(
            PaperCandidates(paper, (item,)) for paper, item in zip("abc", records)
        ), records)

    def side(self, alias, claim=None, refs=()):
        return {"paper_id": alias, "claim": claim,
                "evidence": [{"evidence_id": eid, "anchor": None} for eid in refs]}

    def finding(self, sides):
        return {"aspect": "Retrieval quality", "classification": "INSUFFICIENT_EVIDENCE",
                "sides": sides, "context_differences": []}

    def validate(self, sides):
        return _validate(json.dumps({"findings": [self.finding(sides)]}), self.pool)

    def test_recorded_live_failure_shape_is_rejected(self):
        # The first two recorded findings both repeated P3 with non-null claims
        # and no references; the third had P1/P2/P3 but a P2 claim with no refs.
        raw = {"findings": [
            self.finding([self.side("P3", "Claim A"), self.side("P3", "Claim B")]),
            self.finding([self.side("P3", "Claim C"), self.side("P3", "Claim D")]),
            self.finding([self.side("P1"), self.side("P2", "Claim E"), self.side("P3")]),
        ]}
        with self.assertRaises(GenerationError):
            _validate(json.dumps(raw), self.pool)

    def test_duplicate_alias_is_rejected_independently(self):
        with self.assertRaises(GenerationError):
            self.validate([self.side("P1"), self.side("P2"), self.side("P2")])

    def test_claim_without_evidence_is_rejected_independently(self):
        with self.assertRaises(GenerationError):
            self.validate([self.side("P1", "Claim without reference"), self.side("P2"), self.side("P3")])

    def test_null_claim_and_empty_evidence_are_accepted(self):
        response = self.validate([self.side("P1"), self.side("P2"), self.side("P3")])
        self.assertTrue(all(side.claim is None and not side.evidence
                            for side in response.findings[0].sides))

    def test_one_entry_per_paper_with_owned_evidence_is_accepted(self):
        response = self.validate([self.side("P1", "First claim", ("E1",)),
                                  self.side("P2", "Second claim", ("E2",)), self.side("P3")])
        self.assertEqual([side.paper_id for side in response.findings[0].sides],
                         ["P1", "P2", "P3"])

    def test_unknown_evidence_id_is_rejected(self):
        with self.assertRaises(GenerationError):
            self.validate([self.side("P1", "First claim", ("E999",)),
                           self.side("P2"), self.side("P3")])

    def test_wrong_paper_evidence_id_is_rejected(self):
        with self.assertRaises(GenerationError):
            self.validate([self.side("P1", "First claim", ("E2",)),
                           self.side("P2"), self.side("P3")])
