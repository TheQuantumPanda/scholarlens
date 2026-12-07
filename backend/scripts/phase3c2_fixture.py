"""Publicly shareable, fictitious evidence for the opt-in Phase 3C.2 check."""

from __future__ import annotations

from scholarlens.core.cross_paper import CrossPaperPool, PaperCandidates
from scholarlens.core.models import RetrievalResult


WORKSPACE_ID = "synthetic-workspace"
PAPER_A = "synthetic-cedar-a"
PAPER_B = "synthetic-cedar-b"


def corpus() -> tuple[RetrievalResult, ...]:
    """Canonical source labels and passages are application-owned fixture data."""
    return (
        RetrievalResult(1, PAPER_A, "synthetic-cedar-a.pdf", 1, "a:p1:c1",
                        "Fictitious Paper A studies marker localization error in indoor and outdoor trials. Its explicit objective is to test whether a fixed calibration procedure lowers mean position error. The researchers calibrated the same optical marker tracker before measuring 20 indoor trials on the synthetic Cedar dataset and 20 outdoor trials in shade on the synthetic Dune dataset. They contribute a fixed calibration procedure. The tracker is the evaluated method; mean position error in millimeters is the evaluation metric.", 0.10),
        RetrievalResult(2, PAPER_A, "synthetic-cedar-a.pdf", 2, "a:p2:c1",
                        "In Paper A's 20 indoor Cedar trials, mean position error was 8 mm before calibration and 5 mm after calibration. In its 20 outdoor Dune trials conducted in shade, mean position error after calibration was 7 mm. The authors state that outdoor results may not generalize to direct sunlight.", 0.12),
        RetrievalResult(1, PAPER_B, "synthetic-cedar-b.pdf", 1, "b:p1:c1",
                        "Fictitious Paper B studies marker localization error. Its explicit objective is to test the same fixed calibration procedure for an optical marker tracker. Researchers calibrated before measuring 20 indoor Cedar trials and 20 outdoor Dune trials conducted in direct sunlight. The dataset names are synthetic. Mean position error in millimeters is the evaluation metric.", 0.10),
        RetrievalResult(2, PAPER_B, "synthetic-cedar-b.pdf", 2, "b:p2:c1",
                        "In Paper B's 20 indoor Cedar trials, mean position error was 8 mm before calibration and 5 mm after calibration. In its 20 outdoor Dune trials conducted in direct sunlight, mean position error after calibration was 11 mm. The authors state that direct-sunlight results do not establish performance in shade.", 0.12),
    )


def pool(*, all_evidence: bool) -> CrossPaperPool:
    records = corpus()
    evidence = records if all_evidence else (records[1], records[3])
    return CrossPaperPool(
        "Compare calibration findings in the synthetic Cedar and Dune trials.",
        (PaperCandidates(PAPER_A, records[:2]), PaperCandidates(PAPER_B, records[2:])),
        evidence,
    )


EXPECTED = {
    "indoor": {PAPER_A: (8, 5), PAPER_B: (8, 5)},
    "outdoor": {PAPER_A: (7, "shade"), PAPER_B: (11, "direct sunlight")},
    "analysis_insufficient_fields": ("research_gap", "future_work"),
    "unsupported_claim": "Calibration eliminated all position error in Paper A.",
    "unanswerable_question": "What was the battery life of the tracker?",
    "verification_statuses": {
        "supported-indoor": "SUPPORTED",
        "unsupported-zero-error": "UNSUPPORTED",
        "missing-battery": "INSUFFICIENT_EVIDENCE",
    },
    "synthesis_classifications": ("CONSENSUS", "POTENTIAL_DISAGREEMENT"),
}
