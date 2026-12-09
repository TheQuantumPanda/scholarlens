import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from judge import judge, rank, validate_vector
from run import Embedder


IDENTITY = "qwen-test"


def vector(first, second=0):
    value = np.zeros(2048, dtype=np.float32)
    value[0], value[1] = first, second
    return value / np.linalg.norm(value)


def item(ident, paper, kind, page=1):
    return {"id": ident, "paper_id": paper, "kind": kind, "page": page}


class JudgeTests(unittest.TestCase):
    def test_validates_shape_norm_values_and_identity(self):
        validate_vector(vector(1), IDENTITY, IDENTITY)
        for bad in (np.zeros(2048), np.ones(3), np.full(2048, np.nan)):
            with self.assertRaises(ValueError):
                validate_vector(bad, IDENTITY, IDENTITY)
        with self.assertRaises(ValueError):
            validate_vector(vector(1), "cpu", IDENTITY)

    def test_encoder_rejects_invalid_inputs_before_model_use(self):
        encoder = object.__new__(Embedder)
        for pairs in ([], [("", None)], [(None, None)], [("text", object())]):
            with self.assertRaises(ValueError):
                encoder.encode(pairs, "instruction")

    def test_unique_objects_and_modality_filtering(self):
        rows = [(item("t", "a", "text"), vector(.8, .2)),
                (item("v", "a", "figure", 2), vector(1))]
        hits = rank(vector(1), rows, IDENTITY, IDENTITY, "filtered", "figure")
        self.assertEqual([x["id"] for x in hits], ["v"])
        self.assertEqual(hits[0]["page"], 2)
        with self.assertRaises(ValueError):
            rank(vector(1), rows + [rows[0]], IDENTITY, IDENTITY, "raw", "figure")
        self.assertEqual(rank(vector(1), [], IDENTITY, IDENTITY, "raw", "text"), [])

    def test_cross_paper_requires_both_relevance_groups(self):
        question = {"required_groups": [["a"], ["b"]]}
        self.assertFalse(judge(question, [{"id": "a"}])["success"])
        self.assertTrue(judge(question, [{"id": "a"}, {"id": "b"}])["success"])
        with self.assertRaises(ValueError):
            judge({"required_groups": []}, [])

    def test_frozen_source_identity_and_questions(self):
        corpus = json.loads((Path(__file__).parent / "corpus_manifest.json").read_text())
        questions = json.loads((Path(__file__).parent / "questions.json").read_text())
        objects = corpus["objects"]
        ids = {o["id"] for o in objects}
        self.assertEqual(len(ids), 34)
        self.assertEqual((sum(o["kind"] == "text" for o in objects),
                          sum(o["kind"] == "table" for o in objects),
                          sum(o["kind"] == "figure" for o in objects)), (24, 4, 6))
        for o in objects:
            self.assertEqual(o["document_sha256"], corpus["documents"][o["source_filename"]]["sha256"])
        self.assertEqual(len(questions["questions"]), 12)
        for q in questions["questions"]:
            self.assertTrue(all(set(g) <= ids for g in q["required_groups"]))


if __name__ == "__main__":
    unittest.main()
