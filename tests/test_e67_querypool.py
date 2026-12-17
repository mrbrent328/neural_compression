"""E67 unit checks: locked verdict logic and question-conditioned pooling."""
import sys
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E67"))
import e67_querypool as E67  # noqa: E402


class E67Tests(unittest.TestCase):
    def test_verdict_bands(self):
        c2 = {"shuffled": 0.06, "random": 0.06, "zero": 0.06, "no_context": 0.06}
        c4 = {"shuffled": 0.06, "random": 0.07, "zero": 0.06, "no_context": 0.06}
        # SUPPORTED: k2>=80, k4>=60, mismatched <= 2x control both arms
        self.assertTrue(E67.decide_verdict(0.85, 0.70, 0.06, 0.08, c2, c4).startswith("SUPPORTED"))
        # PARTIAL: k2 50-80
        self.assertTrue(E67.decide_verdict(0.70, 0.65, 0.06, 0.08, c2, c4).startswith("PARTIAL"))
        # PARTIAL: k4 collapses while k2 holds
        self.assertTrue(E67.decide_verdict(0.85, 0.30, 0.06, 0.08, c2, c4).startswith("PARTIAL"))
        # FAIL: k2 < 50
        self.assertTrue(E67.decide_verdict(0.45, 0.30, 0.06, 0.08, c2, c4).startswith("FAIL"))
        # FAIL: approx controls
        self.assertTrue(E67.decide_verdict(0.60, 0.50, 0.06, 0.08,
                                           {**c2, "shuffled": 0.55}, c4).startswith("FAIL"))
        # FAIL: mismatched approx matched (conditioning not steering)
        self.assertTrue(E67.decide_verdict(0.90, 0.70, 0.85, 0.70, c2, c4).startswith("FAIL"))
        # PARTIAL: mismatched above 2x control in k4 prevents SUPPORTED
        self.assertTrue(E67.decide_verdict(0.90, 0.70, 0.06, 0.30, c2, c4).startswith("PARTIAL"))

    def test_question_conditioned_pool_changes_query_and_output(self):
        torch.manual_seed(0)
        pool = E67.QuestionConditionedPool(32)
        q0 = F.layer_norm(torch.randn(32), (32,))
        q1 = F.layer_norm(torch.randn(32), (32,))
        qv0 = pool.query_vector(q0)
        qv1 = pool.query_vector(q1)
        self.assertFalse(torch.allclose(qv0, qv1))
        h = torch.randn(20, 32)
        p0 = pool(h, q0)
        p1 = pool(h, q1)
        self.assertEqual(p0.shape, (32,))
        self.assertFalse(torch.allclose(p0, p1))

    def test_slot_answer_span(self):
        slots = ["alpha", "beta"]
        q = "Tell me: which reference code appears in record note beta? Answer:"
        slot, start, end = E67.slot_answer_span(q, slots)
        self.assertEqual(slot, "beta")
        self.assertEqual(q[start:end], "beta")
        with self.assertRaises(ValueError):
            E67.slot_answer_span("no slot here", slots)

    def test_slot_question_embeddings_pick_slot_token(self):
        # Fake fast tokenizer: word i -> token id i; slot word ids differ.
        class FakeTok:
            vocab = {"record": 0, "note": 1, "alpha": 2, "beta": 3}
            def __call__(self, q, return_offsets_mapping=True):
                words = q.split(" ")
                ids, offs, pos = [], [], 0
                for w in words:
                    ids.append(self.vocab[w])
                    offs.append((pos, pos + len(w)))
                    pos += len(w) + 1
                return {"input_ids": ids, "offset_mapping": offs}
        tok = FakeTok()
        emb = torch.tensor([
            [0, 1, 2, 3, 4, 5, 6, 7],
            [1, 0, 2, 1, 0, 3, 2, 1],
            [1, 2, 4, 8, 16, 32, 64, 128],
            [8, 1, 4, 2, 6, 3, 5, 7],
        ], dtype=torch.float32)
        vs = E67.slot_question_embeddings(
            tok, ["record note alpha", "record note beta"], emb, ["alpha", "beta"])
        self.assertEqual(len(vs), 2)
        for v in vs:
            self.assertEqual(v.shape, (8,))
            self.assertAlmostEqual(float(v.mean()), 0.0, places=5)
        self.assertFalse(torch.allclose(vs[0], vs[1]))


if __name__ == "__main__":
    unittest.main()
