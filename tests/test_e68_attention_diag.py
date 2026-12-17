"""E68 unit checks: locked verdict logic, span mapping, attention mass."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E68"))
import e68_attention_diag as E68  # noqa: E402


class E68Tests(unittest.TestCase):
    def test_mass_classification(self):
        self.assertEqual(E68.classify_mass(0.40, 0.10), "slot_dominant")
        self.assertEqual(E68.classify_mass(0.10, 0.40), "answer_dominant")
        self.assertEqual(E68.classify_mass(0.20, 0.20), "mass_split")
        # Boundary: exactly 2x and exactly +0.10 counts as dominant.
        self.assertEqual(E68.classify_mass(0.20, 0.10), "slot_dominant")
        self.assertEqual(E68.classify_mass(0.21, 0.12), "mass_split")

    def test_verdict_bands(self):
        self.assertTrue(E68.decide_verdict(0.40, 0.10, 0.50).startswith("LABEL CAPTURE"))
        self.assertTrue(E68.decide_verdict(0.40, 0.10, 0.49).startswith("MIXED"))
        self.assertTrue(E68.decide_verdict(0.10, 0.40, 0.19).startswith("RECEIVER WALL"))
        self.assertTrue(E68.decide_verdict(0.10, 0.40, 0.20).startswith("MIXED"))
        self.assertTrue(E68.decide_verdict(0.20, 0.20, 0.80).startswith("MIXED"))

    def test_span_token_idxs_overlap(self):
        offsets = [(0, 0), (0, 5), (5, 10), (10, 15)]
        self.assertEqual(E68.span_token_idxs(offsets, 6, 9), [2])
        self.assertEqual(E68.span_token_idxs(offsets, 4, 11), [1, 2, 3])
        self.assertEqual(E68.span_token_idxs(offsets, 20, 25), [])

    def test_mass_breakdown_sums_and_categories(self):
        spans = [
            {"slot_idx": [0], "code_idx": [1]},
            {"slot_idx": [2], "code_idx": [3]},
        ]
        w = torch.tensor([0.1, 0.2, 0.3, 0.4])
        mass = E68.mass_breakdown(w, spans, 0, 2)
        self.assertAlmostEqual(mass["queried_slot_name"], 0.1, places=6)
        self.assertAlmostEqual(mass["queried_answer_code"], 0.2, places=6)
        self.assertAlmostEqual(mass["other_slot_name"], 0.3, places=6)
        self.assertAlmostEqual(mass["other_answer_code"], 0.4, places=6)
        self.assertAlmostEqual(mass["other_tokens"], 0.0, places=6)
        self.assertAlmostEqual(sum(mass.values()), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
