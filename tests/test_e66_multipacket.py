"""E66 unit checks: locked verdict logic, slot modules, and slot embedding swap."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E66"))
import e66_multipacket as E66  # noqa: E402


class E66Tests(unittest.TestCase):
    def test_verdict_bands(self):
        controls = {"shuffled": 0.06, "random": 0.06, "zero": 0.06, "no_context": 0.06}
        # SUPPORTED
        self.assertTrue(E66.decide_verdict(0.90, 0.75, controls).startswith("SUPPORTED"))
        # FAIL: per-needle < 50%
        self.assertTrue(E66.decide_verdict(0.49, 0.30, controls).startswith("FAIL"))
        # FAIL: approx controls
        self.assertTrue(E66.decide_verdict(0.60, 0.30,
                                           {"shuffled": 0.55, "random": 0.05,
                                            "zero": 0.05, "no_context": 0.05}).startswith("FAIL"))
        # FAIL: all-2-correct approx 0
        self.assertTrue(E66.decide_verdict(0.85, 0.01, controls).startswith("FAIL"))
        # PARTIAL: per-needle 50-80
        self.assertTrue(E66.decide_verdict(0.70, 0.40, controls).startswith("PARTIAL"))
        # PARTIAL: all-2 20-60 with high per-needle
        self.assertTrue(E66.decide_verdict(0.85, 0.40, controls).startswith("PARTIAL"))
        # SUPPORTED requires controls near chance
        self.assertTrue(E66.decide_verdict(0.90, 0.75,
                                           {"shuffled": 0.20, "random": 0.06,
                                            "zero": 0.06, "no_context": 0.06}).startswith("PARTIAL"))

    def test_sender_variants_two_slots(self):
        torch.manual_seed(0)
        h = torch.randn(40, 32)
        for module in (E66.TwoQuerySender(32), E66.SlotQueryPool(32)):
            out = module(h)
            self.assertEqual(out.shape, (2, 32))
            self.assertTrue(torch.isfinite(out).all())

    def test_slot_embedding_swap_is_distinct(self):
        torch.manual_seed(0)
        W, H = 16, 12
        adapter = torch.nn.Sequential(torch.nn.Linear(W, 24), torch.nn.GELU(), torch.nn.Linear(24, H))
        slots = torch.nn.Parameter(torch.randn(2, W) * 0.5)
        pk = torch.randn(4, 2, W)
        normal = E66.apply_slot_embeddings(adapter, slots, pk, swapped=False)
        swapped = E66.apply_slot_embeddings(adapter, slots, pk, swapped=True)
        self.assertEqual(normal.shape, (4, H))
        self.assertFalse(torch.allclose(normal, swapped))

    def test_k_is_two(self):
        self.assertEqual(E66.K, 2)
        self.assertEqual(E66.SLOTS, ["alpha", "beta"])


if __name__ == "__main__":
    unittest.main()
