"""E69 unit checks: locked Q17 verdict, packet serialization, pooling, questions."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "E69"))
sys.path.insert(0, str(ROOT / "E59"))
import e69_adapter_demo as E69  # noqa: E402
import e59_docneedle as E59  # noqa: E402


class E69Tests(unittest.TestCase):
    def test_verdict_bands(self):
        ctrl = {"shuffled": 0.05, "zero": 0.06}
        # SUPPORTED: all three criteria.
        self.assertTrue(E69.decide_verdict(0.95, 0.98, 12.0, 0.92, ctrl).startswith("SUPPORTED"))
        # Reuse within 5pts boundary (0.95 - 0.05 = 0.90).
        self.assertTrue(E69.decide_verdict(0.95, 0.98, 12.0, 0.90, ctrl).startswith("SUPPORTED"))
        self.assertTrue(E69.decide_verdict(0.95, 0.98, 12.0, 0.899, ctrl).startswith("PARTIAL"))
        # Accuracy below 90% of text_full -> PARTIAL (not FAIL if >=50%).
        self.assertTrue(E69.decide_verdict(0.85, 0.98, 12.0, 0.85, ctrl).startswith("PARTIAL"))
        # Token cut below 10x -> PARTIAL.
        self.assertTrue(E69.decide_verdict(0.95, 0.98, 9.9, 0.95, ctrl).startswith("PARTIAL"))
        # Packet below 50% -> FAIL.
        self.assertTrue(E69.decide_verdict(0.49, 0.98, 12.0, 0.49, ctrl).startswith("FAIL"))
        # Controls at/above 0.15 -> FAIL/suspect regardless of accuracy.
        self.assertTrue(E69.decide_verdict(0.95, 0.98, 12.0, 0.95,
                                           {"shuffled": 0.15, "zero": 0.06}).startswith("FAIL"))
        self.assertTrue(E69.decide_verdict(0.95, 0.98, 12.0, 0.95, ctrl,
                                           hooks_live=False).startswith("FAIL"))

    def test_packet_serialization_roundtrip_20_bytes(self):
        torch.manual_seed(0)
        z = torch.randn(1, 16)
        (q, scale), decoded = E56_quantize(z)
        raw = E69.serialize_packet(q.squeeze(0), scale.squeeze(0), 16)
        self.assertEqual(len(raw), 20)
        out = E69.deserialize_packets(raw, 1, 16)
        self.assertEqual(out.shape, (1, 16))
        self.assertTrue(torch.allclose(out, decoded, atol=1e-6))

    def test_pool_layer_norm_token0_invariance(self):
        torch.manual_seed(1)
        pool = E69.LayerNormAttentionPool(8)
        h = torch.randn(12, 8)
        h[0] = h[0] * 1000.0  # giant token-0 outlier must not change LN output
        w = pool.attention(h)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=6)
        h2 = h.clone()
        h2[0] = h2[0] * 2.0
        w2 = pool.attention(h2)
        self.assertTrue(torch.allclose(w, w2, atol=1e-5))
        self.assertEqual(pool(h).shape, (8,))

    def test_reuse_questions_held_out(self):
        qs = E69.REUSE_QUESTIONS
        self.assertEqual(len(qs), 5)
        self.assertEqual(len(set(qs)), 5)
        self.assertEqual(qs[0], E59.Q_TEST)
        for q in qs:
            self.assertNotIn(q, E59.Q_TRAIN)

    def test_token_span_overlap(self):
        offsets = [(0, 0), (0, 5), (5, 10), (10, 15)]
        self.assertEqual(E69.span_token_idxs(offsets, 6, 9), [2])
        self.assertEqual(E69.span_token_idxs(offsets, 4, 11), [1, 2, 3])
        self.assertEqual(E69.span_token_idxs(offsets, 20, 25), [])


def E56_quantize(z):
    sys.path.insert(0, str(ROOT / "E56"))
    import e56_inferential as E56
    return E56.quantize(z, ste=False)


if __name__ == "__main__":
    unittest.main()
