"""E63 unit checks: AttentionPool shapes/weights/gradients."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E63"))
import torch  # noqa: E402

import e63_senderpool as E63  # noqa: E402


class E63Tests(unittest.TestCase):
    def test_attention_pool(self):
        pool = E63.AttentionPool(dim=32)
        h = torch.randn(20, 32, requires_grad=True)
        out = pool(h)
        self.assertEqual(tuple(out.shape), (32,))
        w = torch.softmax((pool.key(h) @ pool.query) / (32 ** 0.5), dim=0)
        self.assertTrue(torch.allclose(w.sum(), torch.ones(()), atol=1e-5))
        out.sum().backward()
        self.assertIsNotNone(pool.query.grad)
        self.assertGreater(float(pool.query.grad.norm()), 0.0)

    def test_chunk_texts_single_mode(self):
        para = " ".join(f"w{i}" for i in range(40))
        one = E63.chunk_texts(para, "FACT", n=1)
        self.assertEqual(len(one), 1)
        self.assertTrue(one[0].endswith("FACT"))
        four = E63.chunk_texts(para, "FACT", n=4)
        self.assertEqual(len(four), 4)
        self.assertTrue(four[-1].endswith("FACT"))


if __name__ == "__main__":
    unittest.main()
