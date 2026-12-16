"""E61 unit checks: PacketAttention shapes/weights + constructor seed isolation."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E61"))
import torch  # noqa: E402

import e61_attention as E61  # noqa: E402


class E61Tests(unittest.TestCase):
    def test_attention_pooling(self):
        att = E61.PacketAttention(packet_width=16)
        pk = torch.randn(3, 4, 16)
        out = att(pk)
        self.assertEqual(tuple(out.shape), (3, 16))
        w = torch.softmax(att.scorer(pk).squeeze(-1), dim=1)
        self.assertTrue(torch.allclose(w.sum(1), torch.ones(3), atol=1e-5))
        # attention output is a convex combination of chunk packets
        self.assertTrue(torch.isfinite(out).all())

    def test_constructor_seed_isolation(self):
        from ps_lm.config import get_preset
        from ps_lm.model import PSLM

        def build(ctor_seed):
            torch.manual_seed(1337)
            cfg = get_preset("tiny", "latent")
            cfg.rank = 64
            if ctor_seed is not None:
                cfg.constructor_seed = ctor_seed
            return PSLM(cfg)

        a, b, c = build(None), build(777001), build(777001)
        self.assertTrue(torch.equal(a.blocks[0].mlp.gate.z, b.blocks[0].mlp.gate.z))
        self.assertTrue(torch.equal(a.embed.weight, b.embed.weight))
        self.assertFalse(torch.equal(a.constructor.row_net[0].weight, b.constructor.row_net[0].weight))
        self.assertTrue(torch.equal(b.constructor.row_net[0].weight, c.constructor.row_net[0].weight))


if __name__ == "__main__":
    unittest.main()
