"""Ablation plumbing: frozen constructor, fourier-off, bootstrap logic."""
import unittest

import numpy as np
import torch

from ps_lm.bootstrap_ci import block_bootstrap_ci
from ps_lm.config import get_preset
from ps_lm.model import PSLM
from ps_lm.train import TrainConfig


class AblationTests(unittest.TestCase):
    def test_frozen_constructor_never_updates(self):
        cfg = get_preset("tiny", "latent")
        cfg.freeze_constructor = True
        m = PSLM(cfg)
        before = [p.clone() for p in m.constructor.parameters()]
        self.assertTrue(all(not p.requires_grad for p in m.constructor.parameters()))
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        y = torch.randint(0, cfg.vocab_size, (2, 16))
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            m(x, y).loss.backward()
            opt.step()
        for p0, p1 in zip(before, m.constructor.parameters()):
            self.assertTrue(torch.equal(p0, p1))
        self.assertIsNotNone(m.blocks[0].mlp.gate.z.grad)

    def test_fourier_off_and_config_overrides(self):
        cfg = TrainConfig(preset="research_small", mode="latent",
                          freeze_constructor=True, constructor_fourier_bands=0).resolved_config()
        self.assertTrue(cfg.freeze_constructor)
        self.assertEqual(cfg.constructor_fourier_bands, 0)
        big = get_preset("tiny", "latent")
        big.constructor_fourier_bands = 0
        m = PSLM(big)
        x = torch.randint(0, big.vocab_size, (2, 8))
        out = m(x)
        self.assertEqual(tuple(out.logits.shape), (2, 8, big.vocab_size))

    def test_constructor_init_calibrated_and_z_trains(self):
        # Regression: pre-fix constructor final std=0.002 + z init 0.02 gave
        # W RMS ~0 and z.grad ~1e-18 (dead MLP branch in all latent runs).
        cfg = get_preset("tiny", "latent")
        cfg.rank = 64
        torch.manual_seed(1337)
        m = PSLM(cfg)
        z = m.blocks[0].mlp.gate.z.detach()
        L, R = m.constructor.factors(z, 0, 0, cfg.d_model, cfg.d_ff)
        wrms = float((L @ R).pow(2).mean().sqrt())
        self.assertTrue(0.008 < wrms < 0.06, wrms)
        z0 = z.clone()
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        y = torch.randint(0, cfg.vocab_size, (2, 16))
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            m(x, y).loss.backward()
            opt.step()
        drift = float((m.blocks[0].mlp.gate.z.detach() - z0).norm())
        self.assertGreater(drift, 1e-4, f"z drift {drift} — dead-branch regression?")

    def test_block_bootstrap_logic(self):
        rng = np.random.default_rng(0)
        diff = rng.normal(-0.03, 0.5, size=8192 * 20)  # true mean -0.03
        r = block_bootstrap_ci(diff, block=8192, reps=200, seed=1)
        self.assertAlmostEqual(r["mean_diff"], -0.03, delta=0.01)
        self.assertLess(r["block_ci95"][0], r["mean_diff"])
        self.assertGreater(r["block_ci95"][1], r["mean_diff"])
        # naive CI narrower than block CI when within-block correlation present
        corr = np.repeat(rng.normal(0, 1, 160000 // 8192 + 1), 8192)[:160000] - 0.03
        r2 = block_bootstrap_ci(corr, block=8192, reps=200, seed=1)
        bw = r2["block_ci95"][1] - r2["block_ci95"][0]
        nw = r2["naive_token_ci95"][1] - r2["naive_token_ci95"][0]
        self.assertGreater(bw, nw)


if __name__ == "__main__":
    unittest.main()
