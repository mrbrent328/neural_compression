"""E51 plumbing tests (smoke scale only — not evidence)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E51"))
import torch  # noqa: E402

import e51_transfer as E51  # noqa: E402


class E51SmokeTests(unittest.TestCase):
    def test_short_run_all_arms_execute(self):
        device = torch.device("cpu")
        out = E51.run_dataset_seed(101, [43, 44], epochs=2, device=device,
                                   widths=[2, 16], receiver_inits=[3101], do_bits=True)
        for arm in ("arm1_paired", "arm2a_adapter_swap", "arm2b_full_swap",
                    "arm3_frozen_sender_fresh_receiver",
                    "arm4_random_sender_fresh_receiver"):
            self.assertIn(arm, out, arm)
        accs = ([out["arm1_paired"]["A"]] + list(out["arm2a_adapter_swap"].values())
                + out["arm3_frozen_sender_fresh_receiver"]["accuracies"])
        for a in accs:
            self.assertTrue(0.0 <= a <= 1.0, a)
        self.assertIn(2, out["arm5_bits_sweep_paired_accuracy"])
        self.assertTrue(out["arm3_frozen_sender_fresh_receiver"]["sender_fingerprint_unchanged"])

    def test_interpret_verdict_logic(self):
        agg = {"arm2a_adapter_swap": {"mean": 0.40},
               "arm3_frozen_sender_fresh_receiver": {"mean": 0.5},
               "arm4_random_sender_fresh_receiver": {"mean": 0.2}}
        self.assertIn("TRANSFERABLE", E51.interpret(agg)["verdict"])
        agg2 = {"arm2a_adapter_swap": {"mean": 0.02},
                "arm3_frozen_sender_fresh_receiver": {"mean": 0.21},
                "arm4_random_sender_fresh_receiver": {"mean": 0.20}}
        self.assertIn("PAIR-PRIVATE", E51.interpret(agg2)["verdict"])
        agg3 = {"arm2a_adapter_swap": {"mean": 0.02},
                "arm3_frozen_sender_fresh_receiver": {"mean": 0.50},
                "arm4_random_sender_fresh_receiver": {"mean": 0.20}}
        self.assertIn("INCONCLUSIVE", E51.interpret(agg3)["verdict"])

    def test_quantize_roundtrip_bounds(self):
        z = torch.randn(8, 16) * 3
        packet, decoded = E51.quantize(z)
        err = (decoded - z).abs().max()
        scale = packet[1].amax()
        self.assertLess(float(err), float(scale) * 1.5)


if __name__ == "__main__":
    unittest.main()
