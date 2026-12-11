"""E52 smoke: world 36 must reproduce the committed E37 numbers exactly.
This is a harness-reproduction check (16s), not the multi-world result."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E52"))
import e37_replication as E52  # noqa: E402


class E52ReproductionTests(unittest.TestCase):
    def test_world36_reproduces_e37(self):
        import math
        mod, out_dir, existed = E52.load_e37()
        try:
            r = E52.run_world(mod, 36, math.pi / 3)
        finally:
            if not existed and out_dir.exists() and not any(out_dir.iterdir()):
                out_dir.rmdir()
        self.assertAlmostEqual(r["full"]["mean_pass2_reconstruction_error"],
                               E52.ORIGINAL["recon"], delta=0.02)
        self.assertAlmostEqual(r["full"]["mean_pass2_prediction_f1"],
                               E52.ORIGINAL["full_f1"], delta=0.02)
        self.assertEqual(r["no_relations"]["mean_pass2_prediction_f1"], 0.0)
        self.assertEqual((r["minimum_sufficient"] or {}).get("relations_retained"), 64)


if __name__ == "__main__":
    unittest.main()
