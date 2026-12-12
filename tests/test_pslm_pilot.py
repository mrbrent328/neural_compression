"""PS-LM pilot plumbing: smoke runs + analysis/decision logic (not evidence)."""
import tempfile
import unittest
from pathlib import Path

from ps_lm.pilot import PilotConfig, analyse, run_pilot


def fake_run(mode, seed, final_loss, curve_final_tok=1000):
    hist = [{"tokens_seen": 250, "val_loss": final_loss + 0.5},
            {"tokens_seen": 500, "val_loss": final_loss + 0.2},
            {"tokens_seen": curve_final_tok, "val_loss": final_loss}]
    return {"mode": mode, "seed": seed, "history": hist,
            "tokens_seen": curve_final_tok, "wall_seconds": 100.0,
            "best_val": final_loss, "persistent_total": 1,
            "dense_equivalent_total": 1, "output_dir": "."}


class PilotLogicTests(unittest.TestCase):
    def test_decision_thresholds(self):
        runs = [fake_run("dense", 1, 1.0), fake_run("lowrank", 1, 1.1),
                fake_run("latent", 1, 1.11), fake_run("lowrank", 2, 1.1),
                fake_run("latent", 2, 1.12)]
        a = analyse(runs, 1000)
        self.assertAlmostEqual(a["mean_paired_diff_final"], 0.015, places=6)
        self.assertIn("PROCEED", a["verdict"])
        runs[2] = fake_run("latent", 1, 1.30); runs[4] = fake_run("latent", 2, 1.28)
        a2 = analyse(runs, 1000)
        self.assertIn("STOP/PIVOT", a2["verdict"])

    def test_cli_accepts_rank_and_latent_dim(self):
        import subprocess, sys, tempfile
        r = subprocess.run([sys.executable, "-m", "ps_lm.pilot", "--help"],
                           capture_output=True, text=True, timeout=120)
        self.assertIn("--rank", r.stdout)
        self.assertIn("--latent-dim", r.stdout)
        with tempfile.TemporaryDirectory() as d:
            r2 = subprocess.run([sys.executable, "-m", "ps_lm.pilot", "--smoke",
                                 "--rank", "64", "--latent-dim", "32", "--seeds", "1337",
                                 "--output-dir", d], capture_output=True, text=True, timeout=600)
            self.assertEqual(r2.returncode, 0, r2.stderr[-500:])

    def test_smoke_pilot_writes_summary(self):
        with tempfile.TemporaryDirectory() as d:
            result = run_pilot(PilotConfig(smoke=True, seeds=(1337,),
                                           output_dir=str(Path(d) / "pilot")))
            self.assertTrue((Path(d) / "pilot" / "pilot_smoke.json").exists())
            self.assertEqual({r["mode"] for r in result["runs"]},
                             {"dense", "lowrank", "latent"})
            self.assertIn("verdict", result["analysis"])


if __name__ == "__main__":
    unittest.main()
