"""E53 plumbing smoke (tiny; requires locally cached models, else skipped)."""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E53"))

LOCAL_SEND = Path("/tmp/opencode/hf/qwen2.5-0.5b")
LOCAL_RECV = Path("/tmp/opencode/hf/smollm2-135m")
HAVE_MODELS = LOCAL_SEND.exists() and LOCAL_RECV.exists()


@unittest.skipUnless(HAVE_MODELS or os.environ.get("E53_ALLOW_DOWNLOAD"),
                     "pretrained models not cached locally")
class E53SmokeTests(unittest.TestCase):
    def test_smoke_dataset_and_arms(self):
        import e53_phase2 as E53

        train_ent, test_ent = E53.build_dataset(2, 1, seed=1)
        self.assertEqual(len(train_ent), 16)
        self.assertEqual(len(test_ent), 8)
        self.assertTrue({e["color_idx"] for e in train_ent} == set(range(8)))
        arms = {"paired": 0.6, "shuffled": 0.125, "random_packet": 0.1,
                "zero_packet": 0.125, "no_injection": 0.125}
        self.assertIn("SUPPORTED", E53.interpret(arms)["verdict"])
        arms["paired"] = 0.15
        self.assertIn("FAIL", E53.interpret(arms)["verdict"])


if __name__ == "__main__":
    unittest.main()
