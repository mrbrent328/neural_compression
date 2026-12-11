"""E54 plumbing/unit checks (no model downloads; dataset + verdict logic)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E54"))
import e54_inferential as E54  # noqa: E402


class E54Tests(unittest.TestCase):
    def test_dataset_invariants(self):
        train_ent, test_ent = E54.make_entities(4, 2, seed=7)
        self.assertEqual(len(train_ent), 32)
        self.assertEqual(len(test_ent), 16)
        entities = {e["entity"] for e in train_ent} & {e["entity"] for e in test_ent}
        self.assertEqual(entities, set())
        for e in train_ent + test_ent:
            for w in E54.COLORS + E54.SHAPES:
                self.assertNotIn(f" {w} ", f" {e['statement']} ")
            # statement must carry the codes for its labels
            self.assertIn(E54.COLOR_CODES[e["color_idx"]], e["statement"])
            self.assertIn(E54.SHAPE_CODES[e["shape_idx"]], e["statement"])
        # test statements use the held-out template wording
        self.assertTrue(all("Field notes" in e["statement"] for e in test_ent))

    def test_verdict_logic(self):
        arms = {"color_paired": 0.9, "shape_paired": 0.85,
                "color_shuffled": 0.125, "color_random_packet": 0.1,
                "color_zero_packet": 0.125, "color_no_injection": 0.125,
                "shape_shuffled": 0.125, "shape_random_packet": 0.125,
                "shape_zero_packet": 0.125, "shape_no_injection": 0.125}
        self.assertIn("SUPPORTED", E54.interpret(arms)["verdict"])
        arms["shape_paired"] = 0.2
        self.assertIn("FAIL", E54.interpret(arms)["verdict"])


if __name__ == "__main__":
    unittest.main()
