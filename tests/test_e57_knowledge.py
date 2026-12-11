"""E57 unit checks: dataset invariants + no name leakage (no model loads)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E57"))
import e57_knowledge as E57  # noqa: E402


class E57Tests(unittest.TestCase):
    def test_dataset_and_leakage(self):
        rng_templates = E57.STMT_TRAIN
        samples = E57.make_samples(E57.TRAIN_ELEMENTS, 3, 42,
                                   lambda sid, sym: rng_templates[0].format(sid=sid, sym=sym),
                                   lambda sid: E57.Q_TRAIN[0].format(sid=sid))
        self.assertEqual(len(samples), 24)
        E57.assert_no_name_leak(samples)  # must not raise
        test_samples = E57.make_samples(E57.TEST_ELEMENTS, 2, 43,
                                        lambda sid, sym: E57.STMT_TEST.format(sid=sid, sym=sym),
                                        lambda sid: E57.Q_TEST.format(sid=sid))
        E57.assert_no_name_leak(test_samples)
        # element sets disjoint
        self.assertTrue({s for s, _ in E57.TRAIN_ELEMENTS}.isdisjoint({s for s, _ in E57.TEST_ELEMENTS}))
        self.assertTrue({n for _, n in E57.TRAIN_ELEMENTS}.isdisjoint({n for _, n in E57.TEST_ELEMENTS}))
        # statements carry the symbol
        self.assertTrue(all(s["sym"] in s["statement"] for s in samples + test_samples))


if __name__ == "__main__":
    unittest.main()
