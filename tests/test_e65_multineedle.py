"""E65 unit checks: multi-needle doc construction invariants."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E65"))
import e65_multineedle as E65  # noqa: E402


class E65Tests(unittest.TestCase):
    def test_build_docs_k_facts(self):
        paras = [f"Paragraph {i} " + " ".join(["filler"] * 100) for i in range(40)]
        docs = E65.build_docs(paras, 16, k=3, seed=7,
                              fact_templates=E65.FACT_TRAIN, q_templates=E65.Q_TRAIN)
        self.assertEqual(len(docs), 16)
        for d in docs:
            self.assertEqual(len(d["facts"]), 3)
            self.assertEqual(len(set(d["codes"])), 3)  # sampled without replacement
            self.assertEqual(len(d["questions"]), 3)
            self.assertEqual(len(d["fracs"]), 3)
            for j, slot in enumerate(E65.SLOT_NAMES[:3]):
                self.assertIn(slot, d["facts"][j].lower())
                self.assertIn(slot, d["questions"][j])
            # all paragraph words preserved (fact words added)
            self.assertEqual(sum(w.startswith("filler") for w in d["text"].split()), 100)


if __name__ == "__main__":
    unittest.main()
