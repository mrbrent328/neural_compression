"""E64 unit checks: position insertion invariants + chunking."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E64"))
import e64_position as E64  # noqa: E402


class E64Tests(unittest.TestCase):
    def test_position_insertion(self):
        para = " ".join(f"w{i}" for i in range(100))
        fact = "FACTSENTENCE here."
        for frac, expect_start in [(0.0, True), (0.5, False), (1.0, False)]:
            chunks = E64.chunk_texts(para, fact, n=4, pos_frac=frac)
            joined = " ".join(chunks)
            self.assertIn(fact, joined)
            # all paragraph words preserved exactly once (plus fact words)
            words = joined.split()
            self.assertEqual(words.count("w0"), 1)
            self.assertEqual(words.count("w99"), 1)
            if frac == 0.0:
                self.assertTrue(joined.startswith("FACTSENTENCE"))
            if frac == 1.0:
                self.assertTrue(joined.endswith("here."))

    def test_build_docs_positions_random(self):
        paras = [f"Paragraph {i} " + " ".join(["filler"] * 80) for i in range(48)]
        import e59_docneedle as E59
        docs = E64.build_chunked_docs(paras, 2, seed=11, fact_templates=E59.FACT_TRAIN,
                                      q_templates=E59.Q_TRAIN, position_mode="random")
        self.assertEqual(len(docs), 32)
        self.assertTrue(all(d["pos_frac"] in (0.0, 0.5, 1.0) for d in docs))
        tail_docs = E64.build_chunked_docs(paras, 2, seed=11, fact_templates=E59.FACT_TRAIN,
                                           q_templates=E59.Q_TRAIN, position_mode="tail")
        self.assertTrue(all(d["pos_frac"] == 1.0 for d in tail_docs))


if __name__ == "__main__":
    unittest.main()
