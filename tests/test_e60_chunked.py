"""E60 unit checks: chunking invariants (no model loads)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E60"))
import e60_chunked as E60  # noqa: E402


class E60Tests(unittest.TestCase):
    def test_chunking_preserves_fact_at_end(self):
        para = " ".join(f"word{i}" for i in range(120))
        fact = "Record note: the reference code for this passage is anchor."
        chunks = E60.chunk_texts(para, fact, n=4)
        self.assertEqual(len(chunks), 4)
        self.assertTrue(chunks[-1].endswith(fact))
        # all paragraph words preserved exactly once across chunks
        joined = " ".join(chunks[:-1] + [chunks[-1][: -len(fact)].strip()])
        self.assertEqual(joined.split(), para.split())

    def test_build_docs_balance(self):
        paras = [f"Paragraph {i} " + " ".join(["filler"] * 80) for i in range(64)]
        import e59_docneedle as E59
        docs = E60.build_chunked_docs(paras, 2, seed=5, fact_templates=E59.FACT_TRAIN, q_templates=E59.Q_TRAIN)
        self.assertEqual(len(docs), 32)
        for d in docs:
            self.assertEqual(len(d["chunks"]), 4)
            self.assertIn(d["code"], d["chunks"][-1])


if __name__ == "__main__":
    unittest.main()
