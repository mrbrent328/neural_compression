"""E59 unit checks: code list tokenization (receiver) + doc building invariants."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E59"))
import e59_docneedle as E59  # noqa: E402


class E59Tests(unittest.TestCase):
    def test_codes_single_token_in_receiver(self):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("/tmp/opencode/hf/qwen2.5-0.5b")
        for w in E59.CODES:
            self.assertEqual(len(tok.encode(" " + w)), 1, w)

    def test_build_docs_balance_and_templates(self):
        paras = [f"Paragraph number {i} with enough words in it to pass filters and more text here now." for i in range(64)]
        docs = E59.build_docs(paras, 2, seed=3, fact_templates=E59.FACT_TRAIN, q_templates=E59.Q_TRAIN)
        self.assertEqual(len(docs), 32)
        from collections import Counter
        counts = Counter(d["code_idx"] for d in docs)
        self.assertTrue(all(v == 2 for v in counts.values()))
        for d in docs:
            self.assertIn(d["code"], d["fact"])
            self.assertTrue(d["text"].endswith(d["fact"]))


if __name__ == "__main__":
    unittest.main()
