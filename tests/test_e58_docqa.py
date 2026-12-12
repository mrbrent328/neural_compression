"""E58 unit checks: candidate scoring + QA collection invariants (small stream)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E58"))
import torch  # noqa: E402

import e58_docqa as E58  # noqa: E402


class E58Tests(unittest.TestCase):
    def test_choice_scores(self):
        logits = torch.tensor([[0.1, 2.0, 0.3, 0.4], [1.0, 0.0, 3.0, 0.0]])
        scores = E58.choice_scores(logits, [[0, 1, 2, 3], [3, 2, 1, 0]])
        self.assertEqual(scores[0].argmax().item(), 1)
        self.assertEqual(scores[1].argmax().item(), 1)  # token 2 (score 3.0) at position 1

    def test_collect_small(self):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("/tmp/opencode/hf/smollm2-135m")
        items = E58.collect_qa("train", 8, tok, seed=99)
        self.assertEqual(len(items), 8)
        for it in items:
            self.assertEqual(len(it["candidates"]), 4)
            self.assertEqual(it["candidates"][it["correct_idx"]], it["answer"])
            self.assertTrue(all(isinstance(i, int) for i in it["candidates_ids"]))


if __name__ == "__main__":
    unittest.main()
