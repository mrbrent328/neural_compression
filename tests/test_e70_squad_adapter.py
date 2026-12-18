"""E70 unit checks: Q18 verdict bands, SQuAD metrics, BM25, packet serialization."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "E70"))
sys.path.insert(0, str(ROOT / "E56"))
import e70_squad_adapter as E70  # noqa: E402
import e56_inferential as E56  # noqa: E402


def ctrl(em=0.04, f1=0.06):
    return {"shuffled": em, "zero": em, "no_context": em}, {
        "shuffled": f1, "zero": f1, "no_context": f1}


class E70Tests(unittest.TestCase):
    def test_verdict_bands(self):
        c_em, c_f1 = ctrl()
        # SUPPORTED: ratio >=0.8 and cut >=5x, controls near floor.
        v = E70.decide_verdict(0.70, 0.85, 6.0,
                               {"shuffled": 0.04, "zero": 0.04}, 0.04,
                               controls_f1=c_f1)
        self.assertTrue(v.startswith("SUPPORTED"), v)
        # PARTIAL: ratio 0.6 is 50-80%.
        v = E70.decide_verdict(0.51, 0.85, 6.0,
                               {"shuffled": 0.04, "zero": 0.04}, 0.04,
                               controls_f1=c_f1)
        self.assertTrue(v.startswith("PARTIAL"), v)
        # PARTIAL: ratio >=0.8 but token cut <5x.
        v = E70.decide_verdict(0.70, 0.85, 4.9,
                               {"shuffled": 0.04, "zero": 0.04}, 0.04,
                               controls_f1=c_f1)
        self.assertTrue(v.startswith("PARTIAL"), v)
        # FAIL: packet <50% of text_full.
        v = E70.decide_verdict(0.40, 0.85, 6.0,
                               {"shuffled": 0.04, "zero": 0.04}, 0.04,
                               controls_f1=c_f1)
        self.assertTrue(v.startswith("FAIL"), v)
        # FAIL: controls above floor (EM).
        v = E70.decide_verdict(0.70, 0.85, 6.0,
                               {"shuffled": 0.20, "zero": 0.04}, 0.04,
                               controls_f1=c_f1)
        self.assertTrue(v.startswith("FAIL"), v)
        # FAIL: controls above floor (F1 only).
        v = E70.decide_verdict(0.70, 0.85, 6.0,
                               {"shuffled": 0.04, "zero": 0.04}, 0.04,
                               controls_f1={"shuffled": 0.30, "zero": 0.06,
                                            "no_context": 0.06})
        self.assertTrue(v.startswith("FAIL"), v)
        # FAIL: prior-dominated no_context >=0.50.
        v = E70.decide_verdict(0.70, 0.85, 6.0,
                               {"shuffled": 0.60, "zero": 0.60}, 0.60,
                               controls_f1={"shuffled": 0.70, "zero": 0.70,
                                            "no_context": 0.70})
        self.assertTrue(v.startswith("FAIL"), v)
        # FAIL: hooks not live.
        v = E70.decide_verdict(0.70, 0.85, 6.0,
                               {"shuffled": 0.04, "zero": 0.04}, 0.04,
                               hooks_live=False, controls_f1=c_f1)
        self.assertTrue(v.startswith("FAIL"), v)

    def test_squad_normalization_em_f1(self):
        self.assertEqual(E70.normalize_answer("The  Denver Broncos!"),
                         "denver broncos")
        self.assertEqual(E70.normalize_answer("Denver-Broncos"), "denverbroncos")
        self.assertEqual(E70.normalize_answer("a an the"), "")
        self.assertEqual(E70.exact_match("The Denver Broncos.", "Denver Broncos"), 1.0)
        self.assertEqual(E70.exact_match("Denver", "Denver Broncos"), 0.0)
        # F1: one shared token out of pred 1 / gold 2 -> 2*(1*0.5)/(1.5)=0.6667
        self.assertAlmostEqual(E70.token_f1("Denver", "Denver Broncos"), 2.0 / 3.0, places=6)
        self.assertEqual(E70.token_f1("", "Denver"), 0.0)
        self.assertEqual(E70.token_f1("the", "a"), 1.0)
        em, f1 = E70.score_prediction("Denver Broncos",
                                      ["Denver Broncos", "Broncos"])
        self.assertEqual((em, f1), (1.0, 1.0))

    def test_bm25_chunks_and_retrieval(self):
        chunks = E70.split_context_chunks(
            "The Denver Broncos won the game. They played well. "
            "The sky is blue and the clouds are white. Extra sentence here.",
            max_words=10)
        self.assertTrue(len(chunks) >= 2)
        for c in chunks:
            self.assertGreater(len(c.split()), 0)
        train_chunks = [
            "The Denver Broncos won the Super Bowl.",
            "Paris is the capital of France.",
            "The quick brown fox jumps over the lazy dog.",
        ]
        r = E70.BM25Retriever(train_chunks)
        best, score, idx = r.retrieve("Which team won the Super Bowl?",
                                      ["Paris is the capital of France.",
                                       "The Denver Broncos won the Super Bowl."])
        self.assertIn("Denver", best)
        self.assertEqual(idx, 1)
        self.assertGreater(score, 0.0)
        # tie/no overlap -> earliest chunk
        best0, score0, idx0 = r.retrieve("zzzz qqqq", ["first chunk", "second chunk"])
        self.assertEqual(idx0, 0)
        self.assertEqual(score0, 0.0)

    def test_packet_serialization_20_bytes(self):
        torch.manual_seed(0)
        z = torch.randn(1, 16)
        (q, scale), decoded = E56.quantize(z, ste=False)
        raw = E69_serialize(q.squeeze(0), scale.squeeze(0), 16)
        self.assertEqual(len(raw), 20)
        out = E69_deserialize(raw, 1, 16)
        self.assertEqual(out.shape, (1, 16))
        self.assertTrue(torch.allclose(out, decoded, atol=1e-6))

    def test_train_example_and_collate(self):
        class FakeTok:
            eos_token_id = 99

            def apply_chat_template(self, msgs, tokenize=False,
                                    add_generation_prompt=True):
                return "PROMPT"

            def __call__(self, text, add_special_tokens=False):
                if text == "PROMPT":
                    return {"input_ids": [1, 2, 3]}
                return {"input_ids": [4, 5]}

        ex = E70.make_train_example(FakeTok(), "q", "answer")
        self.assertEqual(ex["input_ids"], [1, 2, 3, 4, 5, 99])
        self.assertEqual(ex["labels"], [-100, -100, -100, 4, 5, 99])
        ids, labels, attn = E70.collate_examples(
            [ex, {"input_ids": [1, 2], "labels": [-100, 7]}], pad_id=0)
        self.assertEqual(tuple(ids.shape), (2, 6))
        self.assertEqual(tuple(labels.shape), (2, 6))
        self.assertEqual(tuple(attn.shape), (2, 6))
        self.assertEqual(int(attn[1].sum()), 2)
        self.assertEqual(int(labels[1, 1]), 7)

    def test_answer_span_mapping_fake(self):
        class FakeTok:
            def __call__(self, text, return_offsets_mapping=True):
                return {"offset_mapping": [(0, 0), (0, 5), (5, 10), (10, 15)]}

        self.assertEqual(E70.answer_span_idxs(FakeTok(), "0123456789abcde", 6, "6789"),
                         [2])
        with self.assertRaises(ValueError):
            E70.answer_span_idxs(FakeTok(), "0123456789abcde", 20, "zz")


def E69_serialize(q, scale, width):
    import e69_adapter_demo as E69
    return E69.serialize_packet(q, scale, width)


def E69_deserialize(blob, n, width):
    import e69_adapter_demo as E69
    return E69.deserialize_packets(blob, n, width)


if __name__ == "__main__":
    unittest.main()
