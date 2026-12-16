"""PS-LM plumbing tests. These verify the code paths function; they do NOT
train a model for capability (smoke steps only). Run: python -m pytest
tests/test_ps_lm.py -q  (or unittest)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ps_lm.accounting import count_params
from ps_lm.config import get_preset
from ps_lm.data import TokenArray, write_token_bin
from ps_lm.eval import evaluate_multiple_choice, evaluate_perplexity
from ps_lm.export import load_model, materialize_dense, save_checkpoint
from ps_lm.generate import ChatSession, SamplerConfig, generate_ids, stream_text
from ps_lm.model import PSLM
from ps_lm.tokenizer import ByteTokenizer, render_chat
from ps_lm.train import TrainConfig, train


def tiny_hybrid(mode="latent", mtp=0):
    cfg = get_preset("tiny", mode)
    cfg.mixer = "hybrid"; cfg.n_layers = 4
    cfg.gdn_heads = 4; cfg.gdn_head_dim = 32; cfg.mtp_heads = mtp
    cfg.validate()
    return cfg


class AccountingTests(unittest.TestCase):
    def test_counts_match_built_models(self):
        for mode in ("dense", "lowrank", "latent"):
            cfg = get_preset("tiny", mode)
            self.assertEqual(count_params(cfg)["persistent_total"],
                             sum(p.numel() for p in PSLM(cfg).parameters()), mode)
        cfg = tiny_hybrid(mtp=1)
        self.assertEqual(count_params(cfg)["persistent_total"],
                         sum(p.numel() for p in PSLM(cfg).parameters()))

    def test_latent_persists_fewer_than_lowrank_fewer_than_dense(self):
        # same geometry: parameter-count ordering must hold at every preset
        for preset in ("tiny", "research_small", "ps9b_equiv"):
            d = count_params(get_preset(preset, "dense"))["persistent_total"]
            l = count_params(get_preset(preset, "lowrank"))["persistent_total"]
            z = count_params(get_preset(preset, "latent"))["persistent_total"]
            self.assertLess(z, l, preset); self.assertLess(l, d, preset)

    def test_ps9b_equiv_is_dense_equivalent_9b_class(self):
        c = count_params(get_preset("ps9b_equiv", "latent"))
        self.assertTrue(7.5e9 < c["dense_equivalent_total"] < 9.5e9)
        self.assertLess(c["persistent_B"], 4.0)


class ModelTests(unittest.TestCase):
    def test_forward_backward_all_modes(self):
        for mode in ("dense", "lowrank", "latent"):
            cfg = get_preset("tiny", mode)
            m = PSLM(cfg)
            x = torch.randint(0, cfg.vocab_size, (2, 16))
            y = torch.randint(0, cfg.vocab_size, (2, 16))
            out = m(x, y)
            self.assertEqual(tuple(out.logits.shape), (2, 16, cfg.vocab_size))
            self.assertTrue(torch.isfinite(out.loss))
            out.loss.backward()
            self.assertTrue(any(p.grad is not None for p in m.parameters()))

    def test_latent_gradients_reach_z_and_constructor(self):
        cfg = get_preset("tiny", "latent"); m = PSLM(cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 8)); y = torch.randint(0, cfg.vocab_size, (2, 8))
        m(x, y).loss.backward()
        self.assertIsNotNone(m.blocks[0].mlp.gate.z.grad)
        self.assertIsNotNone(m.constructor.row_net[0].weight.grad)

    def test_materialisation_equivalence(self):
        for mode in ("dense", "lowrank", "latent"):
            cfg = get_preset("tiny", mode); m = PSLM(cfg).eval()
            x = torch.randint(0, cfg.vocab_size, (2, 12))
            with torch.no_grad():
                a = m(x).logits; b = materialize_dense(m)(x).logits
            # 1e-4: fp32 matmul-ordering diffs at calibrated factor scale (was ~0 with dead-init factors)
            self.assertLess(float((a - b).abs().max()), 1e-4, mode)

    def test_kv_cache_matches_full_forward(self):
        cfg = get_preset("tiny", "latent"); m = PSLM(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (1, 10))
        with torch.no_grad():
            full = m(x).logits[0, -1]
            out = m(x[:, :6], use_cache=True); past = out.past
            for i in range(6, 10):
                out = m(x[:, i:i + 1], past=past, use_cache=True, start_pos=i); past = out.past
            self.assertLess(float((full - out.logits[0, -1]).abs().max()), 1e-5)

    def test_hybrid_forward_causality_and_cache(self):
        cfg = tiny_hybrid("latent"); m = PSLM(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (1, 10))
        x2 = x.clone(); x2[0, -1] = (x2[0, -1] + 1) % cfg.vocab_size
        with torch.no_grad():
            a, b = m(x).logits, m(x2).logits
            self.assertLess(float((a[0, :-1] - b[0, :-1]).abs().max()), 1e-6)  # causal
            full = a[0, -1]
            out = m(x[:, :6], use_cache=True); past = out.past
            for i in range(6, 10):
                out = m(x[:, i:i + 1], past=past, use_cache=True, start_pos=i); past = out.past
            self.assertLess(float((full - out.logits[0, -1]).abs().max()), 1e-5)

    def test_mtp_aux_loss(self):
        cfg = get_preset("tiny", "latent"); cfg.mtp_heads = 1
        m = PSLM(cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 8)); y = torch.randint(0, cfg.vocab_size, (2, 8))
        out = m(x, y)
        self.assertIsNotNone(out.aux_loss); self.assertTrue(torch.isfinite(out.aux_loss))

    def test_factor_cache_used_in_eval_and_cleared_on_train(self):
        cfg = get_preset("tiny", "latent"); m = PSLM(cfg).eval()
        key = (0, 0)
        x = torch.randint(0, cfg.vocab_size, (1, 4))
        with torch.no_grad():
            m(x)
        self.assertIn(key, m.constructor.cache)
        m.train()
        self.assertEqual(m.constructor.cache, {})


class InteractionTests(unittest.TestCase):
    def test_byte_tokenizer_lossless(self):
        t = ByteTokenizer()
        s = "héllo — persistent structure ✓"
        self.assertEqual(t.decode(t.encode(s)), s)

    def test_generate_and_stream(self):
        cfg = get_preset("tiny", "latent"); m = PSLM(cfg).eval()
        t = ByteTokenizer()
        ids = generate_ids(m, t.encode("hi"), 6, SamplerConfig(greedy=True))
        self.assertEqual(len(ids), 6)
        chunks = list(stream_text(m, t, "hi", 4, SamplerConfig(greedy=True)))
        self.assertEqual(len(chunks), 4)

    def test_chat_session_turns(self):
        cfg = get_preset("tiny", "dense"); m = PSLM(cfg).eval()
        chat = ChatSession(m, ByteTokenizer(), sampler=SamplerConfig(greedy=True), max_new_tokens=4)
        reply = chat.reply("hello")
        self.assertIsInstance(reply, str)
        self.assertEqual([msg["role"] for msg in chat.messages], ["user", "assistant"])
        self.assertIn("<|im_start|>user", render_chat(chat.messages))

    def test_save_load_roundtrip(self):
        cfg = get_preset("tiny", "latent"); m = PSLM(cfg).eval()
        with tempfile.TemporaryDirectory() as d:
            p = save_checkpoint(m, Path(d) / "ck.pt")
            m2 = load_model(p)
            x = torch.randint(0, cfg.vocab_size, (1, 6))
            with torch.no_grad():
                self.assertLess(float((m(x).logits - m2(x).logits).abs().max()), 1e-6)


class DataEvalTrainTests(unittest.TestCase):
    def test_token_bin_and_perplexity(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_token_bin(Path(d) / "t.bin", list(b"abc abc abc " * 100))
            toks = TokenArray.from_bin(p)
            cfg = get_preset("tiny", "latent"); m = PSLM(cfg).eval()
            r = evaluate_perplexity(m, toks, context=32, stride=16, batch_size=2)
            self.assertGreater(r["scored_tokens"], 0)
            self.assertTrue(np.isfinite(r["loss"]))

    def test_multiple_choice(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mc.jsonl"
            p.write_text(json.dumps({"prompt": "the cat sat on the ",
                                     "choices": ["mat", "zzz"], "answer": 0}) + "\n")
            cfg = get_preset("tiny", "latent"); m = PSLM(cfg).eval()
            r = evaluate_multiple_choice(m, ByteTokenizer(), p)
            self.assertEqual(r["n"], 1); self.assertIn(r["acc_raw"], (0.0, 1.0))

    def test_trainer_smoke_writes_checkpoints(self):
        with tempfile.TemporaryDirectory() as d:
            s = train(TrainConfig(preset="tiny", mode="latent", smoke=True, output_dir=d))
            out = Path(s["output_dir"])
            for f in ("latest.pt", "best.pt", "metrics.jsonl", "summary.json"):
                self.assertTrue((out / f).exists(), f)
            # trainer checkpoints load through the interaction-layer loader
            m = load_model(out / "best.pt")
            self.assertEqual(m.cfg.mode, "latent")


if __name__ == "__main__":
    unittest.main()
