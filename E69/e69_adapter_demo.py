#!/usr/bin/env python3
"""E69 — Packet adapter demo: 20B packet as frozen-model input adapter (Q17).

Single-needle E64 protocol with E66 per-token LayerNorm fix kept (E64
single attention-pooled 20B packet, randomized needle position, held-out
docs). Demonstrates the practical claims of the packet interface:
- text_full vs packet accuracy;
- receiver input tokens cut;
- receiver prefill wall-clock on AetalD;
- packet bytes on disk (int8 16B + fp32 scale 4B = 20B);
- same disk-loaded packet reused across 5 held-out question phrasings
  with zero sender re-runs;
- shuffled/zero packet controls (must be ~chance; stop/check hook otherwise).

Locked Q17 bands (ledger, pre-registered before runs):
  SUPPORTED iff packet >= 0.90 * text_full AND token cut >= 10x AND
    reuse >= packet - 0.05 AND max(shuffled, zero) < 0.15 AND hooks live.
  FAIL iff packet < 0.50 OR max(shuffled, zero) >= 0.15 (suspect hook/path).
  PARTIAL otherwise (accuracy holds but reuse degrades, or other missed
    criterion; report exact missed criterion).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "E56"))
sys.path.insert(0, str(ROOT / "E59"))
sys.path.insert(0, str(ROOT / "E64"))
import e56_inferential as E56
import e59_docneedle as E59
import e64_position as E64

# Five distinct held-out question phrasings. Phrasing 1 is E64's held-out
# Q_TEST (the standard single-question packet arm); others are held out from
# both Q_TRAIN templates.
REUSE_QUESTIONS = [
    "Tell me: which reference code labels this passage? Answer:",
    "Which reference code is assigned to this passage? Answer:",
    "Please provide the reference code that tags this passage. Answer:",
    "Identify the reference code attached to this passage. Answer:",
    "State the reference code associated with this passage. Answer:",
]
CONTROL_ABOVE_CHANCE = 0.15
CHANCE = 1.0 / 16.0


class LayerNormAttentionPool(nn.Module):
    """E64 single learned-query attention pooling + E66 per-token LN fix.

    Per-token LayerNorm is applied before the key/attention and pooling, so
    SmolLM2's token-0 hidden outlier cannot dominate the softmax. Query init
    std 0.5 follows E66/E67 (unit-RMS normalized token hiddens).
    """

    def __init__(self, dim: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(dim) * 0.5)
        self.key = nn.Linear(dim, dim, bias=False)

    def attention(self, h):  # (T,D) -> (T,)
        h = F.layer_norm(h, (h.shape[-1],))
        scores = (self.key(h) @ self.query) / math.sqrt(h.shape[1])
        return torch.softmax(scores, dim=0)

    def forward(self, h):  # (T,D) -> (D,)
        h = F.layer_norm(h, (h.shape[-1],))
        scores = (self.key(h) @ self.query) / math.sqrt(h.shape[1])
        w = torch.softmax(scores, dim=0)
        return (h * w.unsqueeze(1)).sum(0)


def decide_verdict(packet_acc, text_full_acc, token_cut, reuse_acc, controls,
                   hooks_live=True):
    """Locked Q17 band operationalization (ledger)."""
    ctrl_max = max(controls["shuffled"], controls["zero"])
    if packet_acc < 0.50:
        return "FAIL (packet accuracy <50%)"
    if ctrl_max >= CONTROL_ABOVE_CHANCE:
        return "FAIL (controls above chance; stop/check hook/path)"
    if not hooks_live:
        return "FAIL (hook checks not live)"
    failed = []
    if packet_acc < 0.90 * text_full_acc:
        failed.append("accuracy <90% text_full")
    if token_cut < 10.0:
        failed.append("token cut <10x")
    if reuse_acc < packet_acc - 0.05:
        failed.append("reuse degraded >5pts")
    if not failed:
        return ("SUPPORTED (packet >=90% text_full, receiver tokens cut >=10x, "
                "reuse within 5pts)")
    return "PARTIAL (" + ", ".join(failed) + ")"


def span_token_idxs(offsets, start: int, end: int):
    """Token indices whose character offsets overlap [start, end)."""
    return [i for i, (a, b) in enumerate(offsets)
            if a != b and a < end and b > start]


def answer_code_span(tok, text: str, doc: dict):
    enc = tok(text, return_offsets_mapping=True)
    fs = text.find(doc["fact"])
    if fs < 0:
        raise ValueError(f"E69 fact not found: {doc['fact']!r}")
    cl = doc["fact"].find(doc["code"])
    if cl < 0:
        raise ValueError(f"E69 code not in fact: {doc['code']!r}")
    idxs = span_token_idxs(enc["offset_mapping"], fs + cl, fs + cl + len(doc["code"]))
    if not idxs:
        raise ValueError(f"empty E69 answer-code span for {doc['code']!r}")
    return idxs


def aggregate(values):
    if not values:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    t = torch.tensor(values, dtype=torch.float64)
    return {"n": len(values), "mean": float(t.mean()), "std": float(t.std(unbiased=False)),
            "min": float(t.min()), "max": float(t.max())}


def serialize_packet(q, scale, packet_width: int) -> bytes:
    q_np = q.detach().cpu().numpy().astype(np.int8).reshape(-1)
    if q_np.size != packet_width:
        raise ValueError(f"packet width mismatch: {q_np.size} vs {packet_width}")
    return q_np.tobytes() + struct.pack("<f", float(scale))


def deserialize_packets(blob: bytes, n: int, packet_width: int):
    step = packet_width + 4
    if len(blob) != n * step:
        raise ValueError(f"packet blob size {len(blob)} != {n * step}")
    rows = []
    for i in range(n):
        chunk = blob[i * step:(i + 1) * step]
        q = np.frombuffer(chunk[:packet_width], dtype=np.int8).astype(np.float32)
        s = struct.unpack("<f", chunk[packet_width:])[0]
        rows.append(torch.from_numpy(q * s))
    return torch.stack(rows)


def token_stats(tok, prompts, batch=16):
    counts, padded_total = [], 0
    for s in range(0, len(prompts), batch):
        enc = tok(prompts[s:s + batch], return_tensors="pt", padding=True,
                  padding_side="left")
        mask = enc["attention_mask"]
        counts.extend(mask.sum(1).tolist())
        padded_total += int(enc["input_ids"].numel())
    return {
        "n": len(counts),
        "total_unpadded": int(sum(counts)),
        "mean_unpadded": float(sum(counts)) / max(1, len(counts)),
        "min_unpadded": int(min(counts)) if counts else None,
        "max_unpadded": int(max(counts)) if counts else None,
        "padded_total": padded_total,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="E69 packet adapter demo (Q17)")
    p.add_argument("--sender-model", default=E56.pick_model_arg("/tmp/opencode/hf/smollm2-135m", "HuggingFaceTB/SmolLM2-135M"))
    p.add_argument("--receiver-model", default=E56.pick_model_arg("/tmp/opencode/hf/qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B"))
    p.add_argument("--seed", type=int, default=5901)
    p.add_argument("--train-per-code", type=int, default=24)
    p.add_argument("--test-per-code", type=int, default=8)
    p.add_argument("--packet-width", type=int, default=16)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--timing-repeats", type=int, default=3)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("runs/E69"))
    a = p.parse_args()
    if a.smoke:
        a.train_per_code, a.test_per_code, a.epochs = 2, 1, 2
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rng = random.Random(a.seed)
    assert REUSE_QUESTIONS[0] == E59.Q_TEST, "phrasing 1 must be E64 Q_TEST"

    # E64 single-needle protocol: NCHUNKS=1, randomized needle position.
    E64.NCHUNKS = 1
    train_paras = E59.collect_paragraphs("train", a.train_per_code * len(E59.CODES), a.seed)
    test_paras = E59.collect_paragraphs("validation", a.test_per_code * len(E59.CODES), a.seed + 1)
    train_docs = E64.build_chunked_docs(train_paras, a.train_per_code, a.seed,
                                        E59.FACT_TRAIN, E59.Q_TRAIN, "random")
    test_docs = E64.build_chunked_docs(test_paras, a.test_per_code, a.seed + 1,
                                       [E59.FACT_TEST], [E59.Q_TEST], "random")
    for d in test_docs:
        d["text"] = " ".join(d["chunks"])
    for d in train_docs:
        d["text"] = " ".join(d["chunks"])
    print(f"E69 packet adapter demo train={len(train_docs)} test={len(test_docs)} "
          f"chunks={E64.NCHUNKS}", flush=True)

    # ---- Sender frozen capture + LayerNorm scale checks --------------------
    stok, smodel = E56.load_frozen(a.sender_model)
    train_tok = E64.capture_tokens(stok, smodel, [d["text"] for d in train_docs])
    test_tok = E64.capture_tokens(stok, smodel, [d["text"] for d in test_docs])
    sender_dim = train_tok[0].shape[1]
    n_inspect = min(16, len(test_tok))
    raw_token0_max = max(float(test_tok[i][0].abs().max()) for i in range(n_inspect))
    raw_other_max = max(float(test_tok[i][1:].abs().max()) for i in range(n_inspect)
                        if test_tok[i].shape[0] > 1)
    ln_h = F.layer_norm(test_tok[0], (sender_dim,))
    ln_max = float(ln_h.abs().max())
    del smodel
    print(f"  sender hidden raw token0_max={raw_token0_max:.2f} "
          f"other_max={raw_other_max:.2f} -> LN max_abs={ln_max:.2f}", flush=True)

    # ---- Receiver frozen load ---------------------------------------------
    rtok, rmodel = E56.load_frozen(a.receiver_model)
    cand_ids = []
    for w in E59.CODES:
        enc = rtok.encode(" " + w)
        if len(enc) != 1:
            raise SystemExit(f"code word {w!r} not single-token in receiver: {enc}")
        cand_ids.append(enc[0])
    harness = E56.ReceiverHarness(rtok, rmodel)
    device_name = socket.gethostname()
    print(f"  device host={device_name} cuda_available={torch.cuda.is_available()} "
          f"torch_threads={torch.get_num_threads()}", flush=True)

    def forward_batch(prompts, injection=None):
        enc = rtok(prompts, return_tensors="pt", padding=True, padding_side="left")
        harness.ctx["enabled"] = injection is not None
        harness.ctx["vector"] = injection
        out = rmodel(**enc)
        harness.ctx["enabled"] = False
        return out.logits[:, -1, :][:, cand_ids]

    if True:
        def run_logits(prompts, injection=None):
            return forward_batch(prompts, injection)

        # ---- Train E64-style sender pooling (LN fix) + adapters -----------
        torch.manual_seed(a.seed)
        pool = LayerNormAttentionPool(sender_dim)
        sender_adapter = E56.SenderAdapter(sender_dim, a.packet_width, 512)
        receiver_adapter = E56.ReceiverAdapter(a.packet_width, rmodel.config.hidden_size)
        opt = torch.optim.AdamW(
            list(pool.parameters()) + list(sender_adapter.parameters())
            + list(receiver_adapter.parameters()), lr=2e-3)

        def doc_packet(h, ste=True):
            pooled = pool(h)
            _, z = E56.quantize(sender_adapter(pooled.unsqueeze(0)), ste=ste)
            return z.squeeze(0)

        order = list(range(len(train_docs)))
        loss_history = []
        for ep in range(a.epochs):
            rng.shuffle(order)
            for s in range(0, len(order), a.batch):
                idx = order[s:s + a.batch]
                pk = torch.stack([doc_packet(train_tok[i], ste=True) for i in idx])
                inj = receiver_adapter(pk)
                prompts = [train_docs[i]["question"] for i in idx]
                labels = torch.tensor([train_docs[i]["code_idx"] for i in idx])
                logits = forward_batch(prompts, injection=inj)
                loss = F.cross_entropy(logits, labels)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            loss_history.append(float(loss.detach()))
            if (ep + 1) % 2 == 0 or ep == 0:
                print(f"  epoch {ep+1}/{a.epochs} loss={loss_history[-1]:.3f}", flush=True)
        pool.eval(); sender_adapter.eval(); receiver_adapter.eval()

        with torch.no_grad():
            # ---- Attention / answer-span checks + 3 examples ------------------
            code_spans = [answer_code_span(stok, d["text"], d) for d in test_docs]
            code_lens = [len(s) for s in code_spans]
            masses, entropies, max_weights, sum_errors = [], [], [], []
            examples = []
            for i, d in enumerate(test_docs):
                w = pool.attention(test_tok[i])
                sum_errors.append(abs(float(w.sum()) - 1.0))
                masses.append(float(w[code_spans[i]].sum()))
                entropies.append(float(-(w * torch.log(w + 1e-12)).sum()))
                max_weights.append(float(w.max()))
                if i < 3:
                    ids = stok(d["text"], return_offsets_mapping=False)["input_ids"]
                    top = torch.topk(w, min(8, len(w))).indices.tolist()
                    cat = set(code_spans[i])
                    examples.append({
                        "doc": i, "query_slot": None, "fact": d["fact"],
                        "code": d["code"], "pos_frac": d["pos_frac"],
                        "text_tail": d["text"][-240:],
                        "top_tokens": [{"idx": int(t), "text": stok.decode([ids[t]]),
                                        "weight": float(w[t]),
                                        "category": "answer_code" if t in cat else "other"}
                                       for t in top],
                        "answer_code_mass": float(w[code_spans[i]].sum()),
                    })
            pool_abs_vals = [float(pool(test_tok[i]).abs().mean()) for i in range(len(test_docs))]
            attention_check = {
                "answer_code_mass": aggregate(masses),
                "entropy": aggregate(entropies),
                "max_weight": aggregate(max_weights),
                "max_sum_error": float(max(sum_errors)),
                "code_span_len_min": int(min(code_lens)),
                "code_span_len_max": int(max(code_lens)),
                "pooled_abs_mean": aggregate(pool_abs_vals),
            }
            assert attention_check["max_sum_error"] < 1e-4, attention_check
            if not a.smoke:
                assert attention_check["answer_code_mass"]["mean"] > 0.25, (
                    "pooling not attending to answer-code span", attention_check)
            print("  attention_check:", {k: (round(v["mean"], 4) if isinstance(v, dict) else round(v, 4))
                                        for k, v in attention_check.items()}, flush=True)
    
            # ---- Quantize packets, serialize to disk (20 B each) --------------
            qs, scales, z_mem = [], [], []
            for h in test_tok:
                pooled = pool(h)
                (q, scale), z = E56.quantize(sender_adapter(pooled.unsqueeze(0)), ste=False)
                qs.append(q.squeeze(0).detach().cpu())
                scales.append(scale.squeeze(0).detach().cpu())
                z_mem.append(z.squeeze(0).detach().cpu())
            z_mem = torch.stack(z_mem)
            raw_blob = b"".join(serialize_packet(qs[i], scales[i], a.packet_width)
                                for i in range(len(test_docs)))
            packets_path = a.out_dir / "packets_test.bin"
            example_packet_path = a.out_dir / "packet_000.bin"
            packets_path.write_bytes(raw_blob)
            example_packet_path.write_bytes(raw_blob[:(a.packet_width + 4)])
            blob = packets_path.read_bytes()
            z_disk = deserialize_packets(blob, len(test_docs), a.packet_width)
            roundtrip_error = float((z_disk - z_mem).abs().max())
            def disk_stats(path):
                st = os.stat(path)
                return {"logical_bytes": int(st.st_size),
                        "fs_block_bytes": int(getattr(st, "st_blocks", 0) * 512)}
            packet_disk = {
                "packet_width": a.packet_width,
                "bytes_per_packet_payload": a.packet_width + 4,
                "payload_format": "int8 payload (packet_width) + little-endian fp32 scale (4)",
                "n_packets": len(test_docs),
                "combined_file": str(packets_path),
                "combined_disk": disk_stats(packets_path),
                "example_file": str(example_packet_path),
                "example_disk": disk_stats(example_packet_path),
                "roundtrip_max_abs_error": roundtrip_error,
            }
            assert packet_disk["combined_disk"]["logical_bytes"] == len(test_docs) * (a.packet_width + 4)
            assert packet_disk["example_disk"]["logical_bytes"] == a.packet_width + 4
            assert roundtrip_error < 1e-4, packet_disk
            print("  packet_disk:", packet_disk, flush=True)
    
            # ---- Packet scale / hook checks -----------------------------------
            gaps = (z_disk[1:] - z_disk[:-1]).abs().mean(dim=1)
            packet_abs = float(z_disk.abs().mean())
            gap_mean = float(gaps.mean())
            gap_min = float(gaps.min())
            inj_all = receiver_adapter(z_disk)
            inj_shuffled = receiver_adapter(torch.roll(z_disk, 1, dims=0))
            inj_zero = receiver_adapter(torch.zeros_like(z_disk))
            probe_docs = test_docs[:min(32, len(test_docs))]
            probe_q = [REUSE_QUESTIONS[0]] * len(probe_docs)
            base_logits = run_logits(probe_q, injection=None)
            packet_logits = run_logits(probe_q, injection=receiver_adapter(z_disk[:len(probe_docs)]))
            shuffled_logits = run_logits(probe_q, injection=receiver_adapter(torch.roll(z_disk, 1, dims=0)[:len(probe_docs)]))
            zero_logits = run_logits(probe_q, injection=receiver_adapter(torch.zeros_like(z_disk[:len(probe_docs)])))
            raw_sender_out_abs = float(torch.stack([
                sender_adapter(pool(test_tok[i]).unsqueeze(0)).abs().mean()
                for i in range(min(16, len(test_docs)))
            ]).mean())
            hook_check = {
                "packet_abs": packet_abs,
                "packet_gap_neighbor_mean": gap_mean,
                "packet_gap_neighbor_min": gap_min,
                "packet_gap_fraction_of_abs": gap_mean / max(1e-12, packet_abs),
                "sender_adapter_raw_output_abs": raw_sender_out_abs,
                "receiver_adapter_injection_abs": float(inj_all.abs().mean()),
                "injection_moves_logits_packet_mean_abs": float((packet_logits - base_logits).abs().mean()),
                "injection_moves_logits_shuffled_mean_abs": float((shuffled_logits - base_logits).abs().mean()),
                "injection_moves_logits_zero_mean_abs": float((zero_logits - base_logits).abs().mean()),
            }
            assert gap_mean > 0 and hook_check["packet_gap_fraction_of_abs"] > 0.005, hook_check
            assert not torch.allclose(packet_logits, base_logits), "hook not firing: injection did not move logits"
            assert not torch.allclose(shuffled_logits, base_logits), "shuffled injection did not move logits"
            assert not torch.allclose(zero_logits, base_logits), "zero injection did not move logits"
            print("  hook_check:", {k: round(v, 6) for k, v in hook_check.items()}, flush=True)
    
            # ---- Accuracy arms from disk-loaded packets -----------------------
            B = 16
            labels = [d["code_idx"] for d in test_docs]
    
            def predict(prompts, injections=None):
                preds = []
                for s in range(0, len(prompts), B):
                    pp = prompts[s:s + B]
                    inj = injections[s:s + len(pp)] if injections is not None else None
                    logits = forward_batch(pp, injection=inj)
                    preds.extend(logits.argmax(-1).tolist())
                return preds
    
            def accuracy(preds):
                return float(sum(int(p == y) for p, y in zip(preds, labels)) / len(labels))
    
            std_q = [d["question"] for d in test_docs]
            assert all(q == REUSE_QUESTIONS[0] for q in std_q), "test doc question differs from Q_TEST"
            preds_text_full = predict([f"{d['text']}\n{d['question']}" for d in test_docs], None)
            preds_packet = predict(std_q, inj_all)
            preds_shuffled = predict(std_q, inj_shuffled)
            preds_zero = predict(std_q, inj_zero)
            preds_no_context = predict(std_q, None)
    
            reuse_preds = {}
            reuse_acc = {}
            for qi, q in enumerate(REUSE_QUESTIONS):
                pr = predict([q] * len(test_docs), inj_all)
                reuse_preds[q] = pr
                reuse_acc[q] = accuracy(pr)
            reuse_accuracy = float(np.mean(list(reuse_acc.values())))
    
            arms = {
                "text_full": accuracy(preds_text_full),
                "packet": accuracy(preds_packet),
                "packet_reuse": reuse_accuracy,
                "shuffled": accuracy(preds_shuffled),
                "zero": accuracy(preds_zero),
                "no_context": accuracy(preds_no_context),
            }
            reuse_detail = {q: reuse_acc[q] for q in REUSE_QUESTIONS}
    
            # ---- Receiver input tokens per arm --------------------------------
            token_text_full = token_stats(rtok, [f"{d['text']}\n{d['question']}" for d in test_docs], B)
            token_packet = token_stats(rtok, std_q, B)
            token_reuse_per_q = {q: token_stats(rtok, [q] * len(test_docs), B) for q in REUSE_QUESTIONS}
            token_reuse_total = {
                "n_prompts": sum(x["n"] for x in token_reuse_per_q.values()),
                "total_unpadded": sum(x["total_unpadded"] for x in token_reuse_per_q.values()),
                "mean_unpadded": float(sum(x["total_unpadded"] for x in token_reuse_per_q.values())
                                       / max(1, sum(x["n"] for x in token_reuse_per_q.values()))),
                "padded_total": sum(x["padded_total"] for x in token_reuse_per_q.values()),
            }
            token_cut = token_text_full["mean_unpadded"] / max(1e-9, token_packet["mean_unpadded"])
    
            # ---- Receiver prefill wall-clock on AetalD ------------------------
            def prefill_pass(prompts, injections):
                t = time.perf_counter()
                for s in range(0, len(prompts), B):
                    pp = prompts[s:s + B]
                    enc = rtok(pp, return_tensors="pt", padding=True, padding_side="left")
                    inj = injections[s:s + len(pp)] if injections is not None else None
                    harness.ctx["enabled"] = inj is not None
                    harness.ctx["vector"] = inj
                    out = rmodel(**enc)
                    harness.ctx["enabled"] = False
                    _ = out.logits[:, -1, :][:, cand_ids]
                return time.perf_counter() - t
    
            def time_prefill(prompts, injections, repeats):
                prefill_pass(prompts, injections)  # warmup pass
                samples = [prefill_pass(prompts, injections) for _ in range(repeats)]
                median = float(np.median(samples))
                return {
                    "samples_s": [float(x) for x in samples],
                    "median_s": median,
                    "per_doc_ms": median / len(prompts) * 1000.0,
                }
    
            text_full_prompts = [f"{d['text']}\n{d['question']}" for d in test_docs]
            prefill_text_full = time_prefill(text_full_prompts, None, a.timing_repeats)
            prefill_packet = time_prefill(std_q, inj_all, a.timing_repeats)
            prefill_reuse_per_q = {}
            for q in REUSE_QUESTIONS:
                prefill_reuse_per_q[q] = time_prefill([q] * len(test_docs), inj_all,
                                                       a.timing_repeats)
            reuse_total_median = float(sum(x["median_s"] for x in prefill_reuse_per_q.values()))
            prefill_reuse_total = {
                "per_question": prefill_reuse_per_q,
                "total_five_phrasing_median_s": reuse_total_median,
                "per_doc_5phrasing_ms": reuse_total_median / len(test_docs) * 1000.0,
            }
    
            # ---- Sender packet-construction time + zero sender calls in reuse -
            # From captured sender hiddens (pool + sender_adapter + quantize);
            # frozen SmolLM2 forward is not included. Reuse arm does not call any
            # of this: packets are read from disk.
            sample_dts = []
            for _ in range(a.timing_repeats):
                t = time.perf_counter()
                for h in test_tok:
                    pooled = pool(h)
                    _ = E56.quantize(sender_adapter(pooled.unsqueeze(0)), ste=False)
                sample_dts.append(time.perf_counter() - t)
            sender_construction = {
                "samples_s": sample_dts,
                "median_s": float(np.median(sample_dts)),
                "per_doc_ms": float(np.median(sample_dts)) / len(test_docs) * 1000.0,
                "boundary": "pool + sender_adapter + quantize on captured sender hiddens; excludes frozen SmolLM2 forward and disk write",
            }
            sender_reuse_calls = 0
            sender_reuse_seconds = 0.0
    
            controls = {"shuffled": arms["shuffled"], "zero": arms["zero"]}
            hooks_live = True
            verdict = decide_verdict(arms["packet"], arms["text_full"], token_cut,
                                     reuse_accuracy, controls, hooks_live=hooks_live)
            result = {
                "experiment": "E69 packet adapter demo (Q17)",
                "smoke": a.smoke,
                "config": {
                    "seed": a.seed, "train_docs": len(train_docs), "test_docs": len(test_docs),
                    "train_per_code": a.train_per_code, "test_per_code": a.test_per_code,
                    "epochs": a.epochs, "batch": a.batch, "packet_width": a.packet_width,
                    "chance": CHANCE, "sender_model": a.sender_model,
                    "receiver_model": a.receiver_model,
                    "pooling": "E64 single learned-query attention pooling + E66 per-token LayerNorm fix; query init std 0.5",
                    "protocol": "E64 single-needle randomized position; NCHUNKS=1",
                    "host": device_name, "torch_threads": torch.get_num_threads(),
                    "timing_repeats": a.timing_repeats,
                    "reuse_questions": REUSE_QUESTIONS,
                    "token_cut_definition": "mean unpadded receiver prompt tokens text_full / packet (standard Q_TEST)",
                    "reuse_accuracy_definition": "mean accuracy over 5 held-out question phrasings with same disk-loaded packets",
                },
                "loss_history": loss_history,
                "arms_accuracy": arms,
                "reuse_accuracy_per_phrasing": reuse_detail,
                "controls": controls,
                "control_max": max(controls.values()),
                "control_above_chance_threshold": CONTROL_ABOVE_CHANCE,
                "token_cut": token_cut,
                "receiver_input_tokens": {
                    "text_full": token_text_full,
                    "packet": token_packet,
                    "packet_reuse_total": token_reuse_total,
                    "packet_reuse_per_question": token_reuse_per_q,
                },
                "prefill_time": {
                    "text_full": prefill_text_full,
                    "packet": prefill_packet,
                    "packet_reuse": prefill_reuse_total,
                    "host": device_name,
                    "device": "cpu" if not torch.cuda.is_available() else "cuda",
                    "boundary": "receiver prompt tokenization + frozen receiver forward + injection hook to candidate logits; batch 16; 1 warmup + repeats; injection vectors precomputed",
                },
                "packet_construction_sender": sender_construction,
                "packet_reuse_sender_calls": sender_reuse_calls,
                "packet_reuse_sender_seconds": sender_reuse_seconds,
                "packet_disk": packet_disk,
                "attention_check": attention_check,
                "examples": examples,
                "hook_check": hook_check,
                "scale_log": {
                    "hidden_token0_max_abs_raw": raw_token0_max,
                    "hidden_other_max_abs_raw": raw_other_max,
                    "hidden_ln_max_abs": ln_max,
                },
                "interpretation": {
                    "packet_vs_text_full_ratio": arms["packet"] / max(1e-9, arms["text_full"]),
                    "reuse_minus_packet": reuse_accuracy - arms["packet"],
                    "locked_bands": "SUPPORTED iff packet>=0.90*text_full AND token_cut>=10x AND reuse>=packet-0.05 AND controls<0.15 AND hooks live; FAIL iff packet<0.50 OR controls>=0.15; else PARTIAL",
                    "verdict": verdict,
                },
                "verdict": verdict,
                "wall_seconds": time.perf_counter() - t0,
                "status": ("SMOKE plumbing run — not evidence" if a.smoke else
                           "packet adapter demo (pre-registered Q17 bands)"),
            }
            # save compact checkpoint/adapters locally (for traceability; not a result)
            try:
                torch.save({
                    "pool": pool.state_dict(),
                    "sender_adapter": sender_adapter.state_dict(),
                    "receiver_adapter": receiver_adapter.state_dict(),
                    "config": result["config"],
                }, a.out_dir / ("e69_smoke_adapters.pt" if a.smoke else "e69_full_adapters.pt"))
            except Exception as e:  # pragma: no cover
                print("  checkpoint save skipped:", e, flush=True)
            harness.close()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    name = "e69_smoke.json" if a.smoke else "e69_full.json"
    (a.out_dir / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "verdict": verdict,
        "arms_accuracy": arms,
        "text_full": arms["text_full"],
        "packet": arms["packet"],
        "reuse": reuse_accuracy,
        "controls": controls,
        "token_cut": token_cut,
        "reuse_per_phrasing": reuse_detail,
        "prefill_median_s": {"text_full": prefill_text_full["median_s"],
                             "packet": prefill_packet["median_s"],
                             "reuse_total": reuse_total_median},
        "packet_disk": packet_disk,
        "wall_seconds": result["wall_seconds"],
    }, indent=2))
    print(f"wrote {a.out_dir / name}")


if __name__ == "__main__":
    main()
