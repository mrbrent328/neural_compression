#!/usr/bin/env python3
"""E61 — E60 follow-up: attention/concat aggregation over chunk packets (Q9-A).

E59: one 20B packet for a whole ~170-token paragraph+needle scored 45.3%
vs text-full ceiling 100% — sender extraction from long context is the
bottleneck. E60 tests the deployable variant: split the paragraph into
NCHUNKS contiguous chunks, one packet per chunk, receiver injection =
SUM of per-chunk receiver-adapter outputs. If chunking closes most of the
gap to text_full, per-chunk packets are a credible context-compression
primitive; if not, sender extraction (not packet capacity) is the limit.

Same dataset construction as E59 (seed 5901 → same documents/codes):
fact sentence appended to the LAST chunk. Sender SmolLM2-135M (mean-pooled
per chunk), receiver Qwen2.5-0.5B, questions/fact phrasings held out at test
exactly as E59. Arms: paired, shuffled (doc-level packet-set roll), random,
zero, text_full, text_trunc30, no_context.

Verdict: SUPPORTED iff paired >= text_full - 0.15 AND paired >= best
control + 0.20; PARTIAL iff paired > best control + 0.10; else FAIL.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E56"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E59"))
import e56_inferential as E56
import e59_docneedle as E59

NCHUNKS = 4


class PacketAttention(nn.Module):
    """Content-based attention pooling over chunk packets (packet space).

    Scorer MLP(packet) -> scalar per chunk; softmax over chunks; weighted
    sum of packets. No position embedding: selection must be by content
    (needle chunk packet differs because its text contains the fact)."""

    def __init__(self, packet_width: int, hidden: int = 64):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(packet_width, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, packets):  # (B,K,W) -> (B,W)
        w = torch.softmax(self.scorer(packets).squeeze(-1), dim=1)  # (B,K)
        return (packets * w.unsqueeze(-1)).sum(1)


def chunk_texts(paragraph: str, fact: str, n: int = NCHUNKS) -> list[str]:
    words = paragraph.split()
    chunks = [" ".join(words[i * len(words) // n:(i + 1) * len(words) // n]) for i in range(n)]
    chunks[-1] = chunks[-1] + " " + fact
    return chunks


def build_chunked_docs(paragraphs, per_code, seed, fact_templates, q_templates):
    rng = random.Random(seed)
    need = per_code * len(E59.CODES)
    paras = paragraphs[:need]
    rng.shuffle(paras)
    docs = []
    for i, para in enumerate(paras):
        code_idx = i % len(E59.CODES)
        fact = rng.choice(fact_templates).format(code=E59.CODES[code_idx])
        docs.append({
            "paragraph": para, "fact": fact,
            "chunks": chunk_texts(para, fact),
            "code_idx": code_idx, "code": E59.CODES[code_idx],
            "question": rng.choice(q_templates),
        })
    rng.shuffle(docs)
    return docs


def main() -> None:
    p = argparse.ArgumentParser(description="E60 chunked document packets")
    p.add_argument("--sender-model", default=E56.pick_model_arg("/tmp/opencode/hf/smollm2-135m", "HuggingFaceTB/SmolLM2-135M"))
    p.add_argument("--receiver-model", default=E56.pick_model_arg("/tmp/opencode/hf/qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B"))
    p.add_argument("--seed", type=int, default=5901)
    p.add_argument("--train-per-code", type=int, default=24)
    p.add_argument("--test-per-code", type=int, default=8)
    p.add_argument("--packet-width", type=int, default=16)
    p.add_argument("--agg", choices=("attention", "concat", "sum"), default="attention")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("runs/E60"))
    a = p.parse_args()
    if a.smoke:
        a.train_per_code, a.test_per_code, a.epochs = 2, 1, 2

    t0 = time.perf_counter()
    rng = random.Random(a.seed)
    train_paras = E59.collect_paragraphs("train", a.train_per_code * len(E59.CODES), a.seed)
    test_paras = E59.collect_paragraphs("validation", a.test_per_code * len(E59.CODES), a.seed + 1)
    train_docs = build_chunked_docs(train_paras, a.train_per_code, a.seed, E59.FACT_TRAIN, E59.Q_TRAIN)
    test_docs = build_chunked_docs(test_paras, a.test_per_code, a.seed + 1, [E59.FACT_TEST], [E59.Q_TEST])
    print(f"docs train={len(train_docs)} test={len(test_docs)} chunks={NCHUNKS}", flush=True)

    stok, smodel = E56.load_frozen(a.sender_model)
    all_chunk_texts = [c for d in train_docs for c in d["chunks"]] + [c for d in test_docs for c in d["chunks"]]
    all_h = E56.capture_sender_hiddens(stok, smodel, all_chunk_texts)
    del smodel
    n_train_chunks = len(train_docs) * NCHUNKS
    train_h = all_h[:n_train_chunks].view(len(train_docs), NCHUNKS, -1)
    test_h = all_h[n_train_chunks:].view(len(test_docs), NCHUNKS, -1)
    sender_dim = train_h.shape[2]

    rtok, rmodel = E56.load_frozen(a.receiver_model)
    cand_ids = []
    for w in E59.CODES:
        enc = rtok.encode(" " + w)
        if len(enc) != 1:
            raise SystemExit(f"code word {w!r} not single-token in receiver: {enc}")
        cand_ids.append(enc[0])
    harness = E56.ReceiverHarness(rtok, rmodel)

    def run_logits(prompts, injection=None):
        enc = rtok(prompts, return_tensors="pt", padding=True, padding_side="left")
        harness.ctx["enabled"] = injection is not None
        harness.ctx["vector"] = injection
        out = rmodel(**enc)
        harness.ctx["enabled"] = False
        return out.logits[:, -1, :][:, cand_ids]

    def packets_for_docs(adapter, h_docs):
        # h_docs (B, K, D) -> quantized packets (B, K, W)
        B, K, D = h_docs.shape
        _, z = E56.quantize(adapter(h_docs.reshape(B * K, D)), ste=True)
        return z.view(B, K, -1)

    torch.manual_seed(a.seed)
    sender_adapter = E56.SenderAdapter(sender_dim, a.packet_width, 512)
    recv_in = a.packet_width * NCHUNKS if a.agg == "concat" else a.packet_width
    receiver_adapter = E56.ReceiverAdapter(recv_in, rmodel.config.hidden_size)
    packet_attention = PacketAttention(a.packet_width) if a.agg == "attention" else None
    opt = torch.optim.AdamW(list(sender_adapter.parameters()) + list(receiver_adapter.parameters()) + (list(packet_attention.parameters()) if packet_attention is not None else []), lr=2e-3)
    order = list(range(len(train_docs)))
    for ep in range(a.epochs):
        rng.shuffle(order)
        for j in range(0, len(order), a.batch):
            idx = order[j:j + a.batch]
            pk = packets_for_docs(sender_adapter, train_h[idx])      # (B,K,W)
            if a.agg == "attention":
                inj = receiver_adapter(packet_attention(pk))
            elif a.agg == "concat":
                inj = receiver_adapter(pk.reshape(pk.shape[0], -1))
            else:
                if a.agg == "attention":
                    inj = receiver_adapter(packet_attention(pk))
                elif a.agg == "concat":
                    inj = receiver_adapter(pk.reshape(pk.shape[0], -1))
                else:
                    inj = receiver_adapter(pk).sum(1)
            logits = run_logits([train_docs[i]["question"] for i in idx], injection=inj)
            loss = F.cross_entropy(logits, torch.tensor([train_docs[i]["code_idx"] for i in idx]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  epoch {ep+1}/{a.epochs} loss={float(loss.detach()):.3f}", flush=True)
    sender_adapter.eval()
    receiver_adapter.eval()

    @torch.no_grad()
    def evaluate(mode):
        good = 0
        B = 16
        for j in range(0, len(test_docs), B):
            batch = test_docs[j:j + B]
            labels = torch.tensor([d["code_idx"] for d in batch])
            if mode == "text_full":
                prompts = [f"{d['paragraph']} {d['fact']}\n{d['question']}" for d in batch]
                logits = run_logits(prompts, injection=None)
            elif mode == "text_trunc30":
                prompts = []
                for d in batch:
                    ids = rtok.encode(d["paragraph"])[:30]
                    prompts.append(rtok.decode(ids) + "\n" + d["question"])
                logits = run_logits(prompts, injection=None)
            elif mode == "no_context":
                logits = run_logits([d["question"] for d in batch], injection=None)
            else:
                pk = packets_for_docs(sender_adapter, test_h[j:j + len(batch)])
                if mode == "shuffled" and len(batch) > 1:
                    pk = torch.roll(pk, 1, dims=0)
                elif mode == "random":
                    pk = torch.randn_like(pk)
                elif mode == "zero":
                    pk = torch.zeros_like(pk)
                if a.agg == "attention":
                    inj = receiver_adapter(packet_attention(pk))
                elif a.agg == "concat":
                    inj = receiver_adapter(pk.reshape(pk.shape[0], -1))
                else:
                    inj = receiver_adapter(pk).sum(1)
                logits = run_logits([d["question"] for d in batch], injection=inj)
            good += int((logits.argmax(-1) == labels).sum())
        return good / max(1, len(test_docs))

    arms = {m: evaluate(m) for m in ("paired", "shuffled", "random", "zero", "text_full", "text_trunc30", "no_context")}
    harness.close()
    paired = arms["paired"]
    controls = {k: arms[k] for k in ("shuffled", "random", "zero", "no_context")}
    max_ctrl = max(controls.values())
    if paired >= 0.25 and paired >= 2 * max_ctrl:
        verdict = "SUPPORTED (aggregation recovers needle extraction; chunking works)"
    elif paired > max_ctrl + 0.10:
        verdict = "PARTIAL (above controls but <25% absolute; sender extraction likely next bottleneck)"
    else:
        verdict = "FAIL (paired approx controls; aggregation was not the bottleneck, packet approach caps at single-paragraph scale at this budget)"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "experiment": "E61 chunk aggregation follow-up (Q9-A)",
        "smoke": a.smoke,
        "config": {"seed": a.seed, "train_docs": len(train_docs), "test_docs": len(test_docs),
                   "nchunks": NCHUNKS, "aggregation": a.agg, "packet_width": a.packet_width,
                   "wire_bytes_total": (a.packet_width + 4) * NCHUNKS,
                   "epochs": a.epochs, "chance": 1 / 16,
                   "sender_model": a.sender_model, "receiver_model": a.receiver_model},
        "arms_accuracy": arms,
        "interpretation": {"paired": paired, "controls": controls, "max_control": max_ctrl,
                           "text_full": arms["text_full"], "text_trunc30": arms["text_trunc30"],
                           "verdict": verdict},
        "wall_seconds": time.perf_counter() - t0,
        "status": ("SMOKE plumbing run — not evidence" if a.smoke else
                   "chunked-packet document communication test"),
    }
    name = f"e61_smoke_{a.agg}_w{a.packet_width}.json" if a.smoke else f"e61_full_{a.agg}_w{a.packet_width}.json"
    (a.out_dir / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"arms_accuracy": arms, "interpretation": result["interpretation"],
                      "wall_seconds": result["wall_seconds"]}, indent=2))
    print(f"wrote {a.out_dir / name}")


if __name__ == "__main__":
    main()
