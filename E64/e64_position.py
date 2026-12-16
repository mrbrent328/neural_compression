#!/usr/bin/env python3
"""E64 — Needle-position generalization (Q12 follow-up to E63).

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
import math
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


class AttentionPool(nn.Module):
    """Single learned query pooling over token hiddens (content selection).

    Justification (in ledger Q9-A): one query shared across chunks/docs,
    no position embedding — selection must be by token content (codeword
    tokens vs filler), the only mechanism that can generalize across
    documents. Mean pooling is content-blind and dilutes the needle."""

    def __init__(self, dim: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(dim) * 0.02)
        self.key = nn.Linear(dim, dim, bias=False)

    def forward(self, h):  # (T,D) -> (D,)
        scores = (self.key(h) @ self.query) / math.sqrt(h.shape[1])
        w = torch.softmax(scores, dim=0)
        return (h * w.unsqueeze(1)).sum(0)


@torch.no_grad()
def capture_tokens(tok, model, texts, batch: int = 32):
    """Per-text middle-layer token hiddens (list of (T,D)), right-padding assumed."""
    layers = E56.decoder_layers(model)
    li = len(layers) // 2
    outs = []
    for j in range(0, len(texts), batch):
        enc = tok(texts[j:j + batch], return_tensors="pt", padding=True)
        out = model(**enc, output_hidden_states=True)
        h = out.hidden_states[li + 1]
        for b, L in enumerate(enc["attention_mask"].sum(1).tolist()):
            outs.append(h[b, :L].detach().clone())
    return outs


def chunk_texts(paragraph: str, fact: str, n: int | None = None, pos_frac: float = 1.0) -> list[str]:
    if n is None:
        n = NCHUNKS
    words = paragraph.split()
    k = int(pos_frac * len(words))
    full = " ".join(words[:k] + [fact] + words[k:])
    fwords = full.split()
    return [" ".join(fwords[i * len(fwords) // n:(i + 1) * len(fwords) // n]) for i in range(n)]


def build_chunked_docs(paragraphs, per_code, seed, fact_templates, q_templates, position_mode="random"):
    rng = random.Random(seed)
    need = per_code * len(E59.CODES)
    paras = paragraphs[:need]
    rng.shuffle(paras)
    docs = []
    for i, para in enumerate(paras):
        code_idx = i % len(E59.CODES)
        fact = rng.choice(fact_templates).format(code=E59.CODES[code_idx])
        pos_frac = 1.0 if position_mode == "tail" else rng.choice([0.0, 0.5, 1.0])
        docs.append({
            "paragraph": para, "fact": fact, "pos_frac": pos_frac,
            "chunks": chunk_texts(para, fact, pos_frac=pos_frac),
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
    p.add_argument("--train-position", choices=("tail", "random"), default="random")
    p.add_argument("--test-position", choices=("tail", "random"), default="random")
    p.add_argument("--mode", choices=("chunked", "single"), default="chunked",
                   help="chunked: 4 chunk packets (E60 budget); single: 1 packet for whole doc (E59 budget)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("runs/E63"))
    a = p.parse_args()
    if a.smoke:
        a.train_per_code, a.test_per_code, a.epochs = 2, 1, 2
    global NCHUNKS
    if a.mode == "single":
        NCHUNKS = 1

    t0 = time.perf_counter()
    rng = random.Random(a.seed)
    train_paras = E59.collect_paragraphs("train", a.train_per_code * len(E59.CODES), a.seed)
    test_paras = E59.collect_paragraphs("validation", a.test_per_code * len(E59.CODES), a.seed + 1)
    train_docs = build_chunked_docs(train_paras, a.train_per_code, a.seed, E59.FACT_TRAIN, E59.Q_TRAIN, a.train_position)
    test_docs = build_chunked_docs(test_paras, a.test_per_code, a.seed + 1, [E59.FACT_TEST], [E59.Q_TEST], a.test_position)
    print(f"docs train={len(train_docs)} test={len(test_docs)} chunks={NCHUNKS}", flush=True)

    stok, smodel = E56.load_frozen(a.sender_model)
    all_chunk_texts = [c for d in train_docs for c in d["chunks"]] + [c for d in test_docs for c in d["chunks"]]
    all_tokens = capture_tokens(stok, smodel, all_chunk_texts)
    del smodel
    n_train_chunks = len(train_docs) * NCHUNKS
    def regroup(flat, ndocs):
        return [flat[i * NCHUNKS:(i + 1) * NCHUNKS] for i in range(ndocs)]
    train_tok = regroup(all_tokens[:n_train_chunks], len(train_docs))
    test_tok = regroup(all_tokens[n_train_chunks:], len(test_docs))
    sender_dim = train_tok[0][0].shape[1]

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

    pool = AttentionPool(sender_dim)

    def packets_for_docs(adapter, h_docs_tokens):
        # h_docs_tokens: list per doc of list per chunk (T,D) -> packets (B,K,W)
        vecs = []
        for chunks in h_docs_tokens:
            pooled = torch.stack([pool(ch) for ch in chunks])  # (K,D)
            _, z = E56.quantize(adapter(pooled), ste=True)
            vecs.append(z)
        return torch.stack(vecs)

    torch.manual_seed(a.seed)
    sender_adapter = E56.SenderAdapter(sender_dim, a.packet_width, 512)
    receiver_adapter = E56.ReceiverAdapter(a.packet_width, rmodel.config.hidden_size)
    opt = torch.optim.AdamW(list(sender_adapter.parameters()) + list(receiver_adapter.parameters()) + list(pool.parameters()), lr=2e-3)
    order = list(range(len(train_docs)))
    for ep in range(a.epochs):
        rng.shuffle(order)
        for j in range(0, len(order), a.batch):
            idx = order[j:j + a.batch]
            pk = packets_for_docs(sender_adapter, [train_tok[i] for i in idx])  # (B,K,W)
            inj = receiver_adapter(pk).sum(1)                        # (B,H) sum over chunks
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
        oks = []
        B = 16
        for j in range(0, len(test_docs), B):
            batch = test_docs[j:j + B]
            labels = torch.tensor([d["code_idx"] for d in batch])
            if mode == "text_full":
                prompts = [f"{' '.join(d['chunks'])}\n{d['question']}" for d in batch]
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
                pk = packets_for_docs(sender_adapter, test_tok[j:j + len(batch)])
                if mode == "shuffled" and len(batch) > 1:
                    pk = torch.roll(pk, 1, dims=0)
                elif mode == "random":
                    pk = torch.randn_like(pk)
                elif mode == "zero":
                    pk = torch.zeros_like(pk)
                inj = receiver_adapter(pk).sum(1)
                logits = run_logits([d["question"] for d in batch], injection=inj)
            pred = logits.argmax(-1)
            good += int((pred == labels).sum())
            oks.extend((pred == labels).tolist())
        evaluate.last_correct = oks
        return good / max(1, len(test_docs))

    arms = {"paired": evaluate("paired")}
    paired_correct = list(evaluate.last_correct)
    for m in ("shuffled", "random", "zero", "text_full", "text_trunc30", "no_context"):
        arms[m] = evaluate(m)
    per_position = {}
    for frac, label in [(0.0, "beginning"), (0.5, "middle"), (1.0, "end")]:
        idxs = [i for i, d in enumerate(test_docs) if d["pos_frac"] == frac]
        per_position[label] = {"n": len(idxs),
                               "acc": (sum(paired_correct[i] for i in idxs) / len(idxs)) if idxs else None}
    harness.close()
    paired = arms["paired"]
    controls = {k: arms[k] for k in ("shuffled", "random", "zero", "no_context")}
    max_ctrl = max(controls.values())
    transfer_note = " [transfer arm: tail-trained]" if a.train_position == "tail" and a.test_position == "random" else ""
    if paired >= 0.90:
        verdict = "POSITION-INVARIANT (paired >=90% at randomized needle positions)" + transfer_note
    elif paired >= 0.50:
        verdict = "PARTIAL (50-90%: selection partly position-anchored; see per-position)" + transfer_note
    else:
        verdict = "ARTIFACT (E63 substantially a tail-position artifact at this budget)" + transfer_note
    a.out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "experiment": "E64 needle-position generalization (Q12)",
        "smoke": a.smoke,
        "config": {"seed": a.seed, "train_docs": len(train_docs), "test_docs": len(test_docs),
                   "nchunks": NCHUNKS, "mode": a.mode, "train_position": a.train_position, "test_position": a.test_position, "pooling": "attention (single learned query)", "packet_width": a.packet_width,
                   "wire_bytes_total": (a.packet_width + 4) * NCHUNKS,
                   "epochs": a.epochs, "chance": 1 / 16,
                   "sender_model": a.sender_model, "receiver_model": a.receiver_model},
        "arms_accuracy": arms,
        "interpretation": {"paired": paired, "controls": controls, "max_control": max_ctrl, "per_position_paired": per_position,
                           "text_full": arms["text_full"], "text_trunc30": arms["text_trunc30"],
                           "verdict": verdict},
        "wall_seconds": time.perf_counter() - t0,
        "status": ("SMOKE plumbing run — not evidence" if a.smoke else
                   "chunked-packet document communication test"),
    }
    name = f"e64_smoke_{a.train_position}-{a.test_position}_{a.mode}_w{a.packet_width}.json" if a.smoke else f"e64_full_{a.train_position}-{a.test_position}_{a.mode}_w{a.packet_width}.json"
    (a.out_dir / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"arms_accuracy": arms, "interpretation": result["interpretation"],
                      "wall_seconds": result["wall_seconds"]}, indent=2))
    print(f"wrote {a.out_dir / name}")


if __name__ == "__main__":
    main()
