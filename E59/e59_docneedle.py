#!/usr/bin/env python3
"""E59 — Prior-proof document packet test (fixes E58's flaw).

E58 failed because the 135M receiver could answer SQuAD questions from
priors/memorization without context (no-context = 58.6%). E59 removes
every prior channel:
  * Paragraphs are real SQuAD texts (distractor bulk, ~150 tokens).
  * A fact sentence with a RANDOMLY ASSIGNED code word (16 candidates,
    balanced) is appended; the code↔document assignment is random, so no
    prior can guess it (no-context must be ≈1/16 if design is clean).
  * Test documents + fact-sentence phrasing + question phrasing are all
    held out from training phrasings.
Sender: SmolLM2-135M (frozen) reads paragraph+fact; sender adapter encodes
mean-pooled-over-last-16-tokens hidden (fact sentence sits at the tail;
documented design choice — full-mean pooling dilutes a 1-token needle in
170 tokens) into a 20-byte packet. Receiver: Qwen2.5-0.5B (frozen, stronger
reader) sees only the question + injected packet; answer scored over the
16 code tokens at the answer position. Adapters train jointly (MCQ CE).

Baselines: text_full (paragraph+fact in prompt — ceiling sanity),
text_trunc30 (first 30 tokens only, fact excluded — must be ≈chance),
no_context (must be ≈chance; verifies prior-proofing), shuffled/random/
zero packets.

Verdict: SUPPORTED iff paired >= trunc30 + 0.20 AND paired >= best
control + 0.20 (chance 1/16). PARTIAL if paired > best control + 0.10.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E56"))
import e56_inferential as E56

CODES = ["anchor", "beacon", "delta", "ember", "harbor", "island", "lantern", "marble",
         "quartz", "timber", "umbrella", "velvet", "atlas", "elm", "hotel", "india"]
FACT_TRAIN = ["Record note: the reference code for this passage is {code}.",
              "This passage is tagged with the reference word {code}."]
FACT_TEST = "Archival tag for this passage: {code}."
Q_TRAIN = ["Question: What is the reference code for this passage?\nAnswer:",
           "What reference code labels this passage? Answer:"]
Q_TEST = "Tell me: which reference code labels this passage? Answer:"


def collect_paragraphs(split: str, want_docs: int, seed: int) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad", split=split, streaming=True)
    seen, out = set(), []
    for ex in ds:
        ctx = " ".join(ex["context"].split())
        if ctx in seen or len(ctx.split()) < 60:
            continue
        seen.add(ctx)
        out.append(ctx)
        if len(out) >= want_docs:
            break
    return out


def build_docs(paragraphs, per_code, seed, fact_templates, q_templates):
    rng = random.Random(seed)
    need = per_code * len(CODES)
    assert len(paragraphs) >= need, (len(paragraphs), need)
    paras = paragraphs[:need]
    rng.shuffle(paras)
    docs = []
    for i, para in enumerate(paras):
        code_idx = i % len(CODES)
        fact = rng.choice(fact_templates).format(code=CODES[code_idx])
        docs.append({
            "paragraph": para,
            "fact": fact,
            "text": para + " " + fact,
            "code_idx": code_idx,
            "code": CODES[code_idx],
            "question": rng.choice(q_templates),
        })
    rng.shuffle(docs)
    return docs


@torch.no_grad()
def capture_tail(tok, model, texts, tail_tokens: int = 16, batch: int = 32):
    """Mean-pooled hidden over the last `tail_tokens` non-pad tokens."""
    layers = E56.decoder_layers(model)
    li = len(layers) // 2
    outs = []
    for j in range(0, len(texts), batch):
        enc = tok(texts[j:j + batch], return_tensors="pt", padding=True)
        out = model(**enc, output_hidden_states=True)
        h = out.hidden_states[li + 1]
        lengths = enc["attention_mask"].sum(1)
        pooled = []
        for b in range(h.shape[0]):
            L = int(lengths[b])
            pooled.append(h[b, max(0, L - tail_tokens):L].mean(0))
        outs.append(torch.stack(pooled).cpu())
    return torch.cat(outs)


def main() -> None:
    p = argparse.ArgumentParser(description="E59 prior-proof document packet test")
    p.add_argument("--sender-model", default=E56.pick_model_arg("/tmp/opencode/hf/smollm2-135m", "HuggingFaceTB/SmolLM2-135M"))
    p.add_argument("--receiver-model", default=E56.pick_model_arg("/tmp/opencode/hf/qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B"))
    p.add_argument("--seed", type=int, default=5901)
    p.add_argument("--train-per-code", type=int, default=24)
    p.add_argument("--test-per-code", type=int, default=8)
    p.add_argument("--packet-width", type=int, default=16)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("runs/E59"))
    a = p.parse_args()
    if a.smoke:
        a.train_per_code, a.test_per_code, a.epochs = 2, 1, 2

    t0 = time.perf_counter()
    rng = random.Random(a.seed)
    train_paras = collect_paragraphs("train", a.train_per_code * len(CODES), a.seed)
    test_paras = collect_paragraphs("validation", a.test_per_code * len(CODES), a.seed + 1)
    train_docs = build_docs(train_paras, a.train_per_code, a.seed, FACT_TRAIN, Q_TRAIN)
    test_docs = build_docs(test_paras, a.test_per_code, a.seed + 1, [FACT_TEST], [Q_TEST])
    print(f"docs train={len(train_docs)} test={len(test_docs)}", flush=True)

    stok, smodel = E56.load_frozen(a.sender_model)
    train_h = capture_tail(stok, smodel, [d["text"] for d in train_docs])
    test_h = capture_tail(stok, smodel, [d["text"] for d in test_docs])
    sender_dim = train_h.shape[1]
    del smodel

    rtok, rmodel = E56.load_frozen(a.receiver_model)
    cand_ids = []
    for w in CODES:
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

    torch.manual_seed(a.seed)
    sender_adapter = E56.SenderAdapter(sender_dim, a.packet_width, 512)
    receiver_adapter = E56.ReceiverAdapter(a.packet_width, rmodel.config.hidden_size)
    opt = torch.optim.AdamW(list(sender_adapter.parameters()) + list(receiver_adapter.parameters()), lr=2e-3)
    order = list(range(len(train_docs)))
    for ep in range(a.epochs):
        rng.shuffle(order)
        for j in range(0, len(order), a.batch):
            idx = order[j:j + a.batch]
            _, z = E56.quantize(sender_adapter(train_h[idx]), ste=True)
            inj = receiver_adapter(z)
            logits = run_logits([train_docs[i]["question"] for i in idx], injection=inj)
            loss = F.cross_entropy(logits, torch.tensor([train_docs[i]["code_idx"] for i in idx]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  epoch {ep+1}/{a.epochs} loss={float(loss):.3f}", flush=True)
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
                prompts = [f"{d['text']}\n{d['question']}" for d in batch]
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
                _, z = E56.quantize(sender_adapter(test_h[j:j + len(batch)]))
                if mode == "shuffled" and len(batch) > 1:
                    z = torch.roll(z, 1, dims=0)
                elif mode == "random":
                    z = torch.randn_like(z)
                elif mode == "zero":
                    z = torch.zeros_like(z)
                logits = run_logits([d["question"] for d in batch], injection=receiver_adapter(z))
            good += int((logits.argmax(-1) == labels).sum())
        return good / max(1, len(test_docs))

    arms = {m: evaluate(m) for m in ("paired", "shuffled", "random", "zero", "text_full", "text_trunc30", "no_context")}
    harness.close()
    paired = arms["paired"]
    controls = {k: arms[k] for k in ("shuffled", "random", "zero", "no_context")}
    max_ctrl = max(controls.values())
    if paired >= arms["text_trunc30"] + 0.20 and paired - max_ctrl >= 0.20:
        verdict = "SUPPORTED (packet beats truncated-text and controls by >=0.20)"
    elif paired > max_ctrl + 0.10:
        verdict = "PARTIAL (packet above controls by >0.10, below SUPPORTED)"
    else:
        verdict = "FAIL (packet not materially above controls)"
    result = {
        "experiment": "E59 prior-proof document packet communication",
        "smoke": a.smoke,
        "config": {"seed": a.seed, "train_docs": len(train_docs), "test_docs": len(test_docs),
                   "packet_width": a.packet_width, "wire_bytes": a.packet_width + 4,
                   "epochs": a.epochs, "codes": CODES, "chance": 1 / 16,
                   "sender_model": a.sender_model, "receiver_model": a.receiver_model},
        "arms_accuracy": arms,
        "interpretation": {"paired": paired, "controls": controls, "max_control": max_ctrl,
                           "text_full": arms["text_full"], "text_trunc30": arms["text_trunc30"],
                           "verdict": verdict},
        "wall_seconds": time.perf_counter() - t0,
        "status": ("SMOKE plumbing run — not evidence" if a.smoke else
                   "prior-proof document packet test (real SQuAD paragraphs + random code needles)"),
    }
    a.out_dir.mkdir(parents=True, exist_ok=True)
    name = "e59_smoke.json" if a.smoke else "e59_full.json"
    (a.out_dir / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"arms_accuracy": arms, "interpretation": result["interpretation"],
                      "wall_seconds": result["wall_seconds"]}, indent=2))
    print(f"wrote {a.out_dir / name}")


if __name__ == "__main__":
    main()
