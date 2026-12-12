#!/usr/bin/env python3
"""E58 — Production-shaped test: document packet communication.

Sender (frozen Qwen2.5-0.5B) reads a real SQuAD paragraph; sender adapter
compresses its pooled hidden state into a quantized packet (no question
seen by the sender — true context compression). Receiver (frozen
SmolLM2-135M) sees only the question + packet injected at a middle layer,
and must pick the correct answer token among 4 candidates (1 correct
single-token answer + 3 distractors from other questions).

Baselines (same receiver, same candidates):
  text_full       paragraph + question in prompt (no packet) — reading ceiling
  text_trunc30    first 30 tokens of paragraph + question — small-context match
  no_context      question only
  shuffled_packet / random_packet / zero_packet (trained adapters)

Adapters (sender+receiver) train JOINTLY end-to-end on train QA (multiple-
choice CE over candidate logits); held-out paragraphs/questions at test.
Pre-registered verdict:
  SUPPORTED if paired >= trunc30 + 0.05 AND paired >= best_control + 0.20
  PARTIAL   if paired > best_control + 0.10 (below SUPPORTED)
  FAIL      otherwise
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
import e56_inferential as E56  # load_frozen, capture (mean pooling), adapters, quantize, harness


def collect_qa(split: str, want: int, tok, seed: int, seen_contexts: set | None = None):
    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad", split=split, streaming=True)
    rng = random.Random(seed)
    out = []
    skipped_ctx = seen_contexts if seen_contexts is not None else set()
    for ex in ds:
        if len(out) >= want:
            break
        answers = ex["answers"]["text"]
        if not answers:
            continue
        ans = answers[0].strip()
        enc = tok.encode(" " + ans)
        if len(enc) != 1:
            continue
        if ex["context"] in skipped_ctx:
            continue
        out.append({"id": ex["id"], "context": ex["context"], "question": ex["question"],
                    "answer": ans, "answer_id": enc[0]})
    # distractors: sample 3 other answers per question (deterministic)
    pool = [o["answer"] for o in out]
    for o in out:
        distractors = []
        while len(distractors) < 3:
            d = rng.choice(pool)
            if d != o["answer"] and d not in distractors:
                distractors.append(d)
        cands = [o["answer"]] + distractors
        rng.shuffle(cands)
        o["candidates"] = cands
        o["candidates_ids"] = [tok.encode(" " + c)[0] if len(tok.encode(" " + c)) == 1 else None for c in cands]
        # distractors drawn from single-token pool by construction (out is filtered)
        assert all(i is not None for i in o["candidates_ids"])
        o["correct_idx"] = cands.index(o["answer"])
    return out


def receiver_logits(harness, prompts, injection=None):
    enc = harness.tok(prompts, return_tensors="pt", padding=True, padding_side="left")
    harness.ctx["enabled"] = injection is not None
    harness.ctx["vector"] = injection
    out = harness.model(**enc)
    harness.ctx["enabled"] = False
    return out.logits[:, -1, :]


def choice_scores(logits, cand_ids_batch):
    """logits (B,V), cand_ids_batch (B,4) -> scores (B,4)"""
    idx = torch.tensor(cand_ids_batch, device=logits.device)
    return logits.gather(1, idx)


@torch.no_grad()
def evaluate(harness, sender_adapter, receiver_adapter, hiddens, items,
             mode: str, sender_ctx_index=None) -> float:
    """mode: paired|shuffled|random|zero|text_full|text_trunc30|no_context"""
    good = 0
    B = 16
    uniq = sender_ctx_index  # list per item: index into hiddens rows
    for j in range(0, len(items), B):
        batch = items[j:j + B]
        if mode == "text_full":
            prompts = [f"Context: {it['context']}\nQuestion: {it['question']}\nAnswer:" for it in batch]
            logits = receiver_logits(harness, prompts, injection=None)
        elif mode == "text_trunc30":
            prompts = []
            for it in batch:
                trunc = " ".join(it["context"].split()[:30])
                prompts.append(f"Context: {trunc}\nQuestion: {it['question']}\nAnswer:")
            logits = receiver_logits(harness, prompts, injection=None)
        elif mode == "no_context":
            prompts = [f"Question: {it['question']}\nAnswer:" for it in batch]
            logits = receiver_logits(harness, prompts, injection=None)
        else:
            rows = [uniq[i] for i in range(j, j + len(batch))]
            pk = E56.packets_for(sender_adapter, hiddens[rows]) if False else None
            # packets_for in E56 expects adapter+hiddens; use quantize directly
            _, z = E56.quantize(sender_adapter(hiddens[rows]))
            if mode == "shuffled" and len(batch) > 1:
                z = torch.roll(z, 1, dims=0)
            elif mode == "random":
                z = torch.randn_like(z)
            elif mode == "zero":
                z = torch.zeros_like(z)
            inj = receiver_adapter(z)
            prompts = [f"Question: {it['question']}\nAnswer:" for it in batch]
            logits = receiver_logits(harness, prompts, injection=inj)
        scores = choice_scores(logits, [it["candidates_ids"] for it in batch])
        pred = scores.argmax(-1).tolist()
        good += sum(1 for p, it in zip(pred, batch) if p == it["correct_idx"])
    return good / max(1, len(items))


def main() -> None:
    p = argparse.ArgumentParser(description="E58 document packet communication (SQuAD)")
    p.add_argument("--sender-model", default=E56.pick_model_arg("/tmp/opencode/hf/qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B"))
    p.add_argument("--receiver-model", default=E56.pick_model_arg("/tmp/opencode/hf/smollm2-135m", "HuggingFaceTB/SmolLM2-135M"))
    p.add_argument("--seed", type=int, default=5801)
    p.add_argument("--train-n", type=int, default=384)
    p.add_argument("--test-n", type=int, default=128)
    p.add_argument("--packet-width", type=int, default=16)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("runs/E58"))
    a = p.parse_args()
    if a.smoke:
        a.train_n, a.test_n, a.epochs = 32, 16, 2

    t0 = time.perf_counter()
    from transformers import AutoTokenizer
    rtok_tmp = AutoTokenizer.from_pretrained(a.receiver_model)
    train_items = collect_qa("train", a.train_n, rtok_tmp, a.seed)
    test_items = collect_qa("validation", a.test_n, rtok_tmp, a.seed + 1)
    print(f"collected train={len(train_items)} test={len(test_items)}", flush=True)
    if len(train_items) < a.train_n // 2 or len(test_items) < a.test_n // 2:
        raise SystemExit("too few single-token QA items collected from SQuAD stream")

    # unique contexts for sender capture
    def ctx_index(items):
        uniq, index = {}, []
        for it in items:
            if it["context"] not in uniq:
                uniq[it["context"]] = len(uniq)
            index.append(uniq[it["context"]])
        return list(uniq.keys()), index

    train_ctxs, train_idx = ctx_index(train_items)
    test_ctxs, test_idx = ctx_index(test_items)

    stok, smodel = E56.load_frozen(a.sender_model)
    train_h = E56.capture_sender_hiddens(stok, smodel, train_ctxs)
    test_h = E56.capture_sender_hiddens(stok, smodel, test_ctxs)
    sender_dim = train_h.shape[1]
    del smodel

    rtok, rmodel = E56.load_frozen(a.receiver_model)
    harness = E56.ReceiverHarness(rtok, rmodel)

    torch.manual_seed(a.seed)
    sender_adapter = E56.SenderAdapter(sender_dim, a.packet_width, 512)
    receiver_adapter = E56.ReceiverAdapter(a.packet_width, rmodel.config.hidden_size)
    opt = torch.optim.AdamW(list(sender_adapter.parameters()) + list(receiver_adapter.parameters()), lr=2e-3)
    rng = random.Random(a.seed)
    order = list(range(len(train_items)))
    for ep in range(a.epochs):
        rng.shuffle(order)
        for j in range(0, len(order), a.batch):
            idx = order[j:j + a.batch]
            rows = [train_idx[i] for i in idx]
            _, z = E56.quantize(sender_adapter(train_h[rows]), ste=True)
            inj = receiver_adapter(z)
            prompts = [f"Question: {train_items[i]['question']}\nAnswer:" for i in idx]
            logits = receiver_logits(harness, prompts, injection=inj)
            scores = choice_scores(logits, [train_items[i]["candidates_ids"] for i in idx])
            labels = torch.tensor([train_items[i]["correct_idx"] for i in idx])
            loss = F.cross_entropy(scores, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  epoch {ep+1}/{a.epochs} loss={float(loss):.3f}", flush=True)
    sender_adapter.eval()
    receiver_adapter.eval()

    arms = {}
    for mode in ("paired", "shuffled", "random", "zero", "text_full", "text_trunc30", "no_context"):
        arms[mode] = evaluate(harness, sender_adapter, receiver_adapter, test_h, test_items, mode, sender_ctx_index=test_idx)
    harness.close()

    paired = arms["paired"]
    controls = {k: arms[k] for k in ("shuffled", "random", "zero", "no_context")}
    max_ctrl = max(controls.values())
    if paired >= arms["text_trunc30"] + 0.05 and paired - max_ctrl >= 0.20:
        verdict = "SUPPORTED (packet beats truncated-text baseline and controls)"
    elif paired > max_ctrl + 0.10:
        verdict = "PARTIAL (packet beats controls by >0.10, below SUPPORTED)"
    else:
        verdict = "FAIL (packet not materially above controls)"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "e58_data.json").write_text(json.dumps(
        {"train": train_items, "test": test_items}, indent=1)[:0] or json.dumps({"n_train": len(train_items), "n_test": len(test_items)}))
    result = {
        "experiment": "E58 document packet communication (SQuAD single-token QA)",
        "smoke": a.smoke,
        "config": {"seed": a.seed, "train_n": len(train_items), "test_n": len(test_items),
                   "packet_width": a.packet_width, "wire_bytes": a.packet_width + 4,
                   "epochs": a.epochs, "sender_model": a.sender_model, "receiver_model": a.receiver_model,
                   "unique_train_contexts": len(train_ctxs), "unique_test_contexts": len(test_ctxs),
                   "chance_4way": 0.25},
        "arms_accuracy": arms,
        "interpretation": {"paired": paired, "controls": controls, "max_control": max_ctrl,
                           "text_trunc30": arms["text_trunc30"], "text_full": arms["text_full"],
                           "verdict": verdict},
        "wall_seconds": time.perf_counter() - t0,
        "status": ("SMOKE plumbing run — not evidence" if a.smoke else
                   "document-context packet communication test"),
    }
    name = "e58_smoke.json" if a.smoke else "e58_full.json"
    (a.out_dir / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"arms_accuracy": arms, "interpretation": result["interpretation"],
                      "wall_seconds": result["wall_seconds"]}, indent=2))
    print(f"wrote {a.out_dir / name}")


if __name__ == "__main__":
    main()
