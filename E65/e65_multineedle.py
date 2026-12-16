#!/usr/bin/env python3
"""E65 — Multi-needle capacity of one attention-pooled packet (Q13).

Same sender/receiver/budget as E64 single arm (SmolLM2 sender, learned-query
attention pooling over the whole document, Qwen receiver, 20B packet at
w16), but each document carries k needle facts (k codewords, slot-labeled
alpha..zeta, inserted at randomized positions). The receiver is queried
per needle (separate question per slot, same packet). Reports per-needle
accuracy, all-k-correct rate, and per-needle-position breakdown.

Pre-registered bands (ledger Q13 entry): per-needle ≥90% at k=4 → capacity
not the near-term limit; graceful degradation → knee; collapse at k=2 →
one packet = one fact.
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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E59"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E64"))
import e56_inferential as E56
import e59_docneedle as E59
from e64_position import AttentionPool, capture_tokens

SLOT_NAMES = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
FACT_TRAIN = ["Record note {slot}: the reference code is {code}.",
              "{Slot} record: reference code {code}."]
FACT_TEST = "Archival note {slot} lists its reference code as {code}."
Q_TRAIN = ["Question: What is the reference code in record note {slot}?\nAnswer:",
           "What code is given in record note {slot}? Answer:"]
Q_TEST = "Tell me: which reference code appears in record note {slot}? Answer:"


def build_docs(paragraphs, n_docs, k, seed, fact_templates, q_templates):
    rng = random.Random(seed)
    paras = paragraphs[:n_docs]
    rng.shuffle(paras)
    docs = []
    for para in paras:
        codes = rng.sample(E59.CODES, k)
        words = para.split()
        fracs = sorted(rng.random() for _ in range(k))
        cuts = [int(f * len(words)) for f in fracs]
        facts = [rng.choice(fact_templates).format(slot=SLOT_NAMES[j], Slot=SLOT_NAMES[j].capitalize(), code=codes[j])
                 for j in range(k)]
        segs, prev = [], 0
        for c in cuts:
            segs.append(" ".join(words[prev:c]))
            prev = c
        segs.append(" ".join(words[prev:]))
        parts = []
        for j, fact in enumerate(facts):
            parts.append(segs[j])
            parts.append(fact)
        parts.append(segs[k])
        text = " ".join(p for p in parts if p)
        questions = [rng.choice(q_templates).format(slot=SLOT_NAMES[j]) for j in range(k)]
        docs.append({"text": text, "paragraph": para, "facts": facts, "codes": codes,
                     "questions": questions, "fracs": fracs,
                     "code_idxs": [E59.CODES.index(c) for c in codes]})
    return docs


def main() -> None:
    p = argparse.ArgumentParser(description="E65 multi-needle packet capacity")
    p.add_argument("--sender-model", default=E56.pick_model_arg("/tmp/opencode/hf/smollm2-135m", "HuggingFaceTB/SmolLM2-135M"))
    p.add_argument("--receiver-model", default=E56.pick_model_arg("/tmp/opencode/hf/qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B"))
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--packet-width", type=int, default=16)
    p.add_argument("--seed", type=int, default=6501)
    p.add_argument("--train-docs", type=int, default=384)
    p.add_argument("--test-docs", type=int, default=128)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("runs/E65"))
    a = p.parse_args()
    if a.smoke:
        a.train_docs, a.test_docs, a.epochs = 32, 16, 2
    assert 1 <= a.k <= 6

    t0 = time.perf_counter()
    rng = random.Random(a.seed)
    train_paras = E59.collect_paragraphs("train", a.train_docs, a.seed)
    test_paras = E59.collect_paragraphs("validation", a.test_docs, a.seed + 1)
    train_docs = build_docs(train_paras, a.train_docs, a.k, a.seed, FACT_TRAIN, Q_TRAIN)
    test_docs = build_docs(test_paras, a.test_docs, a.k, a.seed + 1, [FACT_TEST], [Q_TEST])
    print(f"k={a.k} train_docs={len(train_docs)} test_docs={len(test_docs)}", flush=True)

    stok, smodel = E56.load_frozen(a.sender_model)
    train_tok = capture_tokens(stok, smodel, [d["text"] for d in train_docs])
    test_tok = capture_tokens(stok, smodel, [d["text"] for d in test_docs])
    sender_dim = train_tok[0].shape[1]
    del smodel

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

    torch.manual_seed(a.seed)
    pool = AttentionPool(sender_dim)
    sender_adapter = E56.SenderAdapter(sender_dim, a.packet_width, 512)
    receiver_adapter = E56.ReceiverAdapter(a.packet_width, rmodel.config.hidden_size)
    opt = torch.optim.AdamW(
        list(pool.parameters()) + list(sender_adapter.parameters()) + list(receiver_adapter.parameters()), lr=2e-3)

    def doc_packet(doc_tokens, doc_idx, ste=True):
        pooled = pool(doc_tokens[doc_idx])
        _, z = E56.quantize(sender_adapter(pooled.unsqueeze(0)), ste=ste)
        return z.squeeze(0)

    # training episodes: (doc_idx, slot_idx)
    episodes = [(di, j) for di in range(len(train_docs)) for j in range(a.k)]
    for ep in range(a.epochs):
        rng.shuffle(episodes)
        for s in range(0, len(episodes), a.batch):
            batch = episodes[s:s + a.batch]
            uniq = sorted({di for di, _ in batch})
            pk_by_doc = {di: doc_packet(train_tok, di) for di in uniq}
            inj = receiver_adapter(torch.stack([pk_by_doc[di] for di, _ in batch]))
            prompts = [train_docs[di]["questions"][j] for di, j in batch]
            logits = run_logits(prompts, injection=inj)
            labels = torch.tensor([train_docs[di]["code_idxs"][j] for di, j in batch])
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if (ep + 1) % 4 == 0 or ep == 0:
            print(f"  epoch {ep+1}/{a.epochs} loss={float(loss.detach()):.3f}", flush=True)
    pool.eval(); sender_adapter.eval(); receiver_adapter.eval()

    @torch.no_grad()
    def eval_questions(mode):
        """Returns per-question correctness list aligned with flattened test episodes."""
        oks = []
        for s in range(0, len(test_docs), 16):
            docs = test_docs[s:s + 16]
            if mode == "text_full":
                prompts = [f"{d['text']}\n{d['questions'][j]}" for d in docs for j in range(a.k)]
                logits = run_logits(prompts, injection=None)
            elif mode == "text_trunc30":
                prompts = []
                for d in docs:
                    trunc = rtok.decode(rtok.encode(d["text"])[:30])
                    prompts += [f"{trunc}\n{q}" for q in d["questions"]]
                logits = run_logits(prompts, injection=None)
            elif mode == "no_context":
                prompts = [q for d in docs for q in d["questions"]]
                logits = run_logits(prompts, injection=None)
            else:
                pks = []
                for di in range(s, s + len(docs)):
                    pks.append(doc_packet(test_tok, di, ste=False))
                pk = torch.stack(pks)
                if mode == "shuffled" and len(docs) > 1:
                    pk = torch.roll(pk, 1, dims=0)
                elif mode == "random":
                    pk = torch.randn_like(pk)
                elif mode == "zero":
                    pk = torch.zeros_like(pk)
                inj = receiver_adapter(pk)
                inj = inj.repeat_interleave(a.k, dim=0)
                prompts = [q for d in docs for q in d["questions"]]
                logits = run_logits(prompts, injection=inj)
            labels = torch.tensor([ci for d in docs for ci in d["code_idxs"]])
            oks.extend((logits.argmax(-1) == labels).tolist())
        return oks

    arms = {}
    paired_oks = None
    for mode in ("paired", "shuffled", "random", "zero", "text_full", "text_trunc30", "no_context"):
        oks = eval_questions(mode)
        arms[mode] = sum(oks) / max(1, len(oks))
        if mode == "paired":
            paired_oks = oks
    # all-k-correct + per-position (frac terciles)
    all_correct = 0
    pos_tot = {"beginning": [0, 0], "middle": [0, 0], "end": [0, 0]}
    idx = 0
    for d in test_docs:
        doc_oks = paired_oks[idx:idx + a.k]
        idx += a.k
        if all(doc_oks):
            all_correct += 1
        for j, ok in enumerate(doc_oks):
            bucket = "beginning" if d["fracs"][j] < 0.34 else ("middle" if d["fracs"][j] < 0.67 else "end")
            pos_tot[bucket][1] += 1
            pos_tot[bucket][0] += int(ok)
    per_pos = {k: {"n": v[1], "acc": (v[0] / v[1] if v[1] else None)} for k, v in pos_tot.items()}
    harness.close()

    paired = arms["paired"]
    controls = {k: arms[k] for k in ("shuffled", "random", "zero", "no_context")}
    if paired >= 0.90:
        verdict_k = "capacity-ok at this k (>=90% per-needle)"
    elif paired >= 0.50:
        verdict_k = "partial at this k (50-90%)"
    else:
        verdict_k = "collapse at this k (<50%)"
    result = {
        "experiment": "E65 multi-needle packet capacity (Q13)",
        "smoke": a.smoke,
        "config": {"k": a.k, "packet_width": a.packet_width, "wire_bytes": a.packet_width + 4,
                   "seed": a.seed, "train_docs": len(train_docs), "test_docs": len(test_docs),
                   "epochs": a.epochs, "chance": 1 / 16,
                   "sender_model": a.sender_model, "receiver_model": a.receiver_model},
        "arms_accuracy": arms,
        "per_needle_accuracy": paired,
        "all_k_correct_rate": all_correct / max(1, len(test_docs)),
        "per_position_paired": per_pos,
        "interpretation": {"verdict_this_k": verdict_k, "controls": controls,
                           "text_full": arms["text_full"], "text_trunc30": arms["text_trunc30"],
                           "bands": ">=90% capacity-not-limiting; graceful degradation = knee; collapse at k=2 = one packet one fact (see ledger Q13)"},
        "wall_seconds": time.perf_counter() - t0,
        "status": ("SMOKE plumbing run — not evidence" if a.smoke else
                   "multi-needle capacity test (pre-registered bands in ledger)"),
    }
    a.out_dir.mkdir(parents=True, exist_ok=True)
    name = f"e65_smoke_k{a.k}_w{a.packet_width}.json" if a.smoke else f"e65_full_k{a.k}_w{a.packet_width}.json"
    (a.out_dir / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"k": a.k, "per_needle": round(paired, 4), "all_k": round(result["all_k_correct_rate"], 4),
                      "per_position": per_pos, "verdict_this_k": verdict_k,
                      "wall_seconds": result["wall_seconds"]}, indent=2))
    print(f"wrote {a.out_dir / name}")


if __name__ == "__main__":
    main()
