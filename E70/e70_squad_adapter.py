#!/usr/bin/env python3
"""E70 — Packet adapter on real SQuAD documents/questions + real 3B receiver (Q18).

Pre-registered in NORTHSTAR/EXPERIMENT_LEDGER.md (Q18) before any run.

Design summary:
- Frozen sender: SmolLM2-135M middle-layer token hiddens -> E69 single
  learned-query attention pooling with E66 per-token LayerNorm fix kept ->
  sender adapter -> 20B quantized packet (16B int8 + 4B fp32 scale).
- Frozen receiver: Qwen2.5-3B-Instruct (fp32, CPU-only AetalD; 9B skipped:
  fp32 > RAM and much slower). E56 ReceiverHarness mid-layer injection.
- Real SQuAD v1.1 train/validation documents, one question per document,
  80-220 context words, <=8-word valid gold answer at answer_start.
- Trainable: sender pooling + sender packet adapter + receiver adapter only.
- Arms: text_full, packet (disk-loaded), rag_chunk (BM25 top sentence-group
  chunk), controls shuffled/zero/no_context; packet_reuse skipped (SQuAD has
  no paraphrase questions for same answer span).
- Metrics: SQuAD normalized exact match (primary) + token F1, receiver input
  tokens, receiver prefill wall-clock on AetalD, VRAM peak (N/A CPU-only ->
  host peak RSS logged), packet disk bytes + roundtrip.
- Locked Q18 bands: SUPPORTED iff packet EM >=80% text_full EM AND receiver
  token cut >=5x AND controls not above no_context floor AND hooks live;
  PARTIAL 50-80% or non-FAIL criterion missed; FAIL <50% or controls above
  floor/prior-dominated.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import resource
import socket
import string
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "E56"))
sys.path.insert(0, str(ROOT / "E59"))
sys.path.insert(0, str(ROOT / "E64"))
sys.path.insert(0, str(ROOT / "E69"))
import e56_inferential as E56
import e59_docneedle as E59
import e64_position as E64
import e69_adapter_demo as E69

SYS_PROMPT = "Answer with only the answer span."
MAX_NEW_TOKENS = 12
FLOOR_MARGIN = 0.10
PRIOR_FLOOR = 0.50
TOKEN_CUT_MIN = 5.0
DEFAULT_SENDER = "/tmp/opencode/hf/smollm2-135m"
DEFAULT_RECEIVER = "/tmp/opencode/hf/qwen2.5-3b-instruct"
SENDER_HUB = "HuggingFaceTB/SmolLM2-135M"
RECEIVER_HUB = "Qwen/Qwen2.5-3B-Instruct"


# --------------------------------------------------------------------------
# SQuAD data selection (deterministic, pre-registered)
# --------------------------------------------------------------------------
def select_squad_docs(split: str, need: int, exclude_contexts=None,
                      min_words: int = 80, max_words: int = 220,
                      max_answer_words: int = 8):
    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad", split=split, streaming=True)
    seen = set(exclude_contexts or [])
    seen_q = set()
    docs = []
    for ex in ds:
        ctx = ex["context"]
        ctx_key = " ".join(ctx.split())
        if ctx_key in seen:
            continue
        wc = len(ctx.split())
        if not (min_words <= wc <= max_words):
            continue
        q = " ".join(ex["question"].split())
        if not q or q in seen_q:
            continue
        answers = ex["answers"]
        texts = list(answers["text"])
        starts = list(answers["answer_start"])
        valid = []
        gold = []
        for a, s in zip(texts, starts):
            a_clean = " ".join(str(a).split())
            if not a_clean:
                continue
            if a_clean not in gold:
                gold.append(a_clean)
            if len(a_clean.split()) > max_answer_words:
                continue
            try:
                si = int(s)
            except (TypeError, ValueError):
                continue
            if 0 <= si and si + len(a) <= len(ctx) and ctx[si:si + len(a)] == a:
                valid.append((a_clean, si, a))
        if not valid or not gold:
            continue
        ans_clean, ans_start, ans_raw = valid[0]
        docs.append({
            "id": ex.get("id", ""),
            "title": ex.get("title", ""),
            "context": ctx,
            "context_words": wc,
            "question": q,
            "answers": gold,
            "answer": ans_clean,
            "answer_start": ans_start,
            "answer_raw": ans_raw,
        })
        seen.add(ctx_key)
        seen_q.add(q)
        if len(docs) >= need:
            break
    if len(docs) < need:
        raise RuntimeError(f"SQuAD {split}: found only {len(docs)}/{need} qualifying docs")
    return docs


def context_key(doc: dict) -> str:
    return " ".join(doc["context"].split())


# --------------------------------------------------------------------------
# Prompt formatting (Qwen chat template)
# --------------------------------------------------------------------------
def chat_messages(question: str, context: str | None = None):
    msgs = [{"role": "system", "content": SYS_PROMPT}]
    if context is None:
        user = f"Question: {question}"
    else:
        user = f"Context: {context}\nQuestion: {question}"
    msgs.append({"role": "user", "content": user})
    return msgs


def format_prompt(tok, question: str, context: str | None = None) -> str:
    return tok.apply_chat_template(chat_messages(question, context),
                                   tokenize=False, add_generation_prompt=True)


# --------------------------------------------------------------------------
# SQuAD metrics (official v1.1 normalization / F1)
# --------------------------------------------------------------------------
def normalize_answer(s: str) -> str:
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def token_f1(pred: str, gold: str) -> float:
    p = normalize_answer(pred).split()
    g = normalize_answer(gold).split()
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    common = Counter(p) & Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec = n / len(p)
    rec = n / len(g)
    return 2.0 * prec * rec / (prec + rec)


def score_prediction(pred: str, golds):
    if not golds:
        return 0.0, 0.0
    ems = [exact_match(pred, g) for g in golds]
    f1s = [token_f1(pred, g) for g in golds]
    return float(max(ems)), float(max(f1s))


# --------------------------------------------------------------------------
# BM25 retrieval baseline over sentence-group chunks
# --------------------------------------------------------------------------
TOKEN_RE = re.compile(r"[a-z0-9]+")


def bm25_tokens(text: str):
    return TOKEN_RE.findall(text.lower())


def split_context_chunks(context: str, max_words: int = 48):
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", context.strip())
                 if s.strip()]
    chunks = []
    cur = []
    cur_w = 0
    for s in sentences:
        sw = len(s.split())
        if sw > max_words:
            if cur:
                chunks.append(" ".join(cur))
                cur, cur_w = [], 0
            chunks.append(s)
            continue
        if cur and cur_w + sw > max_words:
            chunks.append(" ".join(cur))
            cur, cur_w = [], 0
        cur.append(s)
        cur_w += sw
    if cur:
        chunks.append(" ".join(cur))
    return chunks or [context.strip()]


class BM25Retriever:
    def __init__(self, train_chunks, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        toks = [bm25_tokens(c) for c in train_chunks]
        self.N = len(toks)
        df = Counter()
        for t in toks:
            df.update(set(t))
        self.df = df
        self.idf = {term: math.log((self.N - n + 0.5) / (n + 0.5) + 1.0)
                    for term, n in df.items()}
        self.default_idf = math.log((self.N + 0.5) / 0.5 + 1.0)
        self.avgdl = sum(len(t) for t in toks) / max(1, self.N)

    def score(self, q_tokens, doc_tokens) -> float:
        if not q_tokens or not doc_tokens:
            return 0.0
        tf = Counter(doc_tokens)
        dl = len(doc_tokens)
        score = 0.0
        for term in q_tokens:
            f = tf.get(term, 0)
            if f == 0:
                continue
            idf = self.idf.get(term, self.default_idf)
            denom = f + self.k1 * (1.0 - self.b + self.b * dl / max(1.0, self.avgdl))
            score += idf * (f * (self.k1 + 1.0)) / denom
        return float(score)

    def retrieve(self, question: str, chunks):
        qt = bm25_tokens(question)
        scores = [self.score(qt, bm25_tokens(c)) for c in chunks]
        best = max(range(len(chunks)), key=lambda i: (scores[i], -i))
        return chunks[best], scores[best], best


# --------------------------------------------------------------------------
# Answer span mapping + aggregation
# --------------------------------------------------------------------------
def span_token_idxs(offsets, start: int, end: int):
    return E69.span_token_idxs(offsets, start, end)


def answer_span_idxs(tok, context: str, start: int, raw_answer: str):
    enc = tok(context, return_offsets_mapping=True)
    idxs = span_token_idxs(enc["offset_mapping"], start, start + len(raw_answer))
    if not idxs:
        raise ValueError(f"empty answer token span at {start}:{start+len(raw_answer)}")
    return idxs


def aggregate(values):
    if not values:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    t = torch.tensor(values, dtype=torch.float64)
    return {"n": len(values), "mean": float(t.mean()),
            "std": float(t.std(unbiased=False)),
            "min": float(t.min()), "max": float(t.max())}


# --------------------------------------------------------------------------
# Tokenizer / generation / prefill helpers
# --------------------------------------------------------------------------
def token_stats(tok, prompts, batch: int = 8):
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


def generate_answers(tok, model, harness, prompts, injections=None,
                     batch: int = 8, max_new_tokens: int = MAX_NEW_TOKENS):
    preds = []
    harness.ctx["enabled"] = False
    harness.ctx["vector"] = None
    for s in range(0, len(prompts), batch):
        pp = prompts[s:s + batch]
        enc = tok(pp, return_tensors="pt", padding=True, padding_side="left")
        inj = injections[s:s + len(pp)] if injections is not None else None
        harness.ctx["enabled"] = inj is not None
        harness.ctx["vector"] = inj
        try:
            with torch.no_grad():
                out = model.generate(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
        finally:
            harness.ctx["enabled"] = False
            harness.ctx["vector"] = None
        gen = out[:, enc["input_ids"].shape[1]:]
        for k in range(gen.shape[0]):
            text = tok.decode(gen[k], skip_special_tokens=True)
            if "\n" in text:
                text = text.split("\n", 1)[0]
            preds.append(text.strip())
    return preds


def last_token_logits(model, input_ids, attention_mask, use_cache: bool):
    """Equivalent to CausalLM(...).logits[:, -1, :] without full-vocab lm_head
    over every prompt position (saves CPU time; last-token logits identical)."""
    hidden = model.model(input_ids=input_ids, attention_mask=attention_mask,
                         use_cache=use_cache).last_hidden_state
    return model.lm_head(hidden[:, -1, :])


def forward_last_logits(tok, model, harness, prompts, injections=None,
                        batch: int = 8):
    outs = []
    harness.ctx["enabled"] = False
    harness.ctx["vector"] = None
    for s in range(0, len(prompts), batch):
        pp = prompts[s:s + batch]
        enc = tok(pp, return_tensors="pt", padding=True, padding_side="left")
        inj = injections[s:s + len(pp)] if injections is not None else None
        harness.ctx["enabled"] = inj is not None
        harness.ctx["vector"] = inj
        try:
            with torch.no_grad():
                logits = last_token_logits(model, enc["input_ids"],
                                           enc["attention_mask"], use_cache=False)
                outs.append(logits.detach().cpu())
        finally:
            harness.ctx["enabled"] = False
            harness.ctx["vector"] = None
    return torch.cat(outs, dim=0)


def prefill_pass(tok, model, harness, prompts, injections=None, batch: int = 8):
    t = time.perf_counter()
    harness.ctx["enabled"] = False
    harness.ctx["vector"] = None
    for s in range(0, len(prompts), batch):
        pp = prompts[s:s + batch]
        enc = tok(pp, return_tensors="pt", padding=True, padding_side="left")
        inj = injections[s:s + len(pp)] if injections is not None else None
        harness.ctx["enabled"] = inj is not None
        harness.ctx["vector"] = inj
        try:
            with torch.no_grad():
                # Real prefill includes KV-cache construction; only last-token
                # logits are requested (lm_head on last position only).
                _ = last_token_logits(model, enc["input_ids"],
                                      enc["attention_mask"], use_cache=True)
        finally:
            harness.ctx["enabled"] = False
            harness.ctx["vector"] = None
    return time.perf_counter() - t


def time_prefill(tok, model, harness, prompts, injections, repeats: int,
                 batch: int = 8):
    warm = prefill_pass(tok, model, harness, prompts, injections, batch)
    samples = [prefill_pass(tok, model, harness, prompts, injections, batch)
               for _ in range(repeats)]
    median = float(np.median(samples))
    return {
        "warmup_s": float(warm),
        "samples_s": [float(x) for x in samples],
        "median_s": median,
        "per_doc_ms": median / max(1, len(prompts)) * 1000.0,
    }


# --------------------------------------------------------------------------
# Training example construction
# --------------------------------------------------------------------------
def make_train_example(tok, question: str, answer: str):
    prompt = format_prompt(tok, question, None)
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tok(answer, add_special_tokens=False)["input_ids"]
    if not answer_ids:
        raise ValueError(f"empty tokenized answer: {answer!r}")
    target_ids = answer_ids + [tok.eos_token_id]
    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    return {"input_ids": input_ids, "labels": labels,
            "prompt_len": len(prompt_ids), "target_len": len(target_ids)}


def collate_examples(examples, pad_id: int):
    max_len = max(len(ex["input_ids"]) for ex in examples)
    b = len(examples)
    input_ids = torch.full((b, max_len), pad_id, dtype=torch.long)
    labels = torch.full((b, max_len), -100, dtype=torch.long)
    attn = torch.zeros((b, max_len), dtype=torch.long)
    for i, ex in enumerate(examples):
        L = len(ex["input_ids"])
        input_ids[i, :L] = torch.tensor(ex["input_ids"], dtype=torch.long)
        labels[i, :L] = torch.tensor(ex["labels"], dtype=torch.long)
        attn[i, :L] = 1
    return input_ids, labels, attn


# --------------------------------------------------------------------------
# Verdict
# --------------------------------------------------------------------------
def controls_above_floor(shuffled_em, zero_em, no_context_em,
                         shuffled_f1, zero_f1, no_context_f1,
                         margin: float = FLOOR_MARGIN):
    em_above = max(shuffled_em, zero_em) > no_context_em + margin
    f1_above = max(shuffled_f1, zero_f1) > no_context_f1 + margin
    return bool(em_above or f1_above)


def decide_verdict(packet_em: float, text_full_em: float, token_cut: float,
                   controls_em: dict, no_context_em: float,
                   hooks_live: bool = True,
                   packet_f1: float | None = None,
                   text_full_f1: float | None = None,
                   controls_f1: dict | None = None,
                   prior_floor: float = PRIOR_FLOOR,
                   margin: float = FLOOR_MARGIN):
    ratio_em = packet_em / max(1e-9, text_full_em)
    ctrl_above = controls_above_floor(
        controls_em["shuffled"], controls_em["zero"], no_context_em,
        controls_f1["shuffled"] if controls_f1 else 0.0,
        controls_f1["zero"] if controls_f1 else 0.0,
        controls_f1["no_context"] if controls_f1 else 0.0,
        margin=margin)
    if not hooks_live:
        return "FAIL (hook checks not live)"
    if ctrl_above:
        return "FAIL (controls above no_context floor; stop/check hook/path)"
    if no_context_em >= prior_floor:
        return f"FAIL (prior-dominated task: no_context EM {no_context_em:.2f} >= {prior_floor:.2f})"
    if ratio_em < 0.50:
        return "FAIL (packet EM <50% of text_full)"
    missed = []
    if ratio_em < 0.80:
        missed.append("packet EM 50-80% of text_full")
    if token_cut < TOKEN_CUT_MIN:
        missed.append(f"receiver token cut {token_cut:.2f}x <{TOKEN_CUT_MIN:g}x")
    if missed:
        return "PARTIAL (" + "; ".join(missed) + ")"
    return ("SUPPORTED (packet EM >=80% of text_full, receiver token cut "
            f">={TOKEN_CUT_MIN:g}x, controls near floor, hooks live)")


def disk_stats(path: Path):
    st = os.stat(path)
    return {"logical_bytes": int(st.st_size),
            "fs_block_bytes": int(getattr(st, "st_blocks", 0) * 512)}


def memory_snapshot():
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    cuda = torch.cuda.is_available()
    return {
        "cuda_available": bool(cuda),
        "vram_peak_bytes": int(torch.cuda.max_memory_allocated()) if cuda else None,
        "vram_note": ("CUDA peak allocated bytes" if cuda else
                      "N/A (CPU-only AetalD host, no CUDA device)"),
        "peak_process_rss_bytes": int(rss_kb) * 1024,
        "peak_process_rss_gb": float(rss_kb) / (1024.0 * 1024.0),
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="E70 SQuAD packet adapter + Qwen 3B receiver (Q18)")
    p.add_argument("--sender-model", default=E56.pick_model_arg(DEFAULT_SENDER, SENDER_HUB))
    p.add_argument("--receiver-model", default=E56.pick_model_arg(DEFAULT_RECEIVER, RECEIVER_HUB))
    p.add_argument("--seed", type=int, default=7001)
    p.add_argument("--train-docs", type=int, default=256)
    p.add_argument("--test-docs", type=int, default=64)
    p.add_argument("--packet-width", type=int, default=16)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--timing-repeats", type=int, default=3)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("runs/E70"))
    a = p.parse_args()
    if a.smoke:
        a.train_docs, a.test_docs, a.epochs = 8, 4, 1
        a.timing_repeats = 1

    a.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    torch.set_num_threads(torch.get_num_threads())
    host = socket.gethostname()
    print(f"E70 SQuAD packet adapter: train={a.train_docs} test={a.test_docs} "
          f"epochs={a.epochs} batch={a.batch} host={host} cuda={torch.cuda.is_available()} "
          f"threads={torch.get_num_threads()}", flush=True)

    # ---- Data -------------------------------------------------------------
    train_docs = select_squad_docs("train", a.train_docs)
    test_docs = select_squad_docs("validation", a.test_docs,
                                  exclude_contexts={context_key(d) for d in train_docs})
    print(f"  docs: train={len(train_docs)} test={len(test_docs)} "
          f"train_ctx_words mean={np.mean([d['context_words'] for d in train_docs]):.1f} "
          f"test_ctx_words mean={np.mean([d['context_words'] for d in test_docs]):.1f}", flush=True)
    print(f"  example test doc: id={test_docs[0]['id']} q={test_docs[0]['question']!r} "
          f"answer={test_docs[0]['answer']!r}", flush=True)

    # ---- Frozen sender capture + LayerNorm scale check --------------------
    stok, smodel = E56.load_frozen(a.sender_model)
    train_tok = E64.capture_tokens(stok, smodel, [d["context"] for d in train_docs])
    test_tok = E64.capture_tokens(stok, smodel, [d["context"] for d in test_docs])
    sender_dim = train_tok[0].shape[1]
    n_inspect = min(16, len(test_tok))
    raw_token0_max = max(float(test_tok[i][0].abs().max()) for i in range(n_inspect))
    raw_other_max = max(float(test_tok[i][1:].abs().max()) for i in range(n_inspect)
                        if test_tok[i].shape[0] > 1)
    ln_h = F.layer_norm(test_tok[0], (sender_dim,))
    ln_max = float(ln_h.abs().max())
    del smodel
    print(f"  sender hidden: raw token0_max={raw_token0_max:.2f} "
          f"other_max={raw_other_max:.2f} -> LN max_abs={ln_max:.2f}", flush=True)

    # ---- Frozen receiver --------------------------------------------------
    rtok, rmodel = E56.load_frozen(a.receiver_model)
    harness = E56.ReceiverHarness(rtok, rmodel)
    recv_param_bytes = sum(p.numel() * p.element_size() for p in rmodel.parameters())
    print(f"  receiver: hidden={rmodel.config.hidden_size} layers={len(harness.layers)} "
          f"inject_layer={len(harness.layers)//2} params={recv_param_bytes/1e9:.2f}GB", flush=True)

    # ---- Prompts, RAG chunks, token stats ---------------------------------
    train_prompts = [format_prompt(rtok, d["question"], None) for d in train_docs]
    train_examples = [make_train_example(rtok, d["question"], d["answer"])
                      for d in train_docs]

    text_full_prompts = [format_prompt(rtok, d["question"], d["context"])
                         for d in test_docs]
    packet_prompts = [format_prompt(rtok, d["question"], None) for d in test_docs]

    train_chunks = [c for d in train_docs for c in split_context_chunks(d["context"])]
    retriever = BM25Retriever(train_chunks)
    rag_chunks, rag_scores, rag_diag = [], [], []
    for d in test_docs:
        chunks = split_context_chunks(d["context"])
        best, sc, idx = retriever.retrieve(d["question"], chunks)
        rag_chunks.append(best)
        rag_scores.append(sc)
        rag_diag.append({
            "id": d["id"], "n_chunks": len(chunks), "chunk_idx": idx,
            "chunk_words": len(best.split()),
            "contains_answer": d["answer"].lower() in best.lower(),
            "bm25_score": sc,
        })
    rag_prompts = [format_prompt(rtok, d["question"], c)
                   for d, c in zip(test_docs, rag_chunks)]
    print(f"  RAG: train_chunks={len(train_chunks)} avg_words={np.mean([len(c.split()) for c in train_chunks]):.1f} "
          f"test_chunk_words mean={np.mean([r['chunk_words'] for r in rag_diag]):.1f} "
          f"contains_answer={np.mean([r['contains_answer'] for r in rag_diag]):.2f}", flush=True)

    tokens = {
        "text_full": token_stats(rtok, text_full_prompts, a.batch),
        "packet": token_stats(rtok, packet_prompts, a.batch),
        "rag_chunk": token_stats(rtok, rag_prompts, a.batch),
    }
    tokens["no_context"] = dict(tokens["packet"])
    tokens["shuffled"] = dict(tokens["packet"])
    tokens["zero"] = dict(tokens["packet"])
    token_cut = tokens["text_full"]["mean_unpadded"] / max(1e-9, tokens["packet"]["mean_unpadded"])
    print(f"  tokens: text_full mean={tokens['text_full']['mean_unpadded']:.2f} "
          f"packet mean={tokens['packet']['mean_unpadded']:.2f} cut={token_cut:.2f}x "
          f"rag mean={tokens['rag_chunk']['mean_unpadded']:.2f}", flush=True)

    # ---- Train E69-style pooling + sender adapter + receiver adapter ------
    torch.manual_seed(a.seed)
    pool = E69.LayerNormAttentionPool(sender_dim)
    sender_adapter = E56.SenderAdapter(sender_dim, a.packet_width, 512)
    receiver_adapter = E56.ReceiverAdapter(a.packet_width, rmodel.config.hidden_size)
    opt = torch.optim.AdamW(
        list(pool.parameters()) + list(sender_adapter.parameters())
        + list(receiver_adapter.parameters()), lr=2e-3)
    rng = random.Random(a.seed)
    order = list(range(len(train_docs)))
    pad_id = rtok.pad_token_id
    loss_history = []
    n_steps = 0
    for ep in range(a.epochs):
        pool.train(); sender_adapter.train(); receiver_adapter.train()
        rng.shuffle(order)
        ep_losses = []
        for s in range(0, len(order), a.batch):
            idx = order[s:s + a.batch]
            pk = []
            for i in idx:
                _, z = E56.quantize(sender_adapter(pool(train_tok[i]).unsqueeze(0)), ste=True)
                pk.append(z.squeeze(0))
            pk = torch.stack(pk)
            inj = receiver_adapter(pk)
            input_ids, labels, attn = collate_examples(
                [train_examples[i] for i in idx], pad_id)
            harness.ctx["enabled"] = True
            harness.ctx["vector"] = inj
            try:
                hidden = rmodel.model(input_ids=input_ids, attention_mask=attn,
                                      use_cache=False).last_hidden_state
            finally:
                harness.ctx["enabled"] = False
                harness.ctx["vector"] = None
            pred_h = hidden[:, :-1, :]
            tgt = labels[:, 1:]
            mask = tgt != -100
            logits = rmodel.lm_head(pred_h[mask])
            loss = F.cross_entropy(logits, tgt[mask])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ep_losses.append(float(loss.detach()))
            n_steps += 1
        loss_history.append(float(np.mean(ep_losses)))
        print(f"  epoch {ep+1}/{a.epochs} loss={loss_history[-1]:.4f} steps={n_steps} "
              f"elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    pool.eval(); sender_adapter.eval(); receiver_adapter.eval()

    # ---- Attention answer-span check + examples ---------------------------
    answer_spans = [answer_span_idxs(stok, d["context"], d["answer_start"], d["answer_raw"])
                    for d in test_docs]
    span_lens = [len(s) for s in answer_spans]
    masses, entropies, max_ws, sum_errors = [], [], [], []
    examples = []
    with torch.no_grad():
        for i, d in enumerate(test_docs):
            w = pool.attention(test_tok[i])
            sum_errors.append(abs(float(w.sum()) - 1.0))
            masses.append(float(w[answer_spans[i]].sum()))
            entropies.append(float(-(w * torch.log(w + 1e-12)).sum()))
            max_ws.append(float(w.max()))
            if i < 3:
                ids = stok(d["context"], return_offsets_mapping=False)["input_ids"]
                k = min(8, len(w))
                top = torch.topk(w, k).indices.tolist()
                ans_set = set(answer_spans[i])
                examples.append({
                    "doc": i, "id": d["id"], "title": d["title"],
                    "question": d["question"], "answer": d["answer"],
                    "context_words": d["context_words"],
                    "answer_span_len": len(answer_spans[i]),
                    "answer_span_mass": float(w[answer_spans[i]].sum()),
                    "top_tokens": [{
                        "idx": int(t), "text": stok.decode([ids[t]]),
                        "weight": float(w[t]),
                        "category": "answer_span" if t in ans_set else "other",
                    } for t in top],
                })
        pooled_abs_vals = [float(pool(test_tok[i]).abs().mean()) for i in range(len(test_docs))]
    attention_check = {
        "answer_span_mass": aggregate(masses),
        "entropy": aggregate(entropies),
        "max_weight": aggregate(max_ws),
        "max_sum_error": float(max(sum_errors)),
        "answer_span_len_min": int(min(span_lens)),
        "answer_span_len_max": int(max(span_lens)),
        "pooled_abs_mean": aggregate(pooled_abs_vals),
    }
    assert attention_check["max_sum_error"] < 1e-4, attention_check
    assert attention_check["answer_span_len_min"] >= 1, attention_check
    print("  attention_check:", {
        k: (round(v["mean"], 4) if isinstance(v, dict) else
            (round(v, 6) if isinstance(v, float) else v))
        for k, v in attention_check.items()}, flush=True)

    # ---- Quantize test packets -> disk -> reload --------------------------
    qs, scales, z_mem = [], [], []
    with torch.no_grad():
        for h in test_tok:
            pooled = pool(h)
            (q, scale), z = E56.quantize(sender_adapter(pooled.unsqueeze(0)), ste=False)
            qs.append(q.squeeze(0).detach().cpu())
            scales.append(scale.squeeze(0).detach().cpu())
            z_mem.append(z.squeeze(0).detach().cpu())
    z_mem = torch.stack(z_mem)
    raw_blob = b"".join(E69.serialize_packet(qs[i], scales[i], a.packet_width)
                        for i in range(len(test_docs)))
    packets_path = a.out_dir / "packets_test.bin"
    example_path = a.out_dir / "packet_000.bin"
    packets_path.write_bytes(raw_blob)
    example_path.write_bytes(raw_blob[:a.packet_width + 4])
    blob = packets_path.read_bytes()
    z_disk = E69.deserialize_packets(blob, len(test_docs), a.packet_width)
    roundtrip_error = float((z_disk - z_mem).abs().max())
    packet_disk = {
        "packet_width": a.packet_width,
        "bytes_per_packet_payload": a.packet_width + 4,
        "payload_format": "int8 payload (packet_width) + little-endian fp32 scale (4)",
        "n_packets": len(test_docs),
        "combined_file": str(packets_path),
        "combined_disk": disk_stats(packets_path),
        "example_file": str(example_path),
        "example_disk": disk_stats(example_path),
        "roundtrip_max_abs_error": roundtrip_error,
    }
    assert packet_disk["combined_disk"]["logical_bytes"] == len(test_docs) * (a.packet_width + 4)
    assert packet_disk["example_disk"]["logical_bytes"] == a.packet_width + 4
    assert roundtrip_error < 1e-4, packet_disk
    print("  packet_disk:", packet_disk, flush=True)

    # ---- Injection vectors + hook/scale checks ----------------------------
    with torch.no_grad():
        inj_all = receiver_adapter(z_disk)
        z_shuffled = torch.roll(z_disk, 1, dims=0)
        z_zero = torch.zeros_like(z_disk)
        inj_shuffled = receiver_adapter(z_shuffled)
        inj_zero = receiver_adapter(z_zero)
        gaps = (z_disk[1:] - z_disk[:-1]).abs().mean(dim=1) if len(z_disk) > 1 else torch.zeros(1)
        packet_abs = float(z_disk.abs().mean())
        gap_mean = float(gaps.mean())
        gap_min = float(gaps.min())
        raw_sender_out_abs = float(torch.stack([
            sender_adapter(pool(test_tok[i]).unsqueeze(0)).abs().mean()
            for i in range(min(16, len(test_docs)))
        ]).mean())
    probe_n = min(8, len(test_docs))
    probe_prompts = packet_prompts[:probe_n]
    base_logits = forward_last_logits(rtok, rmodel, harness, probe_prompts, None, a.batch)
    packet_logits = forward_last_logits(rtok, rmodel, harness, probe_prompts,
                                        inj_all[:probe_n], a.batch)
    shuffled_logits = forward_last_logits(rtok, rmodel, harness, probe_prompts,
                                          inj_shuffled[:probe_n], a.batch)
    zero_logits = forward_last_logits(rtok, rmodel, harness, probe_prompts,
                                      inj_zero[:probe_n], a.batch)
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
    assert not torch.allclose(packet_logits, base_logits), "hook not firing: packet injection"
    assert not torch.allclose(shuffled_logits, base_logits), "hook not firing: shuffled injection"
    assert not torch.allclose(zero_logits, base_logits), "hook not firing: zero injection"
    print("  hook_check:", {k: round(v, 6) for k, v in hook_check.items()}, flush=True)

    # ---- Evaluate held-out arms/controls (from disk-loaded packets) --------
    all_preds = {}

    def run_arm(name, prompts, injections):
        preds = generate_answers(rtok, rmodel, harness, prompts, injections,
                                 batch=a.batch, max_new_tokens=MAX_NEW_TOKENS)
        ems, f1s = [], []
        per_doc = []
        for pred, d in zip(preds, test_docs):
            em, f1 = score_prediction(pred, d["answers"])
            ems.append(em); f1s.append(f1)
            per_doc.append({"id": d["id"], "question": d["question"],
                            "gold": d["answers"], "pred": pred, "em": em, "f1": f1})
        all_preds[name] = per_doc
        res = {
            "n": len(preds),
            "em": float(np.mean(ems)),
            "f1": float(np.mean(f1s)),
            "n_em_correct": int(sum(1 for x in ems if x == 1.0)),
            "per_doc": per_doc,
        }
        print(f"  arm {name}: EM={res['em']:.4f} ({res['n_em_correct']}/{res['n']}) "
              f"F1={res['f1']:.4f} sample={preds[:2]}", flush=True)
        return res

    arms = {}
    arms["text_full"] = run_arm("text_full", text_full_prompts, None)
    arms["packet"] = run_arm("packet", packet_prompts, inj_all)
    arms["rag_chunk"] = run_arm("rag_chunk", rag_prompts, None)
    arms["shuffled"] = run_arm("shuffled", packet_prompts, inj_shuffled)
    arms["zero"] = run_arm("zero", packet_prompts, inj_zero)
    arms["no_context"] = run_arm("no_context", packet_prompts, None)

    arms_acc = {k: v["em"] for k, v in arms.items()}
    arms_f1 = {k: v["f1"] for k, v in arms.items()}
    controls = {"shuffled": arms_acc["shuffled"], "zero": arms_acc["zero"],
                "no_context": arms_acc["no_context"]}
    controls_f1 = {"shuffled": arms_f1["shuffled"], "zero": arms_f1["zero"],
                   "no_context": arms_f1["no_context"]}
    ctrl_above_floor = controls_above_floor(
        controls["shuffled"], controls["zero"], controls["no_context"],
        controls_f1["shuffled"], controls_f1["zero"], controls_f1["no_context"])
    prior_dominated = controls["no_context"] >= PRIOR_FLOOR
    hooks_live = True
    verdict = decide_verdict(
        arms_acc["packet"], arms_acc["text_full"], token_cut,
        {"shuffled": controls["shuffled"], "zero": controls["zero"]},
        controls["no_context"], hooks_live=hooks_live,
        packet_f1=arms_f1["packet"], text_full_f1=arms_f1["text_full"],
        controls_f1=controls_f1)

    if not hooks_live or ctrl_above_floor:
        print("  WARNING: control/hook check tripped — inspect path before trusting numbers", flush=True)

    # ---- Receiver prefill timing on AetalD --------------------------------
    timing = {}
    timing["text_full"] = time_prefill(rtok, rmodel, harness, text_full_prompts,
                                       None, a.timing_repeats, a.batch)
    timing["packet"] = time_prefill(rtok, rmodel, harness, packet_prompts,
                                    inj_all, a.timing_repeats, a.batch)
    timing["rag_chunk"] = time_prefill(rtok, rmodel, harness, rag_prompts,
                                       None, a.timing_repeats, a.batch)
    timing["shuffled"] = time_prefill(rtok, rmodel, harness, packet_prompts,
                                      inj_shuffled, a.timing_repeats, a.batch)
    timing["zero"] = time_prefill(rtok, rmodel, harness, packet_prompts,
                                  inj_zero, a.timing_repeats, a.batch)
    timing["no_context"] = time_prefill(rtok, rmodel, harness, packet_prompts,
                                        None, a.timing_repeats, a.batch)
    print(f"  prefill median s: text_full={timing['text_full']['median_s']:.2f} "
          f"packet={timing['packet']['median_s']:.2f} "
          f"rag={timing['rag_chunk']['median_s']:.2f} "
          f"no_context={timing['no_context']['median_s']:.2f}", flush=True)

    # Sender packet-construction timing (captured hiddens; excludes frozen forward/disk)
    sender_samples = []
    with torch.no_grad():
        for _ in range(a.timing_repeats):
            t = time.perf_counter()
            for h in test_tok:
                pooled = pool(h)
                _ = E56.quantize(sender_adapter(pooled.unsqueeze(0)), ste=False)
            sender_samples.append(time.perf_counter() - t)
    sender_construction = {
        "samples_s": [float(x) for x in sender_samples],
        "median_s": float(np.median(sender_samples)),
        "per_doc_ms": float(np.median(sender_samples)) / max(1, len(test_docs)) * 1000.0,
        "boundary": "pool + sender_adapter + quantize on captured sender hiddens; excludes frozen SmolLM2 forward and disk write",
    }

    # ---- Save adapters locally -------------------------------------------
    try:
        torch.save({
            "pool": pool.state_dict(),
            "sender_adapter": sender_adapter.state_dict(),
            "receiver_adapter": receiver_adapter.state_dict(),
            "config": {"seed": a.seed, "packet_width": a.packet_width,
                       "sender_model": a.sender_model, "receiver_model": a.receiver_model},
        }, a.out_dir / ("e70_smoke_adapters.pt" if a.smoke else "e70_full_adapters.pt"))
    except Exception as e:  # pragma: no cover
        print("  checkpoint save skipped:", e, flush=True)

    mem = memory_snapshot()
    mem["receiver_param_bytes"] = int(recv_param_bytes)
    mem["receiver_param_gb"] = float(recv_param_bytes) / 1e9
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    ratio_em = arms_acc["packet"] / max(1e-9, arms_acc["text_full"])
    ratio_f1 = arms_f1["packet"] / max(1e-9, arms_f1["text_full"])
    result = {
        "experiment": "E70 packet adapter on real SQuAD + frozen Qwen2.5-3B-Instruct receiver (Q18)",
        "smoke": a.smoke,
        "config": {
            "seed": a.seed, "train_docs": len(train_docs), "test_docs": len(test_docs),
            "epochs": a.epochs, "batch": a.batch, "lr": 2e-3, "steps": n_steps,
            "packet_width": a.packet_width,
            "sender_model": a.sender_model, "receiver_model": a.receiver_model,
            "receiver_dtype": "float32",
            "host": host, "cpu_only": not torch.cuda.is_available(),
            "torch_threads": torch.get_num_threads(),
            "pooling": "E69 LayerNormAttentionPool (single learned query; E66 per-token LayerNorm fix; query init std 0.5)",
            "prompt_system": SYS_PROMPT,
            "generation": "greedy, max_new_tokens=12, stop EOS, truncate first newline, strip",
            "timing_repeats": a.timing_repeats,
            "packet_reuse": "SKIPPED: SQuAD v1.1 provides no paraphrase questions for the same answer span",
            "data_selection": "rajpurkar/squad train/validation streaming; first qualifying question per unique context; 80-220 context words; valid <=8-word gold answer at answer_start; test contexts disjoint from train; all gold answers scored; training target first valid answer",
            "rag_method": "sentence split, greedy pack <=48-word chunks, BM25 k1=1.5 b=0.75 IDF over train chunks, retrieve top 1 chunk from doc's own context (ties earliest)",
            "token_cut_definition": "mean unpadded receiver prompt tokens text_full / packet (chat template included)",
            "answer_accuracy_primary": "SQuAD normalized exact match (EM); token F1 secondary",
        },
        "dataset": {
            "train_ids": [d["id"] for d in train_docs],
            "test_ids": [d["id"] for d in test_docs],
            "train_ctx_words_mean": float(np.mean([d["context_words"] for d in train_docs])),
            "test_ctx_words_mean": float(np.mean([d["context_words"] for d in test_docs])),
            "test_examples": [{k: d[k] for k in ("id", "title", "question", "answers", "answer",
                                                 "context_words", "answer_start")}
                              for d in test_docs[:5]],
        },
        "loss_history": loss_history,
        "arms": {k: {kk: vv for kk, vv in v.items() if kk != "per_doc"}
                 for k, v in arms.items()},
        "arms_accuracy": arms_acc,
        "arms_f1": arms_f1,
        "predictions": {k: v["per_doc"] for k, v in arms.items()},
        "controls": controls,
        "controls_f1": controls_f1,
        "controls_above_floor": ctrl_above_floor,
        "prior_dominated": prior_dominated,
        "floor_margin": FLOOR_MARGIN,
        "prior_floor": PRIOR_FLOOR,
        "token_cut": token_cut,
        "receiver_input_tokens": tokens,
        "prefill_time": {
            "arms": timing,
            "host": host,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "batch": a.batch,
            "boundary": "receiver prompt tokenization + frozen receiver forward + injection hook to last-token logits; injection vectors precomputed; 1 warmup + repeats median",
        },
        "sender_packet_construction": sender_construction,
        "packet_reuse": {"skipped": True,
                         "reason": "SQuAD v1.1 provides no paraphrase questions for the same answer span"},
        "packet_disk": packet_disk,
        "rag": {
            "train_chunks": len(train_chunks),
            "train_chunk_words_mean": float(np.mean([len(c.split()) for c in train_chunks])),
            "test_diag": rag_diag,
            "contains_answer_rate": float(np.mean([r["contains_answer"] for r in rag_diag])),
            "test_chunk_words_mean": float(np.mean([r["chunk_words"] for r in rag_diag])),
        },
        "attention_check": attention_check,
        "examples": examples,
        "hook_check": hook_check,
        "scale_log": {
            "hidden_token0_max_abs_raw": raw_token0_max,
            "hidden_other_max_abs_raw": raw_other_max,
            "hidden_ln_max_abs": ln_max,
        },
        "memory": mem,
        "interpretation": {
            "ratio_em_packet_over_text_full": ratio_em,
            "ratio_f1_packet_over_text_full": ratio_f1,
            "packet_minus_rag_em": arms_acc["packet"] - arms_acc["rag_chunk"],
            "packet_minus_rag_f1": arms_f1["packet"] - arms_f1["rag_chunk"],
            "packet_minus_text_full_em": arms_acc["packet"] - arms_acc["text_full"],
            "packet_minus_text_full_f1": arms_f1["packet"] - arms_f1["text_full"],
            "locked_bands": "SUPPORTED iff packet EM >=80% text_full EM AND receiver token cut >=5x AND controls not above no_context floor AND hooks live; PARTIAL 50-80% or non-FAIL criterion missed; FAIL <50% OR controls above floor OR prior-dominated",
            "verdict_em": verdict,
        },
        "verdict": verdict,
        "wall_seconds": time.perf_counter() - t0,
        "status": ("SMOKE plumbing run — not evidence" if a.smoke else
                   "packet adapter on real SQuAD + frozen Qwen 3B receiver (pre-registered Q18 bands)"),
    }
    harness.close()
    name = "e70_smoke.json" if a.smoke else "e70_full.json"
    (a.out_dir / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "verdict": verdict,
        "arms_em": arms_acc,
        "arms_f1": arms_f1,
        "controls": controls,
        "controls_above_floor": ctrl_above_floor,
        "token_cut": token_cut,
        "ratio_em": ratio_em,
        "ratio_f1": ratio_f1,
        "packet_minus_rag_em": arms_acc["packet"] - arms_acc["rag_chunk"],
        "prefill_median_s": {k: v["median_s"] for k, v in timing.items()},
        "packet_disk": packet_disk,
        "memory": mem,
        "wall_seconds": result["wall_seconds"],
    }, indent=2))
    print(f"wrote {a.out_dir / name}")


if __name__ == "__main__":
    main()
