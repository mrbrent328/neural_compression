#!/usr/bin/env python3
"""E68 — Diagnostic: where does query-conditioned pooling actually look? (Q16).

No new architecture. Retrains E67 k=2 at the exact committed budget/seed
(E67 checkpoints were not saved), maps pooling attention to document spans,
and runs oracle-pooling arms with the same trained adapters.

Measurements on held-out docs:
- attention mass on queried slot-name, queried answer-code, other slot-name,
  other answer-code, remainder;
- attention entropy / max weight (matched vs mismatched cyclic query);
- E64 single-needle random-position reference (answer-code mass);
- oracle answer-code pooling and oracle slot-name pooling accuracy;
- q_proj scale over E67 training.

Locked Q16 bands (ledger):
  slot_dominant iff slot_mass >= 2*code_mass and slot_mass-code_mass >= 0.10
  answer_dominant iff code_mass >= 2*slot_mass and code_mass-slot_mass >= 0.10
  LABEL CAPTURE iff slot_dominant and oracle_answer >= 50%
  RECEIVER WALL iff answer_dominant and oracle_answer < 20%
  MIXED otherwise.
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
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "E56"))
sys.path.insert(0, str(ROOT / "E59"))
sys.path.insert(0, str(ROOT / "E64"))
sys.path.insert(0, str(ROOT / "E65"))
sys.path.insert(0, str(ROOT / "E67"))
import e56_inferential as E56
import e59_docneedle as E59
import e64_position as E64
import e65_multineedle as E65
import e67_querypool as E67


def classify_mass(slot_mean: float, code_mean: float) -> str:
    """Locked Q16 dominance operationalization."""
    if slot_mean >= 2.0 * code_mean and (slot_mean - code_mean) >= 0.10:
        return "slot_dominant"
    if code_mean >= 2.0 * slot_mean and (code_mean - slot_mean) >= 0.10:
        return "answer_dominant"
    return "mass_split"


def decide_verdict(slot_mean: float, code_mean: float, oracle_answer: float) -> str:
    """Locked Q16 verdict bands."""
    dom = classify_mass(slot_mean, code_mean)
    if dom == "slot_dominant" and oracle_answer >= 0.50:
        return "LABEL CAPTURE (slot-name mass dominant and oracle answer-pooling >=50%)"
    if dom == "answer_dominant" and oracle_answer < 0.20:
        return "RECEIVER WALL (answer-code mass dominant but oracle answer-pooling <20%)"
    return "MIXED (mass split and/or oracle 20-50%; selection and capacity both bind)"


def span_token_idxs(offsets, start: int, end: int):
    """Token indices whose character offsets overlap [start, end)."""
    return [i for i, (a, b) in enumerate(offsets)
            if a != b and a < end and b > start]


def doc_spans(tok, text: str, doc: dict, k: int):
    """Map each slot-name and answer-code occurrence to SmolLM2 token indices."""
    enc = tok(text, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    spans = []
    for j in range(k):
        fact = doc["facts"][j]
        fs = text.find(fact)
        if fs < 0:
            raise ValueError(f"fact not found in document: {fact!r}")
        slot = E65.SLOT_NAMES[j]
        sl = fact.lower().find(slot)
        code = doc["codes"][j]
        # If the code word equals the slot name (possible at k=4, e.g. delta),
        # take the occurrence after the slot name so spans stay distinct.
        cl = fact.find(code, sl + len(slot))
        if cl < 0:
            cl = fact.find(code)
        if sl < 0 or cl < 0:
            raise ValueError(f"slot/code span not found in fact: {fact!r}")
        slot_idx = span_token_idxs(offsets, fs + sl, fs + sl + len(slot))
        code_idx = span_token_idxs(offsets, fs + cl, fs + cl + len(code))
        if not slot_idx or not code_idx:
            raise ValueError(f"empty token span for {slot!r}/{code!r} in {fact!r}")
        spans.append({"slot": slot, "code": code,
                      "slot_idx": slot_idx, "code_idx": code_idx})
    return spans


def attention_weights(pool, h, q_emb):
    """E67 QuestionConditionedPool attention distribution (sums to 1)."""
    h = F.layer_norm(h, (h.shape[-1],))
    q = pool.query + pool.q_proj(q_emb)
    raw = (pool.key(h) @ q) / math.sqrt(h.shape[-1])
    scores = pool.temp * (raw - raw.mean()) / (raw.std(unbiased=False) + 1e-6)
    return torch.softmax(scores, dim=0)


def mass_breakdown(w, spans, query_j: int, k: int):
    """Attention mass by span category for a packet written for slot query_j."""
    q_slot = set(spans[query_j]["slot_idx"])
    q_code = set(spans[query_j]["code_idx"])
    o_slot = set().union(*[set(spans[n]["slot_idx"]) for n in range(k) if n != query_j])
    o_code = set().union(*[set(spans[n]["code_idx"]) for n in range(k) if n != query_j])
    q_slot.difference_update(q_code)  # defensive if a slot/code token overlaps
    o_slot.difference_update(o_code)
    q_code.difference_update(q_slot)
    o_code.difference_update(o_slot)
    mass = {
        "queried_slot_name": float(w[list(q_slot)].sum()),
        "queried_answer_code": float(w[list(q_code)].sum()),
        "other_slot_name": float(w[list(o_slot)].sum()),
        "other_answer_code": float(w[list(o_code)].sum()),
    }
    mass["other_tokens"] = float(1.0 - sum(mass.values()))
    return mass


def aggregate(values):
    if not values:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    t = torch.tensor(values, dtype=torch.float64)
    return {"n": len(values), "mean": float(t.mean()), "std": float(t.std(unbiased=False)),
            "min": float(t.min()), "max": float(t.max())}


def aggregate_mass(records, key):
    return aggregate([r["mass"][key] for r in records])


def aggregate_entropy(records):
    return {"entropy": aggregate([r["entropy"] for r in records]),
            "max_weight": aggregate([r["max_weight"] for r in records])}


def span_pooled(h, idxs):
    """Uniform pool over a token span, matching E67's per-token LayerNorm."""
    h = F.layer_norm(h, (h.shape[-1],))
    return h[idxs].mean(0)


def packet_from_vector(sender_adapter, vec):
    _, z = E56.quantize(sender_adapter(vec.unsqueeze(0)), ste=False)
    return z.squeeze(0)


def run_e67_diag(a) -> dict:
    t0 = time.perf_counter()
    rng = random.Random(a.seed)
    slots = E65.SLOT_NAMES[:a.k]
    train_paras = E59.collect_paragraphs("train", a.train_docs, a.seed)
    test_paras = E59.collect_paragraphs("validation", a.test_docs, a.seed + 1)
    train_docs = E65.build_docs(train_paras, a.train_docs, a.k, a.seed,
                                E65.FACT_TRAIN, E65.Q_TRAIN)
    test_docs = E65.build_docs(test_paras, a.test_docs, a.k, a.seed + 1,
                               [E65.FACT_TEST], [E65.Q_TEST])
    print(f"E68/E67 diag k={a.k} train={len(train_docs)} test={len(test_docs)}", flush=True)

    stok, smodel = E56.load_frozen(a.sender_model)
    train_tok = E64.capture_tokens(stok, smodel, [d["text"] for d in train_docs])
    test_tok = E64.capture_tokens(stok, smodel, [d["text"] for d in test_docs])
    sender_dim = train_tok[0].shape[1]
    uniq_q = sorted({q for d in train_docs for q in d["questions"]}
                    | {q for d in test_docs for q in d["questions"]})
    q_vectors = E67.slot_question_embeddings(
        stok, uniq_q, smodel.get_input_embeddings().weight.detach(), slots)
    q_emb = dict(zip(uniq_q, q_vectors))
    del smodel

    # Span mapping / sanity on held-out docs.
    test_spans = [doc_spans(stok, d["text"], d, a.k) for d in test_docs]
    span_lens = [len(s["slot_idx"]) for spans in test_spans for s in spans]
    code_lens = [len(s["code_idx"]) for spans in test_spans for s in spans]
    print(f"  spans: slot_len min/max {min(span_lens)}/{max(span_lens)} "
          f"code_len min/max {min(code_lens)}/{max(code_lens)}", flush=True)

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
    pool = E67.QuestionConditionedPool(sender_dim)
    sender_adapter = E56.SenderAdapter(sender_dim, a.packet_width, 512)
    receiver_adapter = E56.ReceiverAdapter(a.packet_width, rmodel.config.hidden_size)
    opt = torch.optim.AdamW(
        list(pool.parameters()) + list(sender_adapter.parameters())
        + list(receiver_adapter.parameters()), lr=2e-3)

    def doc_packet(tok_list, doc_idx, q_vec, ste=True):
        pooled = pool(tok_list[doc_idx], q_vec)
        _, z = E56.quantize(sender_adapter(pooled.unsqueeze(0)), ste=ste)
        return z.squeeze(0)

    def qproj_stats():
        with torch.no_grad():
            return {
                "q_proj_weight_norm": float(pool.q_proj.weight.norm()),
                "q_proj_weight_absmean": float(pool.q_proj.weight.abs().mean()),
                "q_proj_out_abs": float(pool.q_proj(q_vectors[0]).abs().mean()),
                "query_norm": float(pool.query.norm()),
            }

    qproj_history = [{"epoch": 0, **qproj_stats()}]
    base_episodes = [(di, j) for di in range(len(train_docs)) for j in range(a.k)]
    loss_history = []
    for ep in range(a.epochs):
        if a.k == 2:
            episodes = list(base_episodes)
        else:
            episodes = []
            for di in range(len(train_docs)):
                chosen = rng.sample(range(a.k), 2)
                episodes.extend((di, j) for j in chosen)
        rng.shuffle(episodes)
        for s in range(0, len(episodes), a.batch):
            batch = episodes[s:s + a.batch]
            pks = torch.stack([
                doc_packet(train_tok, di, q_emb[train_docs[di]["questions"][j]], ste=True)
                for di, j in batch
            ])
            inj = receiver_adapter(pks)
            prompts = [train_docs[di]["questions"][j] for di, j in batch]
            labels = torch.tensor([train_docs[di]["code_idxs"][j] for di, j in batch])
            logits = run_logits(prompts, injection=inj)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        loss_history.append(float(loss.detach()))
        qproj_history.append({"epoch": ep + 1, **qproj_stats()})
        print(f"  epoch {ep+1}/{a.epochs} loss={loss_history[-1]:.3f} "
              f"qproj_abs={qproj_history[-1]['q_proj_weight_absmean']:.4f} "
              f"qproj_out={qproj_history[-1]['q_proj_out_abs']:.3f}", flush=True)
    pool.eval(); sender_adapter.eval(); receiver_adapter.eval()

    # Attention records on held-out docs (all queried slots).
    records = []
    max_sum_error = 0.0
    with torch.no_grad():
        for i, d in enumerate(test_docs):
            for m in range(a.k):
                w = attention_weights(pool, test_tok[i], q_emb[d["questions"][m]])
                max_sum_error = max(max_sum_error, abs(float(w.sum()) - 1.0))
                mass = mass_breakdown(w, test_spans[i], m, a.k)
                records.append({
                    "doc": i, "query": m, "mass": mass,
                    "entropy": float(-(w * torch.log(w + 1e-12)).sum()),
                    "max_weight": float(w.max()),
                })

    matched_records = records
    mismatched_receiver = []
    with torch.no_grad():
        for i, d in enumerate(test_docs):
            for m in range(a.k):
                j = (m - 1) % a.k  # receiver asks previous slot, packet written for m
                w = attention_weights(pool, test_tok[i], q_emb[d["questions"][m]])
                mismatched_receiver.append({
                    "doc": i, "query": m, "receiver_slot": j,
                    "mass": mass_breakdown(w, test_spans[i], j, a.k),
                    "entropy": float(-(w * torch.log(w + 1e-12)).sum()),
                    "max_weight": float(w.max()),
                })

    # Sanity examples: top-attended tokens with category labels.
    examples = []
    for i in range(min(3, len(test_docs))):
        d = test_docs[i]
        m = 0
        with torch.no_grad():
            w = attention_weights(pool, test_tok[i], q_emb[d["questions"][m]])
        enc = stok(d["text"], return_offsets_mapping=True)
        ids = enc["input_ids"]
        spans = test_spans[i]
        cat = {}
        for n, sp in enumerate(spans):
            for t in sp["slot_idx"]:
                cat[t] = f"slot_name:{sp['slot']}"
            for t in sp["code_idx"]:
                cat[t] = f"answer_code:{sp['code']}"
        top = torch.topk(w, min(8, len(w))).indices.tolist()
        examples.append({
            "doc": i, "query_slot": slots[m],
            "question": d["questions"][m],
            "text_tail": d["text"][-260:],
            "top_tokens": [{"idx": int(t), "text": stok.decode([ids[t]]),
                            "weight": float(w[t]), "category": cat.get(t, "other")}
                           for t in top],
            "mass": mass_breakdown(w, spans, m, a.k),
        })

    # Evaluate matched E67 packets + oracle span pools with same adapters.
    def eval_packets(packets_by_doc):
        oks = []
        all_correct = 0
        B = 16
        for s in range(0, len(test_docs), B):
            docs = test_docs[s:s + B]
            pks = torch.stack(packets_by_doc[s:s + len(docs)])
            inj = receiver_adapter(pks.reshape(-1, a.packet_width))
            prompts = [q for d in docs for q in d["questions"]]
            labels = torch.tensor([ci for d in docs for ci in d["code_idxs"]])
            logits = run_logits(prompts, injection=inj)
            pred = logits.argmax(-1)
            oks.extend((pred == labels).tolist())
        idx = 0
        for _ in test_docs:
            if all(oks[idx:idx + a.k]):
                all_correct += 1
            idx += a.k
        return sum(oks) / max(1, len(oks)), all_correct / max(1, len(test_docs))

    matched_pk, oracle_answer_pk, oracle_slot_pk = [], [], []
    with torch.no_grad():
        for i, d in enumerate(test_docs):
            mps, oas, oss = [], [], []
            for j in range(a.k):
                mps.append(doc_packet(test_tok, i, q_emb[d["questions"][j]], ste=False))
                oas.append(packet_from_vector(
                    sender_adapter, span_pooled(test_tok[i], test_spans[i][j]["code_idx"])))
                oss.append(packet_from_vector(
                    sender_adapter, span_pooled(test_tok[i], test_spans[i][j]["slot_idx"])))
            matched_pk.append(torch.stack(mps))
            oracle_answer_pk.append(torch.stack(oas))
            oracle_slot_pk.append(torch.stack(oss))

    matched_acc, matched_all = eval_packets(matched_pk)
    oracle_answer_acc, oracle_answer_all = eval_packets(oracle_answer_pk)
    oracle_slot_acc, oracle_slot_all = eval_packets(oracle_slot_pk)

    slot_mean = aggregate_mass(matched_records, "queried_slot_name")["mean"]
    code_mean = aggregate_mass(matched_records, "queried_answer_code")["mean"]
    dominance = classify_mass(slot_mean, code_mean)
    verdict = decide_verdict(slot_mean, code_mean, oracle_answer_acc)

    result = {
        "experiment": "E68 attention diagnostic (Q16)",
        "smoke": a.smoke,
        "config": {"k": a.k, "packet_width": a.packet_width, "seed": a.seed,
                   "train_docs": len(train_docs), "test_docs": len(test_docs),
                   "epochs": a.epochs, "batch": a.batch, "chance": 1 / 16,
                   "sender_model": a.sender_model, "receiver_model": a.receiver_model,
                   "pooling": "E67 query-conditioned, slot-word embedding, standardized logits temp 2"},
        "loss_history": loss_history,
        "q_proj_history": qproj_history,
        "attention_mass_matched": {
            key: aggregate_mass(matched_records, key) for key in
            ("queried_slot_name", "queried_answer_code", "other_slot_name",
             "other_answer_code", "other_tokens")
        },
        "attention_entropy_matched": aggregate_entropy(matched_records),
        "attention_mass_mismatched_on_receiver_slot": {
            key: aggregate_mass(mismatched_receiver, key) for key in
            ("queried_slot_name", "queried_answer_code", "other_slot_name",
             "other_answer_code", "other_tokens")
        },
        "attention_entropy_mismatched": aggregate_entropy(mismatched_receiver),
        "span_sanity": {"max_attention_sum_error": max_sum_error,
                        "slot_span_len_min": min(span_lens), "slot_span_len_max": max(span_lens),
                        "code_span_len_min": min(code_lens), "code_span_len_max": max(code_lens)},
        "examples": examples,
        "matched_accuracy": matched_acc,
        "matched_all_k_correct": matched_all,
        "oracle_answer_accuracy": oracle_answer_acc,
        "oracle_answer_all_k_correct": oracle_answer_all,
        "oracle_slot_accuracy": oracle_slot_acc,
        "oracle_slot_all_k_correct": oracle_slot_all,
        "dominance": dominance,
        "verdict": verdict,
        "interpretation": {
            "slot_mean": slot_mean, "code_mean": code_mean,
            "oracle_answer": oracle_answer_acc,
            "bands": "slot_dominant iff slot>=2*code and diff>=0.10; answer_dominant iff code>=2*slot and diff>=0.10; LABEL CAPTURE iff slot_dominant and oracle>=50%; RECEIVER WALL iff answer_dominant and oracle<20%; else MIXED",
        },
        "wall_seconds": time.perf_counter() - t0,
    }
    harness.close()
    return result


def run_e64_reference(a) -> dict:
    """Retrain E64 single-needle random-position reference at committed budget/seed."""
    t0 = time.perf_counter()
    E64.NCHUNKS = 1
    rng = random.Random(a.seed_e64)
    train_paras = E59.collect_paragraphs("train", a.train_per_code * len(E59.CODES), a.seed_e64)
    test_paras = E59.collect_paragraphs("validation", a.test_per_code * len(E59.CODES), a.seed_e64 + 1)
    train_docs = E64.build_chunked_docs(train_paras, a.train_per_code, a.seed_e64,
                                        E59.FACT_TRAIN, E59.Q_TRAIN, "random")
    test_docs = E64.build_chunked_docs(test_paras, a.test_per_code, a.seed_e64 + 1,
                                       [E59.FACT_TEST], [E59.Q_TEST], "random")
    print(f"E68/E64 reference train={len(train_docs)} test={len(test_docs)}", flush=True)

    stok, smodel = E56.load_frozen(a.sender_model)
    train_tok = E64.capture_tokens(stok, smodel, [d["chunks"][0] for d in train_docs])
    test_tok = E64.capture_tokens(stok, smodel, [d["chunks"][0] for d in test_docs])
    sender_dim = train_tok[0].shape[1]
    del smodel

    # Map E64 answer-code spans on held-out docs.
    test_spans = []
    for d in test_docs:
        text = " ".join(d["chunks"])
        enc = stok(text, return_offsets_mapping=True)
        fs = text.find(d["fact"])
        if fs < 0:
            raise ValueError(f"E64 fact not found: {d['fact']!r}")
        cl = d["fact"].find(d["code"])
        if cl < 0:
            raise ValueError(f"E64 code not found: {d['code']!r}")
        idxs = span_token_idxs(enc["offset_mapping"], fs + cl, fs + cl + len(d["code"]))
        if not idxs:
            raise ValueError(f"empty E64 code span: {d['fact']!r}")
        test_spans.append(idxs)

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

    # Match E64's init order: pool is created before the adapter seed reset,
    # so the sender/receiver adapters receive the exact same seed-5901 draws.
    torch.manual_seed(a.seed_e64)
    pool = E64.AttentionPool(sender_dim)
    torch.manual_seed(a.seed_e64)
    sender_adapter = E56.SenderAdapter(sender_dim, a.packet_width, 512)
    receiver_adapter = E56.ReceiverAdapter(a.packet_width, rmodel.config.hidden_size)
    opt = torch.optim.AdamW(
        list(pool.parameters()) + list(sender_adapter.parameters())
        + list(receiver_adapter.parameters()), lr=2e-3)

    def doc_packet(tok_list, doc_idx, ste=True):
        pooled = pool(tok_list[doc_idx])
        _, z = E56.quantize(sender_adapter(pooled.unsqueeze(0)), ste=ste)
        return z.squeeze(0)

    order = list(range(len(train_docs)))
    loss_history = []
    for ep in range(a.epochs_e64):
        rng.shuffle(order)
        for s in range(0, len(order), a.batch_e64):
            idx = order[s:s + a.batch_e64]
            pks = torch.stack([doc_packet(train_tok, i) for i in idx])
            inj = receiver_adapter(pks)
            logits = run_logits([train_docs[i]["question"] for i in idx], injection=inj)
            labels = torch.tensor([train_docs[i]["code_idx"] for i in idx])
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        loss_history.append(float(loss.detach()))
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  E64 epoch {ep+1}/{a.epochs_e64} loss={loss_history[-1]:.3f}", flush=True)
    pool.eval(); sender_adapter.eval(); receiver_adapter.eval()

    # E64 paired accuracy.
    oks = []
    with torch.no_grad():
        for s in range(0, len(test_docs), 16):
            docs = test_docs[s:s + 16]
            pks = torch.stack([doc_packet(test_tok, i, ste=False)
                               for i in range(s, s + len(docs))])
            inj = receiver_adapter(pks)
            logits = run_logits([d["question"] for d in docs], injection=inj)
            labels = torch.tensor([d["code_idx"] for d in docs])
            oks.extend((logits.argmax(-1) == labels).tolist())

    # E64 attention mass on the answer-code span.
    code_mass, other_mass, entropies, max_weights = [], [], [], []
    with torch.no_grad():
        for i, d in enumerate(test_docs):
            h = test_tok[i]
            scores = (pool.key(h) @ pool.query) / math.sqrt(h.shape[1])
            w = torch.softmax(scores, dim=0)
            code_mass.append(float(w[test_spans[i]].sum()))
            other_mass.append(float(1.0 - w[test_spans[i]].sum()))
            entropies.append(float(-(w * torch.log(w + 1e-12)).sum()))
            max_weights.append(float(w.max()))
    harness.close()

    return {
        "experiment": "E68 E64 single-needle reference (Q16)",
        "smoke": a.smoke,
        "config": {"seed": a.seed_e64, "train_docs": len(train_docs), "test_docs": len(test_docs),
                   "epochs": a.epochs_e64, "batch": a.batch_e64, "packet_width": a.packet_width,
                   "sender_model": a.sender_model, "receiver_model": a.receiver_model},
        "paired_accuracy": sum(oks) / max(1, len(oks)),
        "loss_history": loss_history,
        "answer_code_mass": aggregate(code_mass),
        "other_mass": aggregate(other_mass),
        "entropy": aggregate(entropies),
        "max_weight": aggregate(max_weights),
        "span_sanity": {"code_span_len_min": min(len(x) for x in test_spans),
                        "code_span_len_max": max(len(x) for x in test_spans),
                        "n_docs": len(test_docs)},
        "wall_seconds": time.perf_counter() - t0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="E68 pooling-attention diagnostic (Q16)")
    p.add_argument("--mode", choices=("e67", "e64", "all"), default="e67")
    p.add_argument("--k", type=int, choices=(2, 4), default=2)
    p.add_argument("--packet-width", type=int, default=16)
    p.add_argument("--seed", type=int, default=6501)
    p.add_argument("--train-docs", type=int, default=384)
    p.add_argument("--test-docs", type=int, default=128)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed-e64", type=int, default=5901)
    p.add_argument("--train-per-code", type=int, default=24)
    p.add_argument("--test-per-code", type=int, default=8)
    p.add_argument("--epochs-e64", type=int, default=20)
    p.add_argument("--batch-e64", type=int, default=16)
    p.add_argument("--sender-model", default=E56.pick_model_arg("/tmp/opencode/hf/smollm2-135m", "HuggingFaceTB/SmolLM2-135M"))
    p.add_argument("--receiver-model", default=E56.pick_model_arg("/tmp/opencode/hf/qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("runs/E68"))
    a = p.parse_args()
    if a.smoke:
        a.train_docs, a.test_docs, a.epochs = 32, 16, 2
        a.train_per_code, a.test_per_code, a.epochs_e64 = 2, 1, 2
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.mode in ("e67", "all"):
        res = run_e67_diag(a)
        name = (f"e68_e67_k{a.k}_smoke.json" if a.smoke
                else f"e68_e67_k{a.k}_attention.json")
        (a.out_dir / name).write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps({"verdict": res["verdict"], "dominance": res["dominance"],
                          "slot_mean": res["interpretation"]["slot_mean"],
                          "code_mean": res["interpretation"]["code_mean"],
                          "oracle_answer": res["oracle_answer_accuracy"],
                          "matched": res["matched_accuracy"],
                          "wall_seconds": res["wall_seconds"]}, indent=2))
        print(f"wrote {a.out_dir / name}")
    if a.mode in ("e64", "all"):
        res = run_e64_reference(a)
        name = (f"e68_e64_reference_smoke.json" if a.smoke
                else "e68_e64_single_reference.json")
        (a.out_dir / name).write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps({"paired": res["paired_accuracy"],
                          "answer_code_mass": res["answer_code_mass"]["mean"],
                          "entropy": res["entropy"]["mean"],
                          "wall_seconds": res["wall_seconds"]}, indent=2))
        print(f"wrote {a.out_dir / name}")


if __name__ == "__main__":
    main()
