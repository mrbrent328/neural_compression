#!/usr/bin/env python3
"""E67 — Query-conditioned pooling: ask first, then write the packet (Q15).

Follows E63/E64/E65/E66. Documents carry k slot-labeled needles (k=2 or 4,
randomized positions, same generation as E65). For each (document, queried
slot) the sender writes ONE 20B attention-pooled packet (w16) whose pooling
query is conditioned on the receiver's question:

    q = base_query + q_proj( LayerNorm( frozen_slot_word_embedding(question) ) )
    raw_t = key(LayerNorm(h_doc))_t @ q / sqrt(D)
    scores_t = 2.0 * (raw_t - mean(raw)) / std(raw)
    pooled = sum_t softmax(scores)_t * LayerNorm(h_doc)_t

The question text is encoded by the frozen sender's input embedding at the
slot-name token occurrence(s) in the question, mean over token pieces and
LayerNormed, then linearly projected and added to the learned base query.
Smoke-driven choices (logged below in README/ledger):
- Full-sentence mean-pooled question hiddens were 0.99999 cosine-similar
  across slots (template dominated); contextual slot-token hidden was 0.82-
  0.88 cosine-similar; frozen slot-word input embedding is 0.50-0.75.
- Raw attention logits at default init have std ~0.23 (softmax near uniform,
  entropy 4.945 vs 4.970); raising temp to 8 initially helped (packet gap
  36% of pooled scale) but smoke training drove attention one-hot and some
  doc/slot pairs collapsed to identical packets (min gap 0.0 after 2 epochs).
- Per-document logit standardization + fixed temp 2.0 keeps attention broad
  during training (smoke 2 epochs: entropy 2.3-2.6, w_max ~0.3, min packet
  gap 2.5% instead of 0.0).
The receiver gets that single packet + the same question, injected at the
same mid-layer site as E63/E64 (no slot embeddings). Keeps E66's per-token
LayerNorm token-0 outlier fix and query init std 0.5.

Controls: matched, mismatched-query packet (packet written for slot j+1's
question, receiver asked slot j's question), shuffled (same slot/question
from another doc), random, zero, no_context, text_full, text_trunc30
(secondary). Blind reference: committed E65 k=2/k=4 numbers on the same
document generation.

Locked Q15 bands (ledger):
  best_control = max(shuffled, random, zero, no_context) per k.
  FAIL iff matched k=2 <50% OR matched k=2 <= best_control_k2 + 10%
       OR (matched_k2 - mismatched_k2) <= 10%.
  SUPPORTED iff matched k=2 >=80% AND matched k=4 >=60% AND mismatched <=
       2x best_control at both k=2 and k=4.
  PARTIAL otherwise (k=2 50-80%, or k=4 collapses while k=2 holds).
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "E56"))
sys.path.insert(0, str(ROOT / "E59"))
sys.path.insert(0, str(ROOT / "E64"))
sys.path.insert(0, str(ROOT / "E65"))
import e56_inferential as E56
import e59_docneedle as E59
from e64_position import capture_tokens
import e65_multineedle as E65


class QuestionConditionedPool(nn.Module):
    """Single learned-query attention pooling conditioned on a question emb."""

    def __init__(self, dim: int):
        super().__init__()
        # E66 final query init scale: std 0.5 on per-token LayerNormed hiddens.
        self.query = nn.Parameter(torch.randn(dim) * 0.5)
        self.key = nn.Linear(dim, dim, bias=False)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        # Fixed temp 2.0 on per-document standardized logits (smoke: raw
        # score std ~0.23 -> near-uniform; unnormalized temp 8 trained to
        # one-hot and collapsed query-conditioned packets on some docs).
        self.temp = 2.0

    def query_vector(self, q_emb):  # (D,) -> (D,)
        return self.query + self.q_proj(q_emb)

    def forward(self, h, q_emb):  # (T,D), (D,) -> (D,)
        h = F.layer_norm(h, (h.shape[-1],))
        q = self.query_vector(q_emb)
        raw = (self.key(h) @ q) / math.sqrt(h.shape[1])
        scores = self.temp * (raw - raw.mean()) / (raw.std(unbiased=False) + 1e-6)
        w = torch.softmax(scores, dim=0)
        return (h * w.unsqueeze(1)).sum(0)


def slot_answer_span(question: str, slot_names):
    """Character span of the slot-name token in the question text."""
    for s in slot_names:
        start = question.find(s)
        if start >= 0:
            return s, start, start + len(s)
    raise ValueError(f"no slot name found in question: {question!r}")


def slot_question_embeddings(tok, questions, embed_weight, slot_names):
    """Frozen sender input embedding(s) at the question's slot-name token -> LN (D,).

    Smoke: full-sentence mean-pooled hidden was 0.99999 cosine-similar across
    slots, contextual slot-token hidden 0.82-0.88, frozen slot-word input
    embedding 0.50-0.75 -> strongest query-identity separation for pooling.
    """
    outs = []
    for q in questions:
        slot, start, end = slot_answer_span(q, slot_names)
        enc = tok(q, return_offsets_mapping=True)
        ids = enc["input_ids"]
        offs = enc["offset_mapping"]
        idxs = [i for i, (a, b) in enumerate(offs)
                if a != b and a < end and b > start]
        if not idxs:
            raise ValueError(f"no token overlaps slot span {slot!r} in {q!r}")
        v = embed_weight[torch.tensor([ids[i] for i in idxs])].mean(0)
        outs.append(F.layer_norm(v, (v.shape[0],)))
    return outs


def decide_verdict(k2_matched, k4_matched, k2_mismatched, k4_mismatched,
                   k2_controls, k4_controls):
    """Locked Q15 band operationalization (ledger)."""
    ctrl2 = max(k2_controls.values())
    ctrl4 = max(k4_controls.values())
    if (k2_matched < 0.50 or k2_matched <= ctrl2 + 0.10
            or (k2_matched - k2_mismatched) <= 0.10):
        return "FAIL (<50% at k=2, approx controls, or mismatched approx matched)"
    if (k2_matched >= 0.80 and k4_matched >= 0.60
            and k2_mismatched <= 2 * ctrl2 and k4_mismatched <= 2 * ctrl4):
        return "SUPPORTED (ask-first packets work; multi-fact = packet per question on demand)"
    return "PARTIAL (conditioning helps but capacity/interference remains; report knee)"


def main() -> None:
    p = argparse.ArgumentParser(description="E67 query-conditioned pooling (ask first)")
    p.add_argument("--sender-model", default=E56.pick_model_arg("/tmp/opencode/hf/smollm2-135m", "HuggingFaceTB/SmolLM2-135M"))
    p.add_argument("--receiver-model", default=E56.pick_model_arg("/tmp/opencode/hf/qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B"))
    p.add_argument("--k", type=int, choices=(2, 4), default=2)
    p.add_argument("--packet-width", type=int, default=16)
    p.add_argument("--seed", type=int, default=6501)
    p.add_argument("--train-docs", type=int, default=384)
    p.add_argument("--test-docs", type=int, default=128)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("runs/E67"))
    a = p.parse_args()
    if a.smoke:
        a.train_docs, a.test_docs, a.epochs = 32, 16, 2
    slots = E65.SLOT_NAMES[:a.k]

    t0 = time.perf_counter()
    rng = random.Random(a.seed)
    train_paras = E59.collect_paragraphs("train", a.train_docs, a.seed)
    test_paras = E59.collect_paragraphs("validation", a.test_docs, a.seed + 1)
    train_docs = E65.build_docs(train_paras, a.train_docs, a.k, a.seed,
                                E65.FACT_TRAIN, E65.Q_TRAIN)
    test_docs = E65.build_docs(test_paras, a.test_docs, a.k, a.seed + 1,
                               [E65.FACT_TEST], [E65.Q_TEST])
    print(f"E67 k={a.k} train_docs={len(train_docs)} test_docs={len(test_docs)}", flush=True)

    stok, smodel = E56.load_frozen(a.sender_model)
    train_tok = capture_tokens(stok, smodel, [d["text"] for d in train_docs])
    test_tok = capture_tokens(stok, smodel, [d["text"] for d in test_docs])
    sender_dim = train_tok[0].shape[1]

    # Question embeddings from the frozen sender's slot-word input embeddings.
    uniq_q = sorted({q for d in train_docs for q in d["questions"]}
                    | {q for d in test_docs for q in d["questions"]})
    q_vectors = slot_question_embeddings(
        stok, uniq_q, smodel.get_input_embeddings().weight.detach(), slots)
    q_emb = dict(zip(uniq_q, q_vectors))
    train_q = {q: q_emb[q] for q in {q for d in train_docs for q in d["questions"]}}
    test_q = {q: q_emb[q] for q in {q for d in test_docs for q in d["questions"]}}
    max_doc_feat = float(max(h.abs().max() for h in train_tok))
    q_cos = float(F.cosine_similarity(q_vectors[0], q_vectors[1], dim=0)) if len(q_vectors) > 1 else None
    print(f"  question strings={len(uniq_q)} max_sender_hidden={max_doc_feat:.1f} "
          f"q_emb_abs={float(q_vectors[0].abs().mean()):.3f} q_cos_0v1={q_cos:.5f} "
          f"q_gap_0v1={float((q_vectors[0]-q_vectors[1]).abs().mean()):.5f}", flush=True)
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
    pool = QuestionConditionedPool(sender_dim)
    sender_adapter = E56.SenderAdapter(sender_dim, a.packet_width, 512)
    receiver_adapter = E56.ReceiverAdapter(a.packet_width, rmodel.config.hidden_size)
    params = (list(pool.parameters()) + list(sender_adapter.parameters())
              + list(receiver_adapter.parameters()))
    opt = torch.optim.AdamW(params, lr=2e-3)

    def doc_packet(tok_list, doc_idx, q_vec, ste=True):
        pooled = pool(tok_list[doc_idx], q_vec)
        _, z = E56.quantize(sender_adapter(pooled.unsqueeze(0)), ste=ste)
        return z.squeeze(0)

    # Pre-train scale / mechanism check on one doc.
    with torch.no_grad():
        d0 = train_docs[0]
        qs = [train_q[d0["questions"][j]] for j in range(a.k)]
        qvs = [pool.query_vector(q) for q in qs]
        pk_init = torch.stack([doc_packet(train_tok, 0, qs[j], ste=False) for j in range(a.k)])
        query_gap_init = float((qvs[0] - qvs[1]).abs().mean())
        packet_gap_init = float(torch.stack([
            (pk_init[j] - pk_init[(j + 1) % a.k]).abs().mean() for j in range(a.k)
        ]).mean())
    print(f"  pre-train query_gap_0v1={query_gap_init:.5f} packet_gap_0v1={packet_gap_init:.5f} "
          f"base_query_abs={float(pool.query.detach().abs().mean()):.4f} "
          f"q_proj_out_abs={float(pool.q_proj(qs[0]).abs().mean()):.4f}", flush=True)

    # episodes: k=2 all slots each doc; k=4 sample 2 of 4 slots per doc per epoch
    base_episodes = [(di, j) for di in range(len(train_docs)) for j in range(a.k)]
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
                doc_packet(train_tok, di, train_q[train_docs[di]["questions"][j]], ste=True)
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
        if (ep + 1) % 4 == 0 or ep == 0:
            print(f"  epoch {ep+1}/{a.epochs} loss={float(loss.detach()):.3f}", flush=True)
    pool.eval(); sender_adapter.eval(); receiver_adapter.eval()

    # Hook/path firing check: matched vs mismatched packets must differ, and
    # injection must move logits; no identical-packet collapse.
    with torch.no_grad():
        bdocs = test_docs[:4]
        prompts = [bdocs[i]["questions"][j] for i in range(len(bdocs)) for j in range(a.k)]
        base_logits = run_logits(prompts, injection=None)
        # build matched/mismatched packets for this small batch (B,k,W)
        all_pk = torch.stack([
            torch.stack([doc_packet(test_tok, i, test_q[bdocs[i]["questions"][j]], ste=False)
                         for j in range(a.k)])
            for i in range(len(bdocs))
        ])  # (B,k,W)
        pair_gaps = torch.stack([
            (all_pk[i, j] - all_pk[i, (j + 1) % a.k]).abs().mean()
            for i in range(len(bdocs)) for j in range(a.k)
        ])
        packet_gap = float(pair_gaps.mean())
        packet_gap_min = float(pair_gaps.min())
        q_gap = float(torch.stack([
            (pool.query_vector(test_q[bdocs[i]["questions"][j]])
             - pool.query_vector(test_q[bdocs[i]["questions"][(j + 1) % a.k]])).abs().mean()
            for i in range(len(bdocs)) for j in range(a.k)
        ]).mean())
        matched_pk = all_pk.reshape(-1, a.packet_width)
        mis_pk = torch.stack([all_pk[:, (j + 1) % a.k] for j in range(a.k)], dim=1).reshape(-1, a.packet_width)
        logits_m = run_logits(prompts, injection=receiver_adapter(matched_pk))
        logits_x = run_logits(prompts, injection=receiver_adapter(mis_pk))
        pooled_abs = float(pool(test_tok[0], test_q[bdocs[0]["questions"][0]]).abs().mean())
        packet_abs = float(matched_pk.abs().mean())
        hook_check = {
            "pooled_abs": pooled_abs,
            "packet_abs": packet_abs,
            "packet_gap_min_pair": packet_gap_min,
            "packet_gap_fraction_of_abs": packet_gap / max(1e-12, packet_abs),
            "matched_vs_mismatched_packet_gap": packet_gap,
            "matched_vs_mismatched_query_gap": q_gap,
            "injection_moves_logits_mean_abs": float((logits_m - base_logits).abs().mean()),
            "matched_vs_mismatched_logits_mean_abs": float((logits_m - logits_x).abs().mean()),
            "packet_gap_pre_train": packet_gap_init,
            "query_gap_pre_train": query_gap_init,
            "q_proj_out_abs": float(pool.q_proj(test_q[bdocs[0]["questions"][0]]).abs().mean()),
            "base_query_abs": float(pool.query.abs().mean()),
            "attention_temperature": float(pool.temp),
        }
        print("  hook_check:", hook_check, flush=True)
        assert packet_gap > 0, "matched and mismatched packets identical (collapse)"
        assert hook_check["packet_gap_fraction_of_abs"] > 0.005, (
            f"query conditioning too weak / near-identical packets: {hook_check}")
        assert not torch.allclose(base_logits, logits_m), "hook not firing: injection did not move logits"

    @torch.no_grad()
    def eval_all():
        modes = ("matched", "mismatched", "shuffled", "random", "zero",
                 "text_full", "text_trunc30", "no_context")
        oks = {m: [] for m in modes}
        B = 16
        for s in range(0, len(test_docs), B):
            docs = test_docs[s:s + B]
            prompts = [d["questions"][j] for d in docs for j in range(a.k)]
            labels = torch.tensor([d["code_idxs"][j] for d in docs for j in range(a.k)])
            # The three non-injection controls
            logits = run_logits([f"{d['text']}\n{d['questions'][j]}"
                                 for d in docs for j in range(a.k)], injection=None)
            oks["text_full"].extend((logits.argmax(-1) == labels).tolist())
            trunc_prompts = []
            for d in docs:
                trunc = rtok.decode(rtok.encode(d["text"])[:30])
                trunc_prompts += [f"{trunc}\n{q}" for q in d["questions"]]
            logits = run_logits(trunc_prompts, injection=None)
            oks["text_trunc30"].extend((logits.argmax(-1) == labels).tolist())
            logits = run_logits(prompts, injection=None)
            oks["no_context"].extend((logits.argmax(-1) == labels).tolist())

            # Packets for all doc/slot questions in this batch (computed once)
            all_pk = torch.stack([
                torch.stack([doc_packet(test_tok, s + i, test_q[test_docs[s + i]["questions"][j]],
                                        ste=False)
                             for j in range(a.k)])
                for i in range(len(docs))
            ])  # (B,k,W)
            for mode in ("matched", "mismatched", "shuffled", "random", "zero"):
                if mode == "matched":
                    pk = all_pk.clone()
                elif mode == "mismatched":
                    pk = torch.stack([all_pk[:, (j + 1) % a.k] for j in range(a.k)], dim=1)
                elif mode == "shuffled":
                    rolled = torch.roll(all_pk, 1, dims=0) if len(docs) > 1 else all_pk
                    pk = rolled
                elif mode == "random":
                    pk = torch.randn_like(all_pk)
                else:  # zero
                    pk = torch.zeros_like(all_pk)
                inj = receiver_adapter(pk.reshape(-1, a.packet_width))
                logits = run_logits(prompts, injection=inj)
                oks[mode].extend((logits.argmax(-1) == labels).tolist())
        return oks

    all_oks = eval_all()
    arms = {m: sum(v) / max(1, len(v)) for m, v in all_oks.items()}
    matched_oks = all_oks["matched"]

    all_correct = 0
    pos_tot = {"beginning": [0, 0], "middle": [0, 0], "end": [0, 0]}
    slot_tot = {s: [0, 0] for s in slots}
    idx = 0
    for d in test_docs:
        doc_oks = matched_oks[idx:idx + a.k]
        idx += a.k
        if all(doc_oks):
            all_correct += 1
        for j, ok in enumerate(doc_oks):
            bucket = "beginning" if d["fracs"][j] < 0.34 else ("middle" if d["fracs"][j] < 0.67 else "end")
            pos_tot[bucket][1] += 1
            pos_tot[bucket][0] += int(ok)
            slot_tot[slots[j]][1] += 1
            slot_tot[slots[j]][0] += int(ok)
    per_pos = {k: {"n": v[1], "acc": (v[0] / v[1] if v[1] else None)} for k, v in pos_tot.items()}
    per_slot = {s: {"n": slot_tot[s][1],
                    "acc": (slot_tot[s][0] / slot_tot[s][1] if slot_tot[s][1] else None)}
                for s in slots}
    harness.close()

    matched = arms["matched"]
    mismatched = arms["mismatched"]
    controls = {k: arms[k] for k in ("shuffled", "random", "zero", "no_context")}
    result = {
        "experiment": "E67 query-conditioned pooling (Q15)",
        "smoke": a.smoke,
        "config": {"k": a.k, "packet_width": a.packet_width,
                   "wire_bytes": a.packet_width + 4,
                   "seed": a.seed, "train_docs": len(train_docs), "test_docs": len(test_docs),
                   "epochs": a.epochs, "batch": a.batch, "chance": 1 / 16,
                   "sender_model": a.sender_model, "receiver_model": a.receiver_model,
                   "k4_train_sampling": "2 of 4 slots per doc per epoch (uniform w/o replacement)" if a.k == 4 else None,
                   "pooling": "question-conditioned query = base_query(0.5) + Linear(LayerNorm(frozen slot-word input embedding)); per-doc standardized attention logits * fixed temp 2.0; per-token LayerNorm docs"},
        "arms_accuracy": arms,
        "per_needle_accuracy": matched,
        "mismatched_accuracy": mismatched,
        "matched_minus_mismatched": matched - mismatched,
        "all_k_correct_rate": all_correct / max(1, len(test_docs)),
        "per_slot_matched": per_slot,
        "per_position_matched": per_pos,
        "hook_check": hook_check,
        "interpretation": {"controls": controls,
                           "max_control": max(controls.values()),
                           "text_full": arms["text_full"],
                           "text_trunc30": arms["text_trunc30"],
                           "mismatched": mismatched,
                           "bands": "see ledger Q15: FAIL if k2<50%/controls/mismatch~matched; SUPPORTED k2>=80 & k4>=60 & mismatch<=2x ctrl; else PARTIAL"},
        "wall_seconds": time.perf_counter() - t0,
        "status": ("SMOKE plumbing run — not evidence" if a.smoke else
                   "query-conditioned pooling test (pre-registered bands in ledger)"),
    }
    a.out_dir.mkdir(parents=True, exist_ok=True)
    name = (f"e67_smoke_k{a.k}_w{a.packet_width}.json" if a.smoke
            else f"e67_full_k{a.k}_w{a.packet_width}.json")
    (a.out_dir / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"k": a.k, "matched": round(matched, 4),
                      "mismatched": round(mismatched, 4),
                      "all_k": round(result["all_k_correct_rate"], 4),
                      "arms": {m: round(v, 4) for m, v in arms.items()},
                      "per_position": per_pos,
                      "wall_seconds": result["wall_seconds"]}, indent=2))
    print(f"wrote {a.out_dir / name}")


if __name__ == "__main__":
    main()
