#!/usr/bin/env python3
"""E66 — Multi-packet composition: two 20B packets carry two facts (Q14).

Follows E59/E63/E64/E65. Documents carry two slot-labeled needles (alpha,
beta) at randomized positions, generated exactly as E65's k=2 arm. The
sender produces TWO attention-pooled 20B packets (w16), one per needle,
with two sender variants:

  A) two independent learned attention-pooling queries (separate query+key
     per slot), trained jointly through a shared sender adapter;
  B) one shared pooling query/key run twice with a learned per-pass slot
     embedding added to the query.

Receiver gets both packets with distinct learned additive slot embeddings
(slot 0 / slot 1) before the shared receiver adapter; the two receiver
vectors are summed at the same mid-layer injection site as E63/E64. The
receiver is queried per needle using the E65 slot-labeled question.

Controls: shuffled (doc-level packet-pair roll), random, zero, no_context,
text_full, text_trunc30 (secondary), and swapped_slot (exchange slot
embeddings between the two packets at eval).

Locked Q14 bands (per variant):
  SUPPORTED iff per-needle >=80% AND all-2-correct >=60% AND max control <=15%.
  FAIL      iff per-needle <50% OR paired <= max_control + 10% OR all-2 <=2%.
  PARTIAL   otherwise.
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
from e64_position import AttentionPool, capture_tokens
import e65_multineedle as E65

K = 2  # two needles per document
SLOTS = E65.SLOT_NAMES[:K]


class TwoQuerySender(nn.Module):
    """Variant A: two independent learned pooling queries (separate keys)."""

    def __init__(self, dim: int):
        super().__init__()
        self.pools = nn.ModuleList([AttentionPool(dim), AttentionPool(dim)])
        # AttentionPool's 0.02 query init gives near-uniform softmax on
        # LayerNormed token hiddens (pooled gap only 0.3%); rescale query to
        # std 0.5 (x25) so the two passes can select different content.
        with torch.no_grad():
            for pool in self.pools:
                pool.query.mul_(25.0)

    def forward(self, h):  # (T,D) -> (2,D)
        # Per-token LayerNorm neutralizes SmolLM2 mid-layer token-0 massive
        # activation outlier (max ~1.9e4 vs typical ~4) that otherwise makes
        # attention snap to token-0 and destabilizes joint slot training.
        h = F.layer_norm(h, (h.shape[-1],))
        return torch.stack([pool(h) for pool in self.pools])


class SlotQueryPool(nn.Module):
    """Variant B: one shared pooling query/key + learned slot emb per pass."""

    def __init__(self, dim: int):
        super().__init__()
        # Query/slot init at std 0.5 (matching LayerNormed token scale);
        # AttentionPool's 0.02 default gave near-uniform pooling after
        # LayerNorm and tiny 0.02 slot offsets collapsed to identical packets.
        self.query = nn.Parameter(torch.randn(dim) * 0.5)
        self.key = nn.Linear(dim, dim, bias=False)
        self.slot_emb = nn.Parameter(torch.randn(K, dim) * 0.5)

    def forward(self, h):  # (T,D) -> (2,D)
        h = F.layer_norm(h, (h.shape[-1],))
        outs = []
        for s in range(K):
            q = self.query + self.slot_emb[s]
            scores = (self.key(h) @ q) / math.sqrt(h.shape[1])
            w = torch.softmax(scores, dim=0)
            outs.append((h * w.unsqueeze(1)).sum(0))
        return torch.stack(outs)


def apply_slot_embeddings(receiver_adapter, slot_emb, pk, swapped=False):
    """pk (B,2,W) -> summed receiver injection (B,H).

    Slot embeddings are added in packet space, scaled by each packet's RMS
    (packets are quantized with per-packet scale and can grow large during
    training; a fixed absolute tag would be swamped).

    swapped=True exchanges the receiver slot embeddings between the two
    packets (packet 0 gets slot 1's tag, packet 1 gets slot 0's tag).
    """
    pk0, pk1 = pk[:, 0], pk[:, 1]
    if swapped:
        s0, s1 = slot_emb[1], slot_emb[0]
    else:
        s0, s1 = slot_emb[0], slot_emb[1]
    scale0 = pk0.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    scale1 = pk1.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    return receiver_adapter(pk0 + s0 * scale0) + receiver_adapter(pk1 + s1 * scale1)


def decide_verdict(per_needle, all2, controls):
    """Locked Q14 verdict operationalization (ledger)."""
    max_ctrl = max(controls.values())
    if per_needle < 0.50 or per_needle <= max_ctrl + 0.10 or all2 <= 0.02:
        return "FAIL (per-needle <50% or approx controls or all-2-correct approx 0)"
    if per_needle >= 0.80 and all2 >= 0.60 and max_ctrl <= 0.15:
        return "SUPPORTED (two packets compose; multi-fact = shelf of single-fact packets)"
    return "PARTIAL (composition works with interference; measure, don't claim)"


def main() -> None:
    p = argparse.ArgumentParser(description="E66 multi-packet composition (two 20B packets, two facts)")
    p.add_argument("--sender-model", default=E56.pick_model_arg("/tmp/opencode/hf/smollm2-135m", "HuggingFaceTB/SmolLM2-135M"))
    p.add_argument("--receiver-model", default=E56.pick_model_arg("/tmp/opencode/hf/qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B"))
    p.add_argument("--variant", choices=("A", "B"), default="A",
                   help="A: two independent pooling queries; B: shared query + sender slot embedding")
    p.add_argument("--seed", type=int, default=6501)
    p.add_argument("--train-docs", type=int, default=384)
    p.add_argument("--test-docs", type=int, default=128)
    p.add_argument("--packet-width", type=int, default=16)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("runs/E66"))
    a = p.parse_args()
    if a.smoke:
        a.train_docs, a.test_docs, a.epochs = 32, 16, 2

    t0 = time.perf_counter()
    rng = random.Random(a.seed)
    train_paras = E59.collect_paragraphs("train", a.train_docs, a.seed)
    test_paras = E59.collect_paragraphs("validation", a.test_docs, a.seed + 1)
    train_docs = E65.build_docs(train_paras, a.train_docs, K, a.seed, E65.FACT_TRAIN, E65.Q_TRAIN)
    test_docs = E65.build_docs(test_paras, a.test_docs, K, a.seed + 1, [E65.FACT_TEST], [E65.Q_TEST])
    print(f"E66 variant={a.variant} k={K} train_docs={len(train_docs)} test_docs={len(test_docs)}", flush=True)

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
    sender_pool = TwoQuerySender(sender_dim) if a.variant == "A" else SlotQueryPool(sender_dim)
    sender_adapter = E56.SenderAdapter(sender_dim, a.packet_width, 512)
    receiver_adapter = E56.ReceiverAdapter(a.packet_width, rmodel.config.hidden_size)
    recv_slot_emb = nn.Parameter(torch.randn(K, a.packet_width) * 0.5)
    params = (list(sender_pool.parameters()) + list(sender_adapter.parameters())
              + list(receiver_adapter.parameters()) + [recv_slot_emb])
    opt = torch.optim.AdamW(params, lr=2e-3)

    def doc_packets(tok_list, doc_idx, ste=True):
        pooled = sender_pool(tok_list[doc_idx])                # (2,D)
        _, z = E56.quantize(sender_adapter(pooled), ste=ste)   # (2,W)
        return z

    # Verify token capturing / pooling path is live before training.
    with torch.no_grad():
        _p0 = sender_pool(train_tok[0])
        assert _p0.shape == (K, sender_dim) and torch.isfinite(_p0).all()
        _z0 = doc_packets(train_tok, 0, ste=False)
        assert _z0.shape == (K, a.packet_width) and torch.isfinite(_z0).all()

    # training episodes: (doc_idx, slot_idx), flattened as E65
    with torch.no_grad():
        _p_init = sender_pool(train_tok[0])
        _z_init = doc_packets(train_tok, 0, ste=False)
        print(f"  pre-train pool_abs={float(_p_init.abs().mean()):.3f} pool_gap={float((_p_init[0]-_p_init[1]).abs().mean()):.4f} "
              f"pkt_abs={float(_z_init.abs().mean()):.3f} pkt_gap={float((_z_init[0]-_z_init[1]).abs().mean()):.4f}", flush=True)
    episodes = [(di, j) for di in range(len(train_docs)) for j in range(K)]
    for ep in range(a.epochs):
        rng.shuffle(episodes)
        for s in range(0, len(episodes), a.batch):
            batch = episodes[s:s + a.batch]
            uniq = sorted({di for di, _ in batch})
            pk_by_doc = {di: doc_packets(train_tok, di, ste=True) for di in uniq}
            pk = torch.stack([pk_by_doc[di] for di, _ in batch])       # (B,2,W)
            inj = apply_slot_embeddings(receiver_adapter, recv_slot_emb, pk)
            prompts = [train_docs[di]["questions"][j] for di, j in batch]
            labels = torch.tensor([train_docs[di]["code_idxs"][j] for di, j in batch])
            logits = run_logits(prompts, injection=inj)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if (ep + 1) % 4 == 0 or ep == 0:
            with torch.no_grad():
                _p_now = sender_pool(train_tok[0])
                _z_now = doc_packets(train_tok, 0, ste=False)
            print(f"  epoch {ep+1}/{a.epochs} loss={float(loss.detach()):.3f} "
                  f"pool_abs={float(_p_now.abs().mean()):.3f} pool_gap={float((_p_now[0]-_p_now[1]).abs().mean()):.4f} "
                  f"pkt_abs={float(_z_now.abs().mean()):.3f} pkt_gap={float((_z_now[0]-_z_now[1]).abs().mean()):.4f}", flush=True)
    sender_pool.eval(); sender_adapter.eval(); receiver_adapter.eval()

    # Hook/path firing check: a live injection must move logits; swapped-slot
    # injection must differ from normal injection.
    with torch.no_grad():
        bdocs = test_docs[:4]
        prompts = [bdocs[i]["questions"][j] for i in range(len(bdocs)) for j in range(K)]
        base = run_logits(prompts, injection=None)
        pk = torch.stack([doc_packets(test_tok, i, ste=False) for i in range(len(bdocs))])
        inj = apply_slot_embeddings(receiver_adapter, recv_slot_emb, pk)
        inj_swap = apply_slot_embeddings(receiver_adapter, recv_slot_emb, pk, swapped=True)
        inj_rep = inj.repeat_interleave(K, dim=0)
        inj_swap_rep = inj_swap.repeat_interleave(K, dim=0)
        logits_inj = run_logits(prompts, injection=inj_rep)
        logits_swap = run_logits(prompts, injection=inj_swap_rep)
        pk_gap = float((pk[:, 0] - pk[:, 1]).abs().mean())
        recv_gap = float((recv_slot_emb[0] - recv_slot_emb[1]).abs().mean())
        if a.variant == "B":
            sender_gap = float((sender_pool.slot_emb[0] - sender_pool.slot_emb[1]).abs().mean())
        else:
            sender_gap = None
        hook_check = {
            "injection_moves_logits_mean_abs": float((logits_inj - base).abs().mean()),
            "swapped_slot_moves_logits_mean_abs": float((logits_swap - logits_inj).abs().mean()),
            "mean_packet_slot_gap": pk_gap,
            "slot_emb_gap": recv_gap,
            "sender_slot_gap": sender_gap,
            "logits_inj_mean_abs": float(logits_inj.abs().mean()),
            "inj_mean_abs": float(inj.abs().mean()),
            "pk_mean_abs": float(pk.abs().mean()),
        }
        print("  hook_check:", hook_check, flush=True)
        assert not torch.allclose(base, logits_inj), "hook/path not firing: injection left logits unchanged"
        assert not torch.allclose(logits_inj, logits_swap), "slot embeddings identical/wrong: swapped-slot equals paired"
        assert pk_gap > 0, "two slots produced identical packets"

    @torch.no_grad()
    def eval_questions(mode):
        """Returns per-question correctness list aligned with flattened test episodes."""
        oks = []
        for s in range(0, len(test_docs), 16):
            docs = test_docs[s:s + 16]
            if mode == "text_full":
                prompts = [f"{d['text']}\n{d['questions'][j]}" for d in docs for j in range(K)]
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
                pk = torch.stack([doc_packets(test_tok, di, ste=False)
                                  for di in range(s, s + len(docs))])
                if mode == "shuffled" and len(docs) > 1:
                    pk = torch.roll(pk, 1, dims=0)
                elif mode == "random":
                    pk = torch.randn_like(pk)
                elif mode == "zero":
                    pk = torch.zeros_like(pk)
                swapped = (mode == "swapped_slot")
                inj = apply_slot_embeddings(receiver_adapter, recv_slot_emb, pk, swapped=swapped)
                inj = inj.repeat_interleave(K, dim=0)
                prompts = [q for d in docs for q in d["questions"]]
                logits = run_logits(prompts, injection=inj)
            labels = torch.tensor([ci for d in docs for ci in d["code_idxs"]])
            oks.extend((logits.argmax(-1) == labels).tolist())
        return oks

    arms = {}
    paired_oks = None
    for mode in ("paired", "swapped_slot", "shuffled", "random", "zero",
                 "text_full", "text_trunc30", "no_context"):
        oks = eval_questions(mode)
        arms[mode] = sum(oks) / max(1, len(oks))
        if mode == "paired":
            paired_oks = oks

    all_correct = 0
    pos_tot = {"beginning": [0, 0], "middle": [0, 0], "end": [0, 0]}
    slot_tot = [[0, 0] for _ in range(K)]
    idx = 0
    for d in test_docs:
        doc_oks = paired_oks[idx:idx + K]
        idx += K
        if all(doc_oks):
            all_correct += 1
        for j, ok in enumerate(doc_oks):
            bucket = "beginning" if d["fracs"][j] < 0.34 else ("middle" if d["fracs"][j] < 0.67 else "end")
            pos_tot[bucket][1] += 1
            pos_tot[bucket][0] += int(ok)
            slot_tot[j][1] += 1
            slot_tot[j][0] += int(ok)
    per_pos = {k: {"n": v[1], "acc": (v[0] / v[1] if v[1] else None)} for k, v in pos_tot.items()}
    per_slot = {SLOTS[j]: {"n": slot_tot[j][1],
                           "acc": (slot_tot[j][0] / slot_tot[j][1] if slot_tot[j][1] else None)}
                for j in range(K)}
    harness.close()

    paired = arms["paired"]
    all2 = all_correct / max(1, len(test_docs))
    controls = {k: arms[k] for k in ("shuffled", "random", "zero", "no_context")}
    max_ctrl = max(controls.values())
    verdict = decide_verdict(paired, all2, controls)
    result = {
        "experiment": "E66 multi-packet composition (Q14)",
        "variant": a.variant,
        "smoke": a.smoke,
        "config": {"k": K, "variant": a.variant, "packet_width": a.packet_width,
                   "wire_bytes_per_packet": a.packet_width + 4,
                   "wire_bytes_total": 2 * (a.packet_width + 4),
                   "seed": a.seed, "train_docs": len(train_docs), "test_docs": len(test_docs),
                   "epochs": a.epochs, "batch": a.batch, "chance": 1 / 16,
                   "sender_model": a.sender_model, "receiver_model": a.receiver_model,
                   "sender_pooling": ("A: two independent attention queries (separate query+key)"
                                      if a.variant == "A" else
                                      "B: shared attention query/key + per-pass slot embedding")},
        "arms_accuracy": arms,
        "per_needle_accuracy": paired,
        "all_2_correct_rate": all2,
        "per_slot_paired": per_slot,
        "per_position_paired": per_pos,
        "hook_check": hook_check,
        "interpretation": {"verdict": verdict, "controls": controls, "max_control": max_ctrl,
                           "swapped_slot": arms["swapped_slot"],
                           "text_full": arms["text_full"],
                           "text_trunc30": arms["text_trunc30"],
                           "bands": "SUPPORTED >=80% per-needle AND >=60% all-2 AND maxctrl<=15%; FAIL <50% or <=maxctrl+10% or all2<=2%; else PARTIAL"},
        "wall_seconds": time.perf_counter() - t0,
        "status": ("SMOKE plumbing run — not evidence" if a.smoke else
                   "multi-packet composition test (pre-registered bands in ledger)"),
    }
    a.out_dir.mkdir(parents=True, exist_ok=True)
    name = (f"e66_smoke_variant{a.variant}_w{a.packet_width}.json" if a.smoke
            else f"e66_full_variant{a.variant}_w{a.packet_width}.json")
    (a.out_dir / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"variant": a.variant, "per_needle": round(paired, 4),
                      "all_2": round(all2, 4),
                      "arms": {k: round(v, 4) for k, v in arms.items()},
                      "per_position": per_pos, "verdict": verdict,
                      "wall_seconds": result["wall_seconds"]}, indent=2))
    print(f"wrote {a.out_dir / name}")


if __name__ == "__main__":
    main()
