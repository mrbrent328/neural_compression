#!/usr/bin/env python3
"""E51 — Is the E43/E44 latent packet a private pair codebook or transferable structure?

Baseline facts (E43/E44, committed artifacts): co-trained sender/receiver
adapters over frozen random bases transfer unseen-fact values through a
16xint8+scale packet at ~70% vs 1.56% chance; shuffled packets collapse to
chance. What was never tested: whether another receiver can read the packet.

Arms (per dataset seed; world = E44 randomized balanced mapping):
  1 paired            co-trained pair (anchor, ~70% expected)
  2a adapter-swap     sender adapter A + receiver adapter B, SAME frozen bases
  2b full-swap        sender (base+adapter) A + receiver (base+adapter) C,
                      different bases AND adapters
  3 frozen-sender     trained sender frozen; fresh receiver adapter trained
  4 random-sender     sender adapter frozen at random init; fresh receiver
                      (same inits as arm 3) — how fast an arbitrary codebook learns
  5 bits sweep        paired training at packet widths [1,2,4,8,16] (secondary)

Primary endpoint: held-out accuracy at fixed epoch budget (arms 3/4 paired by
receiver init). Secondary: accuracy-vs-epoch on a validation carve-out of the
training facts (never the test split) for arms 3/4.

Pre-registered interpretation (also encoded in interpret()):
  chance = 1/64 = 0.015625
  TRANSFERABLE STRUCTURE if mean swap accuracy > 0.05 (>3x chance)
  PAIR-PRIVATE CODEBOOK   if swap <= 0.05 AND arm3 <= arm4 + 0.02
  otherwise INCONCLUSIVE/MIXED (report numbers, do not upgrade)

This script's paired arm is protocol-identical to E44 at width 16 but its RNG
stream differs (base/adapter seeds are set separately to make swaps well
defined), so do not expect bit-identical numbers to E44.

Usage:
  python E51/e51_transfer.py --smoke --out-dir /tmp/opencode/e51_smoke
  python E51/e51_transfer.py --out-dir runs/E51   # full design (36 training runs)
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

FACT_COUNT, VALUE_COUNT, WIDTH = 2048, 64, 64
TRAIN_COUNT = FACT_COUNT * 3 // 4
CHANCE = 1.0 / VALUE_COUNT
LR = 2e-3


def seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def world(dataset_seed: int):
    """Identical to E44: randomized balanced mapping, disjoint facts."""
    rng = random.Random(dataset_seed)
    tr = [v for v in range(VALUE_COUNT) for _ in range(24)]
    te = [v for v in range(VALUE_COUNT) for _ in range(8)]
    rng.shuffle(tr)
    rng.shuffle(te)
    vals = tr + te
    train = [(i, vals[i]) for i in range(TRAIN_COUNT)]
    test = [(i, vals[i]) for i in range(TRAIN_COUNT, FACT_COUNT)]
    return train, test


class SenderBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.fact = nn.Embedding(FACT_COUNT, WIDTH)
        self.value = nn.Embedding(VALUE_COUNT, WIDTH)
        self.net = nn.Sequential(nn.Linear(WIDTH * 2, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH), nn.GELU())

    def forward(self, f, v):
        return self.net(torch.cat((self.fact(f), self.value(v)), dim=-1))


class ReceiverBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(WIDTH, VALUE_COUNT)

    def forward(self, x):
        return self.head(x)


class SenderAdapter(nn.Module):
    def __init__(self, width: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, width))

    def forward(self, x):
        return self.net(x)


class ReceiverAdapter(nn.Module):
    def __init__(self, width: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))

    def forward(self, x):
        return self.net(x)


def make_bases(base_seed: int, device):
    seed_all(base_seed)
    sender = SenderBase().to(device)
    receiver = ReceiverBase().to(device)
    for m in (sender, receiver):
        for p in m.parameters():
            p.requires_grad_(False)
    return sender, receiver


def make_adapters(adapter_seed: int, device, width: int = 16):
    seed_all(adapter_seed)
    return SenderAdapter(width).to(device), ReceiverAdapter(width).to(device)


def quantize(z: torch.Tensor, ste: bool = False):
    scale = z.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127
    q = torch.round(z / scale).clamp(-127, 127).to(torch.int8)
    decoded = q.float() * scale
    if ste:
        decoded = z + (decoded - z).detach()
    return (q, scale.squeeze(-1)), decoded


def dequantize(packet):
    return packet[0].float() * packet[1].unsqueeze(-1)


@torch.no_grad()
def evaluate(sender_base, sender_adapter, receiver_base, receiver_adapter,
             rows, device, shuffled: bool = False, width: int = 16) -> float:
    good = n = 0
    for j in range(0, len(rows), 512):
        batch = rows[j:j + 512]
        f = torch.tensor([x[0] for x in batch], device=device)
        y = torch.tensor([x[1] for x in batch], device=device)
        packet, _ = quantize(sender_adapter(sender_base(f, y)))
        if shuffled:
            ix = torch.roll(torch.arange(len(batch), device=device), 1)
            packet = (packet[0][ix], packet[1][ix])
        msg = receiver_adapter(dequantize(packet))
        good += int((receiver_base(msg).argmax(-1) == y).sum())
        n += y.numel()
    return good / max(n, 1)


def train_pair(train_rows, base_seed, adapter_seed, epochs, device, width=16,
               val_rows=None, val_at=()):
    """Co-train adapters; bases frozen random (seeded separately)."""
    sender_base, receiver_base = make_bases(base_seed, device)
    sa, ra = make_adapters(adapter_seed, device, width)
    opt = torch.optim.AdamW(list(sa.parameters()) + list(ra.parameters()), lr=LR)
    order = random.Random(adapter_seed + 1)
    rows = list(train_rows)
    curve = {}
    for ep in range(1, epochs + 1):
        order.shuffle(rows)
        for j in range(0, len(rows), 256):
            batch = rows[j:j + 256]
            f = torch.tensor([x[0] for x in batch], device=device)
            y = torch.tensor([x[1] for x in batch], device=device)
            with torch.no_grad():
                h = sender_base(f, y)
            _, z = quantize(sa(h), ste=True)
            loss = F.cross_entropy(receiver_base(ra(z)), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if val_rows is not None and ep in val_at:
            curve[ep] = evaluate(sender_base, sa, receiver_base, ra, val_rows, device, width=width)
    return sender_base, receiver_base, sa, ra, curve


def train_fresh_receiver(train_rows, sender_base, sender_adapter, receiver_base,
                         receiver_seed, epochs, device, width=16,
                         val_rows=None, val_at=()):
    """Arm 3/4 core: sender (base+adapter) frozen, only receiver adapter trains."""
    for p in sender_adapter.parameters():
        p.requires_grad_(False)
    seed_all(receiver_seed)
    ra = ReceiverAdapter(width).to(device)
    opt = torch.optim.AdamW(ra.parameters(), lr=LR)
    order = random.Random(receiver_seed + 1)
    rows = list(train_rows)
    curve = {}
    for ep in range(1, epochs + 1):
        order.shuffle(rows)
        for j in range(0, len(rows), 256):
            batch = rows[j:j + 256]
            f = torch.tensor([x[0] for x in batch], device=device)
            y = torch.tensor([x[1] for x in batch], device=device)
            with torch.no_grad():
                h = sender_base(f, y)
                _, z = quantize(sender_adapter(h), ste=True)
            loss = F.cross_entropy(receiver_base(ra(z)), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if val_rows is not None and ep in val_at:
            curve[ep] = evaluate(sender_base, sender_adapter, receiver_base, ra,
                                 val_rows, device, width=width)
    return ra, curve


def param_fingerprint(module) -> str:
    import hashlib
    h = hashlib.sha256()
    for p in module.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def interpret(agg: dict) -> dict:
    swap = agg.get("arm2a_adapter_swap", {}).get("mean")
    a3 = agg.get("arm3_frozen_sender_fresh_receiver", {}).get("mean")
    a4 = agg.get("arm4_random_sender_fresh_receiver", {}).get("mean")
    if swap is None or a3 is None or a4 is None:
        verdict = "INCONCLUSIVE (missing arms)"
    elif swap > 0.05:
        verdict = "TRANSFERABLE STRUCTURE detected (swap > 3x chance)"
    elif a3 <= a4 + 0.02:
        verdict = "PAIR-PRIVATE CODEBOOK (swap at chance; fresh receiver no better on trained sender than random sender)"
    else:
        verdict = "INCONCLUSIVE/MIXED (swap at chance but fresh receiver beats random-sender control)"
    return {"chance": CHANCE, "swap_mean": swap, "arm3_mean": a3, "arm4_mean": a4,
            "verdict": verdict,
            "thresholds": {"swap_transferable_above": 0.05, "arm3_vs_arm4_tolerance": 0.02}}


def run_dataset_seed(ds: int, model_seeds, epochs: int, device, widths, receiver_inits,
                     do_bits: bool) -> dict:
    train_all, test = world(ds)
    # validation carve-out from TRAIN facts only (test split untouched by curves)
    val_rows, train_rows = train_all[-256:], train_all[:-256]
    val_at = tuple(e for e in (5, 10, 20, 40, 60) if e <= epochs) or (epochs,)
    base_seed = 7000 + ds
    ms_a, ms_b = model_seeds[0], model_seeds[-1]

    # Pairs A and B: SAME bases, different adapter seeds (adapter-swap is clean)
    sA, rA, saA, raA, _ = train_pair(train_all, base_seed, ms_a, epochs, device)
    sB, rB, saB, raB, _ = train_pair(train_all, base_seed, ms_b, epochs, device)
    # Pair C: different bases (full-swap)
    sC, rC, saC, raC, _ = train_pair(train_all, 6000 + ds, ms_a, epochs, device)

    out = {
        "dataset_seed": ds,
        "arm1_paired": {
            "A": evaluate(sA, saA, rA, raA, test, device),
            "B": evaluate(sB, saB, rB, raB, test, device),
            "A_shuffled_control": evaluate(sA, saA, rA, raA, test, device, shuffled=True),
        },
        "arm2a_adapter_swap": {
            "A_sender_B_receiver": evaluate(sA, saA, rA, raB, test, device),
            "B_sender_A_receiver": evaluate(sB, saB, rB, raA, test, device),
        },
        "arm2b_full_swap": {
            "A_sender_C_receiver": evaluate(sA, saA, rC, raC, test, device),
            "C_sender_A_receiver": evaluate(sC, saC, rA, raA, test, device),
        },
    }

    # Arm 3: freeze trained sender A, fresh receivers (paired inits)
    fp_before = param_fingerprint(saA)
    arm3, arm3_curves = [], []
    for rs in receiver_inits:
        ra_new, curve = train_fresh_receiver(train_all, sA, saA, rA, rs, epochs, device, val_rows=val_rows, val_at=val_at)
        arm3.append(evaluate(sA, saA, rA, ra_new, test, device))
        arm3_curves.append(curve)
    out["arm3_frozen_sender_fresh_receiver"] = {
        "accuracies": arm3, "val_curves": arm3_curves,
        "sender_fingerprint_unchanged": param_fingerprint(saA) == fp_before,
    }

    # Arm 4: random frozen sender adapter (fresh init, A's bases), same receiver inits
    seed_all(5500 + ds)
    sa_rand = SenderAdapter(16).to(device)
    for p in sa_rand.parameters():
        p.requires_grad_(False)
    arm4, arm4_curves = [], []
    for rs in receiver_inits:
        ra_new, curve = train_fresh_receiver(train_all, sA, sa_rand, rA, rs, epochs, device, val_rows=val_rows, val_at=val_at)
        arm4.append(evaluate(sA, sa_rand, rA, ra_new, test, device))
        arm4_curves.append(curve)
    out["arm4_random_sender_fresh_receiver"] = {"accuracies": arm4, "val_curves": arm4_curves}

    if do_bits:
        bits = {}
        for w in widths:
            _, _, sa_w, ra_w, _ = train_pair(train_all, base_seed, ms_a, epochs, device, width=w)
            sb, rb = make_bases(base_seed, device)  # same bases for eval consistency
            bits[w] = evaluate(sb, sa_w, rb, ra_w, test, device, width=w)
        out["arm5_bits_sweep_paired_accuracy"] = bits
    return out


def aggregate(per_seed: list[dict]) -> dict:
    def mean_sd(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return {"mean": None, "n": 0}
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / max(1, len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
        return {"mean": m, "sd": sd, "n": len(vals), "values": vals}

    def flat(key, sub=None):
        vals = []
        for r in per_seed:
            cell = r.get(key, {})
            if sub:
                vals.append(cell.get(sub))
            elif isinstance(cell.get("accuracies"), list):
                vals.extend(cell["accuracies"])
            else:
                vals.extend(v for v in cell.values() if isinstance(v, (int, float)))
        return mean_sd(vals)

    agg = {
        "arm1_paired": mean_sd([r["arm1_paired"][k] for r in per_seed for k in ("A", "B")]),
        "arm1_shuffled_control": mean_sd([r["arm1_paired"].get("A_shuffled_control") for r in per_seed]),
        "arm2a_adapter_swap": flat("arm2a_adapter_swap"),
        "arm2b_full_swap": flat("arm2b_full_swap"),
        "arm3_frozen_sender_fresh_receiver": flat("arm3_frozen_sender_fresh_receiver"),
        "arm4_random_sender_fresh_receiver": flat("arm4_random_sender_fresh_receiver"),
    }
    agg["interpretation"] = interpret(agg)
    return agg


def main() -> None:
    p = argparse.ArgumentParser(description="E51 latent-packet transfer test")
    p.add_argument("--dataset-seeds", type=int, nargs="+", default=[101, 102, 103])
    p.add_argument("--model-seeds", type=int, nargs="+", default=[43, 44])
    p.add_argument("--receiver-inits", type=int, nargs="+", default=[3101, 3102])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--widths", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--no-bits-sweep", action="store_true")
    p.add_argument("--smoke", action="store_true", help="tiny plumbing run: 3 epochs, 1 dataset seed")
    p.add_argument("--out-dir", type=Path, default=Path("runs/E51"))
    a = p.parse_args()

    if a.smoke:
        a.dataset_seeds, a.epochs = [101], 3
        a.receiver_inits, a.widths = [3101], [2, 16]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    per_seed = []
    for ds in a.dataset_seeds:
        t = time.perf_counter()
        per_seed.append(run_dataset_seed(ds, a.model_seeds, a.epochs, device,
                                         a.widths, a.receiver_inits, not a.no_bits_sweep))
        print(f"dataset_seed {ds}: done in {time.perf_counter()-t:.1f}s", flush=True)
    agg = aggregate(per_seed)
    result = {
        "experiment": "E51 packet transfer: private codebook vs transferable structure",
        "smoke": a.smoke,
        "config": {"dataset_seeds": a.dataset_seeds, "model_seeds": a.model_seeds,
                   "receiver_inits": a.receiver_inits, "epochs": a.epochs,
                   "widths": a.widths, "bits_sweep": not a.no_bits_sweep, "device": str(device)},
        "per_dataset_seed": per_seed,
        "aggregate": agg,
        "wall_seconds": time.perf_counter() - t0,
        "status": ("SMOKE plumbing run — not evidence" if a.smoke else
                   "synthetic transfer test; not pretrained-LM or compression evidence"),
    }
    a.out_dir.mkdir(parents=True, exist_ok=True)
    name = "e51_smoke.json" if a.smoke else "e51_full.json"
    (a.out_dir / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"aggregate": agg, "wall_seconds": result["wall_seconds"]}, indent=2))
    print(f"wrote {a.out_dir / name}")


if __name__ == "__main__":
    main()
