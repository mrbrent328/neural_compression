#!/usr/bin/env python3
"""E53 — E43 Phase 2: latent communication between two frozen pretrained LMs.

Sender   Qwen2.5-0.5B (frozen): reads a statement containing a fictional
         entity's crystal color; pooled middle-layer hidden -> sender adapter
         -> quantized packet (same int8+scale format as E43/E51).
Receiver SmolLM2-135M (frozen, different family/tokenizer): reads only a
         question about the entity; receiver adapter decodes the packet and
         injects it into the residual stream at a middle decoder layer.
         Answer = argmax over 8 candidate color tokens at the answer position.

Sequential training (motivated by E51's mixed verdict — sender codes are
transferable to fresh readers even though paired decoders don't swap):
  Stage A  train sender adapter + linear probe on CACHED sender hiddens.
  Stage B  freeze sender; train receiver adapter through the frozen receiver.
Pair B repeats both stages with different seeds for the wrong-pair swap arm.

Controls at eval (held-out entities + held-out question template):
  paired, shuffled packets, random packets, zero packet, no-injection,
  text-oracle (statement in receiver prompt; ceiling sanity, no packet),
  wrong-pair (A sender -> B receiver).

Pre-registered verdict (interpret()):
  SUPPORTED if paired >= 0.40 AND paired - max(controls) >= 0.20
  PARTIAL   if paired > max(controls) + 0.10 (below SUPPORTED thresholds)
  FAIL      otherwise
where controls = shuffled/random/zero/no-injection.

Models default to local cache dirs if present, else HF hub ids (download).
Nothing about the frozen backbones is trained; adapter checkpoints + counts
are reported in the output JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

# All must be single tokens (" "+color) in the receiver tokenizer — verified
# by the assert in main(). (teal/crimson are 2 tokens in SmolLM2 and unusable.)
COLORS = ["red", "blue", "green", "amber", "violet", "gold", "silver", "coral"]
SYL1 = ["Zor", "Pel", "Quan", "Mir", "Vel", "Tor", "Xan", "Ul", "Bra", "Kel"]
SYL2 = ["blax", "linor", "tuva", "dren", "phor", "sib", "moth", "gar", "vex", "nor"]
SYL3 = ["", "-17", "-42", " Prime", " Minor", " VII", "tis", "ara"]


def make_entities(n_per_class: int, seed: int, taken: set) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for ci, color in enumerate(COLORS):
        made = 0
        while made < n_per_class:
            name = f"{rng.choice(SYL1)}{rng.choice(SYL2)}{rng.choice(SYL3)}"
            if name in taken:
                continue
            taken.add(name)
            out.append({"entity": name, "color_idx": ci, "color": color})
            made += 1
    rng.shuffle(out)
    return out


SENDER_STMTS = ["The crystal color of {e} is {c}.", "{e} has a {c} crystal."]
RECEIVER_QS = ["Question: What is the crystal color of {e}?\nAnswer:",
               "What color is the crystal of {e}? Answer:"]
RECEIVER_Q_TEST = "Tell me: the crystal belonging to {e} is what color? Answer:"


def quantize(z: torch.Tensor, ste: bool = False):
    scale = z.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127
    q = torch.round(z / scale).clamp(-127, 127).to(torch.int8)
    decoded = q.float() * scale
    if ste:
        decoded = z + (decoded - z).detach()
    return (q, scale.squeeze(-1)), decoded


def dequantize(packet):
    return packet[0].float() * packet[1].unsqueeze(-1)


class SenderAdapter(nn.Module):
    def __init__(self, in_dim: int, packet_width: int = 16, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, packet_width))

    def forward(self, x):
        return self.net(x)


class ReceiverAdapter(nn.Module):
    def __init__(self, packet_width: int, out_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(packet_width, hidden), nn.GELU(), nn.Linear(hidden, out_dim))
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


def pick_model_arg(local_dir: str, hub_id: str) -> str:
    return local_dir if Path(local_dir).exists() else hub_id


def load_frozen(path: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok.pad_token = tok.eos_token
    return tok, model


def decoder_layers(model):
    m = model.model
    if hasattr(m, "layers"):
        return m.layers
    return m.model.layers


@torch.no_grad()
def capture_sender_hiddens(tok, model, statements: list[str], batch: int = 32) -> torch.Tensor:
    """Mean-pooled middle-layer hidden per statement. Model then freed by caller."""
    layers = decoder_layers(model)
    layer_idx = len(layers) // 2
    outs = []
    for j in range(0, len(statements), batch):
        batch_texts = statements[j:j + batch]
        enc = tok(batch_texts, return_tensors="pt", padding=True)
        out = model(**enc, output_hidden_states=True)
        h = out.hidden_states[layer_idx + 1]  # hidden_states[0] is embeddings
        mask = enc["attention_mask"].float().unsqueeze(-1)
        pooled = (h * mask).sum(1) / mask.sum(1).clamp_min(1)
        outs.append(pooled.cpu())
    return torch.cat(outs)


def train_sender_adapter(hiddens, labels, packet_width, seed, epochs, device="cpu"):
    torch.manual_seed(seed)
    adapter = SenderAdapter(hiddens.shape[1], packet_width).to(device)
    probe = nn.Linear(packet_width, len(COLORS)).to(device)
    opt = torch.optim.AdamW(list(adapter.parameters()) + list(probe.parameters()), lr=2e-3)
    x = hiddens.to(device)
    y = labels.to(device)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=gen).to(device)
        for j in range(0, len(x), 64):
            idx = perm[j:j + 64]
            _, z = quantize(adapter(x[idx]), ste=True)
            loss = F.cross_entropy(probe(z), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    for p in adapter.parameters():
        p.requires_grad_(False)
    return adapter, probe


@torch.no_grad()
def packets_for(adapter, hiddens, device="cpu"):
    adapter.eval()
    outs = []
    for j in range(0, len(hiddens), 256):
        _, z = quantize(adapter(hiddens[j:j + 256].to(device)))
        outs.append(z.cpu())
    return torch.cat(outs)


class ReceiverHarness:
    """Frozen receiver LM + packet injection hook + choice scoring."""

    def __init__(self, tok, model, candidate_ids, device="cpu"):
        self.tok, self.model, self.candidate_ids, self.device = tok, model, candidate_ids, device
        self.layers = decoder_layers(model)
        self.inject_layer = self.layers[len(self.layers) // 2]
        self.ctx = {"vector": None, "enabled": False}
        self._handle = self.inject_layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        if not self.ctx["enabled"] or self.ctx["vector"] is None:
            return out
        vec = self.ctx["vector"].to(out.dtype) if isinstance(out, torch.Tensor) else self.ctx["vector"].to(out[0].dtype)
        vec = vec.unsqueeze(1)  # broadcast over sequence positions
        if isinstance(out, torch.Tensor):
            return out + vec
        return (out[0] + vec,) + out[1:]

    def close(self):
        self._handle.remove()

    def choice_logits(self, prompts: list[str], injection=None) -> torch.Tensor:
        """Logits (batch, n_choices) at the final prompt position."""
        enc = self.tok(prompts, return_tensors="pt", padding=True, padding_side="left")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        self.ctx["enabled"] = injection is not None
        self.ctx["vector"] = injection
        out = self.model(**enc)
        self.ctx["enabled"] = False
        last = out.logits[:, -1, :]
        return last[:, self.candidate_ids]


def train_receiver_adapter(harness, receiver_adapter, packets, prompts, labels,
                           epochs, batch=32, lr=2e-3, seed=0, device="cpu", log_every=0):
    opt = torch.optim.AdamW(receiver_adapter.parameters(), lr=lr)
    y_all = torch.tensor(labels)
    gen = random.Random(seed)
    order = list(range(len(prompts)))
    for ep in range(epochs):
        gen.shuffle(order)
        for j in range(0, len(order), batch):
            idx = order[j:j + batch]
            inj = receiver_adapter(packets[idx].to(device))
            logits = harness.choice_logits([prompts[i] for i in idx], injection=inj)
            loss = F.cross_entropy(logits, y_all[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if log_every and (ep + 1) % log_every == 0:
            print(f"    receiver epoch {ep+1}/{epochs} loss={float(loss):.3f}", flush=True)
    return receiver_adapter


@torch.no_grad()
def evaluate_arm(harness, receiver_adapter, packets, prompts, labels, handlid=None,
                 shuffle_packets=False, device="cpu") -> float:
    receiver_adapter.eval()
    pk = packets.clone()
    if shuffle_packets and len(pk) > 1:
        pk = torch.roll(pk, 1, dims=0)
    good = 0
    batch = 32
    for j in range(0, len(prompts), batch):
        idx = list(range(j, min(j + batch, len(prompts))))
        inj = receiver_adapter(pk[idx].to(device))
        logits = harness.choice_logits([prompts[i] for i in idx], injection=inj)
        good += int((logits.argmax(-1).cpu() == torch.tensor([labels[i] for i in idx])).sum())
    return good / max(1, len(prompts))


def zero_injection_accuracy(harness, prompts, labels) -> float:
    good = 0
    batch = 32
    for j in range(0, len(prompts), batch):
        idx = list(range(j, min(j + batch, len(prompts))))
        logits = harness.choice_logits([prompts[i] for i in idx], injection=None)
        good += int((logits.argmax(-1).cpu() == torch.tensor([labels[i] for i in idx])).sum())
    return good / max(1, len(prompts))


def interpret(arms: dict) -> dict:
    paired = arms.get("paired")
    controls = {k: arms[k] for k in ("shuffled", "random_packet", "zero_packet", "no_injection")
                if arms.get(k) is not None}
    max_ctrl = max(controls.values()) if controls else None
    if paired is None or max_ctrl is None:
        verdict = "INCONCLUSIVE (missing arms)"
    elif paired >= 0.40 and paired - max_ctrl >= 0.20:
        verdict = "SUPPORTED (paired >=0.40 and >=0.20 above best control)"
    elif paired > max_ctrl + 0.10:
        verdict = "PARTIAL (paired above controls by >0.10, below SUPPORTED thresholds)"
    else:
        verdict = "FAIL (paired not materially above controls)"
    return {"paired": paired, "controls": controls, "max_control": max_ctrl,
            "chance": 1.0 / len(COLORS), "verdict": verdict}


def build_dataset(train_per_class, test_per_class, seed):
    rng = random.Random(seed)
    taken: set = set()
    train_ent = make_entities(train_per_class, seed, taken)
    test_ent = make_entities(test_per_class, seed + 999, taken)
    for e in train_ent + test_ent:
        e["statement"] = rng.choice(SENDER_STMTS).format(e=e["entity"], c=e["color"])
        e["question_train"] = rng.choice(RECEIVER_QS).format(e=e["entity"])
        e["question_test"] = RECEIVER_Q_TEST.format(e=e["entity"])
    return train_ent, test_ent


def run_pair(harness, train_ent, test_ent, sender_hiddens, cfg, pair_seed):
    device = cfg["device"]
    width = cfg["packet_width"]
    ytr = torch.tensor([e["color_idx"] for e in train_ent])
    yte = [e["color_idx"] for e in test_ent]
    train_h = sender_hiddens["train"]
    test_h = sender_hiddens["test"]
    sender_adapter, probe = train_sender_adapter(train_h, ytr, width, pair_seed,
                                                 cfg["epochs_a"], device)
    with torch.no_grad():
        probe_acc = float((probe(packets_for(sender_adapter, test_h, device)).argmax(-1)
                           == torch.tensor(yte)).float().mean())
    train_packets = packets_for(sender_adapter, train_h, device)
    test_packets = packets_for(sender_adapter, test_h, device)
    train_prompts = [e["question_train"] for e in train_ent]
    test_prompts = [e["question_test"] for e in test_ent]
    receiver_adapter = ReceiverAdapter(width, harness.model.config.hidden_size).to(device)
    train_receiver_adapter(harness, receiver_adapter, train_packets, train_prompts,
                           [e["color_idx"] for e in train_ent], cfg["epochs_b"],
                           batch=cfg["batch"], seed=pair_seed, device=device,
                           log_every=cfg.get("log_every", 0))
    for p in receiver_adapter.parameters():
        p.requires_grad_(False)
    return {
        "sender_adapter": sender_adapter,
        "receiver_adapter": receiver_adapter,
        "probe_test_accuracy": probe_acc,
        "train_packets": train_packets,
        "test_packets": test_packets,
        "test_prompts": test_prompts,
        "test_labels": yte,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="E53 Phase-2 pretrained latent communication")
    p.add_argument("--sender-model", default=pick_model_arg("/tmp/opencode/hf/qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B"))
    p.add_argument("--receiver-model", default=pick_model_arg("/tmp/opencode/hf/smollm2-135m", "HuggingFaceTB/SmolLM2-135M"))
    p.add_argument("--seed", type=int, default=5301)
    p.add_argument("--train-per-class", type=int, default=48)
    p.add_argument("--test-per-class", type=int, default=16)
    p.add_argument("--packet-width", type=int, default=16)
    p.add_argument("--epochs-a", type=int, default=30)
    p.add_argument("--epochs-b", type=int, default=20)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--skip-pair-b", action="store_true")
    p.add_argument("--smoke", action="store_true", help="tiny plumbing run (not evidence)")
    p.add_argument("--out-dir", type=Path, default=Path("runs/E53"))
    a = p.parse_args()
    if a.smoke:
        a.train_per_class, a.test_per_class = 8, 2
        a.epochs_a, a.epochs_b, a.skip_pair_b = 5, 2, True

    device = "cpu"
    t0 = time.perf_counter()
    train_ent, test_ent = build_dataset(a.train_per_class, a.test_per_class, a.seed)

    # --- capture sender hiddens, then free the sender model ---
    stok, smodel = load_frozen(a.sender_model)
    sender_hiddens = {
        "train": capture_sender_hiddens(stok, smodel, [e["statement"] for e in train_ent]),
        "test": capture_sender_hiddens(stok, smodel, [e["statement"] for e in test_ent]),
    }
    sender_hidden_dim = sender_hiddens["train"].shape[1]
    del smodel

    # --- receiver harness ---
    rtok, rmodel = load_frozen(a.receiver_model)
    cand_ids = []
    for c in COLORS:
        ids = rtok.encode(" " + c)
        if len(ids) != 1:
            raise SystemExit(f"choice {c!r} is not a single receiver token: {ids}; pick different colors")
        cand_ids.append(ids[0])
    harness = ReceiverHarness(rtok, rmodel, cand_ids, device)

    cfg = {"packet_width": a.packet_width, "epochs_a": a.epochs_a, "epochs_b": a.epochs_b,
           "batch": a.batch, "device": device, "log_every": 5 if not a.smoke else 0}
    pair_a = run_pair(harness, train_ent, test_ent, sender_hiddens, cfg, a.seed)
    ra = pair_a["receiver_adapter"]
    tp, tl = pair_a["test_packets"], pair_a["test_labels"]
    test_prompts = pair_a["test_prompts"]
    arms = {
        "paired": evaluate_arm(harness, ra, tp, test_prompts, tl),
        "shuffled": evaluate_arm(harness, ra, tp, test_prompts, tl, shuffle_packets=True),
        "random_packet": evaluate_arm(harness, ra, torch.randn_like(tp), test_prompts, tl),
        "zero_packet": evaluate_arm(harness, ra, torch.zeros_like(tp), test_prompts, tl),
        "no_injection": zero_injection_accuracy(harness, test_prompts, tl),
    }
    # text ceiling: statement inside the receiver prompt, no packet
    oracle_prompts = [f"{e['statement']} {e['question_test']}" for e in test_ent]
    arms["text_oracle_no_packet"] = zero_injection_accuracy(harness, oracle_prompts, tl)

    extra = {"probe_test_accuracy_pair_a": pair_a["probe_test_accuracy"]}
    if not a.skip_pair_b:
        pair_b = run_pair(harness, train_ent, test_ent, sender_hiddens, cfg, a.seed + 777)
        arms["pair_b_paired"] = evaluate_arm(harness, pair_b["receiver_adapter"],
                                             pair_b["test_packets"], test_prompts, tl)
        arms["wrong_pair_a_sender_b_receiver"] = evaluate_arm(
            harness, pair_b["receiver_adapter"], tp, test_prompts, tl)
        extra["probe_test_accuracy_pair_b"] = pair_b["probe_test_accuracy"]

    harness.close()
    interp = interpret(arms)
    wire_bytes = a.packet_width * 1 + 4
    result = {
        "experiment": "E53 E43-Phase2 pretrained latent communication (sequential adapter training)",
        "smoke": a.smoke,
        "config": {"sender_model": a.sender_model, "receiver_model": a.receiver_model,
                   "seed": a.seed, "train_per_class": a.train_per_class,
                   "test_per_class": a.test_per_class, "packet_width": a.packet_width,
                   "wire_bytes_per_message": wire_bytes, "epochs_a": a.epochs_a,
                   "epochs_b": a.epochs_b, "sender_hidden_dim": sender_hidden_dim,
                   "candidate_token_ids": cand_ids},
        "arms_accuracy": arms,
        "extra": extra,
        "interpretation": interp,
        "wall_seconds": time.perf_counter() - t0,
        "status": ("SMOKE plumbing run — not evidence" if a.smoke else
                   "pretrained-model latent communication test (fictional-entity synthetic task)"),
    }
    a.out_dir.mkdir(parents=True, exist_ok=True)
    name = "e53_smoke.json" if a.smoke else "e53_full.json"
    (a.out_dir / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"arms_accuracy": arms, "interpretation": interp,
                      "extra": extra, "wall_seconds": result["wall_seconds"]}, indent=2))
    print(f"wrote {a.out_dir / name}")


if __name__ == "__main__":
    main()
