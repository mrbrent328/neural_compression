#!/usr/bin/env python3
"""E55 — E54 with sender-bottleneck fixes (extends E53/E43-Phase2).

E54 result (PARTIAL): color paired 49-66%, shape 28-33%; sender probes
color 54-64% / shape 25-34% on held-out phrasing were the bottleneck.
Diagnosis: shape codes glyph-a..h differ by a single subtoken, and
mean-pooling over the whole statement dilutes code tokens. E55 changes
exactly two things vs E54:
  1. SHAPE_CODES are distinct invented words (ospin/quel/tarn/...) instead
     of glyph-a..h.
  2. Sender pooling = concat(mean-pooled, last-token) hidden (2*dim), so
     late code tokens are not diluted. (Stage A epochs 30 -> 60, cheap on
     cached hiddens.)
Everything else — dataset sizes, templates, arms, verdict thresholds —
is identical to E54, so E54 vs E55 isolates the sender-encoding fix.

E54 — Inferential sender + two-attribute packet (extends E53/E43-Phase2).

Differences from E53 (each removes a caveat):
  1. INFERENTIAL SENDER: the statement never names the answer. Each attribute
     value is encoded by an invented arbitrary code word (color codes:
     zel/mor/tav/...; shape codes: glyph names). The sender adapter must learn
     code->attribute mapping from training entities; test entities use a
     HELD-OUT statement phrasing, so template memorization cannot explain it.
  2. TWO ATTRIBUTES PER PACKET: color (8 values) + shape (8 values) in one
     20-byte packet. The receiver answers EITHER question from the same packet.
  3. Receiver questions at test use a held-out template (as E53).

Sequential training as E53 (licensed by E51): Stage A sender adapter + two
probe heads on cached Qwen2.5-0.5B hiddens; Stage B freeze sender, train
receiver adapter through frozen SmolLM2-135M on both question types.
Pair B repeats for the wrong-pair arm.

Arms (per attribute): paired, shuffled, random, zero, no-injection;
plus text-oracle (statement in prompt — expected near chance for the
invented codes, since the frozen receiver does not know the mapping;
reported as a diagnostic, excluded from verdict controls).

Pre-registered verdict:
  SUPPORTED if paired_color >= 0.40 AND paired_shape >= 0.40
            AND each >= its best control + 0.20
  PARTIAL   if both paired > best control + 0.10 (below SUPPORTED)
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

COLORS = ["red", "blue", "green", "amber", "violet", "gold", "silver", "coral"]
SHAPES = ["sphere", "cone", "prism", "helix", "wedge", "spiral", "pyramid", "cylinder"]
COLOR_CODES = ["zel", "mor", "tav", "quill", "sarn", "vex", "olm", "pri"]
SHAPE_CODES = ["ospin", "quel", "tarn", "uvik", "selu", "orin", "pask", "yont"]
SYL1 = ["Zor", "Pel", "Quan", "Mir", "Vel", "Tor", "Xan", "Ul", "Bra", "Kel"]
SYL2 = ["blax", "linor", "tuva", "dren", "phor", "sib", "moth", "gar", "vex", "nor"]
SYL3 = ["", "-17", "-42", " Prime", " Minor", " VII", "tis", "ara"]

# Train statement phrasings (entity, color_code, shape_code). Answer words
# (COLORS/SHAPES) never appear in any statement.
STMT_TEMPLATES = [
    "The crystal of {e} resonates at the {cc} tone and is catalogued under glyph {sc}.",
    "Mineralogical assay of {e}: resonance class {cc}, crystal glyph {sc}.",
    "{e}'s crystal hums in pattern {cc} and bears the mark {sc}.",
]
STMT_TEST_TEMPLATE = "Field notes on {e} describe a {cc} resonance and a {sc} marking in its crystal."

Q_COLOR_TRAIN = ["Question: What is the crystal color of {e}?\nAnswer:",
                 "What color is the crystal of {e}? Answer:"]
Q_SHAPE_TRAIN = ["Question: What shape is the crystal of {e}?\nAnswer:",
                 "What shape does the crystal of {e} have? Answer:"]
Q_COLOR_TEST = "Tell me: the crystal belonging to {e} is what color? Answer:"
Q_SHAPE_TEST = "Tell me: the crystal belonging to {e} has what shape? Answer:"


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
    return m.layers if hasattr(m, "layers") else m.model.layers


@torch.no_grad()
def capture_sender_hiddens(tok, model, statements, batch: int = 32) -> torch.Tensor:
    layers = decoder_layers(model)
    layer_idx = len(layers) // 2
    outs = []
    for j in range(0, len(statements), batch):
        enc = tok(statements[j:j + batch], return_tensors="pt", padding=True)
        out = model(**enc, output_hidden_states=True)
        h = out.hidden_states[layer_idx + 1]
        mask = enc["attention_mask"].float().unsqueeze(-1)
        mean_pooled = (h * mask).sum(1) / mask.sum(1).clamp_min(1)
        # E55: concat last-token hidden so late code tokens aren't diluted.
        lengths = enc["attention_mask"].sum(1) - 1  # right-padding assumed
        last = h[torch.arange(h.shape[0]), lengths]
        outs.append(torch.cat([mean_pooled, last], dim=1).cpu())
    return torch.cat(outs)


def train_sender_adapter(hiddens, color_labels, shape_labels, packet_width, seed, epochs):
    torch.manual_seed(seed)
    adapter = SenderAdapter(hiddens.shape[1], packet_width)
    probe_c = nn.Linear(packet_width, 8)
    probe_s = nn.Linear(packet_width, 8)
    opt = torch.optim.AdamW(list(adapter.parameters()) + list(probe_c.parameters()) + list(probe_s.parameters()), lr=2e-3)
    x = hiddens
    yc = torch.tensor(color_labels)
    ys = torch.tensor(shape_labels)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=gen)
        for j in range(0, len(x), 64):
            idx = perm[j:j + 64]
            _, z = quantize(adapter(x[idx]), ste=True)
            loss = F.cross_entropy(probe_c(z), yc[idx]) + F.cross_entropy(probe_s(z), ys[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    for p in adapter.parameters():
        p.requires_grad_(False)
    return adapter, probe_c, probe_s


@torch.no_grad()
def packets_for(adapter, hiddens):
    adapter.eval()
    outs = []
    for j in range(0, len(hiddens), 256):
        _, z = quantize(adapter(hiddens[j:j + 256]))
        outs.append(z.cpu())
    return torch.cat(outs)


class ReceiverHarness:
    def __init__(self, tok, model):
        self.tok, self.model = tok, model
        self.layers = decoder_layers(model)
        self.inject_layer = self.layers[len(self.layers) // 2]
        self.ctx = {"vector": None, "enabled": False}
        self._handle = self.inject_layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        if not self.ctx["enabled"] or self.ctx["vector"] is None:
            return out
        vec = self.ctx["vector"].unsqueeze(1)
        if isinstance(out, torch.Tensor):
            return out + vec.to(out.dtype)
        return (out[0] + vec.to(out[0].dtype),) + out[1:]

    def close(self):
        self._handle.remove()

    def choice_logits(self, prompts, candidate_ids, injection=None):
        enc = self.tok(prompts, return_tensors="pt", padding=True, padding_side="left")
        self.ctx["enabled"] = injection is not None
        self.ctx["vector"] = injection
        out = self.model(**enc)
        self.ctx["enabled"] = False
        return out.logits[:, -1, :][:, candidate_ids]


def train_receiver(harness, adapter, episodes, epochs, batch=32, lr=2e-3, seed=0, log_every=0):
    """episodes: list of (packet_row_idx, prompt, label, cand_ids_key)."""
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr)
    rng = random.Random(seed)
    order = list(range(len(episodes)))
    for ep in range(epochs):
        rng.shuffle(order)
        for j in range(0, len(order), batch):
            idx = order[j:j + batch]
            # group by candidate set is unnecessary: cand sets differ per attr,
            # so run two sub-batches
            loss = 0.0
            for attr in ("color", "shape"):
                sub = [i for i in idx if episodes[i][3] == attr]
                if not sub:
                    continue
                inj = adapter(episodes_packets[[episodes[i][0] for i in sub]])
                logits = harness.choice_logits([episodes[i][1] for i in sub],
                                               CAND_IDS[attr], injection=inj)
                loss = loss + F.cross_entropy(logits, torch.tensor([episodes[i][2] for i in sub]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if log_every and (ep + 1) % log_every == 0:
            print(f"    receiver epoch {ep+1}/{epochs}", flush=True)
    return adapter


# filled in main before training (episodes are indexed into this by packet row)
episodes_packets = None
CAND_IDS: dict = {}


@torch.no_grad()
def evaluate(harness, adapter, packets, prompts, labels, cand_ids,
             shuffle=False, use_adapter=True, zero_packets=False):
    pk = packets.clone()
    if shuffle and len(pk) > 1:
        pk = torch.roll(pk, 1, dims=0)
    if zero_packets:
        pk = torch.zeros_like(pk)
    good = 0
    for j in range(0, len(prompts), 32):
        idx = list(range(j, min(j + 32, len(prompts))))
        inj = adapter(pk[idx]) if use_adapter else None
        logits = harness.choice_logits([prompts[i] for i in idx], cand_ids, injection=inj)
        good += int((logits.argmax(-1) == torch.tensor([labels[i] for i in idx])).sum())
    return good / max(1, len(prompts))


def make_entities(n_train_per_color, n_test_per_color, seed):
    rng = random.Random(seed)
    taken: set = set()

    def gen(n_per_color, stmt_fn):
        out = []
        for ci in range(8):
            made = 0
            while made < n_per_color:
                name = f"{rng.choice(SYL1)}{rng.choice(SYL2)}{rng.choice(SYL3)}"
                if name in taken:
                    continue
                taken.add(name)
                si = rng.randrange(8)
                out.append({
                    "entity": name, "color_idx": ci, "shape_idx": si,
                    "statement": stmt_fn(name, COLOR_CODES[ci], SHAPE_CODES[si]),
                })
                made += 1
        rng.shuffle(out)
        return out

    train_ent = gen(n_train_per_color, lambda e, cc, sc: rng.choice(STMT_TEMPLATES).format(e=e, cc=cc, sc=sc))
    test_ent = gen(n_test_per_color, lambda e, cc, sc: STMT_TEST_TEMPLATE.format(e=e, cc=cc, sc=sc))
    for ent in train_ent:
        ent["q_color"] = rng.choice(Q_COLOR_TRAIN).format(e=ent["entity"])
        ent["q_shape"] = rng.choice(Q_SHAPE_TRAIN).format(e=ent["entity"])
    for ent in test_ent:
        ent["q_color"] = Q_COLOR_TEST.format(e=ent["entity"])
        ent["q_shape"] = Q_SHAPE_TEST.format(e=ent["entity"])
    return train_ent, test_ent


def interpret(arms: dict) -> dict:
    def ctrl(attr):
        vals = [arms.get(f"{attr}_{k}") for k in ("shuffled", "random_packet", "zero_packet", "no_injection")]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else None

    pc, ps = arms.get("color_paired"), arms.get("shape_paired")
    cc, cs = ctrl("color"), ctrl("shape")
    if pc is None or ps is None or cc is None or cs is None:
        verdict = "INCONCLUSIVE (missing arms)"
    elif pc >= 0.40 and ps >= 0.40 and pc - cc >= 0.20 and ps - cs >= 0.20:
        verdict = "SUPPORTED (both attributes >=0.40 and >=0.20 above best control)"
    elif pc > cc + 0.10 and ps > cs + 0.10:
        verdict = "PARTIAL (both attributes above controls by >0.10, below SUPPORTED)"
    else:
        verdict = "FAIL (not both attributes materially above controls)"
    return {"color_paired": pc, "shape_paired": ps, "color_max_control": cc,
            "shape_max_control": cs, "chance": 0.125, "verdict": verdict}


def run_pair(harness, train_ent, test_ent, sender_hiddens, cfg, pair_seed):
    global episodes_packets
    width = cfg["packet_width"]
    yc = [e["color_idx"] for e in train_ent]
    ys = [e["shape_idx"] for e in train_ent]
    sender_adapter, probe_c, probe_s = train_sender_adapter(
        sender_hiddens["train"], yc, ys, width, pair_seed, cfg["epochs_a"])
    with torch.no_grad():
        tp = packets_for(sender_adapter, sender_hiddens["test"])
        probe_c_acc = float((probe_c(tp).argmax(-1) == torch.tensor([e["color_idx"] for e in test_ent])).float().mean())
        probe_s_acc = float((probe_s(tp).argmax(-1) == torch.tensor([e["shape_idx"] for e in test_ent])).float().mean())
    train_packets = packets_for(sender_adapter, sender_hiddens["train"])
    test_packets = tp
    episodes_packets = train_packets
    episodes = []
    for i, e in enumerate(train_ent):
        episodes.append((i, e["q_color"], e["color_idx"], "color"))
        episodes.append((i, e["q_shape"], e["shape_idx"], "shape"))
    adapter = ReceiverAdapter(width, harness.model.config.hidden_size)
    train_receiver(harness, adapter, episodes, cfg["epochs_b"], batch=cfg["batch"],
                   seed=pair_seed, log_every=cfg.get("log_every", 0))
    for p in adapter.parameters():
        p.requires_grad_(False)
    return {"sender_adapter": sender_adapter, "receiver_adapter": adapter,
            "train_packets": train_packets, "test_packets": test_packets,
            "probe_color_acc": probe_c_acc, "probe_shape_acc": probe_s_acc}


def eval_pair_arms(harness, pair, test_ent, prefix=""):
    adapter = pair["receiver_adapter"]
    tp = pair["test_packets"]
    arms = {}
    for attr, qkey, lkey in (("color", "q_color", "color_idx"), ("shape", "q_shape", "shape_idx")):
        prompts = [e[qkey] for e in test_ent]
        labels = [e[lkey] for e in test_ent]
        arms[f"{prefix}{attr}_paired"] = evaluate(harness, adapter, tp, prompts, labels, CAND_IDS[attr])
        arms[f"{prefix}{attr}_shuffled"] = evaluate(harness, adapter, tp, prompts, labels, CAND_IDS[attr], shuffle=True)
        arms[f"{prefix}{attr}_random_packet"] = evaluate(harness, adapter, torch.randn_like(tp), prompts, labels, CAND_IDS[attr])
        arms[f"{prefix}{attr}_zero_packet"] = evaluate(harness, adapter, tp, prompts, labels, CAND_IDS[attr], zero_packets=True)
        arms[f"{prefix}{attr}_no_injection"] = evaluate(harness, adapter, tp, prompts, labels, CAND_IDS[attr], use_adapter=False)
    return arms


def main() -> None:
    global CAND_IDS
    p = argparse.ArgumentParser(description="E55 inferential two-attribute latent communication")
    p.add_argument("--sender-model", default=pick_model_arg("/tmp/opencode/hf/qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B"))
    p.add_argument("--receiver-model", default=pick_model_arg("/tmp/opencode/hf/smollm2-135m", "HuggingFaceTB/SmolLM2-135M"))
    p.add_argument("--seed", type=int, default=5401)
    p.add_argument("--train-per-color", type=int, default=48)
    p.add_argument("--test-per-color", type=int, default=16)
    p.add_argument("--packet-width", type=int, default=16)
    p.add_argument("--epochs-a", type=int, default=60)
    p.add_argument("--epochs-b", type=int, default=20)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--skip-pair-b", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("runs/E55"))
    a = p.parse_args()
    if a.smoke:
        a.train_per_color, a.test_per_color = 8, 2
        a.epochs_a, a.epochs_b, a.skip_pair_b = 5, 2, True

    t0 = time.perf_counter()
    train_ent, test_ent = make_entities(a.train_per_color, a.test_per_color, a.seed)
    # invariant: answer words never appear in statements
    for e in train_ent + test_ent:
        for w in COLORS + SHAPES:
            assert f" {w} " not in f" {e['statement']} ", (w, e["statement"])

    stok, smodel = load_frozen(a.sender_model)
    sender_hiddens = {
        "train": capture_sender_hiddens(stok, smodel, [e["statement"] for e in train_ent]),
        "test": capture_sender_hiddens(stok, smodel, [e["statement"] for e in test_ent]),
    }
    del smodel

    rtok, rmodel = load_frozen(a.receiver_model)
    CAND_IDS = {}
    for attr, words in (("color", COLORS), ("shape", SHAPES)):
        ids = []
        for w in words:
            enc = rtok.encode(" " + w)
            if len(enc) != 1:
                raise SystemExit(f"{attr} choice {w!r} not single-token in receiver: {enc}")
            ids.append(enc[0])
        CAND_IDS[attr] = ids
    harness = ReceiverHarness(rtok, rmodel)

    cfg = {"packet_width": a.packet_width, "epochs_a": a.epochs_a, "epochs_b": a.epochs_b,
           "batch": a.batch, "log_every": 5 if not a.smoke else 0}
    pair_a = run_pair(harness, train_ent, test_ent, sender_hiddens, cfg, a.seed)
    arms = eval_pair_arms(harness, pair_a, test_ent)
    # text oracle diagnostic: statement + question, no packet (expected ~chance:
    # frozen receiver does not know the invented code mapping)
    for attr, qkey, lkey in (("color", "q_color", "color_idx"), ("shape", "q_shape", "shape_idx")):
        prompts = [f"{e['statement']} {e[qkey]}" for e in test_ent]
        arms[f"{attr}_text_oracle_no_packet"] = evaluate(
            harness, pair_a["receiver_adapter"], pair_a["test_packets"], prompts,
            [e[lkey] for e in test_ent], CAND_IDS[attr], use_adapter=False)
    extra = {"probe_color_acc_a": pair_a["probe_color_acc"], "probe_shape_acc_a": pair_a["probe_shape_acc"]}
    if not a.skip_pair_b:
        pair_b = run_pair(harness, train_ent, test_ent, sender_hiddens, cfg, a.seed + 777)
        arms["pair_b_color_paired"] = evaluate(harness, pair_b["receiver_adapter"], pair_b["test_packets"],
                                               [e["q_color"] for e in test_ent], [e["color_idx"] for e in test_ent], CAND_IDS["color"])
        arms["pair_b_shape_paired"] = evaluate(harness, pair_b["receiver_adapter"], pair_b["test_packets"],
                                               [e["q_shape"] for e in test_ent], [e["shape_idx"] for e in test_ent], CAND_IDS["shape"])
        arms["wrong_pair_color"] = evaluate(harness, pair_b["receiver_adapter"], pair_a["test_packets"],
                                            [e["q_color"] for e in test_ent], [e["color_idx"] for e in test_ent], CAND_IDS["color"])
        arms["wrong_pair_shape"] = evaluate(harness, pair_b["receiver_adapter"], pair_a["test_packets"],
                                            [e["q_shape"] for e in test_ent], [e["shape_idx"] for e in test_ent], CAND_IDS["shape"])
        extra["probe_color_acc_b"] = pair_b["probe_color_acc"]
        extra["probe_shape_acc_b"] = pair_b["probe_shape_acc"]
    harness.close()
    interp = interpret(arms)
    result = {
        "experiment": "E55 inferential sender + two-attribute packet (extends E53)",
        "smoke": a.smoke,
        "config": {"sender_model": a.sender_model, "receiver_model": a.receiver_model,
                   "seed": a.seed, "train_per_color": a.train_per_color,
                   "test_per_color": a.test_per_color, "packet_width": a.packet_width,
                   "wire_bytes_per_message": a.packet_width + 4,
                   "epochs_a": a.epochs_a, "epochs_b": a.epochs_b,
                   "colors": COLORS, "shapes": SHAPES,
                   "color_codes": COLOR_CODES, "shape_codes": SHAPE_CODES},
        "arms_accuracy": arms,
        "extra": extra,
        "interpretation": interp,
        "wall_seconds": time.perf_counter() - t0,
        "status": ("SMOKE plumbing run — not evidence" if a.smoke else
                   "inferential two-attribute pretrained latent communication test"),
    }
    a.out_dir.mkdir(parents=True, exist_ok=True)
    name = "e55_smoke.json" if a.smoke else "e55_full.json"
    (a.out_dir / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"arms_accuracy": arms, "interpretation": interp, "extra": extra,
                      "wall_seconds": result["wall_seconds"]}, indent=2))
    print(f"wrote {a.out_dir / name}")


if __name__ == "__main__":
    main()
