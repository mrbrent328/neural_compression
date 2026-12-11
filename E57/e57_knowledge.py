#!/usr/bin/env python3
"""E57 — Does the packet carry pretrained knowledge or only learned codes?

E56 showed a sender adapter can learn arbitrary code->attribute mappings
from training entities. E57 removes the mapping from training entirely:
the sender statement contains only an element SYMBOL (e.g. "Fe"); the
element NAME (the receiver's answer) never appears. Sender/receiver
adapters train ONLY on 8 train elements. Evaluation then tests 8 HELD-OUT
elements (disjoint symbols AND names) that no adapter ever saw during
training — success requires the packet to transmit Qwen2.5's pretrained
symbol->name knowledge in a form the receiver adapter (also never trained
on those elements) can steer SmolLM2 to output.

Arms:
  sanity_train_elements   held-out samples of TRAIN elements, held-out phrasing
  transfer_test_elements  held-out ELEMENTS, held-out phrasing, 16 candidates
  controls on transfer set: shuffled / random / zero / no-injection
  wrong-pair on transfer set (pair B receiver + A packets)
  (sender probe is 8-way on train elements only — diagnostic)

Verdict (pre-registered):
  KNOWLEDGE TRANSFER if transfer_paired >= 0.40 and >= best control + 0.20
  PARTIAL            if transfer_paired > best control + 0.10 (below above)
  FAIL               otherwise
Chance on transfer set = 1/16 = 0.0625.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E56"))
import e56_inferential as E56  # reuse harness/adapters/quantize (proven in E53-E56)

TRAIN_ELEMENTS = [("H", "hydrogen"), ("O", "oxygen"), ("C", "carbon"), ("N", "nitrogen"),
                  ("Fe", "iron"), ("Cu", "copper"), ("Ag", "silver"), ("Au", "gold")]
TEST_ELEMENTS = [("He", "helium"), ("Li", "lithium"), ("Na", "sodium"), ("Ca", "calcium"),
                 ("Zn", "zinc"), ("Pb", "lead"), ("Sn", "tin"), ("Hg", "mercury")]
ALL_NAMES = [n for _, n in TRAIN_ELEMENTS + TEST_ELEMENTS]

STMT_TRAIN = ["Sample {sid} contains the element with symbol {sym}.",
              "Assay record {sid}: element {sym}."]
STMT_TEST = "Specimen {sid} was assayed and found to contain {sym}."
Q_TRAIN = ["Question: Which element does sample {sid} contain?\nAnswer:",
           "Which element is in sample {sid}? Answer:"]
Q_TEST = "Tell me: sample {sid} contains which element? Answer:"


def make_samples(elements, per_element, seed, stmt_fn, q_fn):
    rng = random.Random(seed)
    out = []
    for sym, name in elements:
        for k in range(per_element):
            sid = f"K-{rng.randrange(10000, 99999)}-{k}"
            out.append({"sid": sid, "sym": sym, "name": name,
                        "statement": stmt_fn(sid=sid, sym=sym),
                        "question": q_fn(sid=sid)})
    rng.shuffle(out)
    return out


def assert_no_name_leak(samples):
    for s in samples:
        for name in ALL_NAMES:
            assert not re.search(rf"\b{name}\b", s["statement"], flags=re.I), (name, s["statement"])


def train_sender(hiddens, labels8, seed, epochs):
    torch.manual_seed(seed)
    adapter = E56.SenderAdapter(hiddens.shape[1], 32, 512)
    probe = nn.Linear(32, 8)
    opt = torch.optim.AdamW(list(adapter.parameters()) + list(probe.parameters()), lr=2e-3)
    x = hiddens
    y = torch.tensor(labels8)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=gen)
        for j in range(0, len(x), 64):
            idx = perm[j:j + 64]
            _, z = E56.quantize(adapter(x[idx]), ste=True)
            loss = F.cross_entropy(probe(z), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    for p in adapter.parameters():
        p.requires_grad_(False)
    return adapter, probe


def train_receiver(harness, adapter, packets, prompts, labels, cand_ids, epochs, seed, batch=32):
    opt = torch.optim.AdamW(adapter.parameters(), lr=2e-3)
    rng = random.Random(seed)
    order = list(range(len(prompts)))
    for ep in range(epochs):
        rng.shuffle(order)
        for j in range(0, len(order), batch):
            idx = order[j:j + batch]
            inj = adapter(packets[idx])
            logits = harness.choice_logits([prompts[i] for i in idx], cand_ids, injection=inj)
            loss = F.cross_entropy(logits, torch.tensor([labels[i] for i in idx]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    for p in adapter.parameters():
        p.requires_grad_(False)
    return adapter


@torch.no_grad()
def evaluate(harness, adapter, packets, prompts, label_names, cand_ids, cand_names,
             shuffle=False, zero=False, random_pk=False, no_inj=False):
    pk = packets.clone()
    if shuffle and len(pk) > 1:
        pk = torch.roll(pk, 1, dims=0)
    if zero:
        pk = torch.zeros_like(pk)
    if random_pk:
        pk = torch.randn_like(pk)
    name_to_idx = {n: i for i, n in enumerate(cand_names)}
    good = 0
    for j in range(0, len(prompts), 32):
        idx = list(range(j, min(j + 32, len(prompts))))
        inj = None if no_inj else adapter(pk[idx])
        logits = harness.choice_logits([prompts[i] for i in idx], cand_ids, injection=inj)
        pred = [cand_names[i] for i in logits.argmax(-1).tolist()]
        good += sum(1 for i, p in zip(idx, pred) if p == label_names[i])
    return good / max(1, len(prompts))


def run_pair(harness, data, cand, cfg, seed):
    stok_h, test_h, sanity_h = data  # train / transfer-test / sanity hiddens
    train_s, test_s, sanity_s = data_samples  # set in main (module-level for brevity)
    ytr = [c[1] for c in train_s]
    name_to_train_idx = {n: i for i, (_, n) in enumerate(TRAIN_ELEMENTS)}
    labels8 = [name_to_train_idx[n] for n in ytr]
    sender_adapter, probe = train_sender(stok_h, labels8, seed, cfg["epochs_a"])
    train_packets = E56.packets_for(sender_adapter, stok_h) if hasattr(E56, "packets_for") else None
    if train_packets is None:
        raise RuntimeError("E56.packets_for missing")
    return sender_adapter, probe, train_packets


data_samples = None  # (train_samples, transfer_samples, sanity_samples)


def packets_of(adapter, hiddens):
    adapter.eval()
    outs = []
    with torch.no_grad():
        for j in range(0, len(hiddens), 256):
            _, z = E56.quantize(adapter(hiddens[j:j + 256]))
            outs.append(z.cpu())
    return torch.cat(outs)


def main() -> None:
    global data_samples
    p = argparse.ArgumentParser(description="E57 knowledge-inference sender test")
    p.add_argument("--sender-model", default=E56.pick_model_arg("/tmp/opencode/hf/qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B"))
    p.add_argument("--receiver-model", default=E56.pick_model_arg("/tmp/opencode/hf/smollm2-135m", "HuggingFaceTB/SmolLM2-135M"))
    p.add_argument("--seed", type=int, default=5701)
    p.add_argument("--train-per-element", type=int, default=48)
    p.add_argument("--test-per-element", type=int, default=16)
    p.add_argument("--epochs-a", type=int, default=150)
    p.add_argument("--epochs-b", type=int, default=20)
    p.add_argument("--skip-pair-b", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("runs/E57"))
    a = p.parse_args()
    if a.smoke:
        a.train_per_element, a.test_per_element = 8, 2
        a.epochs_a, a.epochs_b, a.skip_pair_b = 10, 2, True

    t0 = time.perf_counter()
    rng = random.Random(a.seed)
    train_s = make_samples(TRAIN_ELEMENTS, a.train_per_element, a.seed,
                           lambda sid, sym: rng.choice(STMT_TRAIN).format(sid=sid, sym=sym),
                           lambda sid: rng.choice(Q_TRAIN).format(sid=sid))
    sanity_s = make_samples(TRAIN_ELEMENTS, a.test_per_element, a.seed + 1,
                            lambda sid, sym: STMT_TEST.format(sid=sid, sym=sym),
                            lambda sid: Q_TEST.format(sid=sid))
    test_s = make_samples(TEST_ELEMENTS, a.test_per_element, a.seed + 2,
                          lambda sid, sym: STMT_TEST.format(sid=sid, sym=sym),
                          lambda sid: Q_TEST.format(sid=sid))
    for group in (train_s, sanity_s, test_s):
        assert_no_name_leak(group)
    data_samples = (train_s, test_s, sanity_s)

    stok, smodel = E56.load_frozen(a.sender_model)
    capture = E56.capture_sender_hiddens
    hiddens = {
        "train": capture(stok, smodel, [s["statement"] for s in train_s]),
        "sanity": capture(stok, smodel, [s["statement"] for s in sanity_s]),
        "test": capture(stok, smodel, [s["statement"] for s in test_s]),
    }
    del smodel
    rtok, rmodel = E56.load_frozen(a.receiver_model)
    cand_ids_all = []
    for n in ALL_NAMES:
        enc = rtok.encode(" " + n)
        if len(enc) != 1:
            raise SystemExit(f"element name {n!r} not single-token in receiver: {enc}")
        cand_ids_all.append(enc[0])
    cand_train = cand_ids_all[:8]
    harness = E56.ReceiverHarness(rtok, rmodel, cand_train) if False else None
    # E56 ReceiverHarness binds candidate ids at construction in E53-lineage;
    # E56's harness signature: (tok, model) with choice_logits(prompt, cand_ids).
    harness = E56.ReceiverHarness(rtok, rmodel)

    def do_pair(seed):
        name_to_idx = {n: i for i, (_, n) in enumerate(TRAIN_ELEMENTS)}
        sender_adapter, probe = train_sender(hiddens["train"], [name_to_idx[s["name"]] for s in train_s], seed, a.epochs_a)
        train_pk = packets_of(sender_adapter, hiddens["train"])
        test_pk = packets_of(sender_adapter, hiddens["test"])
        sanity_pk = packets_of(sender_adapter, hiddens["sanity"])
        adapter = E56.ReceiverAdapter(32, rmodel.config.hidden_size)
        train_receiver(harness, adapter, train_pk, [s["question"] for s in train_s],
                       [name_to_idx[s["name"]] for s in train_s], cand_train, a.epochs_b, seed)
        with torch.no_grad():
            probe_train_acc = float((probe(packets_of(sender_adapter, hiddens["sanity"])).argmax(-1)
                                     == torch.tensor([name_to_idx[s["name"]] for s in sanity_s])).float().mean())
        return {"sender": sender_adapter, "receiver": adapter, "train_pk": train_pk,
                "test_pk": test_pk, "sanity_pk": sanity_pk, "probe_sanity_acc": probe_train_acc}

    pair_a = do_pair(a.seed)
    arms = {}
    arms["sanity_train_elements"] = evaluate(harness, pair_a["receiver"], pair_a["sanity_pk"],
                                             [s["question"] for s in sanity_s], [s["name"] for s in sanity_s],
                                             cand_train, [n for _, n in TRAIN_ELEMENTS])
    tp_prompts = [s["question"] for s in test_s]
    tp_labels = [s["name"] for s in test_s]
    arms["transfer_paired"] = evaluate(harness, pair_a["receiver"], pair_a["test_pk"], tp_prompts, tp_labels, cand_ids_all, ALL_NAMES)
    arms["transfer_shuffled"] = evaluate(harness, pair_a["receiver"], pair_a["test_pk"], tp_prompts, tp_labels, cand_ids_all, ALL_NAMES, shuffle=True)
    arms["transfer_random_packet"] = evaluate(harness, pair_a["receiver"], pair_a["test_pk"], tp_prompts, tp_labels, cand_ids_all, ALL_NAMES, random_pk=True)
    arms["transfer_zero_packet"] = evaluate(harness, pair_a["receiver"], pair_a["test_pk"], tp_prompts, tp_labels, cand_ids_all, ALL_NAMES, zero=True)
    arms["transfer_no_injection"] = evaluate(harness, pair_a["receiver"], pair_a["test_pk"], tp_prompts, tp_labels, cand_ids_all, ALL_NAMES, no_inj=True)
    extra = {"probe_sanity_acc_a": pair_a["probe_sanity_acc"]}
    if not a.skip_pair_b:
        pair_b = do_pair(a.seed + 777)
        arms["pair_b_transfer_paired"] = evaluate(harness, pair_b["receiver"], pair_b["test_pk"], tp_prompts, tp_labels, cand_ids_all, ALL_NAMES)
        arms["wrong_pair_transfer"] = evaluate(harness, pair_b["receiver"], pair_a["test_pk"], tp_prompts, tp_labels, cand_ids_all, ALL_NAMES)
        extra["probe_sanity_acc_b"] = pair_b["probe_sanity_acc"]
    harness.close()

    ctrl = max(arms[k] for k in ("transfer_shuffled", "transfer_random_packet", "transfer_zero_packet", "transfer_no_injection"))
    tr = arms["transfer_paired"]
    if tr >= 0.40 and tr - ctrl >= 0.20:
        verdict = "KNOWLEDGE TRANSFER (transfer >=0.40 and >= best control +0.20)"
    elif tr > ctrl + 0.10:
        verdict = "PARTIAL (transfer above controls by >0.10, below KNOWLEDGE TRANSFER)"
    else:
        verdict = "FAIL (transfer not materially above controls)"
    result = {
        "experiment": "E57 knowledge-inference sender (held-out elements)",
        "smoke": a.smoke,
        "config": {"seed": a.seed, "train_elements": TRAIN_ELEMENTS, "test_elements": TEST_ELEMENTS,
                   "train_per_element": a.train_per_element, "test_per_element": a.test_per_element,
                   "packet_width": 32, "wire_bytes": 36, "epochs_a": a.epochs_a, "epochs_b": a.epochs_b},
        "arms_accuracy": arms,
        "extra": extra,
        "interpretation": {"transfer_paired": tr, "max_control": ctrl, "chance_16way": 1 / 16, "verdict": verdict},
        "wall_seconds": time.perf_counter() - t0,
        "status": ("SMOKE plumbing run — not evidence" if a.smoke else
                   "held-out-element knowledge transfer test"),
    }
    a.out_dir.mkdir(parents=True, exist_ok=True)
    name = "e57_smoke.json" if a.smoke else "e57_full.json"
    (a.out_dir / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"arms_accuracy": arms, "interpretation": result["interpretation"],
                      "extra": extra, "wall_seconds": result["wall_seconds"]}, indent=2))
    print(f"wrote {a.out_dir / name}")


if __name__ == "__main__":
    main()
