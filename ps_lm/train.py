"""Training layer: matched dense/lowrank/latent runs, checkpointing, resume.

Deliberate choices (repo lessons + literature):
  * validation-best checkpoint kept separately from resumable `latest`
    (the 5,000-step runs overfit late; final != best).
  * separate LR multiplier for the constructor (hypernetwork instability)
    and optional cosine-restart schedule (NAACL-2025 hyper-LM finding).
  * no weight decay on norms/embeddings/z/gains; decay on matrices/constructor.
  * bf16 autocast on CUDA/ROCm, fp32 master weights (standard mixed precision).
  * `--smoke` does 2 tiny steps on synthetic bytes: plumbing test only.
    This session's tests use smoke mode; nothing is trained for capability.

Distributed: single-process here by design. For multi-GPU, wrap with DDP via
the same config (see docs) or use the repo's E49 FSDP runner for the E49
geometry; FSDP+constructor factor caching needs cluster validation first.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import PSLMConfig, get_preset
from .data import TokenArray, load_split
from .model import PSLM
from .tokenizer import load_tokenizer


@dataclass
class TrainConfig:
    preset: str = "tiny"
    mode: str = "latent"
    data_dir: str | None = None        # bin dir or text dir (see data.load_split)
    text_file: str | None = None       # single-file fallback (bytes)
    tokenizer: str = "byte"
    output_dir: str = "runs/ps_lm"
    steps: int = 200
    batch_size: int = 8
    grad_accum: int = 1
    context: int | None = None
    vocab_size: int | None = None
    rank: int | None = None
    latent_dim: int | None = None
    freeze_constructor: bool = False
    constructor_seed: int | None = None
    constructor_target_rms: float | None = None
    d_model: int | None = None
    d_ff: int | None = None
    n_heads: int | None = None
    constructor_fourier_bands: int | None = None
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 20
    schedule: str = "cosine"           # cosine | cosine_restart
    restarts: int = 3
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    constructor_lr_mult: float = 1.0
    seed: int = 1337
    eval_every: int = 50
    log_every: int = 10
    eval_batches: int = 8
    device: str = "auto"
    bf16: bool = False
    grad_checkpointing: bool = False
    mtp_weight: float = 0.3
    resume: str | None = None
    smoke: bool = False

    def resolved_config(self) -> PSLMConfig:
        cfg = get_preset(self.preset, self.mode)
        if self.context:
            cfg.context = self.context
        if self.vocab_size:
            cfg.vocab_size = self.vocab_size
        if self.rank:
            cfg.rank = self.rank
        if self.latent_dim:
            cfg.latent_dim = self.latent_dim
        if self.freeze_constructor:
            cfg.freeze_constructor = True
        if self.constructor_seed is not None:
            cfg.constructor_seed = self.constructor_seed
        if self.constructor_target_rms is not None:
            cfg.constructor_target_rms = self.constructor_target_rms
        if self.constructor_fourier_bands is not None:
            cfg.constructor_fourier_bands = self.constructor_fourier_bands
        if self.d_model:
            cfg.d_model = self.d_model
        if self.d_ff:
            cfg.d_ff = self.d_ff
        if self.n_heads:
            cfg.n_heads = self.n_heads
        cfg.validate()
        return cfg


def _lr_at(step: int, total: int, warmup: int, peak: float, floor_ratio: float,
           schedule: str, restarts: int) -> float:
    if warmup > 0 and step < warmup:
        return peak * (step + 1) / warmup
    if schedule == "cosine_restart" and restarts > 1:
        seg_len = max(1, (total - warmup) // restarts)
        within = ((step - warmup) % seg_len) / seg_len
        return peak * (floor_ratio + (1 - floor_ratio) * 0.5 * (1 + math.cos(math.pi * within)))
    if total <= warmup:
        return peak
    ratio = min(1.0, max(0.0, (step - warmup) / (total - warmup)))
    return peak * (floor_ratio + (1 - floor_ratio) * 0.5 * (1 + math.cos(math.pi * ratio)))


def _param_groups(model: PSLM, cfg: TrainConfig):
    decay, nodecay, ctor = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "constructor." in name:
            ctor.append(p)
        elif (name.endswith(".z") or name.endswith(".log_gain") or ".norm" in name
              or "norm" in name or p.ndim < 2):
            nodecay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay, "lr_mult": 1.0},
        {"params": nodecay, "weight_decay": 0.0, "lr_mult": 1.0},
    ]
    if ctor:
        groups.append({"params": ctor, "weight_decay": cfg.weight_decay,
                       "lr_mult": cfg.constructor_lr_mult})
    return groups


def choose_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device(torch.cuda.current_device())
    return torch.device("cpu")


@torch.no_grad()
def _eval_batches(model, data: TokenArray, cfg: TrainConfig, model_cfg: PSLMConfig,
                  device, rng) -> float:
    model.eval()
    losses = []
    for _ in range(cfg.eval_batches):
        x, y = data.batch(cfg.batch_size, model_cfg.context, rng, device=str(device))
        out = model(x, y)
        losses.append(float(out.loss))
    model.train()
    return sum(losses) / max(1, len(losses))


def train(tc: TrainConfig) -> dict:
    random.seed(tc.seed); np.random.seed(tc.seed); torch.manual_seed(tc.seed)
    device = choose_device(tc.device)
    tok = load_tokenizer(tc.tokenizer)
    model_cfg = tc.resolved_config()
    if tc.smoke:
        model_cfg = get_preset("tiny", tc.mode)
        tc.steps, tc.batch_size, tc.eval_every = 2, 2, 1
        train_data = TokenArray(np.frombuffer(
            (b"the persistent structure learns shared patterns. " * 400), dtype=np.uint8).astype(np.int64))
        val_data = train_data
    elif tc.text_file:
        train_data = TokenArray.from_text_file(tc.text_file, tok)
        cut = int(len(train_data) * 0.9)
        val_data = TokenArray(train_data.ids[cut:])
        train_data = TokenArray(train_data.ids[:cut])
    else:
        if not tc.data_dir:
            raise SystemExit("pass --data-dir (train.bin/validation.bin) or --text-file, or --smoke")
        train_data, val_data, _ = load_split(tc.data_dir, model_cfg.context, tok)
    if train_data.__len__() <= model_cfg.context + 1:
        raise SystemExit("training data too small for context; use --context smaller or --preset tiny")

    model = PSLM(model_cfg).to(device)
    if tc.grad_checkpointing:
        raise NotImplementedError("grad checkpointing is not wired for cached/recurrent blocks yet; "
                                  "run without it or use e49_train.py for the E49 geometry")
    groups = _param_groups(model, tc)
    opt = torch.optim.AdamW(groups, lr=tc.lr, betas=(0.9, 0.95), weight_decay=tc.weight_decay)
    start_step, best_val = 0, float("inf")
    out_dir = Path(tc.output_dir) / f"{tc.mode}_{tc.preset}_seed{tc.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    if tc.resume:
        ck = torch.load(tc.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        start_step, best_val = int(ck.get("step", 0)), float(ck.get("best_val", float("inf")))
        model.clear_factor_cache()

    from .accounting import count_params
    counts = count_params(model_cfg)
    rng = np.random.default_rng(tc.seed + 1)
    use_amp = tc.bf16 and device.type == "cuda"
    history = []
    t0 = time.time()
    tokens_seen = 0
    for step in range(start_step, tc.steps):
        model.train()
        lr = _lr_at(step, tc.steps, tc.warmup_steps, tc.lr, tc.min_lr_ratio, tc.schedule, tc.restarts)
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(tc.grad_accum):
            x, y = train_data.batch(tc.batch_size, model_cfg.context, rng, device=str(device))
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(x, y)
                loss = out.loss + (tc.mtp_weight * out.aux_loss if out.aux_loss is not None else 0.0)
            (loss / tc.grad_accum).backward()
            tot += float(out.loss.detach())
            tokens_seen += x.numel()
        if tc.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        opt.step()
        model.clear_factor_cache()  # weights changed; cached factors (eval) would be stale
        if (step + 1) % tc.log_every == 0 or step == 0:
            print(f"step {step+1}/{tc.steps} loss {tot/tc.grad_accum:.4f} lr {lr:.3g} "
                  f"tok/s {tokens_seen/max(1e-9,time.time()-t0):,.0f}", flush=True)
        if (step + 1) % tc.eval_every == 0 or step + 1 == tc.steps:
            val = _eval_batches(model, val_data, tc, model_cfg, device, np.random.default_rng(tc.seed + 2))
            row = {"step": step + 1, "tokens_seen": tokens_seen, "train_loss": tot / tc.grad_accum,
                   "val_loss": val, "perplexity": math.exp(min(20.0, val)),
                   "elapsed_s": time.time() - t0}
            history.append(row)
            with open(metrics_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            ck = {"model": model.state_dict(), "optimizer": opt.state_dict(),
                  "config": model_cfg.to_dict(), "step": step + 1, "best_val": min(best_val, val),
                  "train_config": tc.__dict__}
            torch.save(ck, out_dir / "latest.pt")
            if val < best_val:
                best_val = val
                torch.save(ck, out_dir / "best.pt")
            print(f"  eval val {val:.4f} ppl {row['perplexity']:.2f} (best {best_val:.4f})", flush=True)
    summary = {"config": model_cfg.to_dict(), "counts": {k: counts[k] for k in
               ("persistent_total", "dense_equivalent_total", "constructor", "generated_factor_values_per_forward")},
               "history": history, "output_dir": str(out_dir), "best_val": best_val,
               "smoke": tc.smoke}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PS-LM trainer (dense/lowrank/latent matched runs)")
    p.add_argument("--preset", default="tiny")
    p.add_argument("--mode", choices=("dense", "lowrank", "latent"), default="latent")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--text-file", default=None)
    p.add_argument("--tokenizer", default="byte")
    p.add_argument("--output-dir", default="runs/ps_lm")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--context", type=int, default=None)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--schedule", choices=("cosine", "cosine_restart"), default="cosine")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--constructor-lr-mult", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--mtp-weight", type=float, default=0.3)
    p.add_argument("--resume", default=None)
    p.add_argument("--smoke", action="store_true", help="2-step plumbing test on synthetic bytes (NOT training)")
    return p


def main(argv=None) -> None:
    a = build_argparser().parse_args(argv)
    tc = TrainConfig(**{k: getattr(a, k) for k in TrainConfig.__dataclass_fields__})  # type: ignore[attr-defined]
    train(tc)


if __name__ == "__main__":
    main()
