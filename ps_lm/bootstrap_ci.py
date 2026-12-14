"""Paired block-bootstrap CI for latent-vs-lowrank validation loss diff.

Motivation: per-seed diffs are small (−0.006…−0.045 nats). Two distinct
uncertainty sources must not be conflated:
  * eval-sampling noise (this script): paired per-token NLL differences on
    the SAME validation tokens from two already-trained checkpoints,
    block-bootstrapped over contiguous 8192-token blocks (tokens within a
    document are correlated — naive per-token CIs understate width).
  * training-seed noise: addressed only by multi-seed replication.
This script quantifies the first only, for a same-seed checkpoint pair.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import TokenArray
from .export import load_model


@torch.no_grad()
def per_token_nll(model, tokens: np.ndarray, context: int, batch: int = 8,
                  limit: int | None = None, device: str = "cpu") -> np.ndarray:
    """Next-token NLL per scored token, non-overlapping blocks of context+1."""
    n = len(tokens) if limit is None else min(limit, len(tokens))
    starts = range(0, n - context, context)
    losses = []
    model.eval()
    buf_x, buf_y = [], []

    def flush():
        if not buf_x:
            return
        x = torch.stack(buf_x).to(device)
        y = torch.stack(buf_y).to(device)
        logits = model(x).logits
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
        losses.append(nll.detach().cpu().numpy())
        buf_x.clear()
        buf_y.clear()

    for s in starts:
        seg = np.asarray(tokens[s:s + context + 1]).astype(np.int64)
        if len(seg) < context + 1:
            break
        buf_x.append(torch.from_numpy(seg[:-1]))
        buf_y.append(torch.from_numpy(seg[1:]))
        if len(buf_x) >= batch:
            flush()
    flush()
    return np.concatenate(losses) if losses else np.array([])


def block_bootstrap_ci(diff: np.ndarray, block: int = 8192, reps: int = 2000, seed: int = 0) -> dict:
    diff = np.asarray(diff, dtype=np.float64)
    n_blocks = len(diff) // block
    if n_blocks < 4:
        raise ValueError(f"only {n_blocks} blocks of {block}; need more tokens or smaller blocks")
    trimmed = diff[:n_blocks * block].reshape(n_blocks, block)
    block_means = trimmed.mean(axis=1)
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(block_means, size=n_blocks, replace=True).mean() for _ in range(reps)])
    naive_se = diff.std(ddof=1) / np.sqrt(len(diff))
    return {
        "mean_diff": float(diff.mean()),
        "block_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "naive_token_ci95": [float(diff.mean() - 1.96 * naive_se), float(diff.mean() + 1.96 * naive_se)],
        "n_tokens": int(len(diff)), "n_blocks": int(n_blocks), "block_size": block,
        "note": "block CI accounts for within-document correlation; naive token CI understates width. Neither captures training-seed variance.",
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Paired block-bootstrap CI (latent vs lowrank checkpoints)")
    p.add_argument("--latent-ckpt", required=True)
    p.add_argument("--lowrank-ckpt", required=True)
    p.add_argument("--data", default="data/e49_fineweb_v1/validation.bin")
    p.add_argument("--limit-tokens", type=int, default=None)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--out", default="runs/bootstrap_ci_30m.json")
    a = p.parse_args()

    tokens = np.asarray(TokenArray.from_bin(a.data).ids)
    lat = load_model(a.latent_ckpt, device="cpu")
    low = load_model(a.lowrank_ckpt, device="cpu")
    ctx = lat.cfg.context
    assert low.cfg.context == ctx and low.cfg.vocab_size == lat.cfg.vocab_size
    nll_lat = per_token_nll(lat, tokens, ctx, a.batch, a.limit_tokens)
    nll_low = per_token_nll(low, tokens, ctx, a.batch, a.limit_tokens)
    assert len(nll_lat) == len(nll_low) and len(nll_lat) > 0
    res = block_bootstrap_ci(nll_lat - nll_low, reps=a.reps)
    result = {
        "latent_ckpt": a.latent_ckpt, "lowrank_ckpt": a.lowrank_ckpt, "data": a.data,
        "latent_mean_nll": float(nll_lat.mean()), "lowrank_mean_nll": float(nll_low.mean()),
        **res,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
