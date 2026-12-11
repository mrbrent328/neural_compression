"""Evaluation: sliding-window perplexity + multiple-choice loglikelihood.

Perplexity scores every target token exactly once (stride < context windows
overlap; only the last `stride` targets of each window are counted), matching
the repo's E49 evaluation protocol. Multiple-choice expects JSONL rows:
{"prompt": str, "choices": [str,...], "answer": int}.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F


@torch.no_grad()
def evaluate_perplexity(model, tokens, context: int = 512, stride: int = 128,
                        batch_size: int = 4, device: str = "cpu", limit_windows: int | None = None) -> dict:
    """`tokens` is a ps_lm.data.TokenArray."""
    was = model.training
    model.eval()
    total_nll, total_tok, windows = 0.0, 0, 0
    batch_x, batch_y = [], []

    def flush():
        nonlocal total_nll, total_tok, windows
        if not batch_x:
            return
        x = torch.stack(batch_x).to(device)
        y = torch.stack(batch_y).to(device)
        logits = model(x).logits
        # count only the final `stride` positions of each window (target-exactly-once)
        keep = min(stride, y.shape[1])
        lg = logits[:, -keep:, :]
        tg = y[:, -keep:]
        nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tg.reshape(-1), reduction="sum")
        total_nll += float(nll)
        total_tok += tg.numel()
        windows += x.shape[0]
        batch_x.clear(); batch_y.clear()

    for x, y in tokens.sliding_windows(context, stride):
        # pad short tail window by left-truncation handled in sliding_windows length
        if x.shape[1] < 2:
            continue
        if x.shape[1] != context:
            # first window may be full; tail windows shorter: pad-left with pad id 0 (rare, documented)
            pad = context - x.shape[1]
            x = torch.cat((torch.zeros(1, pad, dtype=torch.long), x), dim=1)
            y = torch.cat((torch.zeros(1, pad, dtype=torch.long), y), dim=1)
        batch_x.append(x[0]); batch_y.append(y[0])
        if len(batch_x) >= batch_size:
            flush()
        if limit_windows and windows >= limit_windows:
            break
    flush()
    model.train(was)
    if total_tok == 0:
        raise ValueError("no tokens scored (data shorter than one window?)")
    loss = total_nll / total_tok
    return {"loss": loss, "perplexity": math.exp(min(20.0, loss)),
            "scored_tokens": total_tok, "windows": windows}


@torch.no_grad()
def _loglikelihood(model, tokenizer, text: str, device: str) -> tuple[float, int]:
    ids = tokenizer.encode(text)
    if len(ids) < 2:
        return 0.0, 0
    x = torch.tensor([ids], device=device)
    logits = model(x).logits[0, :-1]
    tgt = x[0, 1:]
    lp = F.log_softmax(logits.float(), dim=-1)
    return float(lp.gather(1, tgt.unsqueeze(1)).sum()), len(tgt)


@torch.no_grad()
def evaluate_multiple_choice(model, tokenizer, jsonl_path: str | Path,
                             device: str = "cpu") -> dict:
    rows = [json.loads(l) for l in Path(jsonl_path).read_text().splitlines() if l.strip()]
    if not rows:
        raise ValueError("empty eval file")
    was = model.training
    model.eval()
    correct_raw = correct_norm = 0
    for r in rows:
        scores = []
        for ch in r["choices"]:
            ll, n = _loglikelihood(model, tokenizer, r["prompt"] + ch, device)
            scores.append((ll, ll / max(1, n)))
        if max(range(len(scores)), key=lambda i: scores[i][0]) == r["answer"]:
            correct_raw += 1
        if max(range(len(scores)), key=lambda i: scores[i][1]) == r["answer"]:
            correct_norm += 1
    model.train(was)
    n = len(rows)
    return {"n": n, "acc_raw": correct_raw / n, "acc_norm": correct_norm / n}
