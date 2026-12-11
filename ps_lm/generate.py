"""Interaction layer: cached decoding, sampling, streaming, chat sessions.

Decoding does a single prefill, then one-token steps through the model's
KV / recurrent-state cache. In latent mode the constructor's factors are
generated on the prefill and cached for every subsequent step (eval mode),
so per-token cost is the low-rank factors, not weight generation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence

import torch
from torch import Tensor

from .tokenizer import extract_assistant, render_chat


@dataclass
class SamplerConfig:
    temperature: float = 0.8
    top_k: int = 0
    top_p: float = 0.0
    repetition_penalty: float = 1.0
    greedy: bool = False


def _sample_next(logits_row: Tensor, history: List[int], cfg: SamplerConfig,
                 rng: torch.Generator) -> int:
    if cfg.greedy or cfg.temperature <= 0:
        return int(torch.argmax(logits_row).item())
    x = logits_row.float().clone()
    if cfg.repetition_penalty != 1.0 and history:
        idx = torch.tensor(sorted(set(history)), device=x.device)
        x[idx] = torch.where(x[idx] > 0, x[idx] / cfg.repetition_penalty,
                            x[idx] * cfg.repetition_penalty)
    x = x / max(cfg.temperature, 1e-5)
    if cfg.top_k and cfg.top_k > 0:
        v, _ = torch.topk(x, min(cfg.top_k, x.numel()))
        x = x.masked_fill(x < v[-1], float("-inf"))
    if cfg.top_p and 0 < cfg.top_p < 1:
        probs = torch.softmax(x, dim=-1)
        sorted_probs, order = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        keep = cum - sorted_probs < cfg.top_p
        x = x.masked_fill(~keep[order.argsort()], float("-inf"))
    probs = torch.softmax(x.float(), dim=-1)
    return int(torch.multinomial(probs, 1, generator=rng).item())


@torch.no_grad()
def generate_ids(model, prompt_ids: List[int], max_new_tokens: int,
                 sampler: Optional[SamplerConfig] = None, stop_ids: Sequence[int] = (),
                 device: str = "cpu", seed: int = 0) -> List[int]:
    """Greedy/sampled continuation ids (prompt excluded). Cached decoding."""
    sampler = sampler or SamplerConfig(greedy=True)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    was_training = model.training
    model.eval()
    try:
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model(ids, use_cache=True)
        past, pos = out.past, ids.shape[1]
        history = list(prompt_ids)
        new_ids: List[int] = []
        cur_logits = out.logits[0, -1]
        for _ in range(max_new_tokens):
            nxt = _sample_next(cur_logits, history, sampler, rng)
            if nxt in stop_ids:
                break
            new_ids.append(nxt)
            history.append(nxt)
            if len(new_ids) >= max_new_tokens:
                break
            step = torch.tensor([[nxt]], dtype=torch.long, device=device)
            out = model(step, past=past, use_cache=True, start_pos=pos)
            past, pos = out.past, pos + 1
            cur_logits = out.logits[0, -1]
        return new_ids
    finally:
        model.train(was_training)


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = 64,
                  sampler: Optional[SamplerConfig] = None, device: str = "cpu",
                  seed: int = 0) -> str:
    ids = generate_ids(model, tokenizer.encode(prompt), max_new_tokens, sampler,
                       stop_ids=(tokenizer.eos_id,), device=device, seed=seed)
    return tokenizer.decode(ids)


def stream_text(model, tokenizer, prompt: str, max_new_tokens: int = 64,
                sampler: Optional[SamplerConfig] = None, device: str = "cpu",
                seed: int = 0) -> Iterator[str]:
    """Yield decoded text chunk by chunk (token at a time)."""
    ids = tokenizer.encode(prompt)
    sampler = sampler or SamplerConfig(greedy=True)
    full_gen = generate_ids(model, ids, max_new_tokens, sampler,
                            stop_ids=(tokenizer.eos_id,), device=device, seed=seed)
    for i in range(1, len(full_gen) + 1):
        yield tokenizer.decode(full_gen[max(0, i - 1):i])


class ChatSession:
    """Multi-turn chat over the cached decoder. Memory = conversation text.

    `memory_hook` (optional) is the E46-style extension point: an object with
    `inject(prompt_ids)->prompt_ids` style adapters can be attached later
    without changing this loop. Default: none (plain in-context history).
    """

    def __init__(self, model, tokenizer, device: str = "cpu", sampler: Optional[SamplerConfig] = None,
                 max_new_tokens: int = 256, system: Optional[str] = None, memory_hook=None):
        self.model, self.tokenizer, self.device = model, tokenizer, device
        self.sampler = sampler or SamplerConfig(temperature=0.7, top_p=0.9)
        self.max_new_tokens = max_new_tokens
        self.memory_hook = memory_hook
        self.messages: List[dict] = ([{"role": "system", "content": system}] if system else [])

    def reply(self, user_text: str) -> str:
        self.messages.append({"role": "user", "content": user_text})
        prompt = render_chat(self.messages, add_generation_prompt=True)
        ids = self.tokenizer.encode(prompt)
        if self.memory_hook is not None:
            ids = self.memory_hook(ids)
        gen = generate_ids(self.model, ids, self.max_new_tokens, self.sampler,
                           stop_ids=(self.tokenizer.eos_id, 151645, 151644),
                           device=self.device)
        text = extract_assistant(self.tokenizer.decode(gen)).strip()
        self.messages.append({"role": "assistant", "content": text})
        return text

    def stream_reply(self, user_text: str) -> Iterator[str]:
        # Non-incremental cached decode under the hood; yields token chunks.
        self.messages.append({"role": "user", "content": user_text})
        prompt = render_chat(self.messages, add_generation_prompt=True)
        ids = self.tokenizer.encode(prompt)
        gen = generate_ids(self.model, ids, self.max_new_tokens, self.sampler,
                           stop_ids=(self.tokenizer.eos_id,), device=self.device)
        chunks = [self.tokenizer.decode(gen[i:i + 1]) for i in range(len(gen))]
        text = extract_assistant(self.tokenizer.decode(gen)).strip()
        self.messages.append({"role": "assistant", "content": text})
        yield from chunks
