"""Training/eval data: E49-format uint32 token bins + plain text fallback.

Bin format is exactly the repo's E49 one: little-endian uint32 token ids in
train.bin / validation.bin / test.bin. Text fallback treats a file as bytes
(byte tokenizer) or utf-8 text tokenised by a supplied tokenizer.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_token_bin(path: str | Path, ids) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(ids, dtype="<u4").tofile(p)
    return p


class TokenArray:
    """A flat token sequence with random-window batching."""

    def __init__(self, ids: np.ndarray):
        self.ids = np.asarray(ids)
        if self.ids.ndim != 1:
            raise ValueError("token array must be 1-D")

    def __len__(self) -> int:
        return int(self.ids.shape[0])

    def batch(self, batch_size: int, context: int, rng: np.random.Generator,
              device: str = "cpu"):
        if len(self) <= context + 1:
            raise ValueError(f"only {len(self)} tokens for context {context}")
        starts = rng.integers(0, len(self) - context - 1, size=batch_size)
        x = np.stack([self.ids[s:s + context] for s in starts]).astype(np.int64)
        y = np.stack([self.ids[s + 1:s + context + 1] for s in starts]).astype(np.int64)
        return (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device))

    @classmethod
    def from_bin(cls, path: str | Path) -> "TokenArray":
        p = Path(path)
        return cls(np.memmap(p, dtype="<u4", mode="r"))

    @classmethod
    def from_text_file(cls, path: str | Path, tokenizer=None) -> "TokenArray":
        raw = Path(path).read_bytes()
        if tokenizer is None or tokenizer.name == "byte":
            ids = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
        else:
            ids = np.asarray(tokenizer.encode(raw.decode("utf-8", errors="replace")), dtype=np.int64)
        return cls(ids)

    def sliding_windows(self, context: int, stride: int):
        """Yield (x, y) windows scoring each target token exactly once."""
        n = len(self)
        for start in range(0, max(1, n - context), stride):
            seg = np.asarray(self.ids[start:start + context + 1]).astype(np.int64)
            if len(seg) < 2:
                break
            yield torch.from_numpy(seg[:-1][None]), torch.from_numpy(seg[1:][None])


def load_split(data_dir: str | Path, context: int, tokenizer=None):
    """Prefer train.bin/validation.bin bins; fall back to train.txt/val.txt."""
    d = Path(data_dir)
    if (d / "train.bin").exists():
        train = TokenArray.from_bin(d / "train.bin")
        val = TokenArray.from_bin(d / "validation.bin") if (d / "validation.bin").exists() else train
        return train, val, {"format": "bin", "dir": str(d)}
    if (d / "train.txt").exists():
        train = TokenArray.from_text_file(d / "train.txt", tokenizer)
        val = TokenArray.from_text_file(d / "validation.bin" if False else d / "val.txt", tokenizer) \
            if (d / "val.txt").exists() else train
        return train, val, {"format": "text", "dir": str(d)}
    raise FileNotFoundError(f"no train.bin or train.txt under {data_dir}")
