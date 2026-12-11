"""Tokenizers + chat template for the interaction layer.

ByteTokenizer is lossless and dependency-free (used for all tests and for
repo-continuous byte-level pilots). BPE wraps a `tokenizers` Tokenizer file
(e.g. a tokenizer.json you trained yourself, or Qwen's) when one is supplied;
nothing is downloaded implicitly.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence


class ByteTokenizer:
    """Bytes 0..255 as ids 0..255, then specials. Lossless utf-8 round-trip."""

    pad_id, bos_id, eos_id, unk_id = 256, 257, 258, 259
    vocab_size = 260
    name = "byte"

    def encode(self, text: str, add_specials: bool = False) -> List[int]:
        ids = list(text.encode("utf-8", errors="replace"))
        return ([self.bos_id] + ids + [self.eos_id]) if add_specials else ids

    def decode(self, ids: Sequence[int]) -> str:
        bs = bytes(i for i in ids if 0 <= i < 256)
        return bs.decode("utf-8", errors="replace")


class BpeTokenizer:
    def __init__(self, path: str | Path):
        try:
            from tokenizers import Tokenizer
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("BpeTokenizer needs the `tokenizers` package") from e
        self.tok = Tokenizer.from_file(str(path))
        self.vocab_size = self.tok.get_vocab_size(with_added_tokens=True)
        self.pad_id = self.tok.token_to_id("<pad>") or 0
        self.bos_id = self.tok.token_to_id("<|endoftext|>") or self.pad_id
        self.eos_id = self.tok.token_to_id("<|endoftext|>") or self.pad_id
        self.unk_id = self.tok.token_to_id("<unk>") or 0
        self.name = f"bpe:{Path(path).name}"

    def encode(self, text: str, add_specials: bool = False) -> List[int]:
        return self.tok.encode(text, add_special_tokens=add_specials).ids

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids))


def load_tokenizer(spec: str = "byte"):
    if spec == "byte" or spec is None:
        return ByteTokenizer()
    return BpeTokenizer(spec)


def render_chat(messages: Sequence[dict], add_generation_prompt: bool = True) -> str:
    """Minimal ChatML rendering (the format Qwen chat models use)."""
    parts = []
    for m in messages:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def extract_assistant(text: str) -> str:
    """Trim anything after the assistant turn's end marker (for decoding)."""
    for stop in ("<|im_end|>", "<|endoftext|>"):
        if stop in text:
            text = text.split(stop)[0]
    return text


class TokenizerVocabMixin:
    """Attach the invariant vocab sizes the trainer checks."""

    @property
    def vocab(self) -> int:  # pragma: no cover - documentation aid
        return self.vocab_size
