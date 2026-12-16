"""Configuration and presets for the Persistent-Structure LM (PS-LM).

Core hypothesis (from this repo's E47/E49 lineage): replace each SwiGLU MLP
matrix with a tiny per-matrix latent code ``z`` interpreted by ONE shared
coordinate constructor that generates low-rank factors on demand.  Attention,
embeddings, norms and the residual stream stay conventional so the matched
controls (dense / direct low-rank / latent) differ in exactly one variable.

Counting convention (important, see accounting.py):
  * *persistent* parameters = tensors stored in the checkpoint / optimizer.
  * *generated* values      = factor entries materialised per forward pass.
  * *dense-equivalent* size = size if every MLP matrix were dense.
A latent 9B-class model is "9B dense-equivalent" while persisting far fewer
tensors.  Conflating the two is the easiest way to overclaim.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict


@dataclass
class PSLMConfig:
    vocab_size: int = 32768
    context: int = 1024            # max sequence length the model will run
    n_layers: int = 8
    d_model: int = 512
    n_heads: int = 8                # query heads (full/gated attention)
    n_kv_heads: int = 2             # GQA KV heads
    head_dim: int = 64              # explicit: Q projection = n_heads*head_dim
    d_ff: int = 1408
    mode: str = "latent"            # dense | lowrank | latent
    rank: int = 128                 # low-rank bottleneck for lowrank/latent MLPs
    latent_dim: int = 16            # z dimension (latent mode)
    constructor_hidden: int = 256
    constructor_depth: int = 2
    constructor_type_dim: int = 32
    constructor_layer_dim: int = 0  # >0 adds a shared layer embedding to constructor inputs
    constructor_fourier_bands: int = 8
    freeze_constructor: bool = False  # ablation: random-init constructor, never trained
    constructor_seed: int | None = None  # if set, constructor init draw is isolated to this seed (shell/z inits unchanged)
    constructor_target_rms: float = 0.02  # init RMS(L@R) calibration target (dead branch was ~0; 0.02 = dense init)
    mixer: str = "full"             # full | hybrid (3 GatedDeltaNet : 1 gated attention)
    gdn_heads: int = 8
    gdn_head_dim: int = 64
    gdn_conv_kernel: int = 4
    rope_theta: float = 10000.0
    rope_dim: int = 0               # 0 -> head_dim (full rotation); <head_dim = partial RoPE (Qwen3.5 uses 64 of 256)
    norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_embeddings: bool = False
    mtp_heads: int = 0              # auxiliary multi-token-prediction heads (0/1)
    gated_attn_gate: bool = True    # sigmoid output gate on attention (Qwen-style)

    def validate(self) -> None:
        if self.mode not in {"dense", "lowrank", "latent"}:
            raise ValueError(f"bad mode {self.mode!r}")
        if self.mixer not in {"full", "hybrid"}:
            raise ValueError(f"bad mixer {self.mixer!r}")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be a multiple of n_kv_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        if self.rope_dim and self.rope_dim > self.head_dim:
            raise ValueError("rope_dim > head_dim")
        if self.rank > min(self.d_model, self.d_ff):
            raise ValueError("rank must be <= min(d_model, d_ff)")
        if self.n_layers < 1 or self.context < 2 or self.vocab_size < 2:
            raise ValueError("invalid sizes")
        if self.mixer == "hybrid" and self.n_layers < 4:
            raise ValueError("hybrid mixer needs >= 4 layers for the 3:1 pattern")

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "PSLMConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


def tiny_config(mode: str = "latent") -> PSLMConfig:
    """Repo-continuous tiny scale (byte-level, CPU-testable)."""
    return PSLMConfig(
        vocab_size=260, context=256, n_layers=2, d_model=128, n_heads=4,
        n_kv_heads=4, head_dim=32, d_ff=512, mode=mode, rank=32,
        latent_dim=8, constructor_hidden=128, constructor_type_dim=16,
        constructor_fourier_bands=8, mixer="full", tie_embeddings=True,
    )


def research_small_config(mode: str = "latent") -> PSLMConfig:
    """Single-GPU matched-pilot scale (the next real experiment size)."""
    return PSLMConfig(
        vocab_size=32768, context=1024, n_layers=8, d_model=512, n_heads=8,
        n_kv_heads=2, head_dim=64, d_ff=1408, mode=mode, rank=128,
        latent_dim=16, constructor_hidden=256, constructor_type_dim=32,
        constructor_layer_dim=32, constructor_fourier_bands=12,
        mixer="full", tie_embeddings=True,
    )


def ps9b_equivalent_config(mode: str = "latent") -> PSLMConfig:
    """Text-only LM geometry matched to Qwen3.5-9B's language model.

    Qwen3.5-9B (model card): 32 layers, hidden 4096, intermediate 12288,
    vocab 248320 (padded), 16 Q / 4 KV heads of dim 256 with RoPE dim 64,
    3:1 GatedDeltaNet : gated-attention hybrid, 262144 native context.
    We deliberately do NOT copy its vision encoder, its 262k context, or its
    training data/compute; this preset matches LM geometry only so that
    parameter/FLOP accounting is comparable.  Rank/z are the experimental
    variables (defaults: rank 1024 of 12288, z 32; sweep both).
    """
    return PSLMConfig(
        vocab_size=248320, context=8192, n_layers=32, d_model=4096,
        n_heads=16, n_kv_heads=4, head_dim=256, d_ff=12288, mode=mode,
        rank=1024, latent_dim=32, constructor_hidden=1024, constructor_depth=3,
        constructor_type_dim=32, constructor_layer_dim=32,
        constructor_fourier_bands=16, mixer="hybrid", gdn_heads=16,
        gdn_head_dim=128, rope_theta=10000.0, rope_dim=64,
        tie_embeddings=False, mtp_heads=1,
    )


PRESETS = {
    "tiny": tiny_config,
    "research_small": research_small_config,
    "ps9b_equiv": ps9b_equivalent_config,
}


def get_preset(name: str, mode: str | None = None) -> PSLMConfig:
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; choices: {sorted(PRESETS)}")
    cfg = PRESETS[name]()
    if mode:
        cfg.mode = mode
    cfg.validate()
    return cfg
