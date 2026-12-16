"""PS-LM decoder: conventional transformer shell, experimental MLP core.

Modes (identical shell, only MLP parameterisation changes):
  dense     conventional SwiGLU matrices
  lowrank   per-matrix learned L/R factors (direct control)
  latent    tiny z per matrix + ONE shared coordinate constructor (ours)

Mixers:
  full      every layer is GQA softmax attention (+RoPE, optional out-gate)
  hybrid    3 Gated-DeltaNet : 1 gated attention, repeating (Qwen3.5-style
            ratio). The GDN below is a *reference* sequential implementation:
            correct and testable, but O(T) Python steps. Real training at
            scale needs a chunkwise/Fused kernel (e.g. flash-linear-attention);
            the trainer warns loudly if you ask for hybrid without one.

Cache: forward(use_cache=True) returns per-layer state (KV for attention,
recurrent matrix + conv buffer for GDN) so decoding is one token per step
with latent factors generated once (cached in eval mode).
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import PSLMConfig
from .constructor import LatentLinear, LowRankLinear, SharedCoordinateConstructor


@dataclass
class ModelOutput:
    logits: Tensor
    loss: Optional[Tensor] = None
    aux_loss: Optional[Tensor] = None
    past: Optional[list] = None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        n = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return n.to(x.dtype) * self.weight


def _rope_tables(seq_len: int, head_dim: int, rope_dim: int, theta: float,
                 start_pos: int, device, dtype):
    rd = rope_dim or head_dim
    inv = 1.0 / (theta ** (torch.arange(0, rd, 2, device=device, dtype=torch.float32) / rd))
    pos = torch.arange(start_pos, start_pos + seq_len, device=device, dtype=torch.float32)
    f = torch.outer(pos, inv)
    return f.cos().to(dtype)[None, None], f.sin().to(dtype)[None, None], rd


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor, rope_dim: int) -> Tensor:
    rd = rope_dim
    a, b = x[..., : rd // 2], x[..., rd // 2: rd]
    rot = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)
    if x.shape[-1] > rd:
        rot = torch.cat((rot, x[..., rd:]), dim=-1)
    return rot


class Attention(nn.Module):
    """GQA softmax attention with RoPE and optional sigmoid output gate."""

    def __init__(self, cfg: PSLMConfig):
        super().__init__()
        self.cfg = cfg
        self.n_h, self.n_kv, self.hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.q = nn.Linear(cfg.d_model, self.n_h * self.hd, bias=False)
        self.k = nn.Linear(cfg.d_model, self.n_kv * self.hd, bias=False)
        self.v = nn.Linear(cfg.d_model, self.n_kv * self.hd, bias=False)
        self.o = nn.Linear(self.n_h * self.hd, cfg.d_model, bias=False)
        self.gate = nn.Linear(cfg.d_model, self.n_h * self.hd, bias=False) if cfg.gated_attn_gate else None

    def forward(self, x: Tensor, past=None, start_pos: int = 0):
        b, t, _ = x.shape
        q = self.q(x).view(b, t, self.n_h, self.hd).transpose(1, 2)
        k = self.k(x).view(b, t, self.n_kv, self.hd).transpose(1, 2)
        v = self.v(x).view(b, t, self.n_kv, self.hd).transpose(1, 2)
        cos, sin, rd = _rope_tables(t, self.hd, self.cfg.rope_dim, self.cfg.rope_theta,
                                    start_pos, x.device, x.dtype)
        q, k = apply_rope(q, cos, sin, rd), apply_rope(k, cos, sin, rd)
        if past is not None and past.get("k") is not None:
            k = torch.cat((past["k"], k), dim=2)
            v = torch.cat((past["v"], v), dim=2)
        kk, vv = (k, v)
        if self.n_kv != self.n_h:
            r = self.n_h // self.n_kv
            kk = k.repeat_interleave(r, dim=1)
            vv = v.repeat_interleave(r, dim=1)
        y = F.scaled_dot_product_attention(q, kk, vv, is_causal=(past is None))
        y = y.transpose(1, 2).contiguous().view(b, t, self.n_h * self.hd)
        if self.gate is not None:
            y = y * torch.sigmoid(self.gate(x))
        new_past = {"k": k, "v": v} if past is not None or True else None
        return self.o(y), new_past


class GatedDeltaNet(nn.Module):
    """Reference gated delta-rule recurrent mixer (see module docstring).

    Recurrence per step (S: (d_k, d_v) associative memory):
        S <- alpha * S ;  r = v - k @ S ;  S <- S + beta * k (x) r ;  o = q @ S
    q,k are L2-normalised; alpha (forget) and beta (write) are per-head
    data-dependent gates. A short depthwise causal conv (kernel K) on QKV
    mirrors the Qwen/GDN block. State = (S, conv buffer of last K-1 QKV).
    """

    def __init__(self, cfg: PSLMConfig):
        super().__init__()
        self.cfg = cfg
        self.H, self.D = cfg.gdn_heads, cfg.gdn_head_dim
        d = cfg.d_model
        self.qkv = nn.Linear(d, 3 * self.H * self.D, bias=False)
        self.conv_w = nn.Parameter(torch.empty(3 * self.H * self.D, 1, cfg.gdn_conv_kernel))
        nn.init.kaiming_uniform_(self.conv_w.view(3 * self.H * self.D, cfg.gdn_conv_kernel), a=math.sqrt(5))
        self.conv_b = nn.Parameter(torch.zeros(3 * self.H * self.D))
        self.beta_proj = nn.Linear(d, self.H, bias=False)
        self.dt_proj = nn.Linear(d, self.H, bias=True)
        self.A_log = nn.Parameter(torch.log(torch.rand(self.H) + 0.5))
        self.gate_proj = nn.Linear(d, self.H * self.D, bias=False)
        self.out_norm = RMSNorm(self.H * self.D, cfg.norm_eps)
        self.out = nn.Linear(self.H * self.D, d, bias=False)
        self.K = cfg.gdn_conv_kernel

    def _initial_state(self, b: int, device, dtype):
        S = torch.zeros(b, self.H, self.D, self.D, device=device, dtype=dtype)
        buf = torch.zeros(b, 3 * self.H * self.D, self.K - 1, device=device, dtype=dtype)
        return S, buf

    def forward(self, x: Tensor, past=None, start_pos: int = 0):
        b, t, _ = x.shape
        if past is not None and past.get("gdn_S") is not None:
            S, buf = past["gdn_S"], past["gdn_buf"]
        else:
            S, buf = self._initial_state(b, x.device, x.dtype)
        qkv_all = self.qkv(x)                                   # (b,t,C)
        beta_all = torch.sigmoid(self.beta_proj(x))             # (b,t,H)
        dt_all = F.softplus(self.dt_proj(x))                    # (b,t,H)
        gate_all = self.gate_proj(x)
        alpha_all = torch.exp(-dt_all * torch.exp(self.A_log)[None, None, :]).clamp(max=1.0)
        outs = []
        w = self.conv_w[:, 0, :]                                # (C,K), K oldest..newest
        scale = 1.0 / math.sqrt(self.D)
        for ti in range(t):
            cur = qkv_all[:, ti, :]                             # (b,C)
            buf = torch.cat((buf, cur.unsqueeze(-1)), dim=-1)  # (b,C,K) rolling
            convd = (buf * w[None, :, :]).sum(-1) + self.conv_b  # (b,C)
            buf = buf[:, :, 1:]                                 # keep last K-1 for next step
            convd = F.silu(convd)
            q, k, v = convd.chunk(3, dim=-1)
            q = q.view(b, self.H, self.D); k = k.view(b, self.H, self.D); v = v.view(b, self.H, self.D)
            q = F.normalize(q.float(), dim=-1).to(x.dtype)
            k = F.normalize(k.float(), dim=-1).to(x.dtype)
            alpha = alpha_all[:, ti, :].to(x.dtype)             # (b,H)
            beta = beta_all[:, ti, :].to(x.dtype)
            S = S * alpha[:, :, None, None]
            pred = torch.einsum("bhd,bhde->bhe", k, S)
            r = v - pred
            S = S + beta[:, :, None, None] * torch.einsum("bhd,bhe->bhde", k, r)
            o = torch.einsum("bhd,bhde->bhe", q * scale, S)     # (b,H,D)
            outs.append(o.reshape(b, self.H * self.D))
        y = torch.stack(outs, dim=1)                            # (b,t,H*D)
        y = self.out_norm(y) * torch.sigmoid(gate_all)
        new_past = {"gdn_S": S, "gdn_buf": buf}
        return self.out(y), new_past


class SwiGLU(nn.Module):
    def __init__(self, cfg: PSLMConfig, layer_idx: int):
        super().__init__()
        self.mode = cfg.mode
        if cfg.mode == "dense":
            self.gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        elif cfg.mode == "lowrank":
            self.gate = LowRankLinear(cfg.d_model, cfg.d_ff, cfg.rank)
            self.up = LowRankLinear(cfg.d_model, cfg.d_ff, cfg.rank)
            self.down = LowRankLinear(cfg.d_ff, cfg.d_model, cfg.rank)
        else:
            self.gate = LatentLinear(cfg.d_model, cfg.d_ff, cfg.latent_dim, 0, layer_idx)
            self.up = LatentLinear(cfg.d_model, cfg.d_ff, cfg.latent_dim, 1, layer_idx)
            self.down = LatentLinear(cfg.d_ff, cfg.d_model, cfg.latent_dim, 2, layer_idx)

    def forward(self, x: Tensor, constructor=None, use_cache: bool = False) -> Tensor:
        if self.mode == "latent":
            g = self.gate(x, constructor, use_cache)
            u = self.up(x, constructor, use_cache)
            return self.down(F.silu(g) * u, constructor, use_cache)
        return self.down(F.silu(self.gate(x)) * self.up(x))

    @torch.no_grad()
    def materialize(self, constructor=None) -> dict:
        out = {}
        for name in ("gate", "up", "down"):
            mod = getattr(self, name)
            if self.mode == "dense":
                out[name] = mod.weight.detach().clone()
            elif self.mode == "lowrank":
                out[name] = mod.materialize_weight().clone()
            else:
                out[name] = mod.materialize_weight(constructor).clone()
        return out


class Block(nn.Module):
    def __init__(self, cfg: PSLMConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.is_gdn = cfg.mixer == "hybrid" and (layer_idx % 4 != 3)
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mixer = GatedDeltaNet(cfg) if self.is_gdn else Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg, layer_idx)

    def forward(self, x: Tensor, constructor=None, past=None, start_pos: int = 0,
                use_cache: bool = False, want_past: bool = False):
        h = self.norm1(x)
        y, new_past = self.mixer(h, past=past if want_past else None, start_pos=start_pos)
        x = x + y
        x = x + self.mlp(self.norm2(x), constructor, use_cache)
        return x, (new_past if want_past else None)


class PSLM(nn.Module):
    def __init__(self, cfg: PSLMConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self.constructor: Optional[SharedCoordinateConstructor] = None
        if cfg.mode == "latent":
            self.constructor = SharedCoordinateConstructor(
                latent_dim=cfg.latent_dim, rank=cfg.rank,
                hidden=cfg.constructor_hidden, depth=cfg.constructor_depth,
                type_dim=cfg.constructor_type_dim, layer_dim=cfg.constructor_layer_dim,
                fourier_bands=cfg.constructor_fourier_bands, max_layers=max(512, cfg.n_layers),
            )
        self.mtp_norm = RMSNorm(cfg.d_model, cfg.norm_eps) if cfg.mtp_heads else None
        self.mtp_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False) if cfg.mtp_heads else None
        self.apply(self._init_weights)
        if self.constructor is not None:
            for net in (self.constructor.row_net, self.constructor.col_net):
                nn.init.normal_(net[-1].weight, std=0.002)
                nn.init.zeros_(net[-1].bias)
            if cfg.constructor_seed is not None:
                # Re-draw ONLY the constructor init from an isolated seed.
                # Done after apply() (which would otherwise overwrite it
                # with the shell's RNG stream); shell/z inits unaffected.
                torch.manual_seed(cfg.constructor_seed)
                self.constructor.apply(self._init_weights)
                for net in (self.constructor.row_net, self.constructor.col_net):
                    nn.init.normal_(net[-1].weight, std=0.002)
                    nn.init.zeros_(net[-1].bias)
            self._calibrate_constructor(target_rms=cfg.constructor_target_rms)
            if cfg.freeze_constructor:
                for p_ in self.constructor.parameters():
                    p_.requires_grad_(False)
        if cfg.mixer == "hybrid":
            warnings.warn("hybrid mixer uses the O(T) reference GatedDeltaNet; "
                          "use a fused chunkwise kernel for real training.", stacklevel=2)

    def _calibrate_constructor(self, target_rms: float = 0.02) -> None:
        """Proper fan-in init for constructor + output calibration.

        The blanket _init_weights std=0.02 on every Linear plus a 0.002
        final layer made generated factors ~1e-5 RMS and z.grad ~1e-18:
        the latent MLP branch was dead in all pre-fix runs. Here hidden
        layers get kaiming init, embeddings get 0.5 scale, and the final
        layers are rescaled so RMS(L@R) ~= target_rms (dense init scale)
        for probe latents z~N(0,1). Deterministic given construction RNG.
        """
        ctor = self.constructor
        assert ctor is not None
        with torch.no_grad():
            nn.init.normal_(ctor.type_embed.weight, std=0.5)
            if ctor.layer_embed is not None:
                nn.init.normal_(ctor.layer_embed.weight, std=0.5)
            for net in (ctor.row_net, ctor.col_net):
                for lyr in net:
                    if isinstance(lyr, nn.Linear) and lyr is not net[-1]:
                        nn.init.kaiming_normal_(lyr.weight, nonlinearity="linear")
                        nn.init.zeros_(lyr.bias)
            # calibrate final-layer scale so RMS(L@R) ~= target_rms
            probes = []
            gen = torch.Generator().manual_seed(20261216)
            for layer_idx in (0, min(1, self.cfg.n_layers - 1)):
                for kind in range(3):
                    z = torch.randn(self.cfg.latent_dim, generator=gen)
                    L, R = ctor.factors(z, kind, layer_idx, self.cfg.d_model, self.cfg.d_ff)
                    probes.append(float((L @ R).pow(2).mean().sqrt()))
            rms = sum(probes) / len(probes)
            if rms > 0:
                scale = (target_rms / rms) ** 0.5  # applied to BOTH final layers (rule for gate/up/down all use row+col)
                ctor.row_net[-1].weight.mul_(scale)
                ctor.col_net[-1].weight.mul_(scale)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None and m.bias.shape == m.weight.shape[:1]:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def train(self, mode: bool = True):
        # Weights are about to change / have changed: cached factors are stale.
        self.clear_factor_cache()
        return super().train(mode)

    def clear_factor_cache(self) -> None:
        if self.constructor is not None:
            self.constructor.clear_cache()

    @property
    def _use_factor_cache(self) -> bool:
        return (not self.training) and self.constructor is not None

    def forward(self, input_ids: Tensor, labels: Optional[Tensor] = None,
                past: Optional[list] = None, use_cache: bool = False,
                start_pos: int = 0) -> ModelOutput:
        want_past = use_cache or past is not None
        if want_past and past is None:
            past = [None] * len(self.blocks)
        x = self.embed(input_ids)
        new_past = [] if want_past else None
        for i, blk in enumerate(self.blocks):
            x, lp = blk(x, self.constructor, past=(past[i] if want_past else None),
                        start_pos=start_pos, use_cache=self._use_factor_cache,
                        want_past=want_past)
            if want_past:
                new_past.append(lp)
        h = self.norm(x)
        logits = self.lm_head(h)
        loss = aux_loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
            if self.cfg.mtp_heads and labels.shape[1] > 1:
                mh = self.mtp_proj(self.mtp_norm(h[:, :-1]))
                mlogits = self.lm_head(mh)
                aux_loss = F.cross_entropy(mlogits.reshape(-1, mlogits.size(-1)),
                                           labels[:, 1:].reshape(-1))
        return ModelOutput(logits=logits, loss=loss, aux_loss=aux_loss, past=new_past)

    # -- accounting helpers -------------------------------------------------
    def parameter_breakdown(self) -> dict:
        out = {"total": 0, "attention_mixer": 0, "mlp": 0, "latents": 0,
               "constructor": 0, "embeddings_norms_head": 0}
        for name, p in self.named_parameters():
            n = p.numel()
            out["total"] += n
            if ".constructor." in name or name.startswith("constructor."):
                out["constructor"] += n
            elif name.endswith(".z") or name.endswith(".log_gain"):
                out["latents"] += n
            elif ".mlp." in name:
                out["mlp"] += n
            elif ".mixer." in name:
                out["attention_mixer"] += n
            else:
                out["embeddings_norms_head"] += n
        return out

    @torch.no_grad()
    def materialize_dense_state(self) -> dict:
        """Dense-equivalent state dict (same shell, dense SwiGLU weights)."""
        sd = {}
        dense_weights = {}
        for li, blk in enumerate(self.blocks):
            for k, v in blk.mlp.materialize(self.constructor).items():
                dense_weights[f"blocks.{li}.mlp.{k}.weight"] = v
        own = self.state_dict()
        skip_prefixes = ("constructor.",)
        for k, v in own.items():
            if k in dense_weights:
                sd[k] = dense_weights[k]
            elif any(k.startswith(p) for p in skip_prefixes):
                continue
            elif ".mlp.gate." in k or ".mlp.up." in k or ".mlp.down." in k:
                continue  # replaced by materialised dense weights above
            else:
                sd[k] = v.detach().clone()
        sd.update(dense_weights)  # lowrank/latent originals have no `.weight` keys to match
        return sd


def layer_mixer_types(cfg: PSLMConfig) -> list:
    return ["gdn" if (cfg.mixer == "hybrid" and i % 4 != 3) else "attn"
            for i in range(cfg.n_layers)]
