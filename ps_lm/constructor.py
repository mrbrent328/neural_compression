"""Shared coordinate constructor: (z, type, layer, coordinate) -> L/R factors.

Design notes informed by this repo and by online literature (see
docs/PSLM_9B_DESIGN.md):
  * One constructor for the WHOLE model. Its parameter count is independent
    of depth/width/rank-output size because it emits one rank-vector per
    coordinate instead of a matrix-sized output layer (repo v0/E49 idea).
  * Fourier coordinate features fight the spectral bias of coordinate MLPs
    (INR literature; SBS/NeRN 2025 warns bandwidth must scale with count).
  * Hypernetwork training is known to be unstable (HyperLoRA 2024,
    NAACL-2025 restart study): the final layer is initialised tiny, each
    matrix keeps a learned scalar gain, and the trainer exposes a separate
    constructor learning-rate multiplier + optional LR restarts.
  * During eval/generation the generated factors are cached and reused for
    every decode step (the v0 prototype regenerated them per token).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn

MATRIX_TYPES = {"gate": 0, "up": 1, "down": 2}


class SharedCoordinateConstructor(nn.Module):
    def __init__(self, *, latent_dim: int, rank: int, hidden: int, depth: int = 2,
                 type_dim: int = 32, layer_dim: int = 0, fourier_bands: int = 8,
                 n_types: int = 3, max_layers: int = 512):
        super().__init__()
        self.latent_dim = latent_dim
        self.rank = rank
        self.bands = fourier_bands
        self.layer_dim = layer_dim
        self.type_embed = nn.Embedding(n_types, type_dim)
        self.layer_embed = nn.Embedding(max_layers, layer_dim) if layer_dim else None
        coord_dim = 1 + 2 * fourier_bands
        in_dim = latent_dim + type_dim + layer_dim + coord_dim

        def make_net() -> nn.Sequential:
            layers: list[nn.Module] = []
            d = in_dim
            for _ in range(depth):
                layers += [nn.Linear(d, hidden), nn.SiLU()]
                d = hidden
            layers.append(nn.Linear(d, rank))
            net = nn.Sequential(*layers)
            nn.init.normal_(net[-1].weight, std=0.002)
            nn.init.zeros_(net[-1].bias)
            return net

        self.row_net = make_net()
        self.col_net = make_net()
        self._coord_cache: Dict[tuple, Tensor] = {}
        self.cache: Dict[tuple, Tuple[Tensor, Tensor]] = {}

    # -- coordinates ------------------------------------------------------
    def _coords(self, n: int, device, dtype) -> Tensor:
        x = torch.linspace(-1.0, 1.0, n, device=device, dtype=torch.float32).unsqueeze(1)
        feats = [x]
        for k in range(self.bands):
            f = math.pi * (2.0 ** k)
            feats += [torch.sin(f * x), torch.cos(f * x)]
        return torch.cat(feats, dim=1).to(dtype)

    def _coords_for(self, n: int, ref: Tensor) -> Tensor:
        key = (n, ref.device.type, ref.device.index, str(ref.dtype))
        if key not in self._coord_cache:
            self._coord_cache[key] = self._coords(n, ref.device, ref.dtype)
        return self._coord_cache[key]

    def _inputs(self, z: Tensor, type_id: int, layer_idx: int, n: int) -> Tensor:
        coords = self._coords_for(n, z)
        parts = [
            z.reshape(1, -1).expand(n, -1),
            self.type_embed.weight[type_id].to(z.dtype).reshape(1, -1).expand(n, -1),
        ]
        if self.layer_embed is not None:
            parts.append(
                self.layer_embed.weight[layer_idx].to(z.dtype).reshape(1, -1).expand(n, -1)
            )
        parts.append(coords)
        return torch.cat(parts, dim=1)

    # -- factors ----------------------------------------------------------
    def factors(self, z: Tensor, type_id: int, layer_idx: int,
                in_features: int, out_features: int) -> Tuple[Tensor, Tensor]:
        """Return (L, R) with L:(out,rank), R:(rank,in); W = gain * L @ R."""
        left = self.row_net(self._inputs(z, type_id, layer_idx, out_features))
        left = left / math.sqrt(max(1, self.rank))
        right = self.col_net(self._inputs(z, type_id, layer_idx, in_features)).transpose(0, 1).contiguous()
        return left, right

    def cached_factors(self, z: Tensor, type_id: int, layer_idx: int,
                       in_features: int, out_features: int, cache_key: tuple,
                       use_cache: bool) -> Tuple[Tensor, Tensor]:
        if use_cache and cache_key in self.cache:
            return self.cache[cache_key]
        fac = self.factors(z, type_id, layer_idx, in_features, out_features)
        if use_cache:
            self.cache[cache_key] = (fac[0].detach(), fac[1].detach())
        return fac

    def clear_cache(self) -> None:
        self.cache.clear()

    def generated_values(self, in_features: int, out_features: int) -> int:
        return self.rank * (in_features + out_features)


class LatentLinear(nn.Module):
    """Matrix whose only persistent state is z (+layer/type ids + one gain)."""

    def __init__(self, in_features: int, out_features: int, latent_dim: int,
                 type_id: int, layer_idx: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.type_id = int(type_id)
        self.layer_idx = int(layer_idx)
        self.z = nn.Parameter(torch.randn(latent_dim) * 1.0)  # ~N(0,1): comparable to coord features (was 0.02 -> z.grad ~1e-18, dead branch)
        self.log_gain = nn.Parameter(torch.zeros(()))

    def forward(self, x: Tensor, constructor: SharedCoordinateConstructor,
                use_cache: bool = False) -> Tensor:
        from torch.nn import functional as F

        L, R = constructor.cached_factors(
            self.z, self.type_id, self.layer_idx, self.in_features,
            self.out_features, cache_key=(self.layer_idx, self.type_id), use_cache=use_cache,
        )
        return F.linear(F.linear(x, R), L) * self.log_gain.exp()

    @torch.no_grad()
    def materialize_weight(self, constructor: SharedCoordinateConstructor) -> Tensor:
        L, R = constructor.factors(self.z, self.type_id, self.layer_idx,
                                   self.in_features, self.out_features)
        return (L @ R) * self.log_gain.exp()


class LowRankLinear(nn.Module):
    """Direct per-matrix learned factors (the strongest repo control)."""

    def __init__(self, in_features: int, out_features: int, rank: int):
        super().__init__()
        from torch.nn import functional as F  # noqa: F401 (kept local for clarity)

        self.in_features, self.out_features = in_features, out_features
        self.rank = min(rank, in_features, out_features)
        self.R = nn.Parameter(torch.empty(self.rank, in_features))
        self.L = nn.Parameter(torch.empty(out_features, self.rank))
        nn.init.kaiming_uniform_(self.R, a=math.sqrt(5))
        nn.init.normal_(self.L, std=0.02 / math.sqrt(max(1, self.rank)))

    def forward(self, x: Tensor) -> Tensor:
        from torch.nn import functional as F

        return F.linear(F.linear(x, self.R), self.L)

    @torch.no_grad()
    def materialize_weight(self) -> Tensor:
        return self.L @ self.R
