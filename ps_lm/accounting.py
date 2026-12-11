"""Parameter / byte / FLOP accounting, and the Qwen3.5-9B reference.

Everything here is arithmetic on a config (no model needs to be built), so a
9B-scale preset can be sized on a laptop.  Formulas count matrix weights
only for FLOPs (2 per multiply-add) and say so; attention-score and norm
FLOPs are reported separately where they matter.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import PSLMConfig
from .model import layer_mixer_types

# Qwen3.5-9B language-model facts from the official model card (HF Qwen/Qwen3.5-9B):
QWEN35_9B = {
    "name": "Qwen/Qwen3.5-9B (LM only; vision encoder excluded)",
    "params_total_stated_B": 9.0,          # incl. vision encoder
    "n_layers": 32, "d_model": 4096, "d_ff": 12288, "vocab": 248320,
    "pattern": "8 x (3 GatedDeltaNet -> 1 gated attention)",
    "attn_heads_q_kv": (16, 4), "attn_head_dim": 256, "rope_dim": 64,
    "gdn_heads_qk_v": (16, 32), "gdn_head_dim": 128,
    "context_native": 262144, "tie_embeddings": None,  # card lists embed & head separately
}


def _attn_params(cfg: PSLMConfig) -> int:
    q = cfg.d_model * cfg.n_heads * cfg.head_dim
    kv = 2 * cfg.d_model * cfg.n_kv_heads * cfg.head_dim
    o = cfg.n_heads * cfg.head_dim * cfg.d_model
    gate = cfg.d_model * cfg.n_heads * cfg.head_dim if cfg.gated_attn_gate else 0
    return q + kv + o + gate


def _gdn_params(cfg: PSLMConfig) -> int:
    H, D, d = cfg.gdn_heads, cfg.gdn_head_dim, cfg.d_model
    qkv = d * 3 * H * D
    conv = 3 * H * D * cfg.gdn_conv_kernel + 3 * H * D
    beta_dt = d * H + d * H + H + H  # beta proj, dt proj, dt bias, A_log
    gate_out = d * H * D + H * D * d + H * D  # gate proj, out proj, out norm
    return qkv + conv + beta_dt + gate_out


def _mlp_persistent(cfg: PSLMConfig) -> int:
    if cfg.mode == "dense":
        return 3 * cfg.d_model * cfg.d_ff
    if cfg.mode == "lowrank":
        return 3 * cfg.rank * (cfg.d_model + cfg.d_ff)
    return 3 * (cfg.latent_dim + 1)  # z + log_gain per matrix


def _mlp_generated(cfg: PSLMConfig) -> int:
    """Factor entries touched per forward for one layer (0 for dense)."""
    if cfg.mode == "dense":
        return 3 * cfg.d_model * cfg.d_ff  # the weights themselves
    return 3 * cfg.rank * (cfg.d_model + cfg.d_ff)


def _constructor_params(cfg: PSLMConfig) -> int:
    if cfg.mode != "latent":
        return 0
    coord = 1 + 2 * cfg.constructor_fourier_bands
    in_dim = cfg.latent_dim + cfg.constructor_type_dim + cfg.constructor_layer_dim + coord
    per_net, d = 0, in_dim
    for _ in range(cfg.constructor_depth):
        per_net += d * cfg.constructor_hidden + cfg.constructor_hidden
        d = cfg.constructor_hidden
    per_net += d * cfg.rank + cfg.rank
    types = 3 * cfg.constructor_type_dim
    layers = (512 * cfg.constructor_layer_dim) if cfg.constructor_layer_dim else 0
    return 2 * per_net + types + layers


def count_params(cfg: PSLMConfig) -> dict:
    cfg.validate()
    types = layer_mixer_types(cfg)
    mixer = sum(_gdn_params(cfg) if t == "gdn" else _attn_params(cfg) for t in types)
    mlp = cfg.n_layers * _mlp_persistent(cfg)
    latents = cfg.n_layers * 3 * (cfg.latent_dim + 1) if cfg.mode == "latent" else 0
    ctor = _constructor_params(cfg)
    emb = cfg.vocab_size * cfg.d_model
    head = 0 if cfg.tie_embeddings else emb
    norms = cfg.n_layers * 2 * cfg.d_model + cfg.d_model
    mtp = (cfg.d_model + cfg.d_model * cfg.d_model) if cfg.mtp_heads else 0  # mtp norm + proj (head shared)
    total = mixer + mlp + ctor + emb + head + norms + mtp
    generated = cfg.n_layers * _mlp_generated(cfg)
    dense_equiv = total - mlp - ctor + cfg.n_layers * 3 * cfg.d_model * cfg.d_ff
    if cfg.mode == "dense":
        dense_equiv = total
    return {
        "persistent_total": total,
        "persistent_B": total / 1e9,
        "mixer": mixer, "mlp_persistent": mlp, "latents_included_in_mlp": latents,
        "constructor": ctor, "embedding": emb, "head": head, "norms_mtp": norms + mtp,
        "generated_factor_values_per_forward": generated,
        "dense_equivalent_total": dense_equiv,
        "dense_equivalent_B": dense_equiv / 1e9,
        "checkpoint_bytes_fp32": total * 4,
        "checkpoint_bytes_bf16": total * 2,
        "optimizer_bytes_adamw_fp32g_bf16compute": total * (4 + 4 + 8),  # params+grads+2 moments (approx, fp32 master)
        "n_gdn_layers": types.count("gdn"), "n_attn_layers": types.count("attn"),
    }


def flops_per_token(cfg: PSLMConfig) -> dict:
    """Rough matmul FLOPs/token (2*params_touched) + constructor amortised cost."""
    c = count_params(cfg)
    types = layer_mixer_types(cfg)
    mixer_touched = sum((_gdn_params(cfg) if t == "gdn" else _attn_params(cfg)) for t in types)
    mlp_touched = cfg.n_layers * (  # per token, low-rank path touches factors, not dense W
        3 * cfg.d_model * cfg.d_ff if cfg.mode == "dense"
        else 3 * cfg.rank * (cfg.d_model + cfg.d_ff))
    head_touched = 0 if cfg.tie_embeddings else cfg.vocab_size * cfg.d_model
    emb_touched = 0  # embedding lookup is not a matmul
    ctor_per_forward = 0
    if cfg.mode == "latent":
        # one constructor evaluation per coordinate per matrix, once per forward pass
        coords = cfg.n_layers * (2 * cfg.d_ff + cfg.d_model)
        ctor_per_forward = coords * max(1, c["constructor"]) // max(1, cfg.d_model)  # crude proxy, see note
    matmul = 2 * (mixer_touched + mlp_touched + head_touched)
    return {
        "matmul_flops_per_token": matmul,
        "lm_head_flops_per_token": 2 * head_touched,
        "training_flops_per_token_approx_6N": 6 * (mixer_touched + mlp_touched) + 2 * head_touched,
        "note": "constructor regeneration cost is per-forward, not per-token; "
                "with factor caching for decode it is paid once. For training "
                "batch B*T tokens it amortises over B*T. See design doc.",
    }


def chinchilla_tokens(cfg: PSLMConfig, ratio: float = 20.0) -> int:
    """~20 tokens/persistent-param is wrong for latent; use dense-equivalent."""
    return int(ratio * count_params(cfg)["dense_equivalent_total"])


def find_persistent_9b(target_B: float = 9.0) -> list:
    """Grid-search (d_model, layers) whose *persistent* latent size ~= target.

    Documents why '9B persistent latent' is a different beast from Qwen-9B:
    with MLP weights generated instead of stored, 9B persistent params need
    either a huge vocabulary embedding or ~150+ layers of attention.
    """
    from .config import PSLMConfig as C

    out = []
    for d in (4096, 6144, 8192):
        for L in (32, 48, 64, 96, 128, 160):
            cfg = C(vocab_size=248320, context=8192, n_layers=L, d_model=d,
                    n_heads=16, n_kv_heads=4, head_dim=d // 16, d_ff=3 * d,
                    mode="latent", rank=1024, latent_dim=32,
                    constructor_hidden=1024, constructor_depth=3,
                    constructor_layer_dim=32, constructor_fourier_bands=16,
                    mixer="hybrid", gdn_heads=16, gdn_head_dim=128, rope_dim=64, mtp_heads=1)
            try:
                c = count_params(cfg)
            except ValueError:
                continue
            out.append({"d_model": d, "n_layers": L, "persistent_B": round(c["persistent_B"], 2),
                        "dense_equiv_B": round(c["dense_equivalent_B"], 2)})
    out.sort(key=lambda r: abs(r["persistent_B"] - target_B))
    return out[:3]


def compare_to_qwen(cfg: PSLMConfig) -> dict:
    c, f = count_params(cfg), flops_per_token(cfg)
    return {
        "qwen_ref": QWEN35_9B,
        "pslm": {
            "mode": cfg.mode, "persistent_B": round(c["persistent_B"], 3),
            "dense_equivalent_B": round(c["dense_equivalent_B"], 3),
            "checkpoint_GiB_bf16": round(c["checkpoint_bytes_bf16"] / 2**30, 2),
            "generated_values_M_per_forward": round(c["generated_factor_values_per_forward"] / 1e6, 1),
            "gdn_layers": c["n_gdn_layers"], "attn_layers": c["n_attn_layers"],
            "matmul_GFLOP_per_token": round(f["matmul_flops_per_token"] / 1e9, 2),
            "suggested_chinchilla_tokens_B": round(chinchilla_tokens(cfg) / 1e9, 1),
        },
        "interpretation": (
            "Compare dense-equivalent size + FLOPs/token against Qwen-9B for capability; "
            "compare persistent/checkpoint bytes for storage efficiency. A latent win "
            "must show equal quality at equal tokens or equal FLOPs in matched runs — "
            "parameter counts alone prove nothing."
        ),
    }
