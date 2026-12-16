"""Stage-1 matched pilot runner: dense vs lowrank vs latent, curve-first.

Design (docs/RUN_QUEUE.md + docs/PSLM_9B_DESIGN.md §4):
  * equal-token arms, same data order per seed across modes (trainer seeds
    its sampler from the run seed, so modes see identical batch sequences);
  * primary comparison is the validation-loss-vs-tokens CURVE (interpolated
    at common token fractions), not just final loss — the repo's 500-step
    vs 5,000-step reversal is exactly a curve-crossing phenomenon;
  * pre-registered decision thresholds applied mechanically at the end:
      latent within 0.02 nats of low-rank at 100% tokens (mean over seeds)
        -> proceed to stage-2 sweep
      latent >0.05 nats behind -> stop/pivot (see design doc Plan B)
      in between -> inconclusive; report, do not tune on test
  * throughput overhead of latent vs low-rank measured from the same runs.

Tiers:
  tiny            byte-level CPU pilot (needs --text-file; ~10-18k tok/s)
  research_small  41M dense-equiv; needs --data-dir 32k-vocab bins (E49
                  builder) — refuses byte text to avoid silent vocab waste.

Smoke mode exists for plumbing tests only (trainer --smoke, 2 steps).
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .train import TrainConfig, train

TIERS = {
    "tiny": {"preset": "tiny", "batch_size": 16, "grad_accum": 1, "context": 256},
    "research_small": {"preset": "research_small", "batch_size": 8, "grad_accum": 2, "context": 1024, "vocab_size": 32000},
}

DECISION = {"proceed_within_nats": 0.02, "stop_behind_nats": 0.05,
            "fractions": [0.25, 0.5, 0.75, 1.0]}


@dataclass
class PilotConfig:
    tier: str = "tiny"
    modes: tuple = ("dense", "lowrank", "latent")
    seeds: tuple = (1337, 2027)
    tokens: int = 20_000_000
    data_dir: str | None = None
    text_file: str | None = None
    tokenizer: str = "byte"
    output_dir: str = "runs/ps_lm_pilot"
    device: str = "auto"
    bf16: bool = False
    constructor_lr_mult: float = 1.0
    rank: int | None = None
    latent_dim: int | None = None
    freeze_constructor: bool = False
    constructor_seed: int | None = None
    target_rms: float | None = None
    d_model: int | None = None
    d_ff: int | None = None
    n_heads: int | None = None
    fourier_bands: int | None = None
    smoke: bool = False


def _steps_for_tokens(tc_tier: dict, tokens: int) -> int:
    per_step = tc_tier["batch_size"] * tc_tier["context"] * tc_tier["grad_accum"]
    return max(10, tokens // per_step)


def _interp_curve(history: list[dict], fraction: float, total_tokens: int):
    """Validation loss at fraction*total_tokens, linear in log-tokens."""
    import math

    target = fraction * total_tokens
    pts = [(h["tokens_seen"], h["val_loss"]) for h in history]
    if not pts:
        return None
    if target <= pts[0][0]:
        return pts[0][1]
    for (t0, l0), (t1, l1) in zip(pts, pts[1:]):
        if t0 <= target <= t1:
            if t1 == t0:
                return l1
            w = (math.log(target) - math.log(max(t0, 1))) / (math.log(t1) - math.log(max(t0, 1)))
            return l0 + w * (l1 - l0)
    return pts[-1][1]


def analyse(runs: list[dict], total_tokens: int) -> dict:
    """runs: [{mode, seed, history, wall_seconds, tokens_seen}]"""
    by_mode = {}
    for r in runs:
        for frac in DECISION["fractions"]:
            v = _interp_curve(r["history"], frac, total_tokens)
            by_mode.setdefault(r["mode"], {}).setdefault(str(frac), []).append(v)
    means = {}
    for mode, fracs in by_mode.items():
        means[mode] = {f: (sum(v for v in vals if v is not None) / max(1, sum(1 for v in vals if v is not None)))
                       for f, vals in fracs.items()}
    # paired per-seed diffs at final fraction (latent - lowrank)
    diffs = {}
    seeds = sorted({r["seed"] for r in runs})
    for s in seeds:
        lat = next((r for r in runs if r["mode"] == "latent" and r["seed"] == s), None)
        low = next((r for r in runs if r["mode"] == "lowrank" and r["seed"] == s), None)
        if lat and low:
            diffs[s] = _interp_curve(lat["history"], 1.0, total_tokens) - _interp_curve(low["history"], 1.0, total_tokens)
    mean_diff = sum(diffs.values()) / len(diffs) if diffs else None

    def tok_s(mode):
        rs = [r for r in runs if r["mode"] == mode]
        return (sum(r["tokens_seen"] for r in rs) / sum(r["wall_seconds"] for r in rs)) if rs else None

    overhead = None
    if tok_s("latent") and tok_s("lowrank"):
        overhead = 100.0 * (tok_s("lowrank") / tok_s("latent") - 1.0)
    if mean_diff is None:
        verdict = "INCONCLUSIVE (missing latent/lowrank pair)"
    elif mean_diff <= DECISION["proceed_within_nats"]:
        verdict = "PROCEED to stage-2 sweep (latent within threshold at equal tokens)"
    elif mean_diff > DECISION["stop_behind_nats"]:
        verdict = "STOP/PIVOT (latent behind low-rank beyond threshold; see Plan B in design doc)"
    else:
        verdict = "INCONCLUSIVE (between thresholds; report curves, do not tune on test)"
    return {
        "val_loss_means_at_fractions": means,
        "paired_latent_minus_lowrank_final": {str(k): v for k, v in diffs.items()},
        "mean_paired_diff_final": mean_diff,
        "throughput_tok_s": {m: tok_s(m) for m in by_mode},
        "latent_throughput_overhead_pct_vs_lowrank": overhead,
        "decision_thresholds": DECISION,
        "verdict": verdict,
    }


def run_pilot(pc: PilotConfig) -> dict:
    if pc.tier not in TIERS:
        raise ValueError(f"unknown tier {pc.tier!r}; choices {sorted(TIERS)}")
    tier = TIERS[pc.tier]
    if not pc.smoke:
        if pc.tier == "research_small" and pc.text_file and pc.tokenizer == "byte":
            raise SystemExit("research_small needs 32k-vocab token bins via --data-dir "
                             "(see experiments/e49_download_fineweb.py); byte text would "
                             "train only ids <260 of a 32768 embedding.")
        if not pc.data_dir and not pc.text_file:
            raise SystemExit("pilot needs --data-dir (bins) or --text-file (tiny tier)")
    steps = _steps_for_tokens(tier, pc.tokens)
    runs = []
    for mode in pc.modes:
        for seed in pc.seeds:
            tc = TrainConfig(
                preset=tier["preset"], mode=mode, data_dir=pc.data_dir,
                text_file=pc.text_file, tokenizer=pc.tokenizer,
                output_dir=pc.output_dir, steps=steps,
                batch_size=tier["batch_size"], grad_accum=tier["grad_accum"],
                context=tier["context"], vocab_size=tier.get("vocab_size"), rank=pc.rank, latent_dim=pc.latent_dim, freeze_constructor=pc.freeze_constructor, constructor_seed=pc.constructor_seed, constructor_target_rms=pc.target_rms, constructor_fourier_bands=pc.fourier_bands, d_model=pc.d_model, d_ff=pc.d_ff, n_heads=pc.n_heads, seed=seed,
                eval_every=max(1, steps // 20), log_every=max(1, steps // 20),
                eval_batches=8, device=pc.device, bf16=pc.bf16,
                constructor_lr_mult=pc.constructor_lr_mult, smoke=pc.smoke,
            )
            t0 = time.time()
            summary = train(tc)
            wall = time.time() - t0
            hist = summary["history"]
            runs.append({
                "mode": mode, "seed": seed, "steps": steps if not pc.smoke else 2,
                "tokens_seen": hist[-1]["tokens_seen"] if hist else 0,
                "wall_seconds": wall, "history": hist,
                "best_val": summary.get("best_val"),
                "persistent_total": summary["counts"]["persistent_total"],
                "dense_equivalent_total": summary["counts"]["dense_equivalent_total"],
                "output_dir": summary["output_dir"],
            })
            print(f"[{mode} seed={seed}] done wall={wall:.0f}s "
                  f"best_val={summary.get('best_val')}", flush=True)
    total_tokens = pc.tokens if not pc.smoke else max((r["tokens_seen"] for r in runs), default=0)
    result = {
        "pilot": {"tier": pc.tier, "modes": list(pc.modes), "seeds": list(pc.seeds),
                  "tokens_per_run": pc.tokens, "smoke": pc.smoke,
                  "data_dir": pc.data_dir, "text_file": pc.text_file},
        "runs": runs,
        "analysis": analyse(runs, total_tokens),
        "status": ("SMOKE plumbing — not evidence" if pc.smoke else
                   "stage-1 matched pilot (equal tokens; see decision thresholds)"),
    }
    out = Path(pc.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = "pilot_smoke.json" if pc.smoke else "pilot_summary.json"
    (out / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"analysis": result["analysis"]}, indent=2))
    return result


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PS-LM stage-1 matched pilot (dense/lowrank/latent)")
    p.add_argument("--tier", choices=sorted(TIERS), default="tiny")
    p.add_argument("--modes", nargs="+", default=["dense", "lowrank", "latent"])
    p.add_argument("--seeds", type=int, nargs="+", default=[1337, 2027])
    p.add_argument("--tokens", type=int, default=20_000_000)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--text-file", default=None)
    p.add_argument("--tokenizer", default="byte")
    p.add_argument("--output-dir", default="runs/ps_lm_pilot")
    p.add_argument("--device", default="auto")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--constructor-lr-mult", type=float, default=1.0)
    p.add_argument("--rank", type=int, default=None)
    p.add_argument("--latent-dim", type=int, default=None)
    p.add_argument("--target-rms", type=float, default=None,
                   help="constructor init RMS(L@R) calibration target (default 0.02)")
    p.add_argument("--constructor-seed", type=int, default=None,
                   help="isolated RNG seed for constructor init only (shell/z draws unchanged)")
    p.add_argument("--freeze-constructor", action="store_true",
                   help="ablation: freeze random-init constructor (never trained)")
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument("--d-ff", type=int, default=None)
    p.add_argument("--n-heads", type=int, default=None)
    p.add_argument("--fourier-bands", type=int, default=None,
                   help="ablation: constructor Fourier bands (0 = linear coordinate only)")
    p.add_argument("--smoke", action="store_true", help="plumbing only (2 steps/run)")
    return p


def main(argv=None) -> None:
    a = build_argparser().parse_args(argv)
    pc = PilotConfig(tier=a.tier, modes=tuple(a.modes), seeds=tuple(a.seeds),
                     tokens=a.tokens, data_dir=a.data_dir, text_file=a.text_file,
                     tokenizer=a.tokenizer, output_dir=a.output_dir, device=a.device,
                     bf16=a.bf16, constructor_lr_mult=a.constructor_lr_mult,
                     rank=a.rank, latent_dim=a.latent_dim, freeze_constructor=a.freeze_constructor, constructor_seed=a.constructor_seed, target_rms=a.target_rms, fourier_bands=a.fourier_bands, d_model=a.d_model, d_ff=a.d_ff, n_heads=a.n_heads, smoke=a.smoke)
    run_pilot(pc)


if __name__ == "__main__":
    main()
