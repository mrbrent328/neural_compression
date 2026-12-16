#!/usr/bin/env python3
"""E62 — Post-hoc latent distillation: fit constructor+z to a trained dense
model's MLP matrices (supervised regression), then evaluate downstream.

Motivation: from-scratch joint training of the latent branch fails
(latfix/queue10: live branch harmful, z unlearned). Distillation inverts
the problem: the teacher matrices are fixed targets, the constructor is
fit to reconstruct them — the original E11–E14-style question, but for
*compression of a known model* (all layers in-distribution), measured by
downstream val loss after materialization, against SVD-64 reconstruction
of the same matrices. Teacher = dense-eq (d384/ff800) 30M checkpoint,
the equal-storage comparator from Q8.

Pre-registered verdicts are in NORTHSTAR/EXPERIMENT_LEDGER.md (E62 entry).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ps_lm.config import PSLMConfig
from ps_lm.data import TokenArray
from ps_lm.eval import evaluate_perplexity
from ps_lm.model import PSLM
from ps_lm.export import load_model, materialize_dense

KINDS = ["gate", "up", "down"]


def teacher_matrices(sd: dict) -> list[dict]:
    out = []
    for li in range(64):
        keys = [f"blocks.{li}.mlp.{k}.weight" for k in KINDS]
        if keys[0] not in sd:
            break
        for ki, k in enumerate(KINDS):
            out.append({"layer": li, "kind": ki, "name": KINDS[ki], "W": sd[keys[ki]].detach().clone()})
    return out


def student_config(rank: int) -> PSLMConfig:
    return PSLMConfig(
        vocab_size=32000, context=1024, n_layers=8, d_model=384, n_heads=6,
        n_kv_heads=2, head_dim=64, d_ff=800, mode="latent", rank=rank,
        latent_dim=16, constructor_hidden=256, constructor_depth=2,
        constructor_type_dim=32, constructor_layer_dim=32,
        constructor_fourier_bands=12, tie_embeddings=True,
    )


def build_student(teacher_sd: dict, rank: int, seed: int) -> PSLM:
    torch.manual_seed(seed)
    student = PSLM(student_config(rank))
    shell = {k: v for k, v in teacher_sd.items() if ".mlp." not in k}
    missing, unexpected = student.load_state_dict(shell, strict=False)
    bad = [m for m in missing if ".mlp." not in m and "constructor" not in m]
    assert not bad and not unexpected, (bad, unexpected)
    return student


def rel_errors(student: PSLM, mats: list[dict]) -> dict:
    errs = {}
    for m in mats:
        mod = getattr(student.blocks[m["layer"]].mlp, m["name"])
        with torch.no_grad():
            W_hat = mod.materialize_weight(student.constructor)
        rel = float((W_hat - m["W"]).pow(2).mean().sqrt() / m["W"].pow(2).mean().sqrt())
        errs[f"L{m['layer']}_{m['name']}"] = rel
    return errs


def svd_reconstruct(W: torch.Tensor, rank: int) -> torch.Tensor:
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    return (U[:, :rank] * S[:rank]) @ Vh[:rank]


def main() -> None:
    p = argparse.ArgumentParser(description="E62 post-hoc latent distillation")
    p.add_argument("--teacher", default="runs/pslm_dense_eq_long30_s1337/dense_research_small_seed1337/best.pt")
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=6201)
    p.add_argument("--eval-windows", type=int, default=200)
    p.add_argument("--val-data", default="data/e49_fineweb_v1/validation.bin")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("runs/E62"))
    a = p.parse_args()
    if a.smoke:
        a.steps, a.eval_windows = 30, 8

    t0 = time.perf_counter()
    teacher = load_model(a.teacher, device="cpu")
    teacher_sd = teacher.state_dict()
    mats = teacher_matrices(teacher_sd)
    total_vals = sum(m["W"].numel() for m in mats)
    print(f"teacher matrices: {len(mats)} values={total_vals:,}", flush=True)

    student = build_student(teacher_sd, a.rank, a.seed)
    params = [p_ for p_ in student.constructor.parameters()] + \
             [mod.z for blk in student.blocks for mod in (blk.mlp.gate, blk.mlp.up, blk.mlp.down)] + \
             [mod.log_gain for blk in student.blocks for mod in (blk.mlp.gate, blk.mlp.up, blk.mlp.down)]
    opt = torch.optim.AdamW(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
    losses = []
    for step in range(a.steps):
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for m in mats:
            mod = getattr(student.blocks[m["layer"]].mlp, m["name"])
            L_, R_ = student.constructor.factors(mod.z, mod.type_id, mod.layer_idx, mod.in_features, mod.out_features)
            W_hat = (L_ @ R_) * mod.log_gain.exp()
            rel_mse = ((W_hat - m["W"]) ** 2).mean() / (m["W"] ** 2).mean()
            total = total + rel_mse
        loss = total / len(mats)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 500 == 0 or step == 0:
            print(f"  step {step+1}/{a.steps} mean relMSE={losses[-1]:.6f}", flush=True)

    errs = rel_errors(student, mats)
    mean_rel = sum(errs.values()) / len(errs)

    # SVD baseline errors
    svd_errs = {}
    svd_sd = dict(teacher_sd)
    for m in mats:
        approx = svd_reconstruct(m["W"], a.rank)
        key = f"blocks.{m['layer']}.mlp.{m['name']}.weight"
        svd_sd[key] = approx
        svd_errs[f"L{m['layer']}_{m['name']}"] = float(
            (approx - m["W"]).pow(2).mean().sqrt() / m["W"].pow(2).mean().sqrt())

    # downstream eval on identical protocol/subset
    val_tokens = TokenArray.from_bin(a.val_data)
    limit_tokens = a.eval_windows * 1024 + 1024
    val_subset = TokenArray(val_tokens.ids[:limit_tokens])

    def eval_model(model):
        return evaluate_perplexity(model, val_subset, context=1024, stride=256,
                                   batch_size=4, limit_windows=a.eval_windows)

    teacher_res = eval_model(teacher)
    dense_student = materialize_dense(student)
    latent_res = eval_model(dense_student)
    svd_model = load_model(a.teacher, device="cpu")
    svd_model.load_state_dict(svd_sd)
    svd_model.eval()
    svd_res = eval_model(svd_model)

    from ps_lm.accounting import count_params
    student_persist = count_params(student_config(a.rank))["persistent_total"]
    teacher_persist = sum(p.numel() for p in teacher.parameters())
    gap_lat = latent_res["loss"] - teacher_res["loss"]
    gap_svd = svd_res["loss"] - teacher_res["loss"]
    if abs(gap_lat) <= 0.05 and gap_lat < gap_svd:
        verdict = "SUPPORTED (within 0.05 of teacher and better than SVD)"
    elif abs(gap_lat) <= 0.15 or gap_lat < gap_svd:
        verdict = "PARTIAL (within 0.15 of teacher XOR better than SVD)"
    else:
        verdict = "FAIL (worse than SVD or >0.15 from teacher)"
    result = {
        "experiment": "E62 post-hoc latent distillation (fit ctor+z to dense-eq 30M matrices)",
        "smoke": a.smoke,
        "config": {"teacher": a.teacher, "rank": a.rank, "steps": a.steps, "lr": a.lr, "seed": a.seed,
                   "eval_windows": a.eval_windows},
        "teacher_mlp_values": total_vals,
        "student_persistent_params": student_persist,
        "teacher_persistent_params": teacher_persist,
        "mlp_compression_ratio": total_vals / max(1, student_persist - (teacher_persist - total_vals)),
        "fit_rel_mse_first_last": [losses[0], losses[-1]],
        "mean_rel_frobenius_latent": mean_rel,
        "mean_rel_frobenius_svd": sum(svd_errs.values()) / len(svd_errs),
        "per_matrix_rel_err_latent": errs,
        "per_matrix_rel_err_svd": svd_errs,
        "downstream_val": {"teacher": teacher_res, "latent_distilled": latent_res, "svd_rank": svd_res},
        "gaps_vs_teacher": {"latent": gap_lat, "svd": gap_svd},
        "interpretation": {"verdict": verdict},
        "wall_seconds": time.perf_counter() - t0,
        "status": ("SMOKE plumbing run — not evidence" if a.smoke else
                   "post-hoc distillation test (pre-registered bands in ledger)"),
    }
    a.out_dir.mkdir(parents=True, exist_ok=True)
    name = f"e62_smoke_r{a.rank}.json" if a.smoke else f"e62_full_r{a.rank}.json"
    (a.out_dir / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"mean_rel_latent": mean_rel, "mean_rel_svd": result["mean_rel_frobenius_svd"],
                      "downstream": {k: round(v["loss"], 4) for k, v in result["downstream_val"].items()},
                      "gaps": result["gaps_vs_teacher"], "verdict": verdict,
                      "wall_seconds": result["wall_seconds"]}, indent=2))
    print(f"wrote {a.out_dir / name}")


if __name__ == "__main__":
    main()
