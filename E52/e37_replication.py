#!/usr/bin/env python3
"""E52 — Multi-world replication of E37 (Minimal Persistent Relational Structure).

E37's clean ablation (relations carry prediction; F1 0.5534 with relations
vs 0.0 without, reconstruction error identical 0.1717) rests on ONE world
(seed 36) and ONE trajectory pair. E52 re-runs the *identical* MPRS code
(imported, not copied) across independently generated worlds.

Replication axes:
  primary    world_seed 36..45 (10 worlds; 36 = original E37 world, must
             reproduce the committed numbers — this is the harness check)
  robustness trajectory phase for pass B in {0, pi/3, 2pi/3} on the first
             3 worlds (--phase-robustness)

Note: E37's SEED global only calls np.random.seed in main(); the MPRS
algorithm itself is deterministic given a world. World seed is therefore
the replication axis. No tolerances, gates, or cost model are changed.

Pre-registered reading (see interpret()):
  ROBUST if full-condition pass2 F1 >= 0.50 in >= 8/10 worlds
        AND no-relations F1 == 0 in all worlds
        AND reconstruction errors full vs no-relations within 0.05 in >= 8/10
  otherwise report per-world table; do not upgrade E37 beyond SUPPORTED.

Usage:
  python E52/e37_replication.py --smoke --out-dir /tmp/opencode/e52_smoke
  python E52/e37_replication.py --out-dir runs/E52
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

E37_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "250826" / "E37" / "E37_MPRS.py"

# Committed E37 numbers (artifacts/.../e37_summary.json) — smoke must reproduce.
ORIGINAL = {"world_seed": 36, "recon": 0.17174496247493634,
            "full_f1": 0.5534259623702186, "no_rel_f1": 0.0,
            "min_relations": 64, "min_cost": 1248}


def load_e37():
    # E37_MPRS creates its OUT dir at import time (relative to cwd). Remember
    # whether it existed so callers/tests can clean up the empty directory.
    out_dir = Path("synthetic_mprs_e37_traversal_invariance")
    existed = out_dir.exists()
    spec = importlib.util.spec_from_file_location("e37_mprs", E37_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["e37_mprs"] = mod
    spec.loader.exec_module(mod)
    return mod, out_dir, existed


def run_world(mod, world_seed: int, phase_b: float) -> dict:
    world = mod.make_world(world_seed)
    path_a = mod.make_trajectory(phase=0.0, reverse=False)
    path_b = mod.make_trajectory(phase=phase_b, reverse=True)
    frames_a = mod.collect_path_observations(world, path_a)
    frames_b = mod.collect_path_observations(world, path_b)
    conditions = mod.run_ablation(frames_a, frames_b)

    def cond_metrics(cond):
        p2 = cond["pass2"]
        valid = p2[1:] if len(p2) > 1 else []
        return {
            "final_units": p2[-1]["units"] if p2 else 0,
            "final_relations": p2[-1]["relations"] if p2 else 0,
            "mean_pass2_reconstruction_error": float(np.mean([r["reconstruction_error"] for r in p2])) if p2 else None,
            "mean_pass2_prediction_f1": float(np.mean([r["prediction_f1"] for r in valid])) if valid else None,
            "mean_pass2_prediction_position_error": float(np.mean([r["prediction_position_error"] for r in valid])) if valid else None,
        }

    full = cond_metrics(conditions["full"])
    no_rel = cond_metrics(conditions["no_relations"])
    curve, minimum = mod.evaluate_structure_sizes(conditions["full"]["memory"], frames_b)
    dose = {row["relations_retained"]: row["mean_prediction_f1"] for row in curve}
    return {
        "world_seed": world_seed,
        "phase_b_rad": phase_b,
        "world_points": len(world.voxels),
        "full": full,
        "no_relations": no_rel,
        "recon_match_within_0.05": abs(full["mean_pass2_reconstruction_error"]
                                       - no_rel["mean_pass2_reconstruction_error"]) <= 0.05,
        "dose_response_f1_by_relations": {str(k): v for k, v in sorted(dose.items())},
        "minimum_sufficient": minimum,
    }


def interpret(per_world: list[dict], primary_phase: float) -> dict:
    prim = [r for r in per_world if abs(r["phase_b_rad"] - primary_phase) < 1e-9]
    n = len(prim)
    n_f1 = sum(1 for r in prim if (r["full"]["mean_pass2_prediction_f1"] or 0) >= 0.50)
    n_zero = sum(1 for r in prim if r["no_relations"]["mean_pass2_prediction_f1"] == 0.0)
    n_recon = sum(1 for r in prim if r["recon_match_within_0.05"])
    robust = n >= 5 and n_f1 >= max(1, int(math.ceil(0.8 * n))) and n_zero == n and n_recon >= max(1, int(math.ceil(0.8 * n)))
    return {
        "n_primary_worlds": n,
        "worlds_full_f1_ge_0.50": n_f1,
        "worlds_no_relations_f1_zero": n_zero,
        "worlds_recon_match_within_0.05": n_recon,
        "verdict": ("ROBUST across worlds (E37 eligible for SHOWN across-world)"
                    if robust else
                    "NOT ROBUST as pre-registered — report per-world table; E37 stays SUPPORTED/single-world"),
        "thresholds": {"full_f1": 0.50, "fraction_of_worlds": 0.8, "recon_tol": 0.05},
    }


def main() -> None:
    p = argparse.ArgumentParser(description="E52 E37 multi-world replication")
    p.add_argument("--world-seeds", type=int, nargs="+", default=list(range(36, 46)))
    p.add_argument("--phase-robustness", action="store_true",
                   help="also run phases 0 and 2pi/3 on the first 3 worlds")
    p.add_argument("--smoke", action="store_true", help="original world 36 only (must reproduce E37 numbers)")
    p.add_argument("--out-dir", type=Path, default=Path("runs/E52"))
    a = p.parse_args()

    mod, import_out_dir, existed_before = load_e37()
    try:
        if a.smoke:
            cells = [(ORIGINAL["world_seed"], math.pi / 3)]
        else:
            cells = [(ws, math.pi / 3) for ws in a.world_seeds]
            if a.phase_robustness:
                for ws in a.world_seeds[:3]:
                    for ph in (0.0, 2 * math.pi / 3):
                        cells.append((ws, ph))
        t0 = time.perf_counter()
        per_world = []
        for ws, ph in cells:
            t = time.perf_counter()
            r = run_world(mod, ws, ph)
            r["seconds"] = time.perf_counter() - t
            per_world.append(r)
            print(f"world {ws} phase {ph:.3f}: fullF1={r['full']['mean_pass2_prediction_f1']:.4f} "
                  f"noRelF1={r['no_relations']['mean_pass2_prediction_f1']:.4f} "
                  f"recon={r['full']['mean_pass2_reconstruction_error']:.4f} ({r['seconds']:.1f}s)", flush=True)
        interp = interpret(per_world, math.pi / 3)
        smoke_check = None
        if a.smoke:
            r = per_world[0]
            smoke_check = {
                "recon_close": abs(r["full"]["mean_pass2_reconstruction_error"] - ORIGINAL["recon"]) < 0.02,
                "full_f1_close": abs(r["full"]["mean_pass2_prediction_f1"] - ORIGINAL["full_f1"]) < 0.02,
                "no_rel_f1_zero": r["no_relations"]["mean_pass2_prediction_f1"] == 0.0,
                "min_relations": (r["minimum_sufficient"] or {}).get("relations_retained"),
            }
        result = {
            "experiment": "E52 E37 multi-world replication (imported E37_MPRS unmodified)",
            "smoke": a.smoke,
            "per_world": per_world,
            "interpretation": interp,
            "smoke_reproduction_check": smoke_check,
            "original_e37_reference": ORIGINAL,
            "wall_seconds": time.perf_counter() - t0,
            "status": ("SMOKE reproduction check" if a.smoke else
                       "multi-world replication of E37 ablation"),
        }
        a.out_dir.mkdir(parents=True, exist_ok=True)
        name = "e52_smoke.json" if a.smoke else "e52_full.json"
        (a.out_dir / name).write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"interpretation": interp, "smoke_reproduction_check": smoke_check,
                          "wall_seconds": result["wall_seconds"]}, indent=2))
        print(f"wrote {a.out_dir / name}")
    finally:
        if not existed_before and import_out_dir.exists() and not any(import_out_dir.iterdir()):
            import_out_dir.rmdir()


if __name__ == "__main__":
    main()
