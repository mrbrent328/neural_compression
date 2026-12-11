# E52 — E37 multi-world replication

**Status:** implemented + smoke-tested (original world 36 reproduces the
committed E37 numbers). Full runs queued in `docs/RUN_QUEUE.md`.

## Why

E37's relational ablation is the cleanest effect in the repo — relations
removed: reconstruction identical (0.1717), prediction F1 0.5534 → 0.0,
dose–response in retained relations — but it rests on **one world**
(seed 36) and one trajectory pair. E52 re-runs the identical, imported
MPRS code across independently generated worlds.

## Design

- Primary: world seeds 36–45 (10 worlds), pass B phase π/3 reverse (as E37).
- Robustness (optional flag): phases {0, 2π/3} on worlds 36–38.
- No tolerances/gates/cost model changed. E37's `SEED` global is inert
  (only `np.random.seed` in its main); the world seed is the replication axis.

## Pre-registered reading

ROBUST iff full-condition pass-2 F1 ≥ 0.50 in ≥80% of primary worlds,
no-relations F1 = 0 in all, and full-vs-ablated reconstruction within 0.05
in ≥80%. Otherwise E37 stays SUPPORTED/single-world — report the table.

## Commands

```bash
python E52/e37_replication.py --smoke --out-dir /tmp/opencode/e52_smoke   # ~seconds; checks reproduction
python E52/e37_replication.py --out-dir runs/E52                          # 10 worlds
python E52/e37_replication.py --phase-robustness --out-dir runs/E52       # + phase axis
```

Import side-effect note: `E37_MPRS.py` creates `synthetic_mprs_e37_traversal_invariance/`
in the cwd at import; the wrapper removes it again if it created an empty dir.
