#!/bin/bash
# Queue 8: equal-persistent dense control (pre-registered in ledger 2026-12-15).
set -u
cd "$(dirname "$0")/.."
D="--tier research_small --data-dir data/e49_fineweb_v1 --d-model 384 --d-ff 800 --n-heads 6"
echo "=== dense-eq s1337 10M ==="
python3 -m ps_lm.pilot $D --tokens 10000000 --seeds 1337 --modes dense --output-dir runs/pslm_dense_eq_s1337
echo "=== bootstrap CI latent-vs-denseeq (10M s1337 pair) ==="
python3 -m ps_lm.bootstrap_ci \
  --latent-ckpt runs/pslm_sweep_r64/latent_research_small_seed1337/best.pt \
  --lowrank-ckpt runs/pslm_dense_eq_s1337/dense_research_small_seed1337/best.pt \
  --out runs/bootstrap_ci_denseeq_s1337.json
echo "=== dense-eq s31415 10M ==="
python3 -m ps_lm.pilot $D --tokens 10000000 --seeds 31415 --modes dense --output-dir runs/pslm_dense_eq_s31415
echo "=== dense-eq s1337 30M ==="
python3 -m ps_lm.pilot $D --tokens 30000000 --seeds 1337 --modes dense --output-dir runs/pslm_dense_eq_long30_s1337
echo "=== QUEUE8 DONE ==="
