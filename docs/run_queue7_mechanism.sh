#!/bin/bash
# Queue 7: mechanism & robustness (items 1-4). Sequential.
set -u
cd "$(dirname "$0")/.."
echo "=== block-bootstrap CI: 30M s1337 pair (full validation) ==="
python3 -m ps_lm.bootstrap_ci \
  --latent-ckpt runs/pslm_long30_lat_r64/latent_research_small_seed1337/best.pt \
  --lowrank-ckpt runs/pslm_long30_lowrank/lowrank_research_small_seed1337/best.pt \
  --out runs/bootstrap_ci_30m_s1337.json
echo "=== frozen-random constructor ablation (latent r64, 10M, s1337) ==="
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 10000000 --seeds 1337 --modes latent --rank 64 --freeze-constructor \
  --output-dir runs/pslm_abl_frozen_r64
echo "=== lowrank curve r32/r64/r256 (10M, s1337) ==="
for r in 32 64 256; do
  python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
    --tokens 10000000 --seeds 1337 --modes lowrank --rank $r \
    --output-dir runs/pslm_lowrank_r$r
done
echo "=== third seed pair s31415 (10M: latent r64 + lowrank r128) ==="
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 10000000 --seeds 31415 --modes latent --rank 64 \
  --output-dir runs/pslm_s31415_lat_r64
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 10000000 --seeds 31415 --modes lowrank \
  --output-dir runs/pslm_s31415_lowrank
echo "=== fourier-off ablation (latent r64 bands=0, 10M, s1337) ==="
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 10000000 --seeds 1337 --modes latent --rank 64 --fourier-bands 0 \
  --output-dir runs/pslm_abl_fourier0_r64
echo "=== QUEUE7 DONE ==="
