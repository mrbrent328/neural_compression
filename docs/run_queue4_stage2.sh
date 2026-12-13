#!/bin/bash
# Queue 4: PS-LM stage-2 confirmations. research_small, FineWeb bins, CPU.
set -u
cd "$(dirname "$0")/.."
echo "=== r64 latent seed2027 (10M tok) ==="
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 10000000 --seeds 2027 --modes latent --rank 64 \
  --output-dir runs/pslm_sweep_r64_s2027
echo "=== r32 latent seed1337 (10M tok) ==="
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 10000000 --seeds 1337 --modes latent --rank 32 \
  --output-dir runs/pslm_sweep_r32
echo "=== long30 latent r64 seed1337 (30M tok) ==="
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 30000000 --seeds 1337 --modes latent --rank 64 \
  --output-dir runs/pslm_long30_lat_r64
echo "=== long30 lowrank seed1337 (30M tok) ==="
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 30000000 --seeds 1337 --modes lowrank \
  --output-dir runs/pslm_long30_lowrank
echo "=== long30 dense seed1337 (30M tok) ==="
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 30000000 --seeds 1337 --modes dense \
  --output-dir runs/pslm_long30_dense
echo "=== QUEUE4 DONE ==="
