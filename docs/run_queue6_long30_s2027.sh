#!/bin/bash
set -u
cd "$(dirname "$0")/.."
echo "=== long30 latent r64 seed2027 ==="
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 30000000 --seeds 2027 --modes latent --rank 64 \
  --output-dir runs/pslm_long30_lat_r64_s2027
echo "=== long30 lowrank seed2027 ==="
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 30000000 --seeds 2027 --modes lowrank \
  --output-dir runs/pslm_long30_lowrank_s2027
echo "=== QUEUE6 DONE ==="
