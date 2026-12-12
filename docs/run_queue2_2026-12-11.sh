#!/bin/bash
# Queue 2 (2026-12-11): E58 document packet test, then PS-LM stage-2 confirmation.
set -u
cd "$(dirname "$0")/.."
echo "=== E58 full ==="
python3 E58/e58_docqa.py --out-dir runs/E58
echo "=== PS-LM research_small seed 2027 (lowrank+latent, 10M tok) ==="
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 10000000 --seeds 2027 --modes lowrank latent \
  --output-dir runs/ps_lm_pilot_rs_s2027
echo "=== PS-LM research_small dense seed 1337 (10M tok) ==="
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 10000000 --seeds 1337 --modes dense \
  --output-dir runs/ps_lm_pilot_rs_dense
echo "=== QUEUE2 DONE ==="
