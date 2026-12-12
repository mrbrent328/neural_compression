#!/bin/bash
# Queue 3: E59 prior-proof document packet test, then PS-LM stage-2 sweep arms.
set -u
cd "$(dirname "$0")/.."
echo "=== E59 full ==="
python3 E59/e59_docneedle.py --out-dir runs/E59
echo "=== PS-LM sweep: latent rank64 z16 ==="
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 10000000 --seeds 1337 --modes latent --rank 64 \
  --output-dir runs/pslm_sweep_r64
echo "=== PS-LM sweep: latent rank256 z16 ==="
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 10000000 --seeds 1337 --modes latent --rank 256 \
  --output-dir runs/pslm_sweep_r256
echo "=== PS-LM sweep: latent rank128 z32 ==="
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 10000000 --seeds 1337 --modes latent --latent-dim 32 \
  --output-dir runs/pslm_sweep_z32
echo "=== PS-LM sweep: latent rank128 z64 ==="
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 10000000 --seeds 1337 --modes latent --latent-dim 64 \
  --output-dir runs/pslm_sweep_z64
echo "=== QUEUE3 DONE ==="
