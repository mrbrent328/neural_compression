#!/bin/bash
set -u
cd "$(dirname "$0")/.."
for spec in "r64 --rank 64" "r256 --rank 256" "z32 --latent-dim 32" "z64 --latent-dim 64"; do
  set -- $spec; name=$1; shift
  echo "=== PS-LM sweep: latent $name ==="
  python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
    --tokens 10000000 --seeds 1337 --modes latent "$@" \
    --output-dir runs/pslm_sweep_$name
done
echo "=== SWEEP DONE ==="
