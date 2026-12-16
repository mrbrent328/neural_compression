#!/bin/bash
set -u
cd "$(dirname "$0")/.."
echo "=== E61 attention w16 ==="
python3 E61/e61_attention.py --agg attention --packet-width 16 --out-dir runs/E61
echo "=== E61 concat w16 ==="
python3 E61/e61_attention.py --agg concat --packet-width 16 --out-dir runs/E61
echo "=== Frozen draw2 (ctor seed 777001, latent r64, 10M, s1337) ==="
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 10000000 --seeds 1337 --modes latent --rank 64 \
  --freeze-constructor --constructor-seed 777001 \
  --output-dir runs/pslm_abl_frozen2_r64
echo "=== QUEUE9 DONE ==="
