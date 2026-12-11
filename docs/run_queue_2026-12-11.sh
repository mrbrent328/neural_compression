#!/bin/bash
# Sequential production-value queue (2026-12-11). Run: bash docs/run_queue_2026-12-11.sh
# A: E56 rate-distortion sweep (packet widths; 32 already = E56 full pair A)
# B: E57 knowledge-inference sender (held-out elements)
# C: PS-LM research_small pilot on FineWeb bins (CPU-slow; ~4h/run at 10M tokens)
set -u
cd "$(dirname "$0")/.."
echo "=== A: packet-width sweep (skip pair B) ==="
for w in 2 4 8 16; do
  echo "--- width $w ---"
  python3 E56/e56_inferential.py --packet-width $w --skip-pair-b --out-dir runs/E56_sweep/w$w
done
echo "=== B: E57 knowledge transfer ==="
python3 E57/e57_knowledge.py --out-dir runs/E57
echo "=== C: FineWeb data + PS-LM research_small pilot (10M tok, lowrank vs latent, seed 1337) ==="
python3 -m pip install -q "datasets>=3.0" || echo "pip install datasets FAILED (check env)"
python3 experiments/e49_download_fineweb.py --output-dir data/e49_fineweb_v1
python3 -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 10000000 --seeds 1337 --modes lowrank latent \
  --output-dir runs/ps_lm_pilot_rs
echo "=== QUEUE DONE ==="
