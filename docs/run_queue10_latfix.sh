#!/bin/bash
set -u
cd "$(dirname "$0")/.."
P="--tier research_small --data-dir data/e49_fineweb_v1 --tokens 10000000 --seeds 1337 --modes latent --rank 64"
echo "=== latfix RMS 0.005 ==="
python3 -m ps_lm.pilot $P --target-rms 0.005 --output-dir runs/pslm_latfix_rms005
echo "=== latfix RMS 0.002 ==="
python3 -m ps_lm.pilot $P --target-rms 0.002 --output-dir runs/pslm_latfix_rms002
echo "=== latfix RMS 0.02 ctor-lr 0.1 ==="
python3 -m ps_lm.pilot $P --target-rms 0.02 --constructor-lr-mult 0.1 --output-dir runs/pslm_latfix_lr01
echo "=== QUEUE10 DONE ==="
