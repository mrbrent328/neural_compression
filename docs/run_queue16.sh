#!/bin/bash
set -u
cd "$(dirname "$0")/.."
echo "=== E68 E67-k2 pooling-attention diagnostic + oracle arms ==="
python3 E68/e68_attention_diag.py --mode e67 --k 2 --out-dir runs/E68
echo "=== E68 E64 single-needle reference (random positions) ==="
python3 E68/e68_attention_diag.py --mode e64 --out-dir runs/E68
echo "=== QUEUE16 DONE ==="
