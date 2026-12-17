#!/bin/bash
set -u
cd "$(dirname "$0")/.."
echo "=== E67 k=2 query-conditioned pooling ==="
python3 E67/e67_querypool.py --k 2 --out-dir runs/E67
echo "=== E67 k=4 query-conditioned pooling ==="
python3 E67/e67_querypool.py --k 4 --out-dir runs/E67
echo "=== QUEUE15 DONE ==="
