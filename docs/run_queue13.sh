#!/bin/bash
set -u
cd "$(dirname "$0")/.."
for k in 2 3 4 6; do
  echo "=== E65 k=$k w16 ==="
  python3 E65/e65_multineedle.py --k $k --packet-width 16 --out-dir runs/E65
done
echo "=== E65 k=6 w32 (36B) ==="
python3 E65/e65_multineedle.py --k 6 --packet-width 32 --out-dir runs/E65
echo "=== QUEUE13 DONE ==="
