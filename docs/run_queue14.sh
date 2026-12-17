#!/bin/bash
set -u
cd "$(dirname "$0")/.."
echo "=== E66 variant A (two independent pooling queries) ==="
python3 E66/e66_multipacket.py --variant A --out-dir runs/E66
echo "=== E66 variant B (shared query + per-pass slot embedding) ==="
python3 E66/e66_multipacket.py --variant B --out-dir runs/E66
echo "=== QUEUE14 DONE ==="
