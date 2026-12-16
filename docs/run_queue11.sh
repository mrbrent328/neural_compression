#!/bin/bash
set -u
cd "$(dirname "$0")/.."
echo "=== E63 chunked attention-pool w16 ==="
python3 E63/e63_senderpool.py --mode chunked --packet-width 16 --out-dir runs/E63
echo "=== E63 single attention-pool w16 ==="
python3 E63/e63_senderpool.py --mode single --packet-width 16 --out-dir runs/E63
echo "=== QUEUE11 DONE ==="
