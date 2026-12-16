#!/bin/bash
set -u
cd "$(dirname "$0")/.."
echo "=== E64 chunked rand->rand ==="
python3 E64/e64_position.py --mode chunked --train-position random --test-position random --out-dir runs/E64
echo "=== E64 single rand->rand ==="
python3 E64/e64_position.py --mode single --train-position random --test-position random --out-dir runs/E64
echo "=== E64 single tail->rand transfer ==="
python3 E64/e64_position.py --mode single --train-position tail --test-position random --out-dir runs/E64
echo "=== QUEUE12 DONE ==="
