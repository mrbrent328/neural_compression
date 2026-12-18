#!/bin/bash
set -u
cd "$(dirname "$0")/.."
echo "=== E69 packet adapter demo (Q17) ==="
python3 E69/e69_adapter_demo.py --out-dir runs/E69
echo "=== QUEUE17 DONE ==="
