#!/bin/bash
set -u
cd "$(dirname "$0")/.."
echo "=== E70 packet adapter on real SQuAD + frozen Qwen 3B receiver (Q18) ==="
python3 E70/e70_squad_adapter.py --out-dir runs/E70
echo "=== QUEUE18 DONE ==="
