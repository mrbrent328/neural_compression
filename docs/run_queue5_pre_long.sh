#!/bin/bash
set -u
cd "$(dirname "$0")/.."
echo "=== E41 full rerun ==="
python3 E41_relational_concept_memory.py --out artifacts/E41_relational_concept_memory.json
echo "=== E40 vs zlib-9 benchmark ==="
python3 experiments/bench_e40.py --out runs/E40/bench.json
echo "=== E60 chunked w16 ==="
python3 E60/e60_chunked.py --packet-width 16 --out-dir runs/E60
echo "=== E60 chunked w8 ==="
python3 E60/e60_chunked.py --packet-width 8 --out-dir runs/E60
echo "=== E46-B4.1 spec + collect (Qwen2.5-0.5B) + train ==="
python3 E46/e46b_b4_1_generalization.py generate-spec --output E46/e46b_b4_1_dataset.json
python3 E46/e46b_b4_1_generalization.py collect --model-path /tmp/opencode/hf/qwen2.5-0.5b --spec E46/e46b_b4_1_dataset.json --output runs/E46B/B41/activations.pt
python3 E46/e46b_b4_1_generalization.py train --dataset runs/E46B/B41/activations.pt --output-root runs/E46B/B41/adapters --report runs/E46B/B41/e46b4_1_report.json
echo "=== QUEUE5 DONE ==="
