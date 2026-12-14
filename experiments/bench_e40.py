#!/usr/bin/env python3
"""E40 benchmark vs zlib-9 on real files (first external baseline for E40).

For each file: E40 adaptive codec encode (complete size incl. headers),
decode exactness check, zlib level-9 size, and E40's own best-fixed cost.
Usage: python3 experiments/bench_e40.py [--out runs/E40/bench.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zlib
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from E40_adaptive_residual_codec import decode, encode

FILES = ["corpus.txt", "README.md", "LICENSE",
         "E41_relational_concept_memory.py", "ps_lm/model.py", "docs/RUN_QUEUE.md"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs/E40/bench.json")
    p.add_argument("--region-size", type=int, default=1024)
    a = p.parse_args()
    rows = []
    rng_state = 12345
    blobs = {}
    for f in FILES:
        path = Path(f)
        if path.exists():
            blobs[f] = path.read_bytes()
    # synthetic controls (deterministic)
    blobs["synthetic_repeated_64k"] = (b"the quick brown fox jumps over the lazy dog. " * 1500)[:65536]
    rnd = bytearray()
    x = rng_state
    for _ in range(65536):
        x = (1103515245 * x + 12345) % (2 ** 31)
        rnd.append((x >> 16) & 0xFF)
    blobs["synthetic_random_64k"] = bytes(rnd)
    blobs["synthetic_zeros_64k"] = bytes(65536)

    for name, data in blobs.items():
        enc, stats = encode(data, region_size=a.region_size, return_stats=True)
        dec = decode(enc)
        exact = dec == data and hashlib.sha256(dec).hexdigest() == hashlib.sha256(data).hexdigest()
        z = zlib.compress(data, 9)
        rows.append({
            "file": name, "input_bytes": len(data),
            "e40_encoded_bytes": stats.encoded_bytes,
            "e40_ratio": stats.ratio,
            "zlib9_bytes": len(z),
            "zlib9_ratio": len(z) / max(1, len(data)),
            "e40_vs_zlib9": stats.encoded_bytes - len(z),
            "exact_reconstruction": exact,
            "best_fixed_bytes": min(getattr(stats, 'fixed_total_costs', getattr(stats, 'fixed_region_costs', {})).values()) if getattr(stats, 'fixed_total_costs', getattr(stats, 'fixed_region_costs', {})) else None,
        })
        print(f"{name:38s} in={len(data):7d} e40={stats.encoded_bytes:7d} "
              f"zlib9={len(z):7d} diff={stats.encoded_bytes-len(z):+7d} exact={exact}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"region_size": a.region_size, "rows": rows}, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
