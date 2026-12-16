# E64 — Needle-position generalization (Q12)

**Status:** implementing; smoke before full runs. Pre-registered in ledger (Q12 entry) before running.

E63 attention pooling hit 100% with the needle always in the paragraph
tail. E64 randomizes needle position (beginning/middle/end, uniform) in
train+test. Arms: chunked rand→rand (primary), single rand→rand, and
single tail→rand transfer diagnostic. Same docs/codes/budget/controls as
E63; per-position (beginning/middle/end) paired accuracy reported.

Locked bands: paired ≥90% = position-invariant; 50–90% = partial
(position-anchored); <50% or ≈controls = E63 was substantially a
tail-position artifact.

```bash
python E64/e64_position.py --smoke --mode chunked --out-dir /tmp/opencode/e64_smoke
python E64/e64_position.py --mode chunked --out-dir runs/E64
python E64/e64_position.py --mode single --out-dir runs/E64
python E64/e64_position.py --mode single --train-position tail --test-position random --out-dir runs/E64
```
