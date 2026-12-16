# E64 — Needle-position generalization (Q12)

**Status:** FULL RUNS COMPLETE 2026-12-16 — split verdict vs locked bands.
Single rand->rand: **98.4% POSITION-INVARIANT** (beginning 100% / middle
98% / end 97%). Single tail->rand transfer: **97.7% POSITION-INVARIANT**
(beginning 100% / middle 94.1% / end 100%) — E63's tail-trained pooling
already generalizes. Chunked rand->rand: 5.5% approx chance all positions
(ARTIFACT band) — chunking itself breaks extraction under random needle
position (sum aggregation + per-chunk pooling), not pooling. Controls
<=8.6% throughout; text_full 97.7-100%. Results: runs/E64/.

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
