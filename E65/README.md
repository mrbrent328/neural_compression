# E65 — Multi-needle packet capacity (Q13)

**Status:** FULL RUNS COMPLETE 2026-12-16 — COLLAPSE band vs locked Q13 bands.

Per-needle paired accuracy by k (20B packet, w16):
k=2 40.2% · k=3 27.1% · k=4 7.2% · k=6 13.9%; k=6 @w32 (36B) 6.8%.
Controls ≤8.3%; text_full 93.0/82.3/68.0/60.3/60.3%.
All-k-correct rate = 0.0 at every arm (even k=2's above-control 40.2% is
single-slot extraction, one fact per packet). Per-needle position flat
(k=2: beginning 33.3% / middle 40.5% / end 45.2%). Wider packet does not
rescue k=6 → pooling cannot select multiple facts, not packet size.
Locked Q13 verdict: collapse at k=2 → one attention-pooled packet = one fact;
multi-fact documents need multiple packets or a different query mechanism.

Same sender/receiver/budget as E63/E64 single arm (20B packet, w16),
but each document carries k slot-labeled needle facts (codes assigned
per fact, inserted at randomized positions). Receiver is queried per
fact (same packet). Report per-needle accuracy vs k (2/3/4/6),
all-k-correct rate, per-needle-position breakdown; secondary w32
(36B) arm at k=6 separates packet size from pooling.

Locked bands: ≥90% per-needle at k=4 → capacity not near-term limit;
graceful degradation → knee; collapse at k=2 → one packet = one fact.

```bash
python E65/e65_multineedle.py --smoke --k 2 --out-dir /tmp/opencode/e65_smoke
python E65/e65_multineedle.py --k 2 --out-dir runs/E65
python E65/e65_multineedle.py --k 6 --packet-width 32 --out-dir runs/E65
```
