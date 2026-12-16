# E65 — Multi-needle packet capacity (Q13)

**Status:** implementing; smoke before full runs. Pre-registered in ledger (Q13 entry) before running.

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
