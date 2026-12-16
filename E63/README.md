# E63 — Sender-side attention pooling (Q9-A follow-up)

**Status:** FULL RUNS COMPLETE 2026-12-16 — chunked SUPPORTED, single LIFT (locked bands).
Chunked paired **100%** (controls <=8.6%, chance 6.25%; text_full 100%) —
attention pooling recovers chunked needle extraction where mean pooling
7.0% / packet-attention 6.2% / concat 5.5% all failed. Single-packet
attention pooling **100%** vs E59 tail-mean 45.3%. Train loss ->0 by
epoch 10 both arms. Results: runs/E63/.

E60/E61 failed on chunked documents (sum 7.0%, attention-over-packets
6.2%, concat 5.5% — all ≈chance) while E59's single tail-pooled packet
reached 45.3%. Aggregation was exonerated; per-chunk mean pooling
dilutes the needle. E63 changes **only sender pooling**: a single
learned query (shared across chunks/docs, content-based selection, no
position embedding) pools token hiddens before packet encoding.

Arms:
- *chunked* (primary): 4 chunks, attention pool per chunk, sum
  aggregation (E60's, to isolate pooling), w16 = 80 B total.
- *single*: whole paragraph, attention pool over all tokens, w16 = 20 B
  vs E59 tail-16-mean reference (45.3%).

Controls as E60/E61 (paired/shuffled/random/zero/text_full/text_trunc30/
no_context). Locked verdicts in ledger Q9-A entry.

```bash
python E63/e63_senderpool.py --smoke --mode chunked --out-dir /tmp/opencode/e63_smoke
python E63/e63_senderpool.py --mode chunked --out-dir runs/E63
python E63/e63_senderpool.py --mode single --out-dir runs/E63
```
