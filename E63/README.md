# E63 — Sender-side attention pooling (Q9-A follow-up)

**Status:** implementing; smoke before full runs. Pre-registered in ledger (Q9-A entry) before running.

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
