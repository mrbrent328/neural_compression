# E60 — Chunked document packets (production shape)

**Status:** FULL RUNS COMPLETE 2026-12-12 — verdict FAIL (both widths).
w16 paired 7.0%, w8 paired 4.7% (chance 6.25%; text_full 100%).
Sum-aggregation of chunk packets drowns the needle chunk — receiver
cannot extract which chunk carried it. E59 single-packet (45.3%) stands;
concat/attention aggregation untested. Results: `runs/E60/`.

E59 (single 20 B packet for a whole paragraph) scored 45.3% vs text-full
100% — sender extraction from long context is the bottleneck. E60 tests
the deployable variant: paragraph split into 4 chunks, one packet per
chunk (mean-pooled per chunk via the E56-proven capture), receiver
injection = sum of per-chunk adapter outputs. Same documents/codes/
templates as E59 (seed 5901). Runs at packet widths 16 (80 B total) and
8 (48 B total, the E56 sweep knee).

Arms: paired · shuffled (doc-level) · random · zero · text_full ·
text_trunc30 · no_context. Verdict: SUPPORTED iff paired ≥ text_full−0.15
AND ≥ best control+0.20; PARTIAL if > control+0.10; else FAIL.

```bash
python E60/e60_chunked.py --smoke --out-dir /tmp/opencode/e60_smoke
python E60/e60_chunked.py --packet-width 16 --out-dir runs/E60
python E60/e60_chunked.py --packet-width 8 --out-dir runs/E60
```
