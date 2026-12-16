# E61 — Attention/concat aggregation over chunk packets (Q9-A)

**Status:** implementing; smoke before full runs. Pre-registered in ledger (Q9-A) before running.

Follow-up to E60 (sum aggregation of per-chunk packets collapsed to chance).
Only change vs E60: aggregation over the 4 chunk packets.
- **attention (primary):** scorer MLP over packets (packet space, no
  position embedding) → softmax weights → weighted packet sum →
  receiver adapter → injection. Selection must be by content.
- **concat (secondary):** packets concatenated (4×W) → receiver adapter.
  Position-aware by construction (needle is in the last chunk in this
  dataset — noted as a caveat vs attention).

Same documents/codes/templates/budget as E60 (w16 = 80 B total wire).
Reference points: E59 single packet 45.3%, E60 sum 7.0%, text_full 100%.

Verdict bands (locked): paired ≥25% AND ≥2× best control → aggregation
works; paired ≈ shuffled → cap at single-paragraph scale; in between →
partial, sender extraction next bottleneck.

```bash
python E61/e61_attention.py --smoke --agg attention --out-dir /tmp/opencode/e61_smoke
python E61/e61_attention.py --agg attention --packet-width 16 --out-dir runs/E61
python E61/e61_attention.py --agg concat --packet-width 16 --out-dir runs/E61
```
