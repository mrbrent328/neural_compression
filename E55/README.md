# E55 — E54 with sender-bottleneck fixes

**Status:** implementing; smoke before full run.

E54 (PARTIAL) diagnosis: receiver saturated sender information; sender
probes on held-out phrasing were color 54–64% / shape 25–34%. Two suspected
sender-side causes, changed here and **only** here vs E54:

1. **Shape codes**: `glyph-a…h` (single-subtoken differences) →
   distinct invented words (`ospin, quel, tarn, uvik, selu, orin, pask, yont`),
   parallel to the color codes that worked better.
2. **Pooling**: sender hidden = mean-pooled ⊕ last-token (was mean only),
   so late code tokens aren't diluted. Stage-A epochs 30→60 (cheap, cached).

Everything else identical to E54: dataset sizes, templates, arms,
pre-registered verdict (SUPPORTED iff both attributes ≥0.40 and ≥0.20 above
best control). E54↔E55 comparison isolates the sender-encoding fix.

```bash
python E55/e55_inferential.py --smoke --out-dir /tmp/opencode/e55_smoke
python E55/e55_inferential.py --out-dir runs/E55
```
