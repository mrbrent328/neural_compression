# E55 — E54 with sender-bottleneck fixes

**Status:** FULL RUN COMPLETE 2026-12-11 — verdict FAIL (fix refuted for shape).
Color paired 58.6%/60.9% (probes 71.9%/60.2%), shape paired 19.5%/20.3%
(probes 17.2%/17.2%) — shape WORSE than E54 (28.1%/32.8%, probes 25%/33.6%).
Post-hoc diagnostic (raw-hidden linear probes, held-out phrasing):
mean-pooling color 96.1% / shape 76.6%; last-token 16.4%/14.1%;
concat 50%/16.4%. Last-token hidden is a template shortcut that destroys
phrasing generalization; E55's pooling change was actively harmful, and
E54's sender bottleneck is Stage-A packet training (raw mean hidden
contains the codes at 96%/77%). Follow-up: E56 (mean-only + wider/longer
sender). Results: `runs/E55/e55_full.json`.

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
