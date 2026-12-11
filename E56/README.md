# E56 — Sender-capacity fix (mean-only pooling, wider packet, longer Stage A)

**Status:** FULL RUN COMPLETE 2026-12-11 — verdict SUPPORTED.
Color paired 79.7% (B 95.3%), shape paired 83.6% (B 79.7%); probes color
85.2%/98.4%, shape 81.3%/79.7% (near raw-hidden ceilings 96.1%/76.6%);
controls ≤13.3%, wrong-pair 15.6%/8.6% (chance 12.5%), text-oracle ≈chance.
Vs E54: shape paired 28.1%→83.6%. The sender-capacity fix (mean-only
pooling, packet 32, hidden 512, 150 epochs) closed the extraction gap.
Results: `runs/E56/e56_full.json`.

Motivated by E55's post-hoc diagnostic: raw mean-pooled Qwen hiddens probe
at 96.1% (color) / 76.6% (shape) on held-out phrasing, while E54/E55's
Stage-A packets reached only 54–72% / 17–34%. The representation contains
the codes; the packet training failed to extract them. Last-token pooling
is a template shortcut (≈chance) and is reverted.

Changes vs E55 (all else identical — dataset, codes, arms, verdict):
- pooling: mean only (revert mean⊕last concat)
- packet width 16 → 32 (wire 20 B → 36 B)
- sender adapter hidden 256 → 512
- Stage-A epochs 60 → 150 (cached hiddens, cheap)

Prediction: sender probes approach raw-hidden ceilings (color ~96%, shape
~77%); paired receiver accuracies follow since receiver saturates sender
information (E54/E55 pattern). Verdict thresholds as E54: SUPPORTED iff
both attributes paired ≥0.40 and ≥ best control +0.20.

```bash
python E56/e56_inferential.py --smoke --out-dir /tmp/opencode/e56_smoke
python E56/e56_inferential.py --out-dir runs/E56
```
