# E54 — Inferential sender + two-attribute packet

**Status:** FULL RUN COMPLETE 2026-12-11 — verdict PARTIAL.
Color paired 49.2% (pair B 65.6%), shape paired 28.1% (B 32.8%); controls
9–14% (chance 12.5%); wrong-pair ≈chance; text-oracle ≈chance (as predicted).
Bottleneck is sender-side: probes color 54–64%, shape 25–34% on held-out
phrasing (vs 99% direct-answer probe in E53). Receiver ≈ saturates sender
information. Results: `runs/E54/e54_full.json`. Follow-up fix = E55.

Extends E53 (Phase-2 pretrained communication, SUPPORTED) removing its two
main caveats:

1. **Inferential sender.** Statements never name the answer. Each attribute
   value appears only as an invented arbitrary code word (colors: zel, mor,
   tav, quill, sarn, vex, olm, pri; shapes: glyph-a…h). The sender adapter
   must learn code→attribute mapping from training entities. Test entities
   use a **held-out statement phrasing**, so template memorisation can't
   explain sender success. (The mapping is arbitrary by design: this tests
   learned transcoding from indirect evidence, not pretrained physics —
   wavelength→color knowledge would not help here.)
2. **Two attributes per packet.** One 20-byte packet encodes color (8) and
   shape (8). The receiver answers either question from the same packet.

Sequential training as E53 (Stage A sender+probes on cached Qwen2.5-0.5B
hiddens; Stage B receiver adapter through frozen SmolLM2-135M on both
question types; pair B for wrong-pair). Test questions use held-out
templates (as E53). Answer words are asserted absent from all statements.

## Arms (per attribute)

paired · shuffled · random packet · zero packet · no-injection ·
text-oracle (statement+question, no packet; expected ≈chance since the
frozen receiver doesn't know the invented codes — diagnostic only) ·
pair-B paired + wrong-pair per attribute.

## Pre-registered verdict

SUPPORTED iff paired_color ≥ 0.40 AND paired_shape ≥ 0.40 AND each ≥ its
best control + 0.20. PARTIAL if both > controls+0.10 below SUPPORTED.
Else FAIL.

## Commands

```bash
python E54/e54_inferential.py --smoke --out-dir /tmp/opencode/e54_smoke
python E54/e54_inferential.py --out-dir runs/E54
```
