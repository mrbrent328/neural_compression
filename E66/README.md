# E66 — Multi-packet composition (two 20B packets, two facts) — Q14

**Status:** FULL RUNS COMPLETE 2026-12-16 — **FAIL both variants** vs locked Q14 bands.

Per-needle paired: variant A **6.25%** (alpha 8.6% / beta 3.9%),
variant B **5.08%** (alpha 3.9% / beta 6.2%); all-2-correct **0.0%** both.
Controls 4.7–7.8% (shuffled/random/zero/no_context); text_full 93.0%;
text_trunc30 18.0%; swapped-slot 7.0% (A) / 3.9% (B), ~chance.
Per-position flat at chance (A 10.3/2.7/5.8%; B 2.6/8.1/4.8%).
Hook/path check confirmed live: injection moves logits mean-abs 2.31 vs
no-injection, swapped-slot moves logits 0.65 (A) / 0.86 (B), mean packet
slot gap 0.79 (A) / 0.87 (B), so the near-chance numbers are not a dead
hook or identical packets. Training loss reached 1.82 (A) / 1.92 (B)
from 2.77 but held-out per-needle accuracy stayed at chance.
Locked Q14 verdict: FAIL (per-needle <50%, all-2-correct approx 0) ->
receiver/sender cannot keep two packets separate at this budget; next
probe is query-conditioned pooling (receiver query fed to sender).
Artifacts: `runs/E66/e66_full_variant{A,B}_w16.json`.

Documents carry exactly 2 slot-labeled needle facts (alpha, beta) at
randomized positions, generated exactly as E65's k=2 arm. Sender produces
TWO 20B attention-pooled packets (w16 each, 40B total), one per fact:

- **Variant A:** two independent learned pooling queries (separate query+key
  per slot), shared sender adapter, trained jointly.
- **Variant B:** one shared pooling query/key run twice with a learned
  per-pass slot embedding added to the query.

Receiver gets both packets with learned additive slot embeddings (slot 0 /
slot 1) in packet space before the shared receiver adapter; the two receiver
vectors are summed at the same mid-layer injection site as E63/E64. Queried
per needle with E65's slot-labeled question.

**Controls:** shuffled (doc-level packet-pair roll), random, zero, no_context,
text_full, text_trunc30 (secondary), and swapped_slot (exchange slot
embeddings between the two packets at eval).

**Locked verdict bands (per variant):**
- SUPPORTED iff per-needle ≥80% AND all-2-correct ≥60% AND max control ≤15%.
- FAIL iff per-needle <50% OR paired ≈ controls (≤ max_control + 10%) OR
  all-2-correct ≈ 0 (≤2%).
- PARTIAL otherwise (per-needle 50–80% or all-2-correct 20–60%).

**Report:** per-needle accuracy, all-2-correct, per-slot, per-position
(beginning/middle/end), controls, and the hook/path firing check.

## Smoke-driven stabilization: before/after scales (pre-results)

Smoke caught a scale pathology that made the mechanism numerically dead
(identical packets / swapped-slot doing nothing); fixed before full runs.
Same sender model size, docs, epochs, batch, lr and budget as E65 k=2.

**Captured sender hidden scale (SmolLM2-135M mid-layer):** token-0 max abs
**19,226.98** vs next tokens 140.6 / 128.8; mean abs 3.72. This outlier
dominates unscaled attention pooling.

- **Before (initial implementation):**
  - Sender slot-query embedding init std **0.02**; `AttentionPool` query init
    std **0.02**; receiver slot embedding init std **0.02**, added absolute
    to packets.
  - Smoke A: swapped-slot logit delta **2.93e-5** (vs injection 3.69),
    packet gap **0.035**, slot-emb gap **0.027**.
  - Smoke B: after training packet gap **0.0** (two packets bit-identical);
    later debug trace: pre-train pool abs 1.64 → epoch-1 pool abs **30.98**,
    packet abs 1.03 → **175.36**, packet gap 339 → epoch-2 **0.0** (shared
    key snapped both slots onto token-0 outlier; quantized packets collapsed).
- **Scale fix iteration 1:**
  - Sender slot-query embedding init std **0.02 → 0.5**; receiver slot
    embedding init std **0.02 → 0.5** and applied **relative to per-packet
    RMS** (`pk + slot_emb * RMS(pk)`), not absolute (packets grow during
    training).
  - Smoke A: swapped-slot logit delta **2.93e-5 → 4.38e-3** (~150×), packet
    gap **0.035 → 0.077**, slot-emb gap **0.027 → 0.670**.
  - Smoke B still collapsed (pool abs 30.98, packet abs 175, gap 0.0).
    Gradient clipping at norm **1.0** did not help (pool abs 30.98, packet
    abs 175, gap 0.0) and was removed.
- **Scale fix iteration 2 (final, both variants symmetric):**
  - Per-token **LayerNorm** on captured token hiddens before attention
    pooling: token-0 max abs **19,226.98 → unit-RMS per token** (pooled
    hidden mean abs ~**1.64 → 0.18**).
  - Query init std **0.02 → 0.5** (×25) after LayerNorm to restore attention
    selectivity (with 0.02, A pooled gap was only **0.0005** = 0.3%
    relative; at 0.5, **0.0129** = 7.2%). Receiver slot embedding stays
    **std 0.5 relative to per-packet RMS**.
  - Final smoke: A packet abs **0.743** / gap **0.0196**; B pre-train gap
    **0.0028** → post **0.0110** (no collapse), packet abs **0.769**; B pool
    abs **0.204** (vs exploded 30.98). Swapped-slot logit delta nonzero in
    both (A 0.00956, B 0.00145; was 0.0 for B).

Smoke itself is plumbing only — not evidence; locked bands apply to full
runs.

```bash
python E66/e66_multipacket.py --smoke --variant A --out-dir /tmp/opencode/e66_smoke
python E66/e66_multipacket.py --smoke --variant B --out-dir /tmp/opencode/e66_smoke
python E66/e66_multipacket.py --variant A --out-dir runs/E66
python E66/e66_multipacket.py --variant B --out-dir runs/E66
```
