# E67 — Query-conditioned pooling: ask first, then write the packet (Q15)

**Status:** FULL RUNS COMPLETE 2026-12-17 — **FAIL both k=2 and k=4** vs
locked Q15 bands.

k=2: matched per-needle **7.03%**, mismatched **5.08%**, delta 1.95%,
all-k-correct 0.78%; best control 7.42% (shuffled; random 5.47%, zero
5.86%, no_context 5.08%). text_full 92.97%, text_trunc30 17.97%.
k=4: matched **5.86%**, mismatched **6.45%**, delta −0.59%, all-k-correct
0.0%; best control 7.62% (zero; shuffled 5.86%, random 6.45%, no_context
7.23%). text_full 67.97%, text_trunc30 18.75%.

Per-slot k=2: alpha 6.2% / beta 7.8%. k=4: alpha 2.3% / beta 8.6% /
gamma 6.2% / delta 6.2%. Per-position ~chance both (k=2 beginning 5.1% /
middle 4.1% / end 10.6%; k=4 3.9% / 5.6% / 8.2%).

Mechanism was live and strongly query-conditioned: k=2 matched-vs-mismatched
packet gap 0.928 (115% of packet abs 0.805), min pair 0.414, query gap 10.36,
injection moves logits 2.32, matched-vs-mismatched logits 2.245; k=4 packet
gap 0.502 (70% of abs 0.719), min pair 0.129, query gap 6.18, injection
moves logits 2.90, matched-vs-mismatched logits 0.703. So the near-chance
accuracy is not a dead hook or identical packets. Caveat: q_proj grew to
8.85 (k=2) / 5.84 (k=4) abs from 0.43, and k=2 train loss fell to 1.589
from 2.85 while held-out accuracy stayed 7.03% (k=4 train loss 2.66 ≈
chance); conditioning is selecting something, but not the answer fact, and
k=2 overfits. Locked Q15 FAIL -> query-conditioned single packets do not
break the single-slot wall at this budget; next diagnostic must check
whether pooling attends to the slot-name token instead of the answer code
token.

Documents carry k slot-labeled needle facts (k=2 and k=4 arms), randomized
positions, generated exactly as E65. For each (document, queried slot) the
sender produces ONE 20B attention-pooled packet (w16):

    q = base_query + q_proj(LayerNorm(slot_word_input_embedding(question)))
    raw_t = key(LayerNorm(h_doc))_t @ q / sqrt(D)
    scores_t = 2.0 * (raw_t - mean(raw)) / std(raw)
    pooled = sum_t softmax(scores)_t * LayerNorm(h_doc)_t

The question is encoded by the frozen sender's input embedding at the
slot-name token occurrence(s), mean over token pieces, LayerNormed, and
linearly projected. Keeps E66's per-token LayerNorm token-0 outlier fix and
query init std 0.5. Receiver gets that single packet + the same question,
injected at the same mid-layer site as E63/E64 (no slot embeddings).

**Smoke-driven stabilization (before/after scales, logged before full runs):**
- Sentence mean-pooled hidden question embedding: slot-question cosine
  0.99999 (template dominates), diff norm 0.11 vs vector norm 24. Switched to
  contextual slot-token hidden: pairwise slot cosine 0.82–0.88, q_gap 0.232,
  but 2-epoch smoke matched/mismatched packet gap still only 0.0105 (1% of
  packet abs 1.05).
- Raw attention logits at default init: score std ~0.23, softmax entropy
  4.945 vs uniform 4.970, max weight 0.012 vs uniform 0.0069 (near-uniform).
  Temp 8 raised pre-train packet gap to 36% of pooled scale, but smoke
  training drove attention one-hot (w_max 0.996) and some doc/slot pairs
  collapsed to identical packets (min pair gap 0.0 after 2 epochs).
- Final: frozen slot-word input embedding (pairwise slot cosine 0.50–0.75;
  q_emb_abs 0.757, q_cos_0v1 0.748, q_gap 0.564) + per-document
  standardized logits at fixed temp 2.0. Smoke 2 epochs: k=2 packet gap
  mean 0.117 (10.5% of packet abs 1.108), min pair 0.069; query gap 0.707;
  injection moves logits 2.37; matched-vs-mismatched logits 0.039;
  q_proj_out_abs 1.79. k=4 packet gap mean 0.059 (5.3% of abs 1.131), min
  pair 0.013; query gap 0.700; injection moves logits 3.08;
  matched-vs-mismatched logits 0.018; q_proj_out_abs 1.53. Attention stays
  broad (entropy ~2.3–2.6, w_max ~0.3), no identical-packet collapse.

**Controls:** matched, mismatched-query packet (packet written for slot j+1's
question, receiver asked slot j), shuffled (same slot/question from another
doc), random, zero, no_context, text_full; text_trunc30 secondary. Blind
reference: committed E65 k=2 40.2% / k=4 7.2% (same document generation).

**Budget:** SmolLM2-135M sender, Qwen2.5-0.5B receiver, 384 train docs / 128
test docs, 12 epochs, batch 32, lr 2e-3 AdamW, seed 6501. k=2 uses both slots
per doc (768 episodes/epoch); k=4 samples 2 of 4 slots per train doc each epoch
(768 episodes/epoch), test evals all 4 slots.

**Locked verdict bands (per ledger Q15):**
- FAIL iff matched k=2 <50% OR matched k=2 ≤ best_control_k2 + 10% OR
  (matched_k2 − mismatched_k2) ≤ 10%.
- SUPPORTED iff matched k=2 ≥80% AND matched k=4 ≥60% AND mismatched ≤
  2× best_control at both k=2 and k=4.
- PARTIAL otherwise (k=2 50–80%, or k=4 collapses while k=2 holds).

**Report:** matched per-needle by k, matched vs mismatched, all controls,
per-position, per-slot, all-k-correct, hook/path + packet/query scale checks.

```bash
python E67/e67_querypool.py --smoke --k 2 --out-dir /tmp/opencode/e67_smoke
python E67/e67_querypool.py --smoke --k 4 --out-dir /tmp/opencode/e67_smoke
python E67/e67_querypool.py --k 2 --out-dir runs/E67
python E67/e67_querypool.py --k 4 --out-dir runs/E67
```
