# E69 — Packet adapter demo: single-needle packet as frozen-model input adapter (Q17)

**Status:** FULL RUN COMPLETE 2026-12-17 — locked Q17 verdict **SUPPORTED**
(packet 99.22% vs text_full 97.66%, token cut 16.17x, reuse 99.22% on all
5 phrasings, controls at chance). Pre-registered in ledger Q17 before runs.

Single fact (one 20B attention-pooled packet, E64 single protocol with E66
per-token LayerNorm fix kept), held-out randomized-position docs. Tests the
adapter claims: accuracy vs text-full, receiver input-token reduction,
receiver prefill wall-clock on `AetalD`, packet bytes on disk, and same-packet
reuse across 5 question phrasings without sender re-run.

**Arms:** `text_full` (doc+question, no injection); `packet` (question + one
20B packet); `packet_reuse` (same packet, 5 held-out question phrasings, no
sender re-run); controls `shuffled` packet, `zero` packet (plus secondary
`no_context`). Chance = 6.25%.

**Locked Q17 bands:**
- `SUPPORTED` iff packet accuracy >= 90% of text_full accuracy AND receiver
  input-token cut >= 10x AND reuse accuracy within 5 points of single-question
  packet accuracy (>= packet - 0.05) AND shuffled/zero controls < 0.15 AND
  hook checks live.
- `FAIL` iff packet accuracy < 50% OR shuffled/zero >= 0.15 (controls above
  chance -> stop and check hook/path).
- `PARTIAL` otherwise (accuracy holds but reuse degrades, or another missed
  criterion; report exact criterion).

**Measurements:** accuracy per arm/phrasing; unpadded receiver input tokens
(prompt only) and padding; receiver prefill wall-clock (batch 16, 1 warmup +
3 timed passes, median) on AetalD; sender packet construction time; serialized
packet bytes on disk (20 B/packet int8 16B + fp32 scale 4B; 128 packets =
2,560 B payload) and round-trip check. Scale/hook logs: per-token LayerNorm
token-0 outlier reduction, packet gap, injection logit movement, attention
answer-code mass/entropy, 3 example docs.

**Scope honesty:** decode/generation speed unchanged (same frozen receiver);
win claimed only for prefill tokens/time/memory and zero-sender-rerun reuse.

## Smoke plumbing & scale log (not evidence; 2026-12-17)

Ran `--smoke` (32 train / 16 test docs, 2 epochs, 4 steps) on `AetalD`
(AetalD host, CPU-only, `torch_threads=6`; CUDA unavailable).

- Sender hidden outlier and LayerNorm fix: raw token-0 max abs **19,800.98**
  vs other tokens 143.11; per-token LayerNorm max abs **23.85** (unit-RMS
  tokens), pooled abs mean 0.2174.
- Attention weights sum max error `1.19e-7`; code spans 1–2 tokens.
  At 2 smoke epochs (4 optimizer steps) loss 2.979 -> 3.006 and answer-code
  attention mass 0.44% (entropy 4.568, max weight 0.065) — expected not to
  have learned at smoke budget; full budget is 20 epochs (480 steps).
- Packet/hook checks live: packet abs 0.453, neighbor packet gap mean 0.080
  (17.6% of abs, min 0.028), receiver adapter injection abs 0.102,
  injection moves logits mean-abs 1.316 vs no-injection (shuffled 1.316,
  zero 0.994, not allclose).
- Disk serialization: `packets_test.bin` 320 B for 16 packets = **20 B/packet**
  (int8 16B + fp32 scale 4B; `st_size` 320 B, one 4096B FS block; standalone
  `packet_000.bin` 20 B), disk round-trip max abs error **0.0**.
- Smoke accuracies (2 epochs, chance 6.25%): text_full 93.75%, packet 6.25%,
  reuse 6.25%, shuffled 6.25%, zero 6.25%, no_context 6.25% (FAIL band as
  expected for plumbing-only 4-step smoke; not evidence).
- Receiver input tokens: text_full mean **203.75** (range 101–455), packet
  standard **12.0** tokens -> smoke token cut **16.98x** (>=10x met on this
  sample; full run reports held-out mean).
- Receiver prefill wall-clock (16 smoke docs, batch 16, 1 warmup + 3 repeats
  median): text_full **22.07 s**, packet **0.67 s**, reuse total for 5
  phrasings **3.49 s** (per phrasing 0.67–0.72 s). Sender packet construction
  (captured hiddens, pool+adapter+quantize) median 0.0097 s = **0.61 ms/doc**;
  reuse sender calls = **0**.
- Full run: same code/budget/seed 5901/384 train/128 test/20 epochs; prefill
  timing on AetalD with 3 repeats per arm as pre-registered.

## Full results (held-out 128 docs; Q17) — SUPPORTED

**Training:** E64 single-needle protocol with E66 per-token LayerNorm fix
kept (query init 0.5, w16, seed 5901, 384 train / 128 held-out docs, 20
epochs, batch 16, lr 2e-3). Train loss 2.8525 -> 0.9696 (epoch 3) -> 0.0052
(epoch 4) -> 0.0006 (epoch 5) -> ~0 through epoch 20. LayerNorm scale check:
captured SmolLM2 hidden token-0 max abs **19,971.38** vs other tokens 143.11
-> after per-token LN max abs **23.85**; pooled abs mean 0.4677.

| Arm (128 held-out docs) | Accuracy | Count | Notes |
|---|---:|---:|---|
| `text_full` (doc+question, no injection) | **97.66%** | 125/128 | ceiling reference |
| `packet` (question + disk 20B packet) | **99.22%** | 127/128 | 101.6% of text_full |
| `packet_reuse` (5 phrasings, same packet) | **99.22%** | 127/128 each | every phrasing identical |
| `shuffled` packet control | 4.69% | 6/128 | ~chance |
| `zero` packet control | 6.25% | 8/128 | =chance |
| `no_context` secondary | 6.25% | 8/128 | =chance |

Chance = 6.25% (1/16). Reuse accuracy per phrasing (all **99.22%**):
1. "Tell me: which reference code labels this passage? Answer:" (E64 Q_TEST)
2. "Which reference code is assigned to this passage? Answer:"
3. "Please provide the reference code that tags this passage. Answer:"
4. "Identify the reference code attached to this passage. Answer:"
5. "State the reference code associated with this passage. Answer:"

**Locked Q17 verdict: SUPPORTED.** All criteria met: packet 99.22% >= 90%
of text_full 97.66% (ratio 1.016); receiver input-token cut **16.17x** >=
10x; reuse accuracy 99.22% >= packet - 0.05 (delta 0.0); shuffled/zero
controls < 0.15; hook checks live.

**Receiver input tokens (unpadded prompt tokens actually fed to receiver):**
- `text_full`: mean **194.05** tokens/doc (min 92, max 455; total 24,839
  unpadded; padded total 44,432 with batch-16 left padding).
- `packet`: mean **12.00** tokens/doc (total 1,536; padded total 1,536).
- token cut = 194.05 / 12.00 = **16.17x**.
- `packet_reuse`: 5 phrasings, per-prompt mean 11.6 tokens (phrasing means
  12/11/12/12/11; total 7,424 tokens over 640 prompts = 58 tokens/doc for
  all 5 questions, vs 970.3 tokens/doc for 5 text-full prompts).

**Receiver prefill wall-clock on `AetalD`** (CPU-only, CUDA unavailable,
torch_threads=6, batch 16, 1 warmup + 3 timed repeats over all 128 docs,
median; timing = receiver prompt tokenization + frozen receiver forward +
injection hook to candidate logits; injection vectors precomputed):
- `text_full`: median **131.79 s** total (samples 132.05, 131.58, 131.79),
  **1029.6 ms/doc**.
- `packet`: median **5.77 s** total (samples 5.758, 5.771, 5.775),
  **45.09 ms/doc** -> **22.84x** faster receiver prefill than text_full.
- `packet_reuse`: total for all 5 phrasings median **26.39 s**
  (206.17 ms/doc for 5 questions); per phrasing 5.09-5.40 s (39.8-42.2
  ms/doc; phrasing 1 5.38 s). Same packet, no sender re-run.
- Sender packet construction (pool + sender_adapter + quantize from
  captured sender hiddens; excludes frozen SmolLM2 forward and disk write):
  median **0.0784 s** for 128 docs = **0.612 ms/doc**.
- Reuse arm sender calls = **0**, sender time = **0.0 s** (packets read from
  disk; sender path not invoked).

**Packet bytes on disk:** payload format = raw 16 B int8 q + 4 B
little-endian fp32 scale = **20 B/packet**. Combined `runs/E69/packets_test.bin`
= **2,560 logical bytes** for 128 held-out packets (4,096 B filesystem block);
standalone `runs/E69/packet_000.bin` = **20 B** logical (4,096 B block).
Disk round-trip max abs error **0.0**; packet/reuse/control evaluations all
used the disk-loaded packets.

**Attention/span check (held-out 128 docs):** answer-code attention mass mean
**98.44%** (std 9.32%, min 0.08%, max 100%), entropy mean 0.0360 (std 0.106,
max 0.693), max weight mean 0.9892 (min 0.611, max 1.0); attention sums max
error `2.38e-7`; answer-code spans 1-2 tokens. Example docs (top tokens):
- doc 0 (`beacon`, position middle): ` beacon` **1.000** answer_code; code
  mass 100%.
- doc 1 (`delta`, position end): ` delta` **1.000** answer_code; code mass
  100%.
- doc 2 (`timber`, position middle): ` timber` **0.9931** answer_code,
  ` it` 0.0056 other, ` p` 0.0007 other, ` for` 0.0002 other; code mass 99.31%.

**Scale/hook checks (all asserted live):** packet abs 2.1796; neighbor
packet gap mean 2.8391 (130.3% of abs), min 0.0992; sender raw adapter output
abs 2.2024; receiver adapter injection abs 1.5191; injection moves candidate
logits mean-abs **4.5125** for packet, 4.4763 for shuffled, 2.6461 for zero
vs no injection (all not allclose). Controls at chance confirm the path is
live rather than a shortcut.

**Honest scope / caveats:** single seed, single synthetic-needle SQuAD task,
one frozen sender/receiver pair; packet accuracy (127/128) slightly exceeds
text_full (125/128) at n=128, plausibly because the pooled packet suppresses
distractor text, not a general LLM claim and no multi-fact claim. The win is
receiver prompt tokens/prefill/memory and zero-sender-rerun packet reuse;
decode/generation speed is expected unchanged (same frozen receiver, constant
injection add) and was not benchmarked. Sender packet-construction timing
excludes the frozen sender forward pass (captured hiddens input). Prefill
timing is CPU-only on AetalD and includes batch-16 padding.
