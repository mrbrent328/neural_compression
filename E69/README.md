# E69 — Packet adapter demo: single-needle packet as frozen-model input adapter (Q17)

**Status:** PRE-REGISTERED 2026-12-17 (ledger Q17), before any run.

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
