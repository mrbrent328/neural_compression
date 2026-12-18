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
