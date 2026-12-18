# E70 — Packet adapter on real SQuAD documents/questions + real Qwen 3B receiver (Q18)

**Status:** PRE-REGISTERED 2026-12-17 in `NORTHSTAR/EXPERIMENT_LEDGER.md` (Q18)
before any E70 train/eval run. Smoke runs are plumbing only and not evidence.

## Question

Does the E69 packet interface survive **real documents + real questions with
real answer spans (SQuAD)** and a **real frozen 3B-class receiver**? One
question per document, single seed; multi-fact is known broken (E65–E68) and
is not tested here.

## Model choice (logged)

- **Receiver:** frozen `Qwen/Qwen2.5-3B-Instruct` (36 layers, hidden 2048,
  fp32, CPU-only on this host `AetalD`). 3B chosen over 9B because 3B loads
  in ~12.3 GB fp32 (peak RSS ~19 GB with tokenizer/activations) within the
  host's 31 GB RAM, while 9B fp32 (~36 GB) does not fit and CPU decode would
  be much slower; no CUDA device is present on `AetalD` (VRAM N/A; report
  peak process RSS as host-memory proxy).
- **Sender:** frozen `SmolLM2-135M` (same as E69), middle-layer token
  hiddens, same E69 single learned-query attention pooling with E66 per-token
  LayerNorm fix kept before attention/key (query init std 0.5), sender
  adapter -> quantized 16-dim packet (16 B int8 + 4 B little-endian fp32
  scale = **20 B/packet**, same `E56.quantize`/`E59` wire format). Sender
  input is the document paragraph only (not the question), so the packet is
  made once per document and stored on disk.
- **Trainable modules:** frozen backbones; only E69-style sender attention
  pooling + sender packet adapter + receiver adapter train (no backbone
  weights train; mirroring E69's trainable set).

## Data (real SQuAD v1.1; deterministic)

Stream `rajpurkar/squad` (`train` for train docs, `validation` for held-out
docs). For each example in dataset order, normalize only outer display
whitespace for display but keep original `context`/`answer_start`; accept
the first qualifying question per **unique context**:
1. 80 <= context whitespace-word count <= 220 (bounded CPU length; real
   paragraphs, not fragments);
2. at least one gold answer is nonempty, <= 8 whitespace words, and occurs
   exactly at its `answer_start` in the context;
3. question nonempty and not previously used;
4. skip any context already used in train (held-out document split) for
   validation test selection.

Collect **256 train docs** (one question each, from `train`) and **64
held-out test docs** (one question each, from `validation`). Gold answers =
all answer strings for the selected question (training target = first valid
answer text, stripped). No synthetic facts/codes, no question paraphrases
(SQuAD v1.1 does not provide paraphrase questions for the same answer span,
so `packet_reuse` is skipped and logged as skipped).

## Prompt template (identical system message across arms)

System: `"Answer with only the answer span."`

User content:
- `text_full`: `"Context: {context}\nQuestion: {question}"`
- `rag_chunk`: `"Context: {retrieved_chunk}\nQuestion: {question}"`
- `packet` / controls / `no_context`: `"Question: {question}"`

Formatted with the Qwen2.5 chat template `apply_chat_template(...,
add_generation_prompt=True)` for model input. Token counts count the actual
receiver prompt tokens including chat-template tokens.

## Retrieval baseline (`rag_chunk`)

For each document, split its context into sentences
`re.split(r'(?<=[.!?])\s+', context.strip())`, greedily pack consecutive
sentences into chunks of <= 48 whitespace words (a single >48-word sentence
stays its own chunk). Tokenize chunks/questions as lowercase alphanumeric
`[a-z0-9]+`; BM25 (k1=1.5, b=0.75) with IDF estimated over all chunks from
the 256 train docs
`log((N - df + 0.5) / (df + 0.5) + 1)`. For each test doc retrieve the
single highest-scoring chunk from its own context (ties -> earliest); feed
that chunk as `Context:` in the same prompt template. Log retrieval method,
mean chunk words/tokens, and whether the retrieved chunk contains the gold
answer string (diagnostic). Also report packet vs rag_chunk head-to-head
regardless of verdict.

## Training protocol (single seed, pre-registered)

Seed **7001**; same optimizer/lr as E69: AdamW lr 2e-3, trainable sender
pooling + sender adapter (hidden 512 -> 16) + receiver adapter
(16 -> 256 GELU -> Qwen hidden 2048). Frozen receiver injection hook at the
middle decoder layer (`layers[len(layers)//2]`, layer 18 of 36) adding the
receiver-adapter vector to every token position (E56 `ReceiverHarness`).

Training objective: teacher-forced answer-token cross-entropy. Prompt =
chat template + assistant generation prefix; target tokens = first gold
answer text + `<|im_end|>` EOS. Compute frozen base-model hidden states and
apply `lm_head` only at answer-token prediction positions (all prompt/pad
labels -100) to save CPU/memory; receiver adapter injection vector computed
from the quantized sender packet (STE during training, E56 `quantize`).
**6 epochs**, batch **8**, 256 train docs (192 optimizer steps), loss logged
each epoch. (E69 used 384 docs/20 epochs/batch16; reduced here only because
the frozen 3B receiver is ~6x larger on a CPU-only host. This is the single
pre-registered budget adaptation.)

## Held-out arms (64 test docs)

- (a) `text_full`: full context + question, no injection.
- (b) `packet`: question only + one disk-loaded 20B packet injected.
- (c) `rag_chunk`: BM25-retrieved chunk + question, no injection.
- (d) `packet_reuse`: **skipped** (no paraphrase questions in SQuAD v1.1);
  explicitly report skipped.
- Controls: `shuffled` (test packets cyclically rolled by 1 doc, receiver
  adapter applied), `zero` (zero packets through receiver adapter),
  `no_context` (question only, no injection; floor).

Generation: greedy (`do_sample=False`), max 12 new tokens, EOS/pad stop;
decode only new tokens, truncate at first newline, strip whitespace,
no other postprocessing before SQuAD normalization.

## Metrics

- **Primary accuracy:** SQuAD normalized **exact match (EM)** averaged over
  docs (max over gold answers per doc; official SQuAD v1.1 normalization:
  lowercase, remove punctuation and articles a/an/the, collapse whitespace).
- **Secondary:** SQuAD **token F1** (multiset overlap on normalized tokens,
  max over gold answers, mean over docs).
- Receiver input tokens per arm: unpadded prompt token count mean/total/min/
  max + padded total; packet token cut = mean `text_full` prompt tokens /
  mean `packet` prompt tokens (>=5x criterion). Log rag_chunk tokens too.
- Receiver prefill wall-clock on `AetalD`: batch 8, time.perf_counter around
  receiver prompt tokenization + frozen receiver forward + injection hook to
  last-token logits (injection vectors precomputed), 1 warmup pass + 3 timed
  repeats over all 64 held-out docs; report median total seconds, per-doc ms,
  repeat samples, for `text_full`, `packet`, `rag_chunk`, controls.
- Memory: VRAM peak if CUDA available else N/A (CPU-only); log peak process
  RSS (host RAM) and model weight memory.
- Packet bytes: serialize all 64 held-out packets concatenated in doc order
  to `runs/E70/packets_test.bin` (20B each = 1,280 B logical), plus
  `runs/E70/packet_000.bin` (20 B); report `st_size`, filesystem block bytes,
  disk round-trip max abs error (<=1e-4), and evaluate packet/shuffled/zero
  from disk-loaded packets.
- Hook/scale checks (logged and asserted live): sender token-0 hidden raw
  max abs vs other tokens vs after per-token LayerNorm max abs; attention
  weights sum error and answer-span token mass/entropy/max-weight + span
  length sanity + 3 example docs with top-attended tokens; packet abs,
  neighbor packet gap mean/min and fraction of abs; sender adapter raw output
  abs; receiver adapter injection abs; injection changes last-token logits
  mean-abs vs no injection for packet/shuffled/zero (assert not allclose);
  disk round-trip; peak RSS. Assert packet gap >0 and gap/abs >0.005,
  injection moves logits for all three injected conditions, attention weights
  sum to 1 within 1e-4, answer spans nonempty. Do **not** require high
  answer-span attention mass (report honestly).

## Locked Q18 verdict bands (before runs)

Let `ratio_EM = packet_EM / max(1e-9, text_full_EM)`, `ratio_F1 =
packet_F1 / max(1e-9, text_full_F1)`, tokens cut as above. Primary verdict
uses EM; report F1 ratio and flag if the band differs under F1. Floor =
`no_context`; `controls_above_floor` iff
`max(shuffled_EM, zero_EM) > no_context_EM + 0.10` OR
`max(shuffled_F1, zero_F1) > no_context_F1 + 0.10`. Prior sanity (E58
lesson): if `no_context_EM >= 0.50`, flag prior-dominated task and FAIL as
inconclusive/task-flaw.

- **SUPPORTED** iff `ratio_EM >= 0.80` AND receiver token cut `>= 5.0x` AND
  not `controls_above_floor` AND prior sanity passes AND hook checks live.
- **PARTIAL** iff `ratio_EM` is 0.50–0.80 (or `ratio_EM >= 0.80` but token
  cut <5.0x / another non-FAIL criterion missed; report exact missed
  criterion).
- **FAIL** iff `ratio_EM < 0.50` OR `controls_above_floor` (stop, inspect
  hook/path) OR prior-dominated task OR hook checks not live.

Report all arms/controls, both EM and F1, token counts, timing, peak memory,
packet bytes, hook/scale logs, retrieval stats, and packet-vs-rag_chunk
head-to-head regardless of verdict.

## Honest scope / caveats

Single seed, single dataset split (SQuAD v1.1 train -> validation), one
question per document, one frozen sender/receiver model pair; no multi-fact,
no cross-dataset or multi-seed claim. Decode/generation speed is expected
unchanged (same frozen receiver; injection adds a constant vector per
forward) and is not claimed unless measured. Timing is CPU-only on `AetalD`
with fp32 3B receiver; VRAM peak is N/A on this host (report host RSS peak).
Real SQuAD answers are free-form spans; exact match/token F1 include wording
mismatches, not just semantic correctness. No threshold shopping: report the
locked band and unfavorable results honestly.

## Smoke plumbing & scale log (not evidence; 2026-12-17)

Ran `--smoke` (8 train / 4 test docs, 1 epoch = 1 step, timing repeats=1)
on `AetalD` (CPU-only, no CUDA, torch_threads=6). Model: frozen
`Qwen/Qwen2.5-3B-Instruct` fp32, 12.34 GB params, peak process RSS
**18.93 GB**; VRAM peak N/A (no CUDA device). Sender LN fix: raw token-0
hidden max **19,614.74** vs other 145.36 -> LN max 23.85; pooled abs 0.2165.

- Data smoke: train/test context words mean 134.0/114.2; RAG train chunks 31
  (mean 34.6 words), test top-chunk mean 40.0 words, answer-containment 1.00.
  Receiver prompt tokens: text_full mean **192.00**, packet mean **37.50**
  -> smoke token cut **5.12x**, rag mean 96.75.
- Training: 1 step, loss 4.3446 (expected noise at 1 step; not evidence).
- Attention check: answer-span mass mean **2.98%** (spans 2-10 tokens,
  entropy 4.902, max weight 0.025, weight-sum error 0.0) — at 1 step
  untrained pooling attends broadly; full run reports trained held-out mass.
- Packet disk: 4 packets = **80 B** (`packets_test.bin`, 20 B/packet),
  standalone `packet_000.bin` 20 B; disk round-trip max abs error **0.0**.
- Hook live: packet abs 0.331, neighbor gap mean 0.0279 (8.4% of abs, min
  0.0263), sender adapter raw output abs 0.331, receiver adapter injection
  abs 0.0371; injection moves last-token logits mean-abs **2.684** packet /
  **2.683** shuffled / **2.501** zero vs no injection (not allclose).
- Smoke arms (1 step, not evidence): text_full 4/4 EM, rag_chunk 4/4 EM,
  packet 0/4, shuffled/zero/no_context 0/4 (chance floor on 4 docs sample).
- Smoke prefill median (4 docs, one batch): text_full 13.67 s, packet 3.49 s,
  rag_chunk 7.22 s, no_context 3.61 s; total wall 181 s.
- Timing implementation note: prefill computes frozen base-model forward
  with injection hook + `lm_head` only on the last token (identical last-token
  logits; avoids wasted full-vocab lm_head over every prompt position).
- Full run: locked protocol above (256 train/64 test, 6 epochs, batch 8,
  seed 7001, timing repeats=3); smoke is plumbing only.

## Full results (held-out 64 SQuAD docs; Q18) — FAIL

**Locked Q18 verdict: FAIL (controls above `no_context` floor; stop/check
hook/path).** Independent of the control trip, packet EM is only **12.0%**
of `text_full` EM (`ratio_EM = 0.12 < 0.50`), also FAIL. No threshold
shopping; protocol and run are reported as-is.

**Training:** seed 7001, 256 train / 64 held-out SQuAD docs, 6 epochs,
batch 8 (192 steps), AdamW lr 2e-3. Train loss per epoch:
**2.2064 -> 1.7754 -> 1.6243 -> 1.4973 -> 1.4266 -> 1.3811** (32 steps/epoch,
~5 min/epoch on CPU-only `AetalD`; total wall **5,690 s**).

**Receiver / memory:** frozen `Qwen/Qwen2.5-3B-Instruct` fp32, 36 layers,
hidden 2048, injection hook at layer 18/36, 12.34 GB parameters; peak
process RSS **21.43 GB**. CUDA unavailable on `AetalD`; VRAM peak **N/A**
(CPU-only), reported host RSS as proxy. Sender LN fix scale check: raw
SmolLM2 token-0 hidden max abs **20,043.13** vs other tokens 145.36 ->
after per-token LN max abs **23.85**; pooled abs mean 0.4189.

**Data scope actually selected:** train 256 docs span 7 articles
(`Frédéric_Chopin` 53, `University_of_Notre_Dame` 49, `Beyoncé` 49,
`Montana` 38, `Genocide` 26, `Antibiotics` 21, `Sino-Tibetan_relations_
during_the_Ming_dynasty` 20); held-out 64 docs span 2 articles (`Warsaw` 33,
`Super_Bowl_50` 31); 0 context overlap between splits. Context words mean
130.8 train / 121.7 test. This is a narrow article slice from taking the
first qualifying SQuAD docs, not a broad SQuAD benchmark.

**RAG baseline:** 920 train chunks, mean 36.4 words; test top-1 BM25 chunk
mean 38.1 words; retrieved chunk contains the gold answer string in
**93.75%** of test docs. Method exactly as pre-registered (sentence chunks
<=48 words, BM25 k1=1.5 b=0.75, own-context top-1 chunk).

| Arm (64 held-out docs) | EM | Count | Token F1 |
|---|---:|---:|---:|
| `text_full` (context + question) | **78.13%** | 50/64 | 0.8325 |
| `packet` (question + disk 20B packet) | **9.38%** | 6/64 | 0.1656 |
| `rag_chunk` (BM25 top chunk + question) | **71.88%** | 46/64 | 0.7926 |
| `shuffled` control (packet rolled by 1 doc) | 9.38% | 6/64 | 0.1733 |
| `zero` control (zero packet through receiver adapter) | **15.63%** | 10/64 | 0.2235 |
| `no_context` floor (question only, no injection) | 0.00% | 0/64 | 0.0343 |

`packet_reuse`: **skipped** (SQuAD v1.1 provides no paraphrase questions for
the same answer span). Head-to-head regardless of verdict: `packet` trails
`rag_chunk` by **-62.5 EM points** and **-62.7 F1 points**; `rag_chunk` is
92.0% of `text_full` EM using 89.75 mean prompt tokens vs 205.77 text_full
(2.29x fewer tokens) and 119.02 s vs 283.55 s prefill (2.38x faster).

**Verdict checks:** `ratio_EM = 0.09375 / 0.78125 = 0.120` (FAIL: <0.50);
`ratio_F1 = 0.16555 / 0.83250 = 0.199`. Receiver input token cut
`205.766 / 34.516 = 5.96x` (meets >=5x, but does not rescue FAIL).
`controls_above_floor = True`: `zero` EM 0.156 > `no_context` EM 0 + 0.10,
and max(shuffled, zero) F1 0.224 > `no_context` F1 0.034 + 0.10. Note
`no_context` EM = 0.00 < 0.50 so the literal prior-sanity threshold was not
tripped, but the control floor rule did trip; diagnosed below. Hook checks
asserted live.

**Receiver input tokens (unpadded prompt tokens including chat template):**
- `text_full`: mean **205.77** (min 130, max 359; total 13,169; padded total
  17,696 at batch 8).
- `packet`: mean **34.52** (min 29, max 46; total 2,209; padded total 2,656).
- `rag_chunk`: mean **89.75** (min 58, max 141; total 5,744; padded total
  7,120).
- token cut = 205.77 / 34.52 = **5.96x**.

**Receiver prefill wall-clock on `AetalD`** (CPU-only, torch_threads=6,
batch 8, 64 docs, 1 warmup + 3 timed repeats; tokenization + frozen receiver
forward + injection hook to last-token logits; injection vectors
precomputed; median):
- `text_full`: **283.55 s** total (samples 272.38, 285.06, 283.55; warmup
  272.82 s), 4,430.5 ms/doc.
- `packet`: **51.16 s** total (samples 51.16, 50.74, 51.19), 799.4 ms/doc.
  Prefill only 5.54x faster than text_full here (CPU-bound 3B receiver).
- `rag_chunk`: **119.02 s** total (samples 120.41, 118.58, 119.02), 1,859.8
  ms/doc.
- `shuffled`: 51.00 s; `zero`: 48.67 s; `no_context`: 48.22 s.
- Sender packet construction (pool + sender_adapter + quantize from captured
  hiddens; excludes frozen SmolLM2 forward and disk write): median **0.0378 s**
  for 64 docs = **0.591 ms/doc**.
- Decode/generation speed was not benchmarked (expected unchanged; not
  claimed).

**Packet bytes on disk:** 64 packets x (16 B int8 + 4 B little-endian fp32
scale) = **1,280 B logical** in `runs/E70/packets_test.bin` (4,096 B fs
block); standalone `runs/E70/packet_000.bin` 20 B logical (4,096 B block).
Disk round-trip max abs error **0.0**; packet/shuffled/zero evals all used
disk-loaded packets. Hook/scale checks live and asserted: packet abs 0.9302,
neighbor packet gap mean 0.5647 / min 0.0856 (60.7% of abs), sender adapter
raw output abs 0.8401, receiver adapter injection abs 0.5819; injection moves
last-token logits mean-abs **3.960** (packet), **3.846** (shuffled),
**3.992** (zero) vs no injection (all not allclose).

**Attention / answer-span check (held-out 64 docs):** answer-span attention
mass mean **0.0291%** (std 0.16%, min 2.1e-10, max 1.28%), entropy mean
0.9346, max weight mean 0.7101, attention sums max error 3.58e-7, answer
spans 1-16 tokens. Pooling collapsed to one/few positions: in the three
logged examples the top weights concentrate on occurrences of ` with`
(doc0 63.4% + 36.0%, doc1 62.8% + 21.2%, doc2 76.9%), not answer spans.
Do not require high answer-span mass; reported honestly as requested.

**Diagnosis of the FAIL / control trip (stop-and-check):**
1. **Packet carries no usable document information in this setup.** `packet`
   and `shuffled` have identical EM (9.38%, 6/64 each), identical predictions
   on 35/64 docs, and packet has only one correct doc not also correct under
   shuffled. `packet` ≈ `shuffled` shows the receiver is not reading packet
   content.
2. **Control trip is an injection-bias / formatting-prior artifact, not
   packet signal.** `no_context` has 0% EM because 60/64 outputs are literal
   meta strings (`span(...)`, e.g. `span(AFC)`, `span Carolina Panthers`);
   its F1 is 0.034. Passing a zero packet through the receiver adapter (which
   has a learned bias) injects a constant steering vector and flips outputs
   to bare answer spans, exposing Qwen2.5-3B's pretraining/memorization prior
   on public SQuAD validation (zero-arm EM 15.63%, F1 0.2235; by article,
   Warsaw 24.2% EM vs Super Bowl 50 6.5%). Thus the pre-registered
   controls-above-floor rule correctly flags the task: a frozen public-SQuAD
   receiver has a nontrivial prior once answer formatting is enabled, even
   though `no_context` EM was masked by meta-format replies.
3. **Sender pooling collapsed to a single/common token.** The question-
   agnostic single learned-query pooling (E69 design) had no explicit
   answer-code supervision here and collapsed onto frequent function-word
   positions (` with`); answer-span mass ~0.03%, entropy 0.93. E69's
   synthetic answer code was a distinct token the pooling could latch onto;
   real SQuAD answers are not.
4. **Training loss fell for the control shortcut.** Train CE 2.21 -> 1.38
   over 192 steps, but held-out packet accuracy stayed near zero-control
   level: the learned receiver adapter bias + question/domain prior explains
   the loss drop more than document-specific packet use.
5. **Narrow article slice and public-data prior.** Train/test spans only 7
   vs 2 articles (disjoint contexts but topically concentrated); SQuAD
   validation is public and likely in the receiver's pretraining, which
   compounds the control-floor issue. This does not change the locked FAIL
   but bounds any claim.

**Honest scope / next diagnostic:** single seed, single dataset/split,
one question per doc, one frozen SmolLM2-135M sender / Qwen2.5-3B-Instruct
receiver pair, CPU-only timing (fp32, VRAM N/A, host RSS 21.43 GB).
No multi-fact, reuse, cross-dataset, or decode-speed claim. Packet 20B
interface did **not** survive real SQuAD QA with a 3B receiver at this
budget; `rag_chunk` retains most text_full accuracy at 2.3x fewer tokens.
Next experiment should (a) use prior-proof / formatting-matched controls
(and measure `no_context` in answer-mode prompt), (b) test question-
conditioned pooling or larger/multi-token states rather than question-
agnostic single-token pooling, and (c) improve article diversity and/or
use non-public QA to limit receiver memorization. Artifacts: `runs/E70/`
(`e70_full.json`, `packets_test.bin`, `packet_000.bin`,
`e70_full_adapters.pt` saved locally).
