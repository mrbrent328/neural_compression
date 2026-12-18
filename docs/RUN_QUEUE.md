# Run queue — designed tests awaiting free compute

Designed and smoke-tested 2026-12-11. **Smoke results are plumbing checks,
not evidence.** Run in order; each item's decision rule gates the next
where stated. Times below are measured on this CPU-only box unless noted.

## 0. (Doc task, zero compute) Fill the NORTHSTAR ledger

`NORTHSTAR/EXPERIMENT_LEDGER.md` currently has zero entries. Transcribe the
classifications from `NEURAL_COMPRESSION_AUDIT.md` (activation-aware SHOWN;
E15/E16 FAILED; E18 blanket claim RETIRED; E24–E29 geometry SHOWN-local /
axes NOT SHOWN; E41 SUPPORTED/UNSTABLE; Test10 OPEN) plus: E37 SUPPORTED
(single world, pending item 1), E43/E44 SHOWN-in-synthetic-protocol,
E45 addressing SHOWN / payload width-bound, scaling-500step SHOWNs
downgraded per their own table + the 5,000-step follow-up. Fix internal
labels in E10/E11/E12 summaries when next touched.

## 1. E52 — E37 multi-world replication (~3 min CPU) — ✅ RAN 2026-12-11: ROBUST

Result (`runs/E52/e52_full.json`): 10/10 worlds full F1 ≥ 0.50 (0.504–0.648),
no-relations F1 = 0 in 10/10, reconstruction match 10/10; phase robustness
stable. E37 upgraded SUPPORTED → SHOWN across worlds (synthetic system).

```bash
python E52/e37_replication.py --out-dir runs/E52
# optional: python E52/e37_replication.py --phase-robustness --out-dir runs/E52   (+~2 min)
```

10 worlds × 16.4 s measured. Smoke already verified: world 36 reproduces
committed E37 exactly (recon 0.1717, full F1 0.5534, no-relations F1 0.0,
minimum 64 relations).
**Gate:** ROBUST iff F1 ≥ 0.50 in ≥8/10 worlds, no-relations F1 = 0 in all,
recon match in ≥8/10 → E37 upgrades to SHOWN-across-worlds. Else stays
SUPPORTED; report per-world table in `runs/E52/e52_full.json`.

## 2. E51 — packet transfer test (~5–15 min CPU estimated) — ✅ RAN 2026-12-11: MIXED (refined below)

Result (`runs/E51/e51_full.json`, 18 s wall): paired 70.9%; adapter-swap 0.55%
and full-swap 1.95% (chance 1.56%) — existing receivers cannot read another
pair's packets. But frozen trained sender + fresh receiver = **73.5%** vs
random-sender control 9.0% (6/6 inits) — sender codes are transferable
structure a new reader can learn. Refined verdict: *pair-aligned decoding,
transferable sender codes* → sequential training licensed for E53.
Bits sweep (paired): w1 8% · w2 19% · w4 48% · w8 63% · w16 72%.

```bash
python E51/e51_transfer.py --out-dir runs/E51
```

3 dataset seeds × 12 trainings (pairs A/B/C, fresh receivers ×2 inits ×2
sender conditions, bits sweep 1/2/4/8/16) × 60 epochs. Smoke extrapolated
from 21 epoch-units in ~1 s → order 10² epoch-units/min; measure actuals
from per-seed timing lines in the output.
**Gate:** swap > 0.05 → TRANSFERABLE (Phase 2 may train sender/receiver
independently). Swap ≤ 0.05 and arm3 ≤ arm4+0.02 → PAIR-PRIVATE (Phase 2
must co-train adapters). Else INCONCLUSIVE. Verdict computed mechanically
in `e51_full.json:aggregate.interpretation`.

## 3. PS-LM stage-1 curve pilot — tiny tier on CPU (~3 h) — ✅ RAN 2026-12-11: INCONCLUSIVE

Result (`runs/ps_lm_pilot_tiny/pilot_summary.json`, 20M tok/run on corpus.txt):
final val means dense 1.654 / lowrank 1.580 / latent 1.607; paired
latent−lowrank diffs disagree by seed (−0.024 @1337, +0.077 @2027; mean
+0.027, between gates). Dense best early then overfits repeated corpus;
lowrank/latent improve to end. Latent throughput −24.8% vs lowrank at tiny
CPU scale (cf. −3% measured at research_small scale). Seed noise at n=2 +
100-epoch repetition ⇒ this tier cannot decide; item 4 (diverse data) is
the real gate. Checkpoints in per-run dirs are NOT committed.

```bash
python -m ps_lm.pilot --tier tiny --text-file corpus.txt --tokens 20000000 \
  --seeds 1337 2027 --output-dir runs/ps_lm_pilot_tiny
```

6 runs (3 modes × 2 seeds) × 20M tokens. Tiny tier measured ~10–18k tok/s
on this box (batch-2 smoke; expect similar at batch 16) → ~20–35 min/run.
Curves interpolated at 25/50/75/100% tokens; paired latent−lowrank diff
per seed. **Gate:** mean diff ≤ +0.02 nats → stage-2 sweep justified;
> +0.05 → STOP/PIVOT (Plan B: post-hoc dense→latent distillation, design
doc §4); between → inconclusive, report curves. Output:
`runs/ps_lm_pilot_tiny/pilot_summary.json` (+ per-run `metrics.jsonl`).

## 4. PS-LM stage-1 — research_small tier on GPU (half day, gated on item 3) — ✅ RAN on CPU 2026-12-11: PROCEED

Result (`runs/ps_lm_pilot_rs/pilot_summary.json`): 10M tokens, FineWeb bins
(vocab 32000), seed 1337, lowrank vs latent. Final val 5.8564 vs 5.8619
(paired diff **+0.0055 nats**, curves converge: +0.026 → +0.006 → +0.005);
latent persistent 24.0M vs lowrank 29.6M (−19%) at equal quality;
throughput overhead +7.6%. Single seed, undertrained regime — PROCEED to
multi-seed stage-2 sweep justified, not yet a scaling claim. Dense arm
was omitted for time (tiny-tier dense results stand separately).

Systems pilot FIRST (100 steps/mode, measure tok/s + peak memory; kill if
latent overhead >15% vs low-rank), then:

```bash
# data: 32k-vocab bins (see experiments/E49_LLM_SCALE.md; ~5 GB cache, check disk first)
python experiments/e49_download_fineweb.py --output-dir data/e49_fineweb_v1
python -m ps_lm.pilot --tier research_small --data-dir data/e49_fineweb_v1 \
  --tokens 50000000 --seeds 1337 2027 --bf16 --output-dir runs/ps_lm_pilot_rs
```

CPU at this tier measured ~700 tok/s (50M tokens ≈ 20 h/run) — GPU only.
Token budget: set from measured tok/s × available window; equal tokens
across modes regardless. Same gates as item 3. Do not proceed to
`ps9b_equiv` unless this passes at two seeds.

## 5. E43 Phase 2 (pretrained-model communication) — ✅ BUILT as E53, RUNNING 2026-12-11

Gate cleared by E51's refined verdict (sequential training licensed).
Implemented in `E53/e53_phase2.py`: Qwen2.5-0.5B sender → quantized packet →
SmolLM2-135M receiver injection, fictional entities/colors, controls incl.
wrong-pair and text-oracle. Smoke verified (oracle 1.0, controls at chance).
Full run in progress at time of writing; results → `runs/E53/e53_full.json`.

**Result (2026-12-11, 7.2 min wall): SUPPORTED.** Paired A 96.9%, paired B
96.1% on held-out fictional entities + held-out question template; shuffled
14.1% / random 11.7% / zero 12.5% / no-injection 12.5% (chance); wrong-pair
25.0% (partial cross-pair alignment, not zero); text-oracle 88.3% (packet
receiver beats frozen-reading oracle — note oracle gets no trained adapter);
sender probe 99.2%/96.1%. Two frozen pretrained models from different
families/tokenizers communicate a fictional fact through a 20-byte learned
packet, causally (controls). Caveats: statement literally contains the
answer token (sender encoding is easy); single attribute, 8 classes;
adapter alignment is still pair-trained (wrong-pair ≪ paired).

## 6. E54 inferential two-attribute — ✅ RAN 2026-12-11: PARTIAL

Result (`runs/E54/e54_full.json`, 15.3 min): color paired 49.2% (B 65.6%),
shape paired 28.1% (B 32.8%); controls 9–14%; wrong-pair ≈chance;
text-oracle ≈chance (predicted). Sender probes: color 54–64%, shape
25–34% — sender inference from invented codes under held-out phrasing is
the bottleneck (shape codes `glyph-a…h` differ by one subtoken; mean
pooling dilutes). Receiver saturates sender information in both attributes.
Follow-up E55: distinct shape code words + mean⊕last-token pooling.

## 7. E55 sender-fix test — ✅ RAN 2026-12-11: FAIL (diagnosis refuted, then localized)

Result (`runs/E55/e55_full.json`): color paired 58.6%/60.9%, shape
19.5%/20.3% (worse than E54); probes color 71.9%/60.2%, shape 17.2%/17.2%.
Post-hoc raw-hidden probe diagnostic: **mean-pooling probes 96.1% color /
76.6% shape on held-out phrasing; last-token 16.4%/14.1%; concat 50%/16.4%.**
Last-token hidden = template shortcut. Conclusion: representation is fine
(mean-pooled); Stage-A packet training (16-dim STE bottleneck, joint
probes) is the bottleneck. E56: mean-only pooling, packet 32, wider/longer
sender training, E55 code words retained.

## 8. E56 sender-capacity fix — ✅ RAN 2026-12-11: SUPPORTED

Result (`runs/E56/e56_full.json`, 15.5 min): color paired 79.7% (B 95.3%),
shape paired 83.6% (B 79.7%); probes color 85.2%/98.4%, shape 81.3%/79.7%
(raw ceilings 96.1%/76.6%); controls ≤13.3%; wrong-pair 15.6%/8.6%;
text-oracle ≈chance. Vs E54 shape paired 28.1%→83.6%. **Two inferred
attributes (never stated), one 36-byte packet, unseen entities, held-out
sender phrasing + receiver questions: SUPPORTED.** Caveats: arbitrary
code mapping learned from training entities; pair alignment required
(wrong-pair ≈chance; fresh receivers can learn a trained sender per
E51/E53); 36 B for 6 bits — no compression claim.

## 9. E56 rate–distortion sweep — ✅ RAN 2026-12-11

Pair-A paired accuracy vs packet width (wire = width+4 B):
w2/6B: color 34% shape 19% · w4/8B: 54%/44% · **w8/12B: 84%/83% (knee)** ·
w16/20B: 76%/65% (dip = seed noise) · w32/36B: 80%/84%. Production
operating point ≈ 12 bytes/message for two-attribute transfer.
Artifacts: `runs/E56_sweep/w{2,4,8,16}/`.

## 11b. E59 prior-proof document packet — ✅ RAN 2026-12-12: SUPPORTED

Paired 45.3% vs trunc30 5.5% / controls ≤7.0% (chance 6.25%); text_full
100%. Packet preserves random code needle from real ~170-token paragraphs
where truncation loses it. Artifacts: `runs/E59/e59_full.json`.
(Sweep arms in queue3 initially failed on a pilot CLI arg bug — fixed
with CLI regression test, relaunched as queue3b.)

## 13. PS-LM stage-2 sweep (latent rank/z, seed1337, 10M tok) — ✅ RAN 2026-12-12

| Arm | Final val | Persistent | Wall |
|---|---:|---:|---:|
| latent r64 z16 | **5.811** | 23.97M | 145m |
| latent r128 z32 | 5.822 | 24.01M | 150m |
| latent r128 z64 | 5.834 | 24.03M | 150m |
| latent r256 z16 | 5.841 | 24.07M | 164m |
| latent r128 z16 (ref) | 5.862 | 24.00M | 148m |
| lowrank r128 (ref) | 5.856 | 29.63M | 138m |
| dense (ref) | 5.523 | 41.03M | 164m |

All latent arms ≤ lowrank at −19% persistent params (flat vs rank/z as
predicted); arm ordering within seed noise (±0.03 spread). Candidate
operating point: r64 (best val, fastest latent). Dense quality gap
remains 0.29 nats. Artifacts: `runs/pslm_sweep_{r64,r256,z32,z64}/`.

## 14. PS-LM stage-2 confirmations — ✅ COMPLETE 2026-12-12/13: PROCEED (2 seeds + 30M)

r64 seed2027 final 5.858 (paired diff vs lowrank2027 −0.023); r32 seed1337
5.828 (−0.028 vs lowrank1337). Long-30M trio (seed1337): latent r64 5.137 /
lowrank 5.166 (diff −0.030, third confirmation) / dense 4.878. Latent−dense
gap stable: +0.274@25% → +0.259@100% (30M). Walls 425m/404m/485m.
seed2027 pair completed 2026-12-13 (latent 5.1810 vs lowrank 5.1872,
diff −0.006, overhead +7.0%): all 4 seed×budget cells latent ≤ lowrank.
Artifacts: runs/pslm_long30_{lat_r64,lowrank,dense}/ summaries committed;
checkpoints local-only.

r64 seed2027 (10M), r32 seed1337 (10M), then 30M-token trio seed1337
(latent r64 / lowrank / dense). Questions: does r64 hold on a second seed?
does r32 extend the frontier? does the latent−lowrank gap hold/widen at
30M tokens (dense gap trajectory too)? Script: docs/run_queue4_stage2.sh.

## 15. Pre-long queue results (2026-12-12)

- **E41 full rerun (seed41): NEGATIVE replication.** Memory degrades the
  frozen predictor: full-feature cosine 0.542 vs base 0.568; masked-homonym
  0.456 vs base 0.490, context curve declines with more context. Alias
  consistency strong (0.988). E41 stays SUPPORTED-MECHANISM/UNSTABLE with a
  documented negative run (previously prose-only). `artifacts/E41_relational_concept_memory.json`
- **E40 vs zlib-9: LOSES on all 9 files** (exact reconstruction everywhere).
  Text files +40–80% larger than zlib-9; repeated-pattern synthetic
  4635 B vs 260 B. Adaptive-vs-fixed gains don't survive external baseline.
  `runs/E40/bench.json` (bench script fixed: sys.path + return_stats).
- **E60 chunked packets: FAIL both widths** (w16 7.0%, w8 4.7% ≈ chance;
  text_full 100%). Sum aggregation drowns needle chunk. E59 single-packet
  (45.3%) stands. `runs/E60/`
- **E46-B4.1 (Qwen2.5-0.5B host substitute): PARTIAL generalization.**
  Validation 0.5%→~29%; full-256-bank top1: seen+familiar 24.0%,
  seen+novel 30.4%, unseen+familiar 53.1%, unseen+novel 23.7% (chance
  0.4%); nested scaling unseen+novel bank8 76.6% → bank256 21.1%
  (mean rank 1.3→11.8). Addressing generalizes partially, wording
  familiarity dominates entity novelty; payload still untrained by design.
  `runs/E46B/B41/e46b4_1_report.json` (activations/adapters local-only)

## 16. Queue-7 mechanism results — ✅ COMPLETE 2026-12-13

- **Bootstrap CI (30M s1337 pair):** diff −0.0276, block CI [−0.0291,−0.0261]
  (244×8192-token blocks, full 2M val). Eval noise ruled out.
- **Frozen-random constructor (r64, 10M, s1337): 5.8200** vs learned 5.8110
  (diff +0.0090; frozen ahead at steps 180–240). Constructor learning ≈ 0
  at this scale — shared random basis + trained z carries the effect.
- **Fourier-off (bands=0): 5.8190** (+0.008 vs learned). Fourier features
  ≈ unused at this scale.
- **Lowrank curve @1337:** r32 5.8682@25.2M · r64 5.8432@26.7M ·
  r128 5.8564@29.6M · r256 5.8328@35.5M. Latent r64 (5.811@24.0M)
  dominates every point (best val, fewest params).
- **Third seed (31415, 10M):** latent 5.9368 vs lowrank 5.9559 (diff −0.019).
  All 5 latent−lowrank cells now negative (mean −0.025).

## 17. Q8 equal-persistent dense control — ✅ RAN 2026-12-15: DENSE WINS (claim vs dense fails)

Pre-registered (ledger, before runs): d384/ff800 = 23,992,704 (+0.102%).
Dense-eq beats latent r64 at equal storage on both seeds and both budgets
(10M: −0.127/−0.133; 30M: −0.118; bootstrap CI [+0.134,+0.138] for
latent−dense). Storage-efficiency claim survives only vs low-rank.
Artifacts: `runs/pslm_dense_eq_*/`, `runs/bootstrap_ci_denseeq_s1337.json`.

## 18. E63 sender attention pooling — ✅ RAN 2026-12-16: SUPPORTED + LIFT

Chunked paired 100% and single paired 100% (controls ≤8.6%, chance 6.25%,
text_full 100%). Attention pooling inside sender recovers needle
extraction where mean pooling (E60) and packet aggregation (E61) failed;
lifts single-packet 45.3%→100%. Caveat: needle always in tail sentence.
Artifacts: `runs/E63/`.

## 19. E64 needle-position — ✅ RAN 2026-12-16: single POSITION-INVARIANT, chunked ARTIFACT

Single rand/rand 98.4% and tail→rand transfer 97.7% (per-position ≥94%);
chunked rand/rand 5.5% ≈ chance at all positions. Sender attention
pooling is genuinely content-based; chunking (per-chunk pooling + sum)
is the failure mode. Production design: single pooled packet.
Artifacts: `runs/E64/`.

## 20. E65 multi-needle packet capacity — ✅ RAN 2026-12-16: COLLAPSE (one packet = one fact)

Per-needle paired vs k (20B, w16): k=2 40.2%, k=3 27.1%, k=4 7.2%, k=6 13.9%;
k=6 @36B 6.8%. Controls ≤8.3%; text_full 93.0/82.3/68.0/60.3/60.3%.
All-k-correct = 0.0 everywhere; k=2's 40.2% is single-slot extraction only.
Locked Q13 collapse-at-k=2 band → one attention-pooled packet = one fact;
multi-fact needs multiple packets or another query mechanism. Artifacts: `runs/E65/`.

## 25. E70 packet adapter on real SQuAD + frozen Qwen 3B receiver — ✅ RAN 2026-12-17: FAIL (controls above floor)

Locked Q18 verdict **FAIL** (1 seed, 64 held-out docs, 256 train docs, 6 epochs,
batch 8, seed 7001, CPU-only AetalD): `controls_above_floor=True` and
`ratio_EM=0.12` (<0.50). text_full EM **78.13%** (F1 0.8325), packet **9.38%**
(F1 0.1656; 6/64), **rag_chunk BM25 top-1 71.88% (46/64, F1 0.7926)**,
shuffled 9.38%, zero 15.63% (F1 0.2235), no_context 0.00% (F1 0.0343).
Packet trails rag_chunk by −62.5 EM pts / −62.7 F1 pts; rag_chunk reaches
92.0% of text_full EM with 2.29x fewer tokens and 2.38x faster prefill.
`packet_reuse` skipped (SQuAD has no paraphrase questions). Token cut
**5.96x** (text_full 205.77 vs packet 34.52 mean prompt tokens; rag_chunk
89.75). Receiver Qwen2.5-3B-Instruct fp32 12.34 GB params, peak RSS
**21.43 GB**, VRAM N/A (no CUDA). Prefill median: text_full 283.55 s,
packet 51.16 s, rag_chunk 119.02 s; sender construction 0.0378 s
(0.591 ms/doc, excludes frozen sender forward). Packets 20 B each, 64
packets = 1,280 B (`runs/E70/packets_test.bin`), round-trip error 0.0;
hooks live (logits move 3.96 packet / 3.85 shuffled / 3.99 zero vs no
injection). Diagnosis: packet ≈ shuffled (35/64 identical predictions),
attention collapsed onto ` with` positions (answer-span mass 0.029%,
entropy 0.93); zero injection bias flips no_context's `span(...)` meta
replies (60/64) into bare spans and exposes Qwen public-SQuAD prior
(zero EM 15.63%; Warsaw 24.2% vs Super Bowl 50 6.5%). Train docs only 7
articles / test docs only 2 articles (disjoint contexts, narrow slice);
E58-style control-floor rule correctly stopped/flagged the run. Artifacts:
`runs/E70/` (JSON, packet binaries, adapters checkpoint).

## 24. E69 packet adapter demo (single needle, reuse + prefill/token claims) — ✅ RAN 2026-12-17: SUPPORTED

Locked Q17 verdict **SUPPORTED** (1 seed, 128 held-out docs, chance 6.25%):
text_full **97.66%** (125/128), packet **99.22%** (127/128; 101.6% of
text_full), packet_reuse **99.22%** on all 5 held-out question phrasings
(zero sender re-runs), shuffled 4.69%, zero 6.25%, no_context 6.25%.
Receiver input tokens cut **16.17x** (text_full mean 194.05 vs packet 12.00
tokens/doc; reuse 11.6/prompt, 58 tokens/doc for 5 questions). Receiver
prefill on AetalD CPU-only (batch16, 1 warmup + 3 repeats median):
text_full **131.79 s** (1029.6 ms/doc) vs packet **5.77 s** (45.09 ms/doc,
**22.84x** faster) vs reuse 5 phrasings **26.39 s** total; sender packet
construction 0.0784 s (0.612 ms/doc from captured hiddens; excludes sender
forward). Packet on disk **20 B/packet** (int8 16B + fp32 scale 4B): 128
packets = **2,560 B** payload; disk round-trip max error 0.0, all evals
from disk-loaded packets. Attention answer-code mass 98.44% (entropy 0.036,
max weight 0.989); hook live (packet abs 2.18, neighbor gap 2.84 mean/0.099
min, injection moves logits 4.51 vs no injection). LayerNorm fix: token-0
hidden max 19,971 -> LN max 23.85. Caveats: single seed/task; packet
127/128 slightly > text_full 125/128 at n=128; win is prefill/tokens/memory
and reuse; decode/generation speed expected unchanged (not benchmarked).
Artifacts: `runs/E69/` (JSON, packet binaries, adapters checkpoint).

## 23. E68 diagnostic: where does query-conditioned pooling look? — ✅ RAN 2026-12-17: MIXED

E67 k=2 attention mass on 256 held-out episodes: queried slot-name 0.094%,
queried answer-code 0.034%, other slot-name 0.069%, other answer-code 0.030%,
all other tokens **99.77%** (entropy 2.358, max weight 0.396). E64 single
reference: paired 99.22%, answer-code mass **94.68%** (entropy 0.212).
Oracle arms same E67 adapters: matched 7.03%, oracle answer-code 4.69%,
oracle slot-name 7.03%; all-2 0.78% / 0.0% / 0.78%. Locked Q16 verdict
**MIXED** (mass split; oracle answer <20%): attention ignores both fact
spans and even forced answer pooling fails with E67 adapters; both selection
and capacity/adapters bind. k=4 and frozen-q_proj retrain omitted (not
cheap; no checkpoints). E64 retrain init-order fix noted in README/ledger.
Artifacts: `runs/E68/`.

## 22. E67 query-conditioned pooling (ask first, then write the packet) — ✅ RAN 2026-12-17: FAIL both k

k=2 matched 7.03% per-needle, mismatched 5.08%, all-k 0.78%; k=4 matched
5.86%, mismatched 6.45%, all-k 0.0%. Best controls 7.42% (k=2) / 7.62%
(k=4); text_full 92.97% / 67.97%. Hook strongly query-conditioned (packet
gap 0.928/0.502; matched-vs-mismatched logits 2.245/0.703), so not a dead
path. Caveat: q_proj grew 0.43→8.85/5.84 and k=2 train loss 1.589 but
held-out 7.03% (overfit); k=4 stayed at chance loss. Locked Q15 FAIL →
ask-first single packets do not break the single-slot wall at this budget;
next diagnostic: slot-name vs answer-code token attention. Artifacts:
`runs/E67/`.

## 21. E66 multi-packet composition (2x20B, 2 facts) — ✅ RAN 2026-12-16: FAIL both variants

Variant A (two independent pooling queries) per-needle 6.25%, all-2 0.0%;
variant B (shared query + slot embedding per pass) per-needle 5.08%, all-2 0.0%.
Controls 4.7–7.8%; text_full 93.0%; swapped-slot ~chance (7.0%/3.9%). Hook/path
verified live (injection moves logits 2.31; swapped-slot 0.65/0.86; packet
gap 0.79/0.87). Locked Q14 FAIL → two-packet composition does not hold at
this budget; next probe query-conditioned pooling. Artifacts: `runs/E66/`.

## 11. E58 document packet QA — ✅ RAN 2026-12-11: FAIL (task flaw, not packet evidence)

Paired 65.6% ≈ shuffled 64.1% ≈ text_full 64.1% ≈ no_context 58.6%
(chance 25%): SmolLM2-135M exploits candidate priors / memorized SQuAD
without context. Task cannot measure packet value at this receiver size.
Redesign needs prior-proof candidates. Artifacts: `runs/E58/e58_full.json`.

## 12. PS-LM stage-2 confirmation (seed 2027 + dense) — ✅ RAN 2026-12-11: PROCEED (2 seeds)

Combined 2-seed paired diffs (latent−lowrank, final): +0.0055 @1337,
−0.0452 @2027 → mean **−0.0198** (latent nominally ahead); latent ≤ lowrank
at 50/75/100% fractions on means. Latent persistent 24.0M vs lowrank
29.6M (−19%), overhead +7.4%. Dense (seed1337): val 5.523 vs latent 5.862
— dense quality gap +0.34 nats remains; latent thesis = lowrank-level
quality at −19% persistent params, not dense parity. Stage-2 sweep
(rank/z/bands, longer) justified per pre-registered rule.
Artifacts: `runs/ps_lm_pilot_rs_s2027/`, `runs/ps_lm_pilot_rs_dense/`
(summaries committed; checkpoints local-only).

## 10. E57 knowledge-inference sender — ✅ RAN 2026-12-11: FAIL (decisive negative)

Transfer to 8 held-out elements: **0.0%** both pairs (controls ≤1.6%);
sanity on train elements only 47.7% (probe 76.6% A / 40.6% B). The packet
carries learned codes, not pretrained knowledge transferable to unseen
classes — per-task adapter training on target classes is required
(which E53/E56 show works). Artifacts: `runs/E57/e57_full.json`.

Design exists in `E43_README.md:54-113` (two distinct frozen pretrained
models, adapters only, entity-disjoint facts, text-budget-matched baseline).
Build after E51's verdict determines co-trained vs independent adapters.
Needs: two small downloadable checkpoints (e.g. Qwen2.5-0.5B + Qwen3-0.6B
class; ~1–2 GB total — check disk), activation capture/injection reuse
from `E46/e46b_memory_adapter.py`, and a GPU or patient CPU budget for
~10³ frozen forward passes. Estimated design+build: one focused session.

## Smoke-test inventory (already executed, plumbing only)

| Test | Suite | Result |
|---|---|---|
| E51 arms execute, sender frozen, verdict logic | `tests/test_e51_transfer.py` | 3/3 pass, ~1 s |
| E52 world-36 reproduction vs committed E37 | `tests/test_e52_replication.py` | pass, 16.4 s |
| PS-LM pilot smoke + decision thresholds | `tests/test_pslm_pilot.py` | 2/2 pass |
| PS-LM core (model/cache/materialise/eval/train) | `tests/test_ps_lm.py` | 17/17 pass |
