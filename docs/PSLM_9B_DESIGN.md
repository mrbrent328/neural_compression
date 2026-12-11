# PS-LM: a 9B-class latent/shared-constructor language model

Design built from this repository's research (E18–E49) plus online literature
checked 2026-12-11. Code: `ps_lm/`. Tests: `tests/test_ps_lm.py` (17 tests,
all passing; smoke steps only — **nothing was trained for capability**).

## 0. TL;DR — the honest verdict first

1. **Your core mechanism is corroborated in neighbouring forms, not tested
   head-on anywhere.** Shared-basis/shared-machinery compression repeatedly
   beats independent per-matrix compression (Basis Sharing, ICLR'25; VeRA,
   ICLR'25; VB-LoRA, NeurIPS'24), and hypernetworks that *generate* low-rank
   adapters work but are unstable (HyperLoRA EMNLP'24; hyper-LM restart
   study NAACL'25). Nobody in the searched literature pretrains a 9B LM
   from scratch with tiny per-matrix codes + one coordinate constructor.
   That test is still yours to run — which is good news and bad news.
2. **"9B parameters" needs disambiguation before any Qwen comparison.**
   A latent model at Qwen3.5-9B's LM geometry has 8.36B *dense-equivalent*
   parameters but only **3.54B persistent** (checkpoint/optimizer) parameters.
   A *persistent*-9B latent model would need ~160 layers at width 4096
   (33.6B dense-equivalent) — a different, much more expensive model.
   All claims below use dense-equivalent for capability/FLOPs and persistent
   for storage/optimizer memory. Mixing the two counts is how this area
   overclaims.
3. **Matching Qwen3.5-9B end-to-end from scratch is not a plausible goal
   without comparable data + compute + post-training.** Qwen3.5-9B is a
   multimodal model trained with multi-token prediction, strong-to-weak
   distillation and scaled RL, on undisclosed (trillion-token-class) data.
   A Chinchilla-ratio run of our 9B-equivalent geometry needs ~167B tokens
   ≈ 6.7×10²¹ FLOPs ≈ ~6,200 H100-hours at 300 TFLOP/s effective — and that
   buys a *base* text model, not Qwen's post-trained benchmark profile
   (MMLU-Pro 82.5, GPQA 81.7). The testable claim — and the one this
   codebase is built to falsify — is narrower and stronger:
   *at matched tokens and matched FLOPs, does latent beat dense and
   direct-low-rank on the quality frontier, and at lower persistent cost?*
   Win that at two scales and the 9B question becomes an engineering
   budget question. Lose it and no amount of scale saves the thesis.

## 1. What this repo actually established (with its own caveats)

| Finding | Evidence in repo | Status / limit |
|---|---|---|
| Behavioural fidelity ≠ weight fidelity; activation-aware >> plain SVD | Audit §1 (rank-64 logit RMSE 0.065→0.042; rank-128 24/24 vs 23/24) | Corroborated online (ASVD, SVD-LLM, Dobi-SVD) |
| Tiny latents only count if the constructor is shared + costed | E14-era decoder-memorisation confound; audit §3 | Design rule adopted everywhere below |
| Latent ≈ low-rank quality at 65–78% of params (small scale) | 500-step: latent ≤ low-rank loss at all 3 scales; **5,000-step: latent 0.043 nats *behind* low-rank at medium, still ~30% fewer params, and slower** (`SCALING_RESULTS_5000.md`) | The 5k result supersedes the 500-step optimism; late-training val deterioration unresolved |
| Constructor cost does not grow with width/depth | 52–58K params at all repo scales; 6.6M at 9B-equiv preset | Shown; the *compute* of generating factors does grow and was slower on CPU |
| Relations carry info locals don't (synthetic) | E37 ablation (F1 0.55 → 0.0 without relations); E41 unstable across seeds | Mechanism shown in synthetic systems only; PS-LM does **not** claim it for language |

## 2. Online corroboration map

| Your claim / design choice | Closest modern result | Verdict |
|---|---|---|
| Shared structure across layers beats independent factors | **Basis Sharing** (ICLR'25): shared SVD basis + per-layer coefficients beats SVD-LLM/ASVD ≤50% compression, no fine-tuning | **Supports** (post-hoc compression of a trained model, not from-scratch pretraining) |
| Tiny per-layer codes + shared machinery can match direct adapters | **VeRA** (ICLR'24): one frozen shared random A/B pair + per-layer scaling vectors ≈ LoRA at ≪ params; **VB-LoRA** (NeurIPS'24) pushes further with a vector bank | **Supports** (fine-tuning ΔW on a frozen base — different regime from pretraining all weights this way) |
| A hypernetwork generating low-rank weights is trainable | **HyperLoRA** (EMNLP'24), HyperAdaLoRA'25, Zhyper'25 (26× fewer params): work, with constrained losses/demo selection needed for stability | **Supports with warning**: instability is the known failure mode; §4 budgets a separate constructor LR and optional LR restarts |
| Hyper-LM optimisation needs different schedules | NAACL'25 restart study: periodic LR restarts help hypernetworks more than ordinary nets | **supports** optional `cosine_restart` in trainer |
| Activation-aware objectives beat weight-space error | ASVD (2023→), SVD-LLM (ICLR'25), Dobi-SVD (ICLR'25) | **Supports** your E18-era finding; note E18's own functional objective did *not* consistently win — keep both controls |
| Coordinate/Fourier constructor can represent weight structure | INR literature; **SBS/NeRN** (2025): represent CNN weights with coordinate MLPs, but spectral bias worsens with size and bandwidth must be scaled | **Supports with warning**: Fourier bands are a tuned hyperparameter, not a free lunch; sweep them |
| Hybrid linear/softmax attention is the efficiency frontier at 9B | **Gated DeltaNet** (ICLR'25) adopted by Qwen3-Next/Qwen3.5 at 3:1; Kimi Linear'25; GDN-2'26 | **Supports borrowing the ratio** (PS-LM hybrid preset); this is Qwen's trick, not yours — credit it and ablate it |
| Smaller + longer training can beat Chinchilla-optimal under inference cost | Beyond-Chinchilla (ICML'24); data-constrained scaling (JMLR'25): ≤4 epochs ≈ fresh data | **Supports** evaluating equal-FLOP *and* equal-token frontiers; persistent-byte savings only pay off if inference demand is real |

No searched source contradicts the core hypothesis; none tests it at
pretraining scale either. The nearest neighbours all change one variable
(post-hoc vs from-scratch, fine-tune vs pretrain, adapter vs full weight).

## 3. Architecture (`ps_lm/model.py`, `constructor.py`, `config.py`)

Conventional shell — embeddings, RMSNorm, residual stream, RoPE GQA
attention — with exactly one experimental variable: how SwiGLU matrices
are parameterised.

```
mode=dense    gate/up/down = Linear(d,ff)                      (control)
mode=lowrank  gate/up/down = L@R, L,R learned per matrix       (strongest control)
mode=latent   gate/up/down = gain * L(z) @ R(z)                (ours)
              L,R generated per forward by ONE shared constructor:
              f(z [16..32], type-emb, layer-emb, Fourier(coord)) -> rank-vector
              z = 17 persistent scalars per matrix; constructor ≈ 6.6M @ 9B scale
```

Borrowed from Qwen3.5 (ablatable, credited): 3:1 GatedDeltaNet:gated-attention
hybrid (`mixer="hybrid"`; the delta-rule block here is a correct O(T)
*reference* implementation — production training needs a fused chunkwise
kernel), gated attention output, partial RoPE (64/256), MTP auxiliary head.
`full` mixer = E49-compatible shell for matched pilots.

**Presets** (`python -m ps_lm info --preset ps9b_equiv` reproduces this):

| Preset / mode | Persistent | Dense-equiv | Ckpt BF16 | Matmul GFLOP/tok |
|---|---:|---:|---:|---:|
| ps9b_equiv dense | 8.363B | 8.363B | 15.58 GiB | 14.66 |
| ps9b_equiv lowrank r1024 | 5.142B | 8.363B | 9.58 GiB | 8.22 |
| **ps9b_equiv latent r1024 z32** | **3.538B** | **8.363B** | **6.59 GiB** | **8.22** (+ctor) |
| research_small latent | 24.4M | 41.4M | 0.05 GiB | 0.03 |

Constructor regeneration for training: ~0.92M coordinates/forward × ~4.5 MFLOP
≈ 4 TFLOP per forward — <1% of matmul at realistic microbatch tokens, ~6% at
tiny microbatch; **zero at decode** (factors cached after prefill). Retained
generated factors for backward ≈1.61B values (3.2 GB BF16) — the real cost,
same class of cost E49's doc flagged. Note latent and low-rank have identical
matmul FLOPs at equal rank: **the latent thesis is quality-per-persistent-
parameter, not quality-per-FLOP.** Anyone selling it as free compute is wrong.

Qwen3.5-9B reference (model card): 32L, d4096, ff12288, vocab 248320,
16Q/4KV×256 RoPE-64, 24 GDN + 8 gated-attn layers, 262k context, stated 9B
*incl.* vision encoder (our dense-equiv LM-only count with untied head is
8.36B; tied would be 7.35B — the card lists embedding and head separately).
Its training data/compute are undisclosed; token/FLOP parity with it cannot
be asserted, only approached.

## 4. Training layer (`ps_lm/train.py`)

Matched-run trainer: identical shell/data/seed across modes; AdamW with
no-decay on norms/z/gains, decay elsewhere, **separate constructor LR
multiplier**, cosine or cosine-restart schedules, bf16 autocast (fp32 master),
grad-accum, best-val + latest(resumable) checkpoints, JSONL metrics,
E49-format uint32 bins or plain text. `--smoke` = 2-step plumbing test.

**Pilot runner:** `python -m ps_lm.pilot --tier tiny|research_small ...`
(`ps_lm/pilot.py`) executes the matched arms, interpolates val-loss curves
at common token fractions, computes paired latent−low-rank diffs and
throughput overhead, and applies the gates below mechanically. Full run
queue with costs: `docs/RUN_QUEUE.md` items 3–4.

**Staged protocol (the actual experiment ladder — do not jump to 9B):**
0. ✅ Smoke (done in this session): all modes fwd/bwd, cache/materialise
   equivalence, trainer checkpoint → chat/eval/export round-trips.
1. `research_small` (41M dense-equiv): 3 modes × 2 seeds × fixed 50M-token
   budget, equal-token *and* equal-FLOP arms. Gate: latent within 0.02 nats
   of low-rank at equal tokens, ≥25% fewer persistent params.
2. ~300M–1B dense-equiv: sweep rank {256,512,1024} × z {16,32,64} × Fourier
   bands {8,16}; 3 seeds at best config. Gate: latent on the Pareto frontier
   (quality vs persistent bytes *and* vs FLOPs) at two scales.
3. Only then `ps9b_equiv`: ~167B tokens (Chinchilla@dense-equiv) ≈
   3.4×10²¹ FLOPs latent-path ≈ ~3,200 H100-h at 300 TFLOP/s eff. (order-of-
   magnitude; MFU/data-bound realities multiply this). Multi-GPU needs the
   FSDP path (repo `experiments/e49_train.py` pattern) — the new trainer is
   single-process; validate factor-cache × FSDP sharding on a cluster first.
**Kill criteria (pre-registered):** latent >0.05 nats behind low-rank at equal
tokens at stage ≥2 after the sweep; or constructor wall-clock overhead >15%
at equal FLOPs. Either → archive the negative result (your own E49 rule).

## 5. Interaction layer (`ps_lm/generate.py`, `cli.py`)

Cached prefill+step decoding (KV cache for attention, recurrent state +
conv buffer for GDN; latent factors generated once, reused every step),
temperature/top-k/top-p/repetition-penalty sampling, token streaming,
ChatML chat sessions with an E46-style `memory_hook` extension point
(default: plain in-context history — the memory adapter is *not* claimed
integrated). Dense-materialisation export (`export`) serves latent/lowrank
checkpoints as ordinary dense models for vLLM-style deployment.

```bash
python -m ps_lm doctor
python -m ps_lm info --preset ps9b_equiv --mode latent --show-persistent-search
python -m ps_lm train --smoke --mode latent          # plumbing test, not training
python -m ps_lm train --preset research_small --mode latent --data-dir data/e49_fineweb_v1 --steps 5000
python -m ps_lm generate --checkpoint runs/ps_lm/latent_research_small_seed1337/best.pt --prompt "The "
python -m ps_lm chat     --checkpoint <best.pt>       # piped stdin works too (tested)
python -m ps_lm eval     --checkpoint <best.pt> --data data/e49_fineweb_v1/validation.bin --context 1024
python -m ps_lm export   --checkpoint <best.pt> --out exports/pslm_dense
```

## 6. Verification performed in this session (no capability training)

17 unittest tests pass (`tests/test_ps_lm.py`): accounting == built-model
parameter counts (incl. hybrid+MTP); latent<lowrank<dense persistent counts
at all presets; fwd/bwd all modes; grads reach z+constructor; materialised
dense logits == source (<1e-6); KV-cache and hybrid/GDN cache == full forward
(<1e-5); GDN causality exact; factor-cache lifecycle; byte tokenizer lossless;
generate/stream/chat; trainer smoke checkpoint loads in the interaction
layer; perplexity + multiple-choice eval run. CLI smoke: doctor/info/train
(3 modes)/generate/chat-piped/export/eval all executed.
Two bugs were found by these tests and fixed (materialisation missing
low-rank weights; CLI train flag passthrough) — see git history of the files.

## 7. Open risks, stated plainly

- GDN reference impl is O(T) Python: hybrid training at scale needs FLA-style
  chunkwise kernels (not vendored here; disk/GPU absent in this env).
- No grad-checkpointing in the new trainer (raises, documented); retained
  generated factors are the memory cost to profile in stage 1.
- Spectral bias: constructor Fourier bandwidth vs 12k-wide coordinates is
  unproven; stage-2 sweep decides.
- The 5,000-step repo result (latent behind low-rank, slower) is the base
  rate. PS-LM v2 changes (layer embedding, deeper constructor, factor
  caching, separate LR/restarts) are hypotheses for closing that gap, not
  established fixes.
- Qwen comparison endpoints (benchmarks) require a trained model + matched
  eval data we do not have; `eval.py` implements the harness, not the result.
