# Northstar — Experiment Ledger

This is the canonical working index. Update it whenever an experiment is proposed, changed, executed, evaluated, or retired. Keep entries concise but traceable.

## Active research lead

**Working description:** Shared-constructor language-model approach.

**Question:** Can compact per-structure learned state, interpreted by shared constructor machinery, support useful next-token learning while reducing persistent parameter storage without unacceptable quality, compute, or temporary-memory costs?

**Current source trail (historical labels retained only for traceability):**
- `latent_transformer_v0/`: integrated prototype, checkpoints, reports, samples, and inference diagnostics.
- `experiments/E49_LLM_SCALE.md`: later matched dense / direct-low-rank / shared-constructor comparison plan and implementation notes.
- `NEURAL_COMPRESSION_AUDIT.md`: broader research synthesis and rationale.

**Status:** Selected as the current lead for Northstar. This is a prioritization decision, not evidence that the approach works. The existence of scripts, checkpoints, or documentation does not prove that a particular run was executed or validated. Re-inspect exact artifacts before reporting status.

**Next action:** Audit the current implementation and all available run outputs. Establish exactly what exists, what ran, what is reproducible, and the most meaningful next experiment. Do not change the scientific question or silently substitute a different scale/configuration.

## Entry template

Copy this block for each distinct experiment or run family:

### [Human-readable experiment name]
- **Status:** PROPOSED / APPROVED / WRITTEN / TESTED / RUNNING / COMPLETED / FAILED / INCONCLUSIVE / RETIRED
- **Question / hypothesis:**
- **Exact source files:**
- **Code revision (commit SHA):**
- **Resolved configuration:**
- **Dataset / tokenizer / manifest hashes:**
- **Controls:**
- **Run IDs and output paths:**
- **Commands actually executed:**
- **Tests actually executed and outcomes:**
- **Measured results:**
- **Estimates or inferences (clearly separated):**
- **Limitations / deviations:**
- **Decision and rationale:**
- **Next action:**

## Evidence vocabulary

- **SHOWN:** directly demonstrated by the specified executed test/run.
- **SUPPORTED:** evidence exists but is limited, conditional, or not fully replicated.
- **OPEN:** not yet tested or not resolved.
- **FAILED:** the specified criterion was not met.
- **INCONCLUSIVE:** execution or evidence cannot distinguish the hypotheses.
- **RETIRED:** intentionally no longer pursued; preserve the record and reason.

Never upgrade a claim's status based only on code being written.

## Entries (backfilled 2026-12-11 from audit + executed runs; see docs/RUN_QUEUE.md)

### Activation-aware vs SVD low-rank (pre-E18 comparison)
- **Status:** SHOWN (scoped: Qwen2-0.5B q_proj, rank 48–128, sensitive-prompt caveat applies to exact counts)
- **Measured:** rank64 logit RMSE 0.0655 (SVD) → 0.0416–0.0435 (activation-aware); rank128 continuations 24/24 vs 23/24.

### E11/E12 decoder capacity / latent capacity
- **Status:** SHOWN as confound — decoder memorization quantified (117–353 MB decoder for 1.6 MB weight; latent 1–16 identical behavior). Results files mislabeled internally; treat with care.

### E15/E16 relational constructors (pooled / pairwise attention)
- **Status:** FAILED (held-out werr ≥1.0, no better than zero; no-relation control artifacts missing from summaries)

### E18 functional latent objective (blanket claim)
- **Status:** RETIRED — function objective worse than weight-MSE (seed 10 materially worse)

### E24–E29 latent geometry
- **Status:** SHOWN local anisotropy (11–44×, orientation seed-dependent); NOT SHOWN universal axes / curvature→importance (E28 corr −0.374, inversions); further rotation tests RETIRED

### E37 minimal persistent relational structure
- **Status:** SHOWN across worlds (upgraded by E52, 2026-12-11: 10/10 worlds F1≥0.50, no-relations F1=0 10/10, recon match 10/10; synthetic traversal system only)
- **Artifacts:** artifacts/250826/E37/ + runs/E52/e52_full.json

### E41 relational concept memory
- **Status:** SUPPORTED MECHANISM / UNSTABLE IMPLEMENTATION (seed/config pattern unrecorded; artifacts missing — numbers prose-only)

### Test9/Test10 lossless compression
- **Status:** Test9 mechanism SHOWN exact; whole-file zlib win NOT established (decoder charged 0 for 75% prefix — authors' own correction). Test10 OPEN (code+manifest, no results artifact)

### E43/E44 latent communication (synthetic)
- **Status:** SHOWN in synthetic protocol (E44: 70.4% vs 1.56% chance, 25/25, shuffled→chance). Pair-aligned decoding; no compression advantage (160 bits / 6-bit answer; gzip oracle 3.84 B/msg)
- **Artifacts:** E43/results/, E44/results/e44_factorial_summary.json

### E45 persistent latent memory (factorial Phase 3C, 60 runs)
- **Status:** SHOWN addressing 100% all cells; payload fidelity width-bound (unseen cosine 0.32@8D → 1.00@32D same-width autoencoder). Bytes vs raw fp32 only (no zlib baseline)

### E51 packet transfer (2026-12-11)
- **Status:** COMPLETED — INCONCLUSIVE/MIXED pre-registered, refined: pair-aligned decoding (swaps 0.55%/1.95%) with transferable sender codes (fresh receiver on frozen trained sender 73.5% vs random-sender 9.0%)
- **Artifacts:** runs/E51/e51_full.json (aggregate excludes shuffled control from paired mean)

### E52 E37 multi-world replication (2026-12-11)
- **Status:** COMPLETED — ROBUST (see E37 entry). Artifacts: runs/E52/e52_full.json

### E53 Phase-2 pretrained latent communication (2026-12-11)
- **Status:** COMPLETED — SUPPORTED. Frozen Qwen2.5-0.5B sender → 20 B packet → frozen SmolLM2-135M receiver injection: paired 96.9%/96.1% (pairs A/B) vs controls ≤14.1% (chance 12.5%), wrong-pair 25.0%, text-oracle 88.3%. Single attribute; answer token present in statement
- **Artifacts:** runs/E53/e53_full.json

### E54 inferential two-attribute packet (2026-12-11)
- **Status:** COMPLETED — PARTIAL. Invented code words (answer never in statement), held-out phrasing at test: color paired 49.2%/65.6% (pairs A/B), shape 28.1%/32.8%, controls 9–14%, wrong-pair ≈chance, text-oracle ≈chance. Sender probe bottleneck (shape 25–34%)
- **Artifacts:** runs/E54/e54_full.json

### E55 sender-fix test (2026-12-11)
- **Status:** COMPLETED — FAIL. Distinct shape codes + mean⊕last pooling made shape worse (paired 19.5%/20.3%, probes 17.2%). Diagnostic: raw mean-pooled probes 96.1%/76.6% (held-out phrasing) vs last-token ≈chance — Stage-A packet training is the bottleneck, not representation/pooling
- **Artifacts:** runs/E55/e55_full.json

### E56 sender-capacity fix (2026-12-11)
- **Status:** COMPLETED — SUPPORTED. Mean-only pooling + packet32/hidden512/StageA150ep: color paired 79.7%/95.3%, shape 83.6%/79.7%, probes 85–98%/80–81%, controls ≤13.3%, wrong-pair ≈chance. Two inferred attributes via one 36B packet between frozen Qwen2.5-0.5B and SmolLM2-135M, unseen entities + held-out phrasings. Caveats: learned arbitrary code mapping; pair alignment required; no compression claim
- **Artifacts:** runs/E56/e56_full.json

### E56 rate–distortion sweep (2026-12-11)
- **Status:** COMPLETED — knee at width 8 (12 B wire): color 84.4% / shape 82.8% pair-A; w2 34%/19%, w4 54%/44%, w16 76%/65% (noise dip), w32 80%/84%. Production operating point ≈12 B/msg for 2 attributes
- **Artifacts:** runs/E56_sweep/w{2,4,8,16}/

### E57 knowledge-inference sender (2026-12-11)
- **Status:** COMPLETED — FAIL. Held-out-element transfer 0.0% (both pairs, controls ≤1.6%); sanity train-elements 47.7%. Packet carries learned codes, not zero-shot pretrained knowledge; per-task adapter training required
- **Artifacts:** runs/E57/e57_full.json

### PS-LM research_small pilot, FineWeb (2026-12-11)
- **Status:** COMPLETED — PROCEED gate met (single seed). 10M tok: latent−lowrank +0.0055 nats final (curves converge), latent persistent 24.0M vs 29.6M (−19%), overhead +7.6%. Multi-seed stage-2 sweep justified; not yet a scaling claim
- **Artifacts:** runs/ps_lm_pilot_rs/pilot_summary.json (checkpoints local-only; data bins not committed)

### E60 chunked packets (2026-12-12)
- **Status:** COMPLETED — FAIL. Chunked (4×packet, sum injection) w16 7.0% / w8 4.7% ≈ chance (text_full 100%). Sum aggregation loses needle chunk; E59 single-packet stands
- **Artifacts:** runs/E60/e60_full_w{16,8}.json

### E41 rerun (2026-12-12) / E40 benchmark (2026-12-12)
- **Status:** E41 full-default seed41 NEGATIVE (memory 0.542<base 0.568; masked homonym 0.456<0.490) — instability now documented with artifact; classification unchanged SUPPORTED/UNSTABLE. E40 exact on 9/9 files but loses to zlib-9 on all (text +40–80%)
- **Artifacts:** artifacts/E41_relational_concept_memory.json, runs/E40/bench.json

### E46-B4.1 addressing generalization (2026-12-12, Qwen2.5-0.5B host)
- **Status:** COMPLETED — PARTIAL. Full-bank top1: seen+familiar 24.0%, seen+novel 30.4%, unseen+familiar 53.1%, unseen+novel 23.7% (chance 0.4%); scaling bank8→256: 76.6%→21.1%. Addressing only; payload untrained
- **Artifacts:** runs/E46B/B41/e46b4_1_report.json (activations/adapters local-only)

### E58 document packet QA (2026-12-11)
- **Status:** COMPLETED — FAIL (task flaw). Paired 65.6% ≈ shuffled/text_full/no_context (58.6%): receiver prior/memorization swamps packet signal at 135M scale. Not evidence about packets; redesign needs prior-proof candidates
- **Artifacts:** runs/E58/e58_full.json

### PS-LM stage-2 confirmation, research_small (2026-12-11)
- **Status:** COMPLETED — PROCEED gate met on 2 seeds. Paired latent−lowrank diffs +0.0055/−0.0452 (mean −0.0198); latent −19% persistent params, +7.4% overhead; dense leads quality by 0.34 nats (seed1337). Stage-2 sweep justified; dense parity NOT shown
- **Artifacts:** runs/ps_lm_pilot_rs_s2027/, runs/ps_lm_pilot_rs_dense/ (summaries; checkpoints local-only)

### E59 prior-proof document packet (2026-12-12)
- **Status:** COMPLETED — SUPPORTED. Real SQuAD paragraphs + random code needles: paired 45.3% vs trunc30 5.5%/controls ≤7.0% (chance 6.25%), text_full 100%. 20B packet preserves needle from ~170-token context where truncation loses it
- **Artifacts:** runs/E59/e59_full.json

### PS-LM stage-2 sweep research_small (2026-12-12)
- **Status:** COMPLETED (seed1337 arms). Latent r64/z16 final 5.811, z32 5.822, z64 5.834, r256 5.841 — all ≤ lowrank ref 5.856 at −19% persistent params (24.0M flat vs rank/z); dense ref 5.523 (gap 0.29). Single-seed arm ordering = noise; r64 candidate operating point pending multi-seed confirm
- **Artifacts:** runs/pslm_sweep_{r64,r256,z32,z64}/ (summaries committed in this commit series)

### PS-LM long30 trio + r64/r32 confirmations (2026-12-12/13)
- **Status:** COMPLETED. 30M tok seed1337: latent r64 5.1369 / lowrank 5.1664 (−0.0295, third latent≤lowrank confirmation) / dense 4.8776; latent−dense gap 0.274→0.259 across fractions (stable). r64@2027 diff −0.023; r32@1337 −0.028 vs lowrank. Latent thesis = −19% persistent params at lowrank-level quality; dense parity NOT shown and gap not closing
- **Artifacts:** runs/pslm_long30_{lat_r64,lowrank,dense}/, runs/pslm_sweep_r64_s2027/, runs/pslm_sweep_r32/ (summaries)
- **Completion (2026-12-13):** 30M seed2027 pair: latent 5.1810 vs lowrank 5.1872 (diff −0.006, overhead +7.0%). Full grid latent−lowrank: −0.045/−0.023 @10M, −0.030/−0.006 @30M — all 4 cells favor latent (mean −0.026)

### Queue-7 mechanism ablations (2026-12-12/13)
- **Status:** COMPLETED. Frozen-random ctor 5.8200 vs learned 5.8110 (+0.009); Fourier-off 5.8190 (+0.008) — constructor learning & Fourier features contribute ≤0.01 nats at rs scale; shared random basis + trained z carries the effect (VeRA-like). Lowrank curve r32/r64/r256: 5.8682/5.8432/5.8328 @25.2M/26.7M/35.5M — latent r64 dominates. Seed31415 diff −0.019 (5/5 cells latent≤lowrank). Bootstrap CI (30M s1337): −0.0276 [−0.0291,−0.0261]
- **Artifacts:** runs/pslm_abl_{frozen,fourier0}_r64/, runs/pslm_lowrank_r{32,64,256}/, runs/pslm_s31415_{lat_r64,lowrank}/, runs/bootstrap_ci_30m_s1337.json

### Q8 equal-persistent dense control — PRE-REGISTERED 2026-12-15 (before runs)
- **Question:** at latent r64's persistent budget (23,968,376), what does a plain smaller dense transformer reach under matched training?
- **Geometry (single, within ±0.5% band):** dense d_model=384, d_ff=800, n_heads=6 (head_dim preserved at 64; kv=2 still divides), depth 8, vocab 32000 tied, context 1024 — all else identical to research_small. Persistent = **23,992,704 (+0.102% vs latent)** by ps_lm.accounting.count_params (embeddings/tied head/norms included; no biases in dense linears by design).
- **Protocol:** same data/order (pilot seed mechanism), 10M tokens, seed 1337; lr 3e-4 cosine default = latent run's LR (neither arm LR-tuned — stated for writeup fairness). Then seed 31415 @10M, then 30M @seed1337, in that order. Bootstrap CI (latent vs dense, full val) after first run.
- **Verdict (locked before seeing numbers), diff = dense_final − 5.8110 (latent r64 @10M s1337):** diff < −0.01 → dense wins at equal storage, claim vs dense FAILS at this scale; |diff| ≤ 0.01 → tie at equal storage; diff > +0.01 → latent dominates equal-storage dense. No threshold shopping.
- **Runs:** (pending) runs/pslm_dense_eq_s1337, runs/pslm_dense_eq_s31415, runs/pslm_dense_eq_long30_s1337; bootstrap runs/bootstrap_ci_denseeq_s1337.json
- **RESULT (2026-12-15): VERDICT = dense wins (claim vs dense FAILS).** dense-eq finals: 5.684 @10M s1337 (diff −0.127), 5.8043 @10M s31415 (latent 5.9368, diff −0.133), 5.019 @30M s1337 (latent 5.1369, diff −0.118). Bootstrap (latent−dense, full val): +0.1357 CI [0.1336, 0.1378]. All three diffs < −0.01 pre-registered threshold. Claim narrows to beating low-rank factorization; mechanism result (frozen≈learned) becomes headline. Artifacts: runs/pslm_dense_eq_*/, runs/bootstrap_ci_denseeq_s1337.json

### Q9-A E61 attention/concat chunk aggregation — PRE-REGISTERED 2026-12-15 (before runs)
- **Question:** does attention (primary) or concat aggregation over chunk packets recover needle extraction on multi-chunk documents at E60's total byte budget (w16: 4×20B=80B)? vs E60-sum FAIL (7.0%) and E59 single-packet reference (45.3%, same docs/seed).
- **Only change vs E60:** aggregation over chunk packets (attention scorer over packets in packet space, no position embedding; concat-to-adapter as secondary arm). Same data/templates/sender/receiver/training as E60.
- **Verdict (locked):** paired ≥25% absolute AND ≥2x best control → chunking works with right aggregation; paired ≈ controls (within noise of shuffled) → aggregation wasn't bottleneck, packet approach caps at single-paragraph scale at this budget; in between (>controls+0.10 but <25%) → partial recovery, sender extraction next bottleneck. No threshold shopping.
- **Runs:** (pending) E61 attention w16, E61 concat w16 — runs/E61/

### Q9-B frozen-constructor second draw — PRE-REGISTERED 2026-12-15 (before runs)
- **Question:** does a second independent frozen-random constructor draw also land within ~0.01 nats of learned (draw1: 5.8200 vs learned 5.8110, diff +0.009)?
- **Protocol:** identical to Queue-7 frozen run (latent r64, 10M tok, seed1337 shell/data order, lr 3e-4) with ONE change: constructor init RNG isolated to seed 777001 (shell/z inits bit-identical to draw1/learned). All constructor params frozen; only z/gains+shell train.
- **Verdict (locked), diff = frozen2_final − 5.8110:** ≤+0.015 → mechanism hardens (not a lucky draw); +0.015..+0.04 → weakens to "constructor learning contributes little, draw-dependent"; >+0.04 → draw1 was lucky, mechanism headline needs rethinking.
- **Runs:** (pending) runs/pslm_abl_frozen2_r64

### CRITICAL BUG: dead latent MLP branch in all pre-fix latent runs (found 2026-12-16)
- **Finding:** z AND constructor received ~1e-18 gradients in every latent run (PS-LM rs pilots/sweep/stage2, hence comparably v0/E49-era latent code with same std=0.002 final init): z bit-identical to init in learned/frozen1/frozen2 checkpoints; generated-factor RMS ~0 (dense init 0.02). Cause: constructor final-layer std=0.002 x blanket 0.02 hidden init x z init 0.02 vs O(1) coords -> dx/dz ~1e-18, Adam eps-dominated. Latent models trained attention+embeddings with ~zero MLP branch.
- **Impact:** all latent-vs-lowrank/dense comparisons measured a dead-MLP model. "latent<lowrank" results and frozen≈learned mechanism table are INVALID as architecture evidence (both arms dead-branch). Unaffected: dense/lowrank arms (normal inits), comms line E51-E59 (standard adapter init), E52/E37, bootstrap protocol itself.
- **Fix (2026-12-16):** constructor recalibration (kaiming hidden init, embeddings 0.5, final layers scaled to RMS(L@R)=0.02 at init; z init N(0,1)). Verified: W RMS 0.019, z.grad 4e-3 (was 1e-18), z drift >0 in 5 steps. Regression tests added. Rerun of latent headline arms required before any latent claim is re-asserted.
- **Artifacts:** ps_lm/model.py::_calibrate_constructor, tests/test_pslm_ablations.py::test_constructor_init_calibrated_and_z_trains

### E61 attention/concat aggregation (2026-12-16)
- **Status:** COMPLETED — FAIL both arms (pre-registered bands). Attention paired 6.2%, concat 5.5% (chance 6.25%; text_full 100%). Train losses to 0.02-0.2 (memorization) with chance test accuracy: per-chunk sender extraction doesn't generalize. E59 tail-pooled single packet (45.3%) stands
- **Artifacts:** runs/E61/e61_full_{attention,concat}_w16.json

### Latfix rerun (fixed init) — RESULT 2026-12-16: FAIL (live branch much worse)
- **Status:** COMPLETED — latent r64 fixed-init @10M s1337 final **7.0329** vs dead-branch 5.8110 (+1.22), lowrank 5.8564, dense-eq 5.684. Diagnostics: z drift 0.014 (unlearned), ctor drift small vs init norms, generated W RMS grew 0.019->0.105 during training; train 7.156/val 7.033 (underfit, not overfit). Properly-scaled generated matrices hurt optimization at this budget/LR; dead branch was regularization-by-absence. Next: target-RMS sweep (0.005/0.002) + ctor-LR 0.1 arm (queue10). Prior latent-vs-* comparisons remain invalidated per CRITICAL BUG entry; this does not rehabilitate them.
- **Artifacts:** runs/pslm_latfix_r64_s1337/

### Queue10 latfix scale sweep (2026-12-16)
- **Status:** COMPLETED — live branch harmful at all tested scales. RMS0.002: 5.8638 (≈lowrank 5.8564, +0.053 vs dead 5.8110); RMS0.005: 7.0820; RMS0.02+ctorLR0.1: 7.1367 (LR not the issue); RMS0.02 lr1.0: 7.0329. Monotonic in RMS. From-scratch shared-constructor MLPs do not learn at rs scale/10M tok under tested LRs/scales. Pivot candidate: post-hoc distillation (fit ctor+z to trained dense matrices)
- **Artifacts:** runs/pslm_latfix_{rms005,rms002,lr01}/

### E62 post-hoc latent distillation — PRE-REGISTERED 2026-12-16 (before runs)
- **Question:** can constructor+z FIT (supervised regression) reconstruct a trained dense model's MLP matrices well enough to preserve downstream val loss? (Distinct from from-scratch joint training, which failed in latfix/queue10.)
- **Protocol:** teacher = dense-eq d384/ff800 30M checkpoint (val 5.019 trainer-eval). Student latent (same shell/geometry, rank64, z16) initialized from teacher shell; only z+constructor train on sum of per-matrix relative MSE vs teacher MLP matrices (24 matrices, 7.37M values -> ~236k persistent). Baselines on identical eval (sliding-window val subset): teacher itself, SVD-rank64 reconstruction of same matrices.
- **Verdict (locked):** SUPPORTED if student downstream val within 0.05 nats of teacher AND better than SVD-64; PARTIAL if within 0.15 of teacher XOR better than SVD; FAIL if worse than SVD-64 or >0.15 from teacher while ≤SVD. Report per-matrix relative Frobenius errors either way.
- **Runs:** (pending) runs/E62/

### E62 post-hoc distillation — RESULT 2026-12-16: FAIL
- **Status:** COMPLETED — FAIL per locked bands. Fit relMSE 1.61->0.997 (zero level, never learned); downstream latent 9.079 vs teacher 5.226 vs SVD64 7.982 (identical sliding eval). Single-matrix diagnostic: relFrob 0.99 vs SVD 0.80 after 3000 steps @lr3e-3+1e-2 — coordinate constructor cannot represent arbitrary trained matrices (smoothness-in-index prior vs permutation symmetry). Post-hoc pivot closed; from-scratch latent also failed (latfix/queue10)
- **Artifacts:** runs/E62/e62_full_r64.json

### Q11/E63 sender attention pooling — PRE-REGISTERED 2026-12-16 (before runs)
- **Question:** does learned attention pooling INSIDE the sender (per-chunk token selection) recover needle extraction on chunked documents, where mean pooling (E60, 7.0%) and packet-level attention/concat (E61, ~chance) failed? References: E59 single tail-pooled packet 45.3%, E60 sum 7.0%, E61 attention 6.2% / concat 5.5%, text_full 100%.
- **Design:** same docs/codes/templates/budget as E60/E61. ONE change: sender pooling = single learned query (shared across chunks/docs, needle-agnostic saliency by token content; no position embedding) over token hiddens, replacing per-chunk mean pooling. Chunked arm aggregation = sum (E60's, to isolate pooling). Single-packet arm: same attention pooling over the whole paragraph vs E59 tail-16 mean reference. Packet w16 (chunked total 80B, single 20B).
- **Verdict (locked, chunked arm):** paired ≥25% absolute AND ≥2x best control → chunking works with attention pooling (sender extraction was bottleneck, fixable); paired ≈ controls (within noise of shuffled) → chunk packets cap at single-paragraph scale regardless of pooling, next lever is sender capacity/budget; in between (>controls+0.10 but <25%) → partial recovery.
- **Single-packet arm (secondary):** ≥50% = pooling lifts E59's 45.3%; 40–50% = no change; <40% = worse. Same controls.
- **Runs:** (pending) E63 chunked-attnpool w16, E63 single-attnpool w16 — runs/E63/

### E63 sender attention pooling (2026-12-16)
- **Status:** COMPLETED — chunked SUPPORTED + single LIFT per locked Q9-A bands. Chunked paired 100% (shuffled 7.8%/random 8.6%/zero 6.3%/no_ctx 6.3%/trunc30 5.5%, text_full 100%); single paired 100% vs E59 reference 45.3%. Learned-query attention pooling inside sender (content selection, no position embedding) solves needle extraction that mean pooling (E60 7.0%) and packet-level aggregation (E61) could not. Caveat: needle fact sentence always at paragraph tail; selection is content-based but position-generalization (needle anywhere) untested
- **Artifacts:** runs/E63/e63_full_{chunked,single}_w16.json

### Q12/E64 needle-position generalization — PRE-REGISTERED 2026-12-16 (before runs)
- **Question:** E63 attention pooling hit 100% with needle always in tail sentence. Is selection position-invariant or a tail artifact? Same docs/codes/templates/budget/sender/receiver as E63; needle sentence inserted at randomized positions (beginning/middle/end, uniform) in train+test (primary arms), plus transfer diagnostic (train tail-only, test randomized, single mode).
- **Verdict (locked, randomized-test arms):** paired ≥90% → position-invariant, E63 robust; 50–90% → partial, report per-position breakdown; <50% or ≈controls → E63 substantially a tail-position artifact, headline shrinks to tail-needle extraction. Per-position (beginning/middle/end) paired accuracy reported either way. Transfer arm is diagnostic (no locked band): report paired + per-position.
- **Runs:** (pending) E64 chunked rand/rand, E64 single rand/rand, E64 single tail→rand transfer — runs/E64/

### E64 needle-position generalization (2026-12-16)
- **Status:** COMPLETED — split verdict vs locked Q12 bands. Single rand/rand 98.4% POSITION-INVARIANT (beg 100%/mid 98.0%/end 97.0%); single tail->rand transfer 97.7% POSITION-INVARIANT (100%/94.1%/100%) — E63 pooling already position-invariant zero-shot. Chunked rand/rand 5.5% ARTIFACT band (6.8%/2.0%/9.1%): chunking+sum breaks extraction at random positions despite E63 chunked-tail 100%. Production design = single attention-pooled packet (20B), not chunked
- **Artifacts:** runs/E64/e64_full_*.json

### Q13/E65 multi-needle packet capacity — COMPLETED 2026-12-16 (bands locked pre-run)
- **Question:** one 20B attention-pooled packet carries k needle facts (k=2,3,4,6; slot-labeled facts at randomized positions, per-fact questions, same packet). Per-needle accuracy vs k + all-k-correct rate. Secondary: w32 (36B) at k=6 to separate packet size from pooling.
- **Verdict (locked):** per-needle ≥90% at k=4 → packet carries multiple facts, capacity not near-term limit; graceful degradation (≥90% at k=2 falling through k=3-4) → report knee; collapse at k=2 (<50% or ≈controls) → one packet = one fact, design narrows. Controls shuffled/random/zero/no_ctx/text_full per k.
- **Result:** COLLAPSE band at every k. Per-needle paired: k=2 40.2% (controls 5.1–7.4%, text_full 93.0%), k=3 27.1% (controls 5.0–8.3%, full 82.3%), k=4 7.2% (controls 6.1–7.8%, full 68.0%), k=6 13.9% (controls 5.3–6.8%, full 60.3%); k=6 @w32 6.8% (controls 5.6–6.8%, full 60.3%). **all-k-correct rate = 0.0 at every arm** — even k=2's above-control 40.2% is single-slot extraction (one fact per packet), not multi-fact. Per-needle position flat (k=2 beg 33.3%/mid 40.5%/end 45.2%). Packet-size sweep at k=6 (20B→36B) shows no rescue.
- **Interpretation:** one attention-pooled 20B packet carries ONE fact; multi-fact docs need multiple packets or different query mechanism. Design story narrows accordingly.
- **Artifacts:** runs/E65/e65_full_k{2,3,4,6}_w16.json, e65_full_k6_w32.json

### Q14/E66 multi-packet composition (two 20B packets, two facts) — PRE-REGISTERED 2026-12-16 (before runs)
- **Question:** can TWO 20B attention-pooled packets carry TWO facts in one document if each packet comes from its own pooling pass and the receiver gets distinct slot embeddings? Docs carry exactly 2 slot-labeled needles (alpha, beta) at randomized positions, same generation/templates/codes as E65 k=2 arm.
- **Sender variants (run both):** A = two independent learned attention-pooling queries (separate query+key per slot), trained jointly through a shared sender adapter (w16, 20B/packet, 40B total); B = one shared pooling query/key run twice with a learned per-pass slot embedding added to the query. Receiver gets both packets with learned additive packet-space slot embeddings s0/s1 before the receiver adapter, summed into the same mid-layer injection site as E63/E64; queried per needle with the E65 slot-labeled question. Budget same as E65 k=2: SmolLM2-135M sender, Qwen2.5-0.5B receiver, 384 train docs, 128 test docs, 12 epochs, batch 32, lr 2e-3 AdamW, seed 6501, w16.
- **Controls:** shuffled doc-level packet pairs (both packets from another doc), random, zero, no_context, text_full; text_trunc30 secondary; swapped-slot control (exchange slot embeddings between the two packets at eval) tests whether slot identity carries routing.
- **Verdict bands (locked, applied per variant and reported for both):**
  - SUPPORTED iff per-needle >=80% AND all-2-correct >=60% AND controls near chance (max of shuffled/random/zero/no_context <=15%).
  - FAIL iff per-needle <50% OR paired approx controls (paired <= max_control + 10%) OR all-2-correct approx 0 (<=2%).
  - PARTIAL otherwise (covers per-needle 50-80% or all-2-correct 20-60%: composition works with interference; measure, don't claim).
  - Report per-needle accuracy, all-2-correct, per-position (beginning/middle/end) breakdown, per-slot breakdown, and all controls.
- **Implementation note (pre-run smoke; scale log):** SmolLM2 mid-layer token-0 hidden outlier max abs 19,226.98 vs next 140.6/128.8. Initial sender/receiver slot init std 0.02 collapsed variant B packets (post-train packet gap 0.0; pool abs 1.64→30.98, packet abs 1.03→175) and made swapped-slot negligible in A (logit delta 2.9e-5). Before full runs: sender slot init 0.02→0.5; receiver slot init 0.02→0.5 relative to per-packet RMS; per-token LayerNorm before pooling (token-0 max 19,227→unit RMS; pooled abs ~1.64→0.18) and pooling query init 0.02→0.5 after LayerNorm (A pooled gap 0.0005→0.0129; smoke B pre train packet gap 0.0028→post 0.0110, no collapse; swapped-slot nonzero A 0.00956/B 0.00145). Grad clip 1.0 tested and removed (no effect). Bands/docs/budget unchanged.
- **Result (COMPLETED 2026-12-16):** **FAIL both variants** vs locked Q14 bands. Variant A per-needle 6.25% (alpha 8.6%/beta 3.9%, 128 each), all-2-correct 0.0%; variant B per-needle 5.08% (alpha 3.9%/beta 6.2%), all-2-correct 0.0%. Controls 4.7–7.8% (shuffled/random/zero/no_context); text_full 93.0%; text_trunc30 18.0%; swapped-slot 7.0% A / 3.9% B (~chance). Per-position ~chance both (A beg 10.3%/mid 2.7%/end 5.8%; B 2.6/8.1/4.8). Hook/path verified live: injection moves logits 2.31, swapped-slot moves logits 0.65 A / 0.86 B, packet slot gap 0.79 A / 0.87 B (not identical). Train loss 1.82 A / 1.92 B from 2.77, but held-out per-needle stayed chance. FAIL band ⇒ receiver/sender cannot keep two packets separate at this budget; next probe = query-conditioned pooling (receiver query fed to sender).
- **Artifacts:** runs/E66/e66_full_variant{A,B}_w16.json

### Q15/E67 query-conditioned pooling (ask first, then write the packet) — PRE-REGISTERED 2026-12-16 (before runs)
- **Question:** E65/E66 wrote packets blind from document alone. If the receiver's question conditions pooling BEFORE packet writing, can ONE 20B packet answer a specific question about a k-needle document?
- **Design:** docs carry k needles (k=2 and k=4 arms), randomized positions, same generation/templates/codes as E65 (seed 6501). Keep E66's per-token LayerNorm on captured SmolLM2-135M mid-layer hiddens (token-0 outlier fix) and query init std 0.5. For each (doc, queried slot): question text encoded by mean-pooling its frozen sender mid-layer token hiddens -> LayerNorm -> learned linear projection added to the learned base pooling query (`q = base_query + q_proj(q_emb)`); that question-conditioned query pools the doc hiddens with E64 AttentionPool (key shared), sender adapter -> ONE 20B w16 packet (quantized). Receiver gets that single packet + the same question, injected at the same mid-layer site as E63/E64 (no slot embeddings). Budget: SmolLM2-135M sender, Qwen2.5-0.5B receiver, 384 train docs / 128 test docs, 12 epochs, batch 32, lr 2e-3 AdamW, seed 6501. k=2: both slot queries per doc (768 episodes/epoch); k=4: sample 2 of 4 slot queries per train doc uniformly without replacement each epoch (768 episodes/epoch, same budget), test evaluates all 4 slots on all test docs.
- **Controls (per k):** matched, mismatched-query packet (packet written for next slot's question, receiver asked this slot's question; cyclic j+1 mod k), shuffled packet (same slot/question from another doc, doc-level roll), random packet, zero packet, no_context, text_full; text_trunc30 secondary. Blind reference: committed E65 k=2 40.2% per-needle / k=4 7.2% (all-k-correct 0.0) on the same document generation, reported as reference (fresh blind retrain omitted to keep budget on conditioned arms).
- **Verdict bands (locked, per operationalization):** best_control = max(shuffled, random, zero, no_context) per arm.
  - FAIL iff matched per-needle k=2 <50% OR matched k=2 <= best_control_k2 + 10% OR (matched_k2 - mismatched_k2) <= 10% (conditioning not steering selection).
  - SUPPORTED iff matched per-needle >=80% at k=2 AND >=60% at k=4 AND mismatched <= 2x best_control at k=2 AND k=4.
  - PARTIAL otherwise (covers matched 50-80% at k=2, or k=4 collapses while k=2 holds: measure the knee).
  - Report matched per-needle by k, matched-vs-mismatched, all controls, per-position (beginning/middle/end), per-slot, packet gaps, and hook logit checks.
- **Implementation / smoke scale log (pre-full-run, 2026-12-17):** kept E66 per-token LayerNorm and query init std 0.5. Smoke fixes: full-sentence mean-pool question hidden was 0.99999 cosine across slot questions -> contextual slot-token hidden 0.82–0.88 -> final frozen slot-word input embedding 0.50–0.75 (q_emb_abs 0.757, q_gap 0.564). Raw attention logits at init had std ~0.23 (entropy 4.945 vs uniform 4.970, packet gap 1%); unnormalized temp 8 helped at init (36% of pooled scale) but smoke training drove attention one-hot (w_max 0.996) and collapsed some doc/slot packet pairs to identical (min gap 0.0). Final per-document standardized logits at fixed temp 2.0: smoke 2 epochs k=2 packet gap mean 0.117 (10.5% of abs 1.108), min pair 0.069, query gap 0.707, injection moves logits 2.37, matched-vs-mismatched logits 0.039; k=4 packet gap mean 0.059 (5.3% of abs 1.131), min pair 0.013, query gap 0.700, injection moves logits 3.08, matched-vs-mismatched logits 0.018; attention entropy ~2.3–2.6, w_max ~0.3. Bands/budget/docs unchanged.
- **Result (COMPLETED 2026-12-17):** **FAIL both k=2 and k=4** vs locked Q15 bands. k=2 matched per-needle 7.03%, mismatched 5.08%, delta 1.95%, all-k-correct 0.78%; best control 7.42% (shuffled; random 5.47%, zero 5.86%, no_context 5.08%); text_full 92.97%, text_trunc30 17.97%. k=4 matched 5.86%, mismatched 6.45%, delta −0.59%, all-k-correct 0.0%; best control 7.62% (zero; shuffled 5.86%, random 6.45%, no_context 7.23%); text_full 67.97%, text_trunc30 18.75%. Per-slot k=2 alpha 6.2%/beta 7.8%; k=4 alpha 2.3%/beta 8.6%/gamma 6.2%/delta 6.2%. Per-position ~chance (k=2 5.1/4.1/10.6%; k=4 3.9/5.6/8.2%). Hook live and strongly query-conditioned: k=2 packet gap 0.928 (115% of packet abs 0.805), min pair 0.414, query gap 10.36, injection moves logits 2.32, matched-vs-mismatched logits 2.245; k=4 packet gap 0.502 (70% of abs 0.719), min pair 0.129, query gap 6.18, injection moves logits 2.90, matched-vs-mismatched logits 0.703. Caveat: q_proj grew 0.43 -> 8.85 (k=2) / 5.84 (k=4), k=2 train loss 2.85 -> 1.589 but held-out 7.03% (overfit), k=4 train loss 2.66 ≈ chance; conditioning selects something but not the answer fact. FAIL band => query-conditioned single packets do not break the single-slot wall at this budget; next diagnostic: does pooling attend to the slot-name token instead of the answer code token?
- **Artifacts:** runs/E67/e67_full_k{2,4}_w16.json
- **Runs:** E67 k=2 w16, E67 k=4 w16 — runs/E67/

### Q16/E68 diagnostic: where does query-conditioned pooling look? — PRE-REGISTERED 2026-12-17 (before runs)
- **Question:** E67 query conditioning strongly steered packets (k=2 matched/mismatched gap 0.928) but matched accuracy was 7.03% (chance). Hypothesis: pooling attention lands on the slot-NAME token (label) instead of the answer-CODE token, so the packet carries the question, not the answer.
- **Design (diagnostic only, no new architecture):** retrain E67 k=2 with the exact committed E67 budget/seed (384 train / 128 test docs, 12 epochs, batch 32, lr 2e-3 AdamW, seed 6501, w16, same per-token LayerNorm / slot-word embedding / standardized temp-2 pooling) because E67 checkpoints were not saved; save the checkpoint. On held-out test docs, for each doc and queried slot, record the sender pooling attention weights over document tokens. Map character spans to SmolLM2 token indices for (a) the queried slot-name occurrence in its fact sentence, (b) the queried answer-code occurrence, (c) all other slot-name occurrences, (d) all other answer-code occurrences, (e) remainder. Report mean, std, min, max for each category; entropy and max weight for matched and mismatched (cyclic next-slot) queries. Verify weights sum to 1 and spans map to the expected token text; print 3 example docs with top-attended tokens.
- **Reference:** retrain E64 single-needle random-position model at its committed budget/seed (5901, 384 train / 128 test, 20 epochs, batch 16, w16) because no checkpoint was saved; report its held-out attention mass on the answer-code token(s) vs all other tokens, plus entropy/max weight. Slot-name mass is N/A for E64 (no slot labels).
- **Oracle arms (same trained E67 sender/receiver adapters, only pooling replaced):** (i) oracle_answer = uniform attention over the true queried answer-code token span; (ii) oracle_slot = uniform attention over the queried slot-name token span (negative reference). Evaluate receiver per-needle accuracy on the same 128 test docs x 2 slots; report matched E67 accuracy alongside.
- **Locked interpretation bands (operationalized before runs):**
  - `slot_dominant` iff matched mean queried slot-name mass >= 2 x matched mean queried answer-code mass AND the difference >= 0.10; `answer_dominant` iff matched mean queried answer-code mass >= 2 x matched mean queried slot-name mass AND the difference >= 0.10; otherwise `mass_split`.
  - **LABEL CAPTURE** iff `slot_dominant` AND oracle_answer accuracy >= 50%.
  - **RECEIVER WALL** iff `answer_dominant` AND oracle_answer accuracy < 20%.
  - **MIXED** otherwise (including oracle_answer 20-50%, mass_split, or a dominance/oracle combination not covered above).
- **Secondary (cheap only):** q_proj weight norm / output scale over training epochs. A separate q_proj-frozen-at-init retrain is omitted unless the base diagnostic finishes with budget to spare; if omitted, state it.
- **Result (COMPLETED 2026-12-17):** locked Q16 verdict **MIXED**. E67 k=2 retrain reproduced committed run (loss 2.852 -> 1.589; q_proj_out_abs 0.433 -> 8.852; q_proj weight norm 13.85 -> 28.52). Held-out attention mass (256 episodes; max sum error 2.38e-7; slot span 1 tok, code span 1–2 tok): queried slot-name 0.094% (mean 0.000937, std 0.00195, max 1.85%), queried answer-code 0.034% (0.000335, std 0.00100, max 1.01%), other slot-name 0.069%, other answer-code 0.030%, all other tokens **99.77%** (0.997735). Mass split; neither fact span dominant. Entropy 2.358 (std 0.777), max weight 0.396; mismatched cyclic query same aggregate (2.358/0.396), receiver-slot masses swap (receiver slot .069%, query slot .094%; receiver code .030%, query code .034%). Example top tokens all punctuation/filler unrelated to fact. Oracle arms (same E67 adapters): matched 7.03% (all-2 0.78%), oracle answer-code 4.69% (all-2 0.0%), oracle slot-name 7.03% (all-2 0.78%). E64 single reference retrain: paired 99.22%, answer-code mass 94.68%, other 5.32%, entropy 0.212, max weight 0.948 (successful pooling selects answer code). Caveat: first E64 retrain failed (6.25%) due to pool init shifting adapter RNG; init order fixed to match E64 and reran to 99.22%. Frozen-q_proj arm and k=4 omitted (not cheap from no checkpoints); q_proj scale history logged. Verdict MIXED ⇒ both selection and capacity/adapters bind; E67 ignores both slot-name and answer spans (99.77% elsewhere) and even oracle answer pooling fails with E67 adapters.
- **Artifacts:** runs/E68/e68_e67_k2_attention.json, runs/E68/e68_e64_single_reference.json
- **Runs:** E68 E67-k2 attention diagnostic + oracle arms; E68 E64 single reference. — runs/E68/

### Q17/E69 packet adapter demo (single needle, reuse + prefill/token claims) — PRE-REGISTERED 2026-12-17 (before runs)
- **Question / hypothesis:** Does the frozen receiver + one attention-pooled 20B packet work as an input-side adapter: reach text-full accuracy with >=10x fewer receiver input tokens, cheaper receiver prefill, and reuse the same packet for 5 held-out question phrasings without re-running the sender? (Not multi-fact; single needle.)
- **Protocol:** E64 single-needle random-position protocol, same held-out docs/codes/templates: SmolLM2-135M frozen sender, Qwen2.5-0.5B frozen receiver, 384 train / 128 test docs (24/8 per code), 20 epochs, batch 16, lr 2e-3 AdamW, seed 5901, w16 (20B quantized packet: int8 payload 16B + fp32 scale 4B). Sender pooling = E64 single learned-query attention pooling with E66 per-token LayerNorm fix kept (LN each token hidden before key/attention; query init std 0.5; key Linear; attention softmax; sender adapter -> quantize). Receiver gets question only + mid-layer injection through E64 receiver adapter. Model checkpoints/adapters saved locally (not required for result).
- **Arms (held-out 128 docs, chance 1/16=6.25%):**
  - (a) `text_full`: receiver gets whole doc + standard held-out Q_TEST + no injection.
  - (b) `packet`: question (standard Q_TEST) + one dequantized disk-loaded 20B packet, no doc text.
  - (c) `packet_reuse`: the SAME disk-loaded packets, no sender call/re-run, evaluated on 5 distinct held-out question phrasings: (1) "Tell me: which reference code labels this passage? Answer:" (same as E64 Q_TEST/standard single-question), (2) "Which reference code is assigned to this passage? Answer:", (3) "Please provide the reference code that tags this passage. Answer:", (4) "Identify the reference code attached to this passage. Answer:", (5) "State the reference code associated with this passage. Answer:". Report each phrasing accuracy and reuse_accuracy = mean over the 5 phrasings.
- **Controls:** `shuffled` packet (doc-level roll by 1, same question), `zero` packet (zeros w16), secondary `no_context` (question only, no injection). Expected ~chance. Controls-above-chance pre-check: max(shuffled, zero) >= 0.15 (chance 6.25%, ~4 sigma at n=128) => stop and inspect hook/path, locked as FAIL/suspect.
- **Measurements:**
  - Accuracy per arm/phrasing.
  - Receiver input tokens per arm: unpadded tokenized prompt tokens actually fed to receiver; mean per prompt and total; also log padded tokens. Token cut ratio = mean text_full receiver prompt tokens / mean packet receiver prompt tokens (standard question). Reuse reports per-prompt mean and total for 5 phrasings.
  - Wall-clock receiver prefill time per arm on `AetalD` (this CPU-only host): time.perf_counter around batch receiver prompt tokenization + frozen receiver forward + injection hook to candidate logits, batch 16, one warmup pass then 3 timed repeats over all 128 held-out docs; report median total wall seconds, per-doc ms, all repeats. For `packet_reuse` report per-question pass and total 5-phrasing pass. Separately log sender packet-construction wall time per doc for `packet` and 0 for reuse (assert no sender call in reuse).
  - Packet bytes on disk: serialize all 128 held-out packets concatenated in doc order to `runs/E69/packets_test.bin` as raw 16B int8 + 4B little-endian fp32 scale each (20B/packet, expected 2,560B total), plus standalone `runs/E69/packet_000.bin` (20B); report `st_size` logical bytes and filesystem block allocation; verify disk round-trip equals in-memory quantized packet (max abs error ~0) and evaluate packet/reuse/controls from disk-loaded packets.
- **Scale/hook checks (logged + asserted, E66-E68 style):** token-0 hidden max abs before/after per-token LayerNorm; pooled abs; packet abs; neighbor packet gap mean/min and fraction of abs; sender adapter output abs; receiver adapter output abs; injection changes logits mean-abs vs no injection for packet/shuffled/zero; answer-code token attention mass/entropy/max with span sanity (slot spans 1 token, code spans 1-2 tokens, attention sums to 1 within tolerance); quantized packet disk round-trip max error. Assert packet gap >0 and gap/abs >0.005, injection not allclose to no-injection, attention weights sum ~1 and spans nonempty. Print/log 3 example docs with top-attended tokens.
- **Locked verdict bands (Q17, operationalized before runs):**
  - `SUPPORTED` iff packet accuracy >= 0.90 * text_full accuracy AND receiver token cut >= 10.0x AND reuse_accuracy >= packet_accuracy - 0.05 AND max(shuffled, zero) < 0.15 AND hook checks live.
  - `FAIL` iff packet_accuracy < 0.50 OR max(shuffled, zero) >= 0.15 (controls above chance; stop/check hook/path).
  - `PARTIAL` otherwise (includes accuracy holds but reuse degrades, packet accuracy 50-90% of text_full, or token cut <10x; report exact missed criterion).
- **Honest scope:** generation/decode speed is expected unchanged (same frozen receiver; injection adds a constant vector per forward); claimed win is receiver prefill token/time reduction, prompt memory, and zero-sender-rerun packet reuse. Report text_full vs packet prefill times honestly even if small or unfavorable.
- **Result (COMPLETED 2026-12-17):** locked Q17 verdict **SUPPORTED**. Training loss 2.8525 -> 0.0052 epoch 4 -> ~0 through epoch 20; LN scale check token-0 max abs 19,971.38 vs other 143.11 -> LN max 23.85. Accuracy (128 held-out docs, chance 6.25%): text_full **97.66%** (125/128), packet **99.22%** (127/128; 101.6% of text_full), packet_reuse **99.22%** (127/128 on every one of 5 held-out phrasings), shuffled **4.69%**, zero **6.25%**, no_context **6.25%**. Receiver input tokens: text_full mean **194.05** (92-455; total 24,839; padded 44,432) vs packet **12.00** -> token cut **16.17x**; reuse 5 phrasings 7,424 tokens / 640 prompts (mean 11.6/prompt, 58 tokens/doc for 5 questions). Receiver prefill on AetalD CPU-only (torch_threads=6, batch16, 1 warmup + 3 repeats median, tokenization+forward+hook): text_full **131.79 s** (1029.6 ms/doc) vs packet **5.77 s** (45.09 ms/doc; **22.84x** faster) vs reuse 5 phrasings total **26.39 s** (per phrasing 5.09-5.40 s); sender packet construction median 0.0784 s = 0.612 ms/doc from captured hiddens (excludes frozen sender forward), reuse sender calls 0 / time 0. Packet on disk: **20 B/packet** (16B int8 + 4B fp32 scale), combined `packets_test.bin` **2,560 B** for 128 packets (4,096 B block), standalone 20 B; disk round-trip max abs error **0.0** and all evals use disk-loaded packets. Attention answer-code mass mean **98.44%** (std 9.32%, min 0.08%), entropy 0.0360, max weight 0.9892; sums max error 2.38e-7; code spans 1-2 tokens. Examples: beacon 100% (` beacon` 1.0), delta 100% (` delta` 1.0), timber 99.31% (` timber` 0.9931). Hook live: packet abs 2.1796, neighbor packet gap mean 2.8391 (130.3% of abs, min 0.0992), receiver adapter injection abs 1.5191, injection moves logits mean-abs 4.5125 packet / 4.4763 shuffled / 2.6461 zero vs no injection. Caveats: single seed/task; packet 127/128 slightly above text_full 125/128 at n=128 (distractor suppression plausible, not general LLM claim); win is prefill/tokens/memory + zero-sender-rerun reuse, decode/generation speed expected unchanged and not benchmarked; sender construction timing excludes frozen sender forward; CPU-only AetalD prefill includes batch-16 padding.
- **Artifacts:** runs/E69/e69_full.json, runs/E69/packets_test.bin, runs/E69/packet_000.bin, runs/E69/e69_full_adapters.pt
- **Runs:** E69 full train + packet/reuse/prefill diagnostic — runs/E69/

### Q18/E70 packet adapter on real SQuAD + frozen Qwen 3B receiver — PRE-REGISTERED 2026-12-17 (before runs)
- **Question:** Does the E69 20B attention-pooled packet interface survive **real documents + real SQuAD questions/answer spans** with a **frozen 3B-class receiver**? One question per document (multi-fact E65–E68 excluded); single seed.
- **Receiver/model choice:** frozen `Qwen/Qwen2.5-3B-Instruct` fp32 on CPU-only `AetalD` (31 GB RAM, no CUDA; peak load ~19 GB RSS). 9B skipped: ~36 GB fp32 > RAM and much slower CPU decode. Frozen `SmolLM2-135M` sender (same as E69). E69 single learned-query attention pooling with E66 per-token LayerNorm fix kept; sender adapter -> 16-dim packet -> 16 B int8 + 4 B little-endian fp32 scale = **20 B/packet**. Sender input = context only (not question); packet made once/doc and stored on disk. Frozen backbones; trainable = E69-style sender attention pooling + sender packet adapter + receiver adapter (no backbone weights).
- **Data (real SQuAD v1.1):** stream `rajpurkar/squad`; train split -> train docs, validation split -> held-out test docs; first qualifying question per unique context with 80–220 context whitespace words, valid nonempty gold answer at `answer_start` of <=8 whitespace words, test contexts disjoint from train contexts. **256 train docs / 64 held-out test docs**, one question per doc, all gold answers used for scoring; training target = first gold answer stripped. No paraphrases available -> `packet_reuse` skipped and stated.
- **Prompt format:** Qwen2.5 chat template with fixed system `"Answer with only the answer span."`; user `"Context: {context}\nQuestion: {question}"` for text_full, `"Context: {retrieved_chunk}\nQuestion: {question}"` for rag_chunk, `"Question: {question}"` for packet/controls/no_context.
- **RAG baseline (`rag_chunk`):** split context into sentences, greedily pack <=48-word chunks; BM25 (k1=1.5, b=0.75) with IDF over train chunks, lowercase `[a-z0-9]+` tokens; retrieve top 1 chunk from the doc's own context for the question (ties earliest); log method, chunk lengths, answer-containment diagnostic; report packet vs rag_chunk head-to-head regardless of verdict.
- **Training:** seed 7001; AdamW lr 2e-3; 6 epochs, batch 8 (192 steps), 256 train docs (single budget adaptation because frozen 3B CPU receiver is ~6x larger than E69's 0.5B); teacher-forced answer-token CE with target = first gold answer + `<|im_end|>`; E56 ReceiverHarness mid-layer (layer 18/36) injection; base-model hidden states + lm_head only at answer positions; STE quantize during training; frozen models.
- **Arms/generation (64 test docs):** `text_full`, `packet` (disk-loaded 20B packet), `rag_chunk`, controls `shuffled` (cyclic doc roll), `zero`, `no_context`; greedy generation max 12 new tokens, stop EOS/newline, decode new tokens only, strip. Report EM (primary) and token F1 (secondary) using official SQuAD normalization/F1 (max over gold answers, mean over docs).
- **Measurements:** EM + token F1 per arm/control; receiver input prompt tokens (unpadded mean/total/min/max + padded total) and token cut vs text_full; receiver prefill wall-clock on `AetalD` (batch 8, tokenization+forward+hook to last-token logits, 1 warmup + 3 timed repeats, median/repeats/per-doc ms) for text_full/packet/rag_chunk/controls; VRAM peak (N/A CPU-only) + peak process RSS; packet disk bytes (`packets_test.bin` = 64*20 = 1,280 B logical, standalone 20 B; st_blocks; round-trip max abs error <=1e-4 and eval from disk-loaded packets).
- **Scale/hook checks:** sender token-0 raw hidden max vs other vs LN max abs; attention sums ~1, answer-span mass/entropy/max weight + span lengths + 3 examples; packet abs/gaps (mean/min/fraction of abs, assert gap>0 and fraction>0.005); sender adapter output abs; receiver adapter injection abs; injection moves logits vs no injection for packet/shuffled/zero (assert not allclose); disk round-trip. Do not require high answer-span mass; report honestly.
- **Locked verdict bands (Q18):** primary accuracy = EM; `ratio_EM = packet_EM / text_full_EM`; `ratio_F1` reported alongside. Floor = no_context; `controls_above_floor` iff max(shuffled,zero) EM > no_context EM + 0.10 OR F1 > no_context F1 + 0.10. Prior sanity: no_context EM >= 0.50 => prior-dominated task (FAIL/inconclusive, E58 lesson).
  - `SUPPORTED` iff ratio_EM >= 0.80 AND receiver token cut >= 5.0x AND not controls_above_floor AND prior sanity passes AND hook checks live.
  - `PARTIAL` iff ratio_EM 0.50–0.80, or ratio_EM >=0.80 with token cut <5x/other non-FAIL criterion missed (report exact missed criterion).
  - `FAIL` iff ratio_EM < 0.50 OR controls_above_floor OR prior-dominated OR hooks not live.
- **Honest scope:** single seed, single dataset/split, single question per doc, one frozen sender/receiver pair; no multi-fact/general LLM claim; decode speed expected unchanged and not claimed unless measured; CPU-only timing/fp32; VRAM N/A (host RSS proxy); SQuAD EM/F1 penalize wording mismatches; report locked band and packet-vs-rag head-to-head regardless of outcome.
- **Runs:** (pending) E70 full train + SQuAD eval/prefill/memory diagnostic — runs/E70/

### E70 packet adapter on real SQuAD + frozen Qwen 3B receiver — RESULT 2026-12-17: FAIL (controls above floor; packet ~shuffled)

- **Locked Q18 verdict: FAIL** (pre-registered bands; no threshold shopping). `controls_above_floor=True` (zero EM 0.156 > no_context 0 + 0.10; max(shuffled,zero) F1 0.2235 > no_context F1 0.0343 + 0.10) and independently `ratio_EM = 0.09375/0.78125 = 0.120 < 0.50`.
- **Arms (64 held-out SQuAD validation docs):** text_full EM **78.13%** (50/64, F1 0.8325); packet **9.38%** (6/64, F1 0.1656); **rag_chunk BM25 top-1 71.88% (46/64, F1 0.7926)**; shuffled 9.38% (F1 0.1733); zero 15.63% (F1 0.2235); no_context 0.00% (F1 0.0343). Hit-wise packet trails rag_chunk by −62.5 EM pts / −62.7 F1 pts; rag_chunk is 92.0% of text_full EM at 2.29x fewer prompt tokens and 2.38x faster prefill. `packet_reuse` skipped (no SQuAD paraphrases).
- **Training/data:** seed 7001, 256 train/64 test real SQuAD docs, 6 epochs, batch 8 (192 steps), lr 2e-3; train loss 2.2064->1.7754->1.6243->1.4973->1.4266->1.3811; wall 5,690 s on CPU-only AetalD. Train docs span only 7 articles (Chopin 53, Notre Dame 49, Beyoncé 49, Montana 38, Genocide 26, Antibiotics 21, Sino-Tibetan 20); test docs span 2 articles (Warsaw 33, Super_Bowl_50 31), 0 context overlap; narrow article slice from taking first qualifying docs. Mean context words 130.8 train / 121.7 test; test RAG top chunk contains answer 93.75%.
- **Receiver/memory/tokens:** Qwen2.5-3B-Instruct fp32 (12.34 GB params, 36 layers, hidden 2048, injection layer 18) peak process RSS **21.43 GB**; VRAM N/A (no CUDA). LN fix check: raw SmolLM2 token-0 hidden max 20,043.13 vs other 145.36 -> LN max 23.85; pooled abs mean 0.4189. Prompt tokens mean: text_full 205.77 (min 130/max 359), packet 34.52 (29/46), rag_chunk 89.75 (58/141); token cut **5.96x** (meets >=5x). Prefill median (batch 8, 1 warmup + 3 repeats): text_full 283.55 s, packet 51.16 s, rag_chunk 119.02 s, shuffled 51.00 s, zero 48.67 s, no_context 48.22 s; sender construction 0.0378 s (0.591 ms/doc, excludes frozen sender forward); decode speed not benchmarked.
- **Disk/hook/attention:** packets 20 B each (16B int8 + 4B fp32 scale), 64 packets 1,280 B logical (`runs/E70/packets_test.bin`, 4,096 B block), standalone 20 B; round-trip max error 0.0, all evals disk-loaded. Hooks live/asserted: packet abs 0.9302, gap mean 0.5647/min 0.0856 (60.7% of abs), adapter raw 0.8401, injection abs 0.5819, logits movement mean-abs 3.960 packet / 3.846 shuffled / 3.992 zero vs no injection. Attention **collapsed**: answer-span mass 0.0291% (entropy 0.9346, max weight 0.7101, sum error 3.58e-7, spans 1-16 tokens); examples attend to ` with` occurrences (63-77%).
- **Diagnosis:** packet == shuffled (same 9.38% EM, 35/64 identical predictions, only 1 packet-exclusive correct) => packet content not conveyed. Zero-packet injection through receiver adapter bias acts as a constant answer-format steering vector: no_context outputs literal `span(...)` on 60/64, while zero injection flips to bare spans and exposes Qwen's public-SQuAD memorization prior (Warsaw 24.2% EM, Super Bowl 50 6.5%), so controls-above-floor correctly flags the task (E58 lesson). Question-agnostic single-query E69 pooling collapsed onto frequent token positions; real SQuAD lacks a distinctive answer-code token. Next: prior-proof/format-matched controls, question-conditioned or wider sender states, broader article diversity/non-public QA.
- **Artifacts:** runs/E70/e70_full.json, runs/E70/packets_test.bin, runs/E70/packet_000.bin, runs/E70/e70_full_adapters.pt

### PS-LM tiny matched pilot (2026-12-11)
- **Status:** INCONCLUSIVE — 20M tok × 3 modes × 2 seeds on corpus.txt: latent−lowrank −0.024/+0.077 by seed (mean +0.027). Seed noise + 100-epoch repetition; diverse-data run still required. Checkpoints local-only.
- **Artifacts:** runs/ps_lm_pilot_tiny/pilot_summary.json

### E40 / E42
- **Status:** E40 exact adaptive codec CLOSED engineering-wise (no external-baseline benchmark committed). E42 smoke only (messages-off best at smoke scale); full run OPEN.
