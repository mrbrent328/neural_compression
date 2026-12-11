# E53 — E43 Phase 2: latent communication between frozen pretrained LMs

**Status:** FULL RUN COMPLETE 2026-12-11 — verdict SUPPORTED.
Paired 96.9% (pair B 96.1%) vs shuffled 14.1% / random 11.7% / zero 12.5% /
no-injection 12.5%; wrong-pair 25.0%; text-oracle 88.3%; sender probe
99.2%. Results: `runs/E53/e53_full.json`. See `docs/RUN_QUEUE.md` item 5
for caveats (answer token present in statement; single attribute).

## Design (informed by E51)

E51's mixed verdict — paired decoders don't swap, but fresh receivers learn
trained senders as well as the original receiver — licenses *sequential*
training, which is also much cheaper than joint end-to-end training:

- **Sender:** Qwen2.5-0.5B (frozen). Reads a fictional-entity statement
  ("The crystal color of Zorblax-17 is teal."). Mean-pooled middle-layer
  hidden → sender adapter (896→256→16) → int8+scale packet (20 B, E43 format).
  Stage A trains the adapter + linear probe on cached hiddens.
- **Receiver:** SmolLM2-135M (frozen; distinct family/tokenizer). Reads only
  a question. Receiver adapter (16→576) decodes the packet and injects at a
  middle decoder layer. Stage B trains only this adapter, through the frozen
  receiver, with cross-entropy over the 8 candidate color tokens at the
  answer position.
- **Task:** fictional entities (disjoint train/test), 8 colors, held-out
  question template at test. Neither model can know fictional facts a priori.

## Arms

paired · shuffled packets · random packets · zero packet · no-injection ·
text-oracle (statement in prompt, no packet — ceiling sanity) ·
pair-B paired + wrong-pair (A sender → B receiver).

## Pre-registered verdict

SUPPORTED iff paired ≥ 0.40 and paired − best control ≥ 0.20 (controls:
shuffled/random/zero/no-injection, chance 0.125). PARTIAL if paired beats
best control by >0.10 below those thresholds. Else FAIL.

## Commands

```bash
python E53/e53_phase2.py --smoke --out-dir /tmp/opencode/e53_smoke   # plumbing
python E53/e53_phase2.py --out-dir runs/E53                          # full: 384 train / 128 test entities, pairs A+B
```

Models resolve to `/tmp/opencode/hf/{qwen2.5-0.5b,smollm2-135m}` if present,
else HF hub ids `Qwen/Qwen2.5-0.5B` / `HuggingFaceTB/SmolLM2-135M`
(--sender-model/--receiver-model override). CPU-only by design here;
`--device` is fixed to CPU in this version.
