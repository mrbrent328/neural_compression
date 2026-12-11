# E51 — Packet transfer: private codebook or transferable structure?

**Status:** implemented + smoke-tested (plumbing only). Full runs queued in
`docs/RUN_QUEUE.md` — do not cite smoke numbers as evidence.

## Question

E43/E44 showed co-trained adapters transfer unseen-fact values through a
quantized latent packet (70% vs 1.56% chance, shuffled→chance). But sender
and receiver were trained *together*, so the packet may be a private
codebook only that pair can read. E51 tests transferability directly.
This gates the design of any pretrained-model Phase 2: pair-private →
adapters must co-train; transferable → independently trained sender/receiver
becomes meaningful.

## Arms (per dataset seed, E44 randomized world, 60 epochs)

| Arm | Setup | Reading |
|---|---|---|
| 1 paired | co-trained A, B (+ shuffled control) | anchor |
| 2a adapter-swap | sender adapter A + receiver adapter B, **same frozen bases** | protocol transfer given identical models |
| 2b full-swap | A sender + C receiver (different bases + adapters) | cross-model transfer |
| 3 frozen-sender | trained sender frozen, fresh receivers (2 inits) | can a new receiver learn to read an existing sender? |
| 4 random-sender | random frozen sender adapter, same fresh-receiver inits | control: learning an arbitrary codebook |
| 5 bits sweep (secondary) | paired training at widths 1/2/4/8/16 | rate–distortion shape; current point spends 160 bits on a 6-bit answer |

Primary endpoint: held-out accuracy at fixed epochs (arms 3/4 paired by
receiver init — same inits, same bases, only the frozen sender differs).
Secondary: val accuracy-vs-epoch curves on a carve-out of *training* facts.

## Pre-registered interpretation (encoded in `interpret()`)

Chance = 1/64 ≈ 0.0156.
- **TRANSFERABLE** if mean adapter-swap accuracy > 0.05 (>3× chance).
- **PAIR-PRIVATE CODEBOOK** if swap ≤ 0.05 *and* arm3 ≤ arm4 + 0.02.
- Otherwise **INCONCLUSIVE/MIXED** — report, don't upgrade.

## Commands

```bash
# smoke (plumbing; 3 epochs, ~seconds — verifies arms execute, sender frozen)
python E51/e51_transfer.py --smoke --out-dir /tmp/opencode/e51_smoke

# full design: 3 dataset seeds x (3 pairs + 2x2 fresh-receiver + 5 widths) = 36 trainings
python E51/e51_transfer.py --out-dir runs/E51
```

Base/adapter seeds are set separately (unlike E44's single stream) so that
"same bases, different adapters" (2a) vs "different bases" (2b) are distinct,
well-defined conditions. Paired arm is protocol-identical to E44 at width 16
but not RNG-identical.

## Relation to E43 Phase 2 (pretrained)

Gated on E51's verdict — do not build Phase 2 until this returns:
- PAIR-PRIVATE → Phase 2 co-trains adapters on two frozen pretrained models
  (distinct families/tokenizers), entity-disjoint, text-budget-matched
  baseline, wrong-receiver control still worth including as a sanity arm.
- TRANSFERABLE → Phase 2 can train sender and receiver *independently*
  (sender on its own task loss, receiver on its own), the stronger claim.
