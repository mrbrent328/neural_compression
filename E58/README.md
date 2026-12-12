# E58 — Document packet communication (production-shaped)

**Status:** FULL RUN COMPLETE 2026-12-11 — verdict FAIL (task-design flaw found).
Paired 65.6% ≈ shuffled 64.1% ≈ text_full 64.1% ≈ no_context 58.6% (chance
25%): the 135M receiver answers from candidate priors/memorized SQuAD
without any context, so the task cannot measure packet contribution.
Lesson: production-shaped QA needs prior-proof candidates (type-matched
distractors, fictional/held-out facts) or a stronger receiver. Results:
`runs/E58/e58_full.json`.

Sender (frozen Qwen2.5-0.5B) reads a real SQuAD paragraph — *without seeing
the question* — and compresses it to a 20-byte packet (width 16). Receiver
(frozen SmolLM2-135M) gets only the question + injected packet and picks
the correct single-token answer among 4 candidates. This is the deployable
shape of the E53/E56 primitive: context compression for inter-model QA.

Baselines: text_full (paragraph in prompt), text_trunc30 (30-token
truncation), no_context, shuffled/random/zero packets. Adapters train
jointly on train QA; test on validation split, held-out paragraphs.

Pre-registered: SUPPORTED iff packet ≥ trunc30+0.05 AND ≥ best control+0.20
(controls: shuffled/random/zero/no_context; chance 0.25).

```bash
python E58/e58_docqa.py --smoke --out-dir /tmp/opencode/e58_smoke
python E58/e58_docqa.py --out-dir runs/E58
```
