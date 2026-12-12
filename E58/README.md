# E58 — Document packet communication (production-shaped)

**Status:** implementing; smoke-tested before full run.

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
