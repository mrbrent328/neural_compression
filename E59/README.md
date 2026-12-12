# E59 — Prior-proof document packet communication

**Status:** FULL RUN COMPLETE 2026-12-12 — verdict SUPPORTED.
Paired 45.3% vs shuffled 7.0% / random 6.3% / zero 6.3% / no_context 6.3% /
text_trunc30 5.5% (chance 6.25%); text_full 100%. A 20-byte packet preserves
the needle from a ~170-token real paragraph where 30-token truncation
loses it entirely. Results: `runs/E59/e59_full.json`.

Fixes E58's flaw (receiver priors/memorization swamped the signal):
real SQuAD paragraphs as bulk, a randomly-assigned code word appended as a
fact sentence, 16-way scoring. Random assignment ⇒ no-context and
truncated baselines are at chance *by construction*; the packet must carry
the needle. Sender is SmolLM2-135M reading paragraph+fact (tail-16 mean
pooling, documented), receiver is the stronger Qwen2.5-0.5B. Held-out
documents, fact phrasing, and question phrasing at test.

Arms: paired · shuffled · random · zero · text_full · text_trunc30 ·
no_context. Verdict: SUPPORTED iff paired ≥ trunc30+0.20 AND ≥ best
control+0.20 (chance 1/16); PARTIAL if > control+0.10; else FAIL.

```bash
python E59/e59_docneedle.py --smoke --out-dir /tmp/opencode/e59_smoke
python E59/e59_docneedle.py --out-dir runs/E59
```
