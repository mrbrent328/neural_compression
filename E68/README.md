# E68 — Diagnostic: where does query-conditioned pooling actually look? (Q16)

**Status:** pre-registered in the ledger (Q16 entry, commit pending) before any
run. Diagnostic only — no new architecture.

E67 query conditioning strongly steered packets (k=2 matched/mismatched packet
gap 0.928) yet matched accuracy was 7.03% (chance). This diagnostic retrains
E67 k=2 at the exact committed budget/seed (checkpoints were not saved), maps
pooling attention to document spans, and runs oracle-pooling arms.

**Measurements**
- Attention mass on queried slot-name token(s), queried answer-code token(s),
  other slot-name token(s), other answer-code token(s), remainder; mean/std/
  min/max over held-out doc × slot episodes.
- Entropy and max attention weight, matched vs mismatched query.
- E64 single-needle random-position reference: answer-code mass vs rest.
- Oracle arms: uniform attention over true answer-code span; negative
  reference uniform over slot-name span; same trained E67 adapters/injection.
- q_proj scale over training; frozen-q_proj retrain only if budget remains.

**Locked interpretation bands**
- `slot_dominant`: slot-name mass >= 2× answer-code mass and difference >= 0.10.
- `answer_dominant`: answer-code mass >= 2× slot-name mass and difference >= 0.10.
- **LABEL CAPTURE:** slot_dominant AND oracle_answer >= 50%.
- **RECEIVER WALL:** answer_dominant AND oracle_answer < 20%.
- **MIXED:** otherwise (including oracle 20–50% or mass split).

**Sanity checks:** attention weights sum to 1; spans map to expected token
text; 3 example docs with top-attended tokens printed in the log/README.

**Runs:** E67-k2 retrain + attention/oracle diagnostic, E64 single reference.
k=4 only if cheap after these.

**Smoke (plumbing only, not evidence):** `--mode all --smoke` completed in
71 s. E67 smoke k=2: spans all nonempty (slot 1 token, code 1–2 tokens),
attention sums max error `2.4e-7`; attention was broad (entropy `3.03`,
`w_max 0.18`) but almost none on the fact spans (`slot 9.2e-5`,
`code 8.4e-5`, other tokens `0.9996`); matched/oracle all 0% as expected at
2 epochs on 32 docs. E64 smoke (2 epochs) collapsed to one token and loss
11.4 — not meaningful; full reference uses the committed E64 budget (20
epochs, 384 docs). k=4 is omitted because E67 saved no checkpoints and a
fresh k=4 retrain (~28 min extra) is not cheap; the locked diagnostic is
k=2, where the E67 failure and the slot-name hypothesis were observed.
