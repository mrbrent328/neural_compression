# E68 — Diagnostic: where does query-conditioned pooling actually look? (Q16)

**Status:** FULL DIAGNOSTIC COMPLETE 2026-12-17 — locked Q16 verdict **MIXED**
(mass split + oracle answer <20%). Diagnostic only — no new architecture.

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


## Results (held-out k=2, 128 docs x 2 slots = 256 episodes)

**E67 k=2 retrain** reproduced the committed E67 run exactly (loss 2.852 ->
1.589; q_proj_out_abs 0.433 -> 8.852; q_proj weight norm 13.85 -> 28.52,
absmean 0.0208 -> 0.0380; query norm ~11.30 -> 11.36).

**Where pooling looks (mean attention mass, matched query):**

| Category | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| Queried slot-name token(s) | 0.000937 (0.094%) | 0.001949 | 6.1e-6 | 0.01851 |
| Queried answer-code token(s) | 0.000335 (0.034%) | 0.001002 | 3.8e-7 | 0.01014 |
| Other slot-name token(s) | 0.000690 | 0.001104 | 1.1e-5 | 0.00842 |
| Other answer-code token(s) | 0.000304 | 0.000862 | 8.1e-7 | 0.00919 |
| All other tokens | **0.997735 (99.77%)** | 0.003099 | 0.97747 | 0.99995 |

Neither fact span is dominant (`mass_split`): 99.77% of attention lands
outside all slot/code tokens. Attention entropy mean **2.358** (std 0.777,
min 0.209, max 4.119); max weight mean **0.3955** (min 0.100, max 0.971).
Mismatched cyclic query has the same aggregate entropy/max (2.358/0.396; same
query set); on the receiver's own slot the masses swap as expected
(receiver-slot name 0.00069, other/query name 0.000937; receiver code 0.000304,
other/query code 0.000335), i.e. it tracks the query token iff it tracks
anything, but both are ~0.1%.

**Span sanity:** max attention sum error `2.38e-7`; slot spans 1 token,
answer-code spans 1–2 tokens across all 256 episodes.

**Sanity examples (top-attended tokens, query slot alpha; all 'other'):**
- doc 0: `-` 0.157, `-` 0.111, ` set` 0.088, `-` 0.078, `-` 0.063, ` yard` 0.050;
  queried slot-name 0.0004, queried code 0.00014.
- doc 1: ` back` 0.179, ` throw` 0.156, ` Southern` 0.132, ` footh` 0.099,
  `zz` 0.079, ` off` 0.030; queried slot-name 0.00018, queried code 0.00011.
- doc 2: ` than` 0.326, ` a` 0.189, `-` 0.187, ` anti` 0.081, ` very` 0.076,
  ` year` 0.039; queried slot-name 8.3e-5, queried code 0.00091.

**Oracle / evaluation (same E67 adapters, only pooling replaced):**
- E67 matched: **7.03%** per-needle; all-2-correct 0.78%.
- Oracle answer-code pooling: **4.69%** per-needle (all-2-correct 0.0%).
- Oracle slot-name pooling (negative reference): **7.03%** per-needle
  (all-2-correct 0.78%).

**E64 single-needle reference:** paired **99.22%** (committed 98.4%);
answer-code mass **94.68%**, other 5.32%; entropy **0.212**, max weight
**0.948**; code spans 1–2 tokens. Successful single-needle pooling sharply
selects the answer-code token. (First reference retrain got 6.25% because
`pool` was initialized after `torch.manual_seed`, shifting adapter RNG order;
fixed to match E64's init order and reran — 99.22%.)

**Locked Q16 verdict: MIXED.** `mass_split`: slot 0.094% vs code 0.034%
(difference ~0.0006 < 0.10 threshold), and oracle answer 4.69% <20%. Both
selection and downstream capacity/adapters bind: E67 attention lands almost
entirely on unrelated tokens (99.77%), ignoring both slot-name and answer
spans, and even forced oracle answer-code pooling does not lift receiver
accuracy with the E67-trained adapters. No new architecture claim; k=4
omitted (no E67 checkpoints saved; fresh k=4 retrain ~28 min was not cheap).
Frozen-q_proj retrain was also omitted (not cheap); q_proj scale history is
logged above.
