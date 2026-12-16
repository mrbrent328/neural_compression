# E62 — Post-hoc latent distillation (pivot after latfix failure)

**Status:** implementing; smoke-tested. Pre-registered in ledger (E62 entry) before full run.

From-scratch joint training of the latent branch fails (latfix/queue10:
live branch harmful at every init scale). This inverts the problem:
fit constructor+z by supervised regression to a trained dense model's
MLP matrices (dense-eq d384/ff800 30M teacher, 24 matrices, 7.37M
values → ~236k persistent student params for the MLP part), then measure
downstream validation loss of the materialized student vs the teacher
and vs SVD-rank64 reconstruction of the same matrices, all on an identical
sliding-window eval subset.

Verdict bands (locked): SUPPORTED = within 0.05 nats of teacher AND
better than SVD; PARTIAL = within 0.15 XOR better than SVD; FAIL =
worse than SVD or >0.15 from teacher. Per-matrix relative Frobenius
errors reported either way.

```bash
python E62/e62_distill.py --smoke --out-dir /tmp/opencode/e62_smoke
python E62/e62_distill.py --rank 64 --steps 3000 --out-dir runs/E62
```
