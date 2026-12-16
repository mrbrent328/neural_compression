# E62 — Post-hoc latent distillation (pivot after latfix failure)

**Status:** FULL RUN COMPLETE 2026-12-16 — verdict FAIL (pre-registered bands).
Fit never learned: mean relMSE stuck at 0.997 (zero-matrix level);
downstream latent 9.08 vs teacher 5.23 vs SVD-64 7.98 (identical eval).
Single-matrix diagnostic also fails (relFrob 0.99 vs SVD 0.80 after
3000 steps, two LRs): coordinate-MLP generation assumes entries vary
smoothly with row/col index — trained weights do not (permutation
symmetry). Results: runs/E62/e62_full_r64.json.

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
