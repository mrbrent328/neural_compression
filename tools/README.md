# Experiment tools

## TensorBoard instrumentation

\`tools/tensorboard_logger.py\` provides optional, observational PyTorch
instrumentation shared by experiments. It logs:

- training/validation scalars supplied by the experiment;
- grouped global gradient norms (constructor, latent codes, attention, other);
- per-code latent-vector norms and a combined latent histogram;
- constructor parameter and gradient histograms;
- sampled output distributions from shared constructor row/column networks.

The logger does not alter forward passes, loss functions, gradients, optimizer
steps, or checkpoints. It only attaches read-only forward hooks to
\`model.constructor.row_net\` and \`col_net\`, when those modules exist.
Only the latest detached activation from each is retained.

### Install

TensorBoard is optional. In the same Python environment as the experiment:

\`\`\`bash
python -m pip install tensorboard
\`\`\`

### E49 local pilot

From the repository root, add \`--tensorboard\` to the existing
\`experiments/e49_train_local.py\` command:

\`\`\`bash
python experiments/e49_train_local.py \\
  --mode latent \\
  --data-dir data/e49_tokens \\
  --output-dir runs/e49_local_latent \\
  --vocab-size 32000 \\
  --tokens 100000 \\
  --tensorboard
\`\`\`

Logs are written to \`runs/e49_local_latent/tensorboard\` by default. Start the
dashboard in another terminal:

\`\`\`bash
tensorboard --logdir runs/e49_local_latent/tensorboard
\`\`\`

Open the local URL printed by TensorBoard (normally
\`http://localhost:6006\`). Use \`--tensorboard-dir PATH\` to choose another
log directory and \`--tensorboard-hist-every N\` to change the histogram
interval (default 100 optimizer steps).

When resuming a run, the writer uses the resumed optimizer step as its
purge point so stale events beyond the checkpoint are hidden.

### Design notes and limits

- Scalar logging follows the runner's existing \`--log-every\` and validation
  intervals; histogram logging is less frequent to limit overhead.
- Constructor activation histograms are samples of the latest row/column
  network output observed during the step, not a full archive of every
  generated factor.
- The helper works with latent models and still logs grouped gradients for
  dense/low-rank controls. Constructor/latent-specific plots are naturally
  absent for those controls.
- TensorBoard event files are diagnostics, not canonical experiment results.
  Keep the existing JSONL metrics, run config, checkpoints, and manifests as
  the authoritative record.
- This first integration targets the single-GPU E49 pilot. The same helper
  can be reused by E43/E44/E45 after their own metric boundaries are selected.
