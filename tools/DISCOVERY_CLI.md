# Local LM Studio Discovery CLI

A small, read-only tool-calling harness for testing whether a local model can reconstruct the Neural Compression experimental workflow from repository evidence. It uses LM Studio's OpenAI-compatible `/v1` API and Python's standard library. No Codex CLI, agent framework, cloud API, or package installation is required.

## Requirements

- Python 3.10+
- LM Studio with its local server enabled and a model loaded
- A model that supports tool/function calling through LM Studio's Chat Completions API
- A local clone of `mrbrent328/neural_compression`

## Run

From the repository root:

```bash
python tools/discovery_cli.py --list-models
python tools/discovery_cli.py --root .
```

The default endpoint is `http://localhost:1234/v1`. Select a loaded model explicitly if needed:

```bash
python tools/discovery_cli.py \
  --base-url http://localhost:1234/v1 \
  --model "your-loaded-model-id" \
  --root . \
  --max-steps 24
```

If `--model` is omitted, the first model returned by `/v1/models` is selected. The endpoint and model can also be set with `LM_STUDIO_BASE_URL` and `LM_STUDIO_MODEL`.

## First discovery task

The default task asks the model to reconstruct how historical tests were run, starting with `PROJECT_WORKFLOW.md`, the latest handoff and research log, then representative experiment scripts, READMEs, configurations and result artifacts. It requests recurring steps, family-specific protocols, governing documents, controls, validation, measurements, output artifacts, gaps, and evidence confidence.

Override it with `--task "..." `.

## Tools exposed to the model

| Tool | Purpose | Bounds |
|---|---|---|
| `list_files` | Browse project paths | 500 entries per call; depth capped |
| `read_file` | Read UTF-8 source/docs/results | 120 KB per call; optional line range |
| `search_text` | Find literal text | 100 matches per call; skips large/binary files |

The model cannot execute shell commands, run experiments, install packages, edit project files, or commit to GitHub. Reads are restricted to `--root`; path traversal is rejected. The only writes are the two output files under `--output`:

- `discovery_report.md` — final report
- `discovery_trace.json` — tool calls and returned evidence for auditing

Default output: `discovery_runs/first_pass`. Treat this as an agent-generated reconstruction, not experimental evidence. Review important claims against the trace and original source files before adding anything to the research log.

## Evaluation

Check whether the model:

- distinguishes the canonical conversation workflow from protocols inside individual experiment scripts;
- marks planned/not-run work and documentation-only run commands correctly;
- separates latent-memory/communication tests, predictor diagnostics, and lossless byte-compression tests;
- reports seeds, splits, controls, measurements, exactness checks and output paths only when found;
- cites paths and line numbers;
- preserves negative results and limitations;
- marks unknowns instead of filling gaps with plausible defaults.

Do not score fluency as accuracy. An unsupported command or result is a serious failure.

## Troubleshooting

- **Connection refused:** enable LM Studio's local server and confirm the endpoint/port.
- **No models:** load a model before running the harness.
- **No tool calls:** use a model with tool-calling support and confirm the local server exposes the OpenAI-compatible Chat Completions endpoint.
- **Large file:** use a narrower line range with `read_file`; file reads are intentionally bounded.
