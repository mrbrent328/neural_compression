# Persistent Structure

**Persistent Structure** is an experimental research project investigating how much of the information required to explain or reconstruct observations can be represented by a smaller, reusable structure rather than by storing every parameter or observation directly.

The project began as an exploration of neural-weight compression. Over time, the research shifted toward a broader question:

> What is the smallest persistent relational structure capable of explaining multiple observations of the same underlying system?

The current research direction is especially interested in tiny per-structure latent representations, shared constructors, low-rank generated structure, and persistent relational information.

## What this repository is

This is a research archive and experimental codebase, not a finished architecture or a claim of a solved compression problem.

The repository preserves experiments, controls, negative results, research notes, prototypes, and the reasoning that led from one experiment to the next. Some experiments are exploratory or incomplete. That is intentional: the history is part of the research record.

The strongest current question is:

> Does a latent/shared-constructor representation improve language-learning efficiency per parameter, byte, or unit compute as scale increases?

The project has already produced an integrated latent-native language-model prototype. The next meaningful test is not whether the individual pieces can work, but whether the combined representation produces a measurable advantage against appropriately matched dense and direct-low-rank controls.

## Current research picture

The experiments provide several useful pieces of evidence, with important limits.

Behavioral fidelity is not always the same thing as weight-space fidelity. Activation-aware low-rank factorization produced lower logit reconstruction error than truncated SVD at the same rank in a controlled comparison, and at one tested rank recovered all held-out continuations in the reported runs.

Very small latent representations can retain useful behavior in some settings. However, the experiments also showed that a target-specific decoder can hide information in the constructor. A tiny latent is therefore only interesting when the machinery interpreting it is genuinely shared and its cost is properly accounted for.

Persistent relational experiments provide evidence that relationships between local units can carry predictive information that the local units alone do not contain in controlled synthetic systems. The persistent relational concept-memory experiments are promising but unstable across seeds and configurations, so they are not presented here as a solved mechanism.

The project also found local anisotropic geometry in latent spaces. Later experiments showed that this geometry does not automatically provide a universal semantic coordinate system or a universal predictor of behavioral importance.

The lossless-compression branch further demonstrated that learned shared predictive structure can become economical when its fixed model cost is amortized over sufficiently large inputs. This is a useful engineering result, but it does not by itself establish that the same mechanism produces a better neural representation.

These distinctions matter. The repository deliberately records both positive and negative results.

## Research lineage

The project developed through several stages:

neural weight compression -> behavioral/activation-aware compression -> tiny latent representations -> shared constructors -> relational representations -> persistent relational structure -> latent/shared-constructor language models.

The original repository name, neural_compression, is retained as historical provenance. The research title is now **Persistent Structure**.

See ORIGIN.md for the project's conceptual lineage.

See NEURAL_COMPRESSION_AUDIT.md for the current reconstructed state of the research and its evidence boundaries.

See RESEARCH_LOG.md for the evolving research record.

## Important negative results

The project does not claim that every proposed mechanism worked.

A simple functional latent objective did not consistently outperform weight-MSE optimization.

Generic relational attention did not automatically produce held-out generalization.

Latent curvature or ridge directions did not universally predict behavioral importance.

Some persistent relational memory configurations improved ambiguous queries while others degraded them.

Early behavioral evaluations also contained insensitive prompts, which led to a stronger emphasis on continuous logit and activation metrics.

These results narrowed the research question and changed what experiments were pursued next.

## Shared experiment tooling

Optional PyTorch instrumentation lives in [`tools/`](tools/README.md). The first integration is TensorBoard logging for the single-GPU E49 pilot, including gradient norms, latent-code distributions, and shared-constructor activation/parameter histograms. It is opt-in and does not change training behavior or canonical JSONL/checkpoint outputs.

## Reproducing the work

The repository contains many historical experiments with different dependencies, datasets, configurations, and hardware assumptions. There is not yet a single one-command reproduction environment for the entire archive.

Experiment-specific scripts and documentation should be treated as the authoritative source for reproducing individual results.

Where a result has not been fully replicated or an artifact is missing, the repository attempts to say so explicitly rather than presenting it as established.

## Status

This is an experimental research release.

It should be read as a documented body of work and a set of testable hypotheses, not as a production compression library, a proven replacement for conventional transformers, or evidence for claims outside the experiments themselves.

The next major experiment proposed by the current audit is a matched comparison between:

- an ordinary dense transformer,
- a direct low-rank transformer,
- and a latent/shared-constructor transformer using tiny per-structure latents and generated low-rank MLP structure.

The comparison should match data, tokenizer, optimization budget, seeds, and compute accounting as closely as practical, and measure validation loss/perplexity, throughput, active state bytes, checkpoint bytes, constructor amortization, memory, and behavioral performance.

## License

This repository is released under the Apache License 2.0. See LICENSE for the full terms.

The project attribution in NOTICE and CITATION.cff is intended to make the research provenance easy to preserve and reference.

## Attribution

This project was developed by Brent Malone (GitHub: @mrbrent328) with substantial AI-assisted research, analysis, coding, and documentation.

The project history is intentionally preserved in Git. Earlier experiments and research notes remain part of the record.

The work should be understood as a human-AI research collaboration: the repository's chronology, experiment decisions, results, and surviving artifacts provide the most precise record of how the project developed.

If you build on this work, please cite the specific experiment, commit, or release that you use whenever practical.

## Latest scaling follow-up

The 5,000-step dense vs low-rank vs latent comparison is documented in [SCALING_RESULTS_5000.md](SCALING_RESULTS_5000.md). It supplements the earlier 500-step study in [SCALING_RESULTS.md](SCALING_RESULTS.md). The longer run found a medium-scale latent model within 0.0435 validation-loss units of direct low-rank while using about 29.6% fewer parameters, but low-rank remained more accurate and faster in that comparison. Several runs showed late-training validation deterioration, so this is an efficiency/parameter-count result with unresolved training-stability questions—not evidence of a general speed or quality win.

## Active integration workstream: E46 pretrained-model memory adapter

Alongside the latent/shared-constructor scaling line, E46 investigates a memory adapter for already-trained neural networks. The host model remains frozen; a separate interface captures contextual activations, writes address/payload records to persistent external storage, retrieves them in a later interaction, and conditions the host model through a selected decoder-layer boundary.

E46-A provides a black-box text-memory control. E46-B now contains an initial activation-level writer/query/reader scaffold, persistent memory bank, residual injection hook, CPU unit tests, and a local Qwen host-check runner. These are implementation scaffolds, not evidence that pretrained-model memory is useful or compressed effectively. The next gate is to validate activation capture, persistence across process restart, and injection on Qwen3-1.7B-Base before training the interface.

See [E46/README.md](E46/README.md) and [E46/E46B_MEMORY_ADAPTER.md](E46/E46B_MEMORY_ADAPTER.md). Keep this workstream's results and controls distinct from the latent/shared-constructor language-model scaling experiments.

## Research archive

The repository's Git history is an important part of the archive. Please do not treat the latest files as the entire story.

For questions about a particular result, start with the relevant experiment file, result artifact, research-log entry, and commit history together.

## Disclaimer

This project is exploratory research. Results are subject to the limitations described in the corresponding experiment records and audit documents. No claim in this repository should be interpreted more strongly than the evidence supporting it.


## E43 / E44 latent communication experiments

The synthetic latent-communication protocol and its ten-seed replication are documented in [E43_README.md](E43_README.md), with uploaded results archived under [E43/results/](E43/results/). The next randomized-world robustness experiment is isolated under [E44/](E44/README.md). These experiments are synthetic protocol studies; they do not yet establish pretrained-model communication or a compression advantage.

## PS-LM — 9B-class latent/shared-constructor system (2026-12-11)

[`ps_lm/`](ps_lm/) is a complete, testable system built on the
latent/shared-constructor thesis above: model (dense/lowrank/latent matched
shell, optional Qwen-style 3:1 GatedDeltaNet hybrid), shared coordinate
constructor with factor caching, matched trainer, cached generation/chat
interaction layer, evaluation, dense-materialisation export, and honest
parameter/FLOP accounting against Qwen3.5-9B. At Qwen3.5-9B LM geometry the
latent preset is 8.36B dense-equivalent / 3.54B persistent parameters.
Design, literature corroboration (Basis Sharing, VeRA/VB-LoRA, HyperLoRA,
ASVD/Dobi-SVD, GDN), staged falsification protocol, and limits:
[docs/PSLM_9B_DESIGN.md](docs/PSLM_9B_DESIGN.md). Nothing was trained for
capability; `python -m unittest discover -s tests -p 'test_ps_lm.py'` (17
tests) verifies the code paths. Start with `python -m ps_lm info --preset ps9b_equiv`.

## E49 — LLM-scale matched architecture test

E49 now contains a Llama-7B-class decoder configuration and matched dense,
direct-low-rank, and latent/shared-constructor SwiGLU implementations, with
source-isolated tokenizer data preparation, parameter/memory preflight, and a
BF16 FSDP training runner. The default comparison budget is 20B tokens; run a
short matched systems pilot on the target cluster before committing to the
full budget. The runner and architecture are new research infrastructure and
have not yet been validated on a multi-GPU cluster. See
[experiments/E49_LLM_SCALE.md](experiments/E49_LLM_SCALE.md).
