# E50 — Relational and Transformation Compression Research Checkpoint

**Date:** 2026-11-29  
**Status:** PLANNING CHECKPOINT ONLY — no executable experiment has been selected, implemented, or run.  
**Canonical branch:** `main`

## Purpose of this checkpoint

Preserve the current research discussion so work can resume without reconstructing it from chat history. The current direction concerns the original byte-stream compression problem: whether reusable relationships and transformations between byte patterns, sequences, or regions can provide predictive information or a more compact exact representation.

This checkpoint is not a claim that a new compression method exists, and it does not define the final architecture.

## Research intent and guardrails

The user wants to use existing mathematics and prior research where it genuinely helps, while retaining control of the research direction. Existing work is a source of tools and comparisons, not a template that dictates the hypothesis. Do not change the experiment merely because a published method or convenient implementation already exists.

Northstar is not the active organizing priority for this line of work. It may be reviewed later, but it must not be treated as the required architecture or roadmap for the byte-compression question.

The idea space currently includes several potentially connected levels:
- local byte/context relationships;
- relationships between distant sequences or regions;
- transformations that map one pattern or representation into another, such as shifts, reorderings, substitutions, or other structure-preserving changes;
- relationships between transformations, including reuse of the same operation in different places.

These are conceptual categories for investigation, not settled architectural layers. The correct placement and representation remain open.

## Relevant prior work to revisit

The repository contains several research families that may provide evidence or reusable tools, but they must not be conflated:

- E18–E22 explored functional and relational latent representations and relational attention.
- E37 investigated minimal persistent relational structure in a synthetic setting.
- E40 explored adaptive residual coding; E41 explored relational concept memory.
- E43–E44 investigated communication between independent neural networks in controlled synthetic tasks.
- E45 studied persistent latent memory and shared/frozen codecs on synthetic associations and value domains.
- E46 extends the memory line toward pretrained-model integration; its stages and limitations should be read from its current README before relying on it.
- E47 compares dense, low-rank, and latent/shared-constructor parameterizations at matched scales.
- E48 studies latent capacity.
- E49 defines an LLM-scale latent/shared-constructor comparison and includes a smaller local pilot path. Its documentation contains substantial configuration and systems plans; do not treat configuration-derived estimates or a documented run path as measured results.

The raw-byte compressor work is a distinct but directly relevant line. Earlier implementations use causal byte prediction and range coding with encoder/decoder state synchronization. The uploaded S4 material includes independent predictor states, adaptive state use, and fingerprint/latent-geometry diagnostics. The S4E4 artifacts probe how states react to controlled changes in byte identity, repetition, order, position, and context. These are observations about predictor behavior, not proof that relations or transformations improve compression.

The local-structure V3/V4 selector work examines byte arrangement through window statistics, run structure, distribution shape, and adjacent-pair structure, then allocates or selects representational capacity. Its adaptive allocation results should be interpreted cautiously: some tested regions received uniform allocations because their measured complexity values were similar.

## Non-negotiable compression constraints

Any eventual byte-stream experiment must:
- reconstruct the original bytes exactly;
- use causal information available to both encoder and decoder at the point of prediction;
- keep encoder and decoder state transitions deterministic and synchronized;
- explicitly signal any information the decoder cannot independently derive;
- count model, transform, relation, index, framing, and metadata overhead in total encoded size;
- distinguish improved prediction from a genuinely smaller complete bitstream.

A relation discovered only after decoding a region cannot be used retroactively to encode that same region for free. It may support later regions, or require buffering and explicit signaling. No learned relationship or transformation is free simply because it is represented internally by a model.

## Existing mathematics: how to use it

Relevant established fields may include multi-view learning, representation similarity, manifold alignment, information theory, relational learning, and transformation/group structure. Use these only where their assumptions match the concrete problem. In particular, distinguish representation similarity from reconstructive sufficiency, and distinguish visualization/embedding methods from lossless coding mechanisms.

The working principle agreed in discussion: **borrow mathematics, not someone else's research agenda.** For each imported method, record what it proves, what assumptions it needs, and whether those assumptions preserve the original research question.

## Current workflow position

The project workflow has completed the persistent-state review for this discussion. We are still in the proposal/discussion stage:
- no single scientific question for the next byte-compression experiment has been finalized;
- no experiment design has been approved;
- no new executable experiment code has been written;
- no new empirical result has been produced.

This checkpoint is deliberately not presented as a completed scientific experiment. The E50 number is reserved here as a planning record so the next conversation has a stable place to resume.

## Next action

Resume by mapping the relevant prior experiments and their actual measurements onto the relationship/transformation questions. Identify which concepts are supported by existing observations, which are only hypotheses, and what remains unknown. Then propose exactly one small, discriminating experiment under `PROJECT_WORKFLOW.md`; discuss and approve its question and design before coding.

Do not begin by choosing a layer or architecture for relationships and transformations. First determine what information they should represent, how the decoder could reproduce or receive that information, and whether it can reduce total encoded length.
