# Context Handoff — E50 Relational and Transformation Compression Planning

**Date:** 2026-11-29  
**Project:** Neural Compression  
**Canonical branch:** `main`  
**Checkpoint:** [E50 planning record](E50/README.md)  
**Status:** Planning/discussion only. No executable experiment was approved, implemented, or run in this session.

## Where we are

We are continuing the original byte-stream compression research, now exploring whether reusable relationships and transformations can expose structure that a short-context byte predictor misses. The architecture is intentionally undecided. Do not assume relationships belong in a particular layer or that transformations should be implemented as a fixed preprocessing stage.

The user clarified an important research principle: use existing mathematics and research when it genuinely addresses the same problem, but do not let a convenient existing method steer the project away from its own question. Existing research should provide tools, comparisons, and mathematical shortcuts—not dictate the hypothesis.

Northstar is not the current priority and must not be treated as the roadmap for this work. It can be reviewed later; do not let its organization determine the architecture.

## Discussion so far

We have identified several possible kinds of structure:
- relationships between nearby bytes or short contexts;
- relationships between distant sequences or regions;
- transformations describing how one pattern becomes another;
- reusable transformations or relationships between transformations.

These may be separate mechanisms, nested levels, or different views of one underlying structure. We have not decided which interpretation is correct.

A useful conceptual distinction is:
- a relationship says that two things are connected or correspond;
- a transformation says how one thing changes into another.

The key open architectural question is not simply where to put these components. It is what object they operate on and what information they make available to prediction or reconstruction.

## Relevant repository context

The latest inspected `main` head before this checkpoint was `d6fa2def4955d474fd94833e432c4a95f5075a06` (2026-11-29), following the merge of PR #17 for reusable TensorBoard instrumentation.

The standing workflow is `PROJECT_WORKFLOW.md`. It requires one experiment per conversation, persistent-state review, one proposal, discussion and approval, implementation design, code, commit to `main`, a real user-run, analysis of actual output, and a handoff.

The repository already contains numbered work through E49:
- E18–E22: functional and relational latent work.
- E37: minimal persistent relational structure, tested in a synthetic setting.
- E40–E41: adaptive residual coding and relational concept memory.
- E43–E44: controlled latent communication between independent networks.
- E45: persistent latent memory, including shared frozen codec and cross-domain tests.
- E46: pretrained-model memory integration stages.
- E47: matched multi-scale dense/low-rank/latent parameterization study.
- E48: latent capacity sweep.
- E49: LLM-scale latent/shared-constructor study and local pilot path.

These research families are related at the level of representation, structure, and reusable information, but their results do not automatically establish anything about lossless byte-stream compression. Read each experiment's protocol and result status before drawing connections. E49's configuration estimates and run instructions are not measured results.

The raw-byte compressor line includes causal neural next-byte prediction with range coding and mirrored online updates. The supplied S4 artifacts investigate independent predictor states, adaptive use, and state response fingerprints under controlled byte-context perturbations. S4E4's perturbations include byte identity, repetition, swaps/order, position moves, and context substitutions. These are diagnostic measurements, not a demonstrated compression gain from relational transformations.

The V3/V4 local-structure selector work describes windows, runs, byte-distribution shape, and adjacent-pair structure. It explores strategy/capacity selection rather than a general learned relation/transform system.

## Hard constraints for any future codec experiment

1. Exact byte-for-byte reconstruction is mandatory.
2. Encoder and decoder must derive identical state from shared decoded history or receive explicit side information.
3. No relation, transform, index, model state, or metadata is free: count all transmitted overhead.
4. Information learned after a region is decoded cannot be used retroactively to encode that region unless the design explicitly buffers/signals it.
5. Report total bitstream size and exactness separately from prediction metrics, model size, speed, and compute.

## Current stage

We are in the workflow's proposal/discussion stage. No single next scientific question has been chosen, and no experiment design has been approved. The user asked for a durable checkpoint because they were tired; this commit is a planning record, not an executable experiment or a claim of new evidence.

## Resume instructions

Start by reading `E50/README.md`, this handoff, `PROJECT_WORKFLOW.md`, and the relevant raw-byte/S4 experiment files and results. Then map prior observations to the relationship/transformation hypothesis. Keep observations, interpretations, and open hypotheses separate. Propose exactly one experiment only after the question is sufficiently clear; do not code until the user approves the design.

The next experiment should test whether a specific, explicitly defined relation or transformation provides reusable predictive information beyond the existing causal byte-context baseline, with exact decoder synchronization and full signaling/metadata costs accounted for. That is a direction for framing—not yet an approved experiment.
