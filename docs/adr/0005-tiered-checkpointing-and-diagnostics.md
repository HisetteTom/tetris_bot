# 5. Tiered Checkpointing, Lightweight Telemetry and Death Snapshots

Date: 2026-09-13

## Status

Accepted

## Context

Training evolutionary neural networks for thousands of generations can generate massive amounts of log data if every move is tracked. Conversely, logging only aggregate scalar scores leaves the developer blind to *why* an AI tops out (e.g. inability to clear droughts, improper well positioning, or panic placements at level 19+ speeds).
We need a lightweight, deterministic diagnostic and checkpointing system that provides deep insight into failures without degrading training throughput or consuming large disk space.

## Decision

We adopt a **Three-Tiered Diagnostics and Checkpointing System**:
1. **Generation Metrics Stream (`training_log.jsonl`)**:
   * Appends exactly one JSON object per generation summarizing: `gen`, `best_fitness`, `mean_fitness`, `best_score`, `lines`, `level`, `tetris_rate`, and `duration_ms`.
2. **Model Persistence (`checkpoints/`)**:
   * Compact binary/bincode serialization of network weights.
   * `best_agent.bin` updated on new all-time high fitness.
   * Periodic snapshots (`gen_0050.bin`, `gen_0100.bin`) to enable rollback and branched evolution.
   * Full CLI support for `--resume-from <path>`.
3. **Death Snapshot & Rollout Trace (`traces/`)**:
   * For the top individual of each generation (or when a new high score occurs), write a compact text trace: the final $10 \times 20$ ASCII board, hole locations, death piece, and the last 10 placement decisions.

## Consequences

### Positive
* Negligible I/O overhead during training loops.
* Immediate post-mortem visibility into failure modes directly from terminal or text editor.
* Safe, interruptible training runs that can be resumed at any time.

### Negative / Trade-offs
* Full replay of games requires deterministically re-running the seed with the saved weights rather than storing every frame's inputs.
