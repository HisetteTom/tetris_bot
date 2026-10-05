# 13. Standardized Held-Out Benchmark Checkpointing

Date: 2026-10-05

## Status

Accepted

## Context

In previous generations (gen 61–137), `checkpoints/best.bin` was locked to generation 61 because:
1. `best.bin` was only overwritten when an in-training generation beat the carried-over record fitness (527k).
2. Because in-training runs used random or rotating seeds, a lucky run could set an inflated record that subsequent generations on harder seeds could not beat.
3. `checkpoints/latest.bin` copied `self.best_model` rather than the active generation's top individual, meaning even `latest.bin` remained frozen on generation 61.

## Decision

1. **Dual Checkpoint Roles**:
   * `checkpoints/latest.bin`: Periodically (every 10 generations) saves the active generation's top individual and current population weights, ensuring training state is never lost.
   * `checkpoints/best.bin`: Updated **only** when a candidate elite sets a new record on the standardized, deterministic held-out benchmark suite (10 fixed held-out seeds, 1,000-piece cap), completely decoupled from in-training random seed variability.
2. **Fresh Baseline on Resume**:
   * Resuming via `--resume` or `--resume-from` automatically re-evaluates the loaded model against the held-out validation suite to establish a clean, comparable baseline.

## Consequences

### Positive
* `best.bin` strictly contains models with verified general competence, impervious to lucky seed flukes.
* `latest.bin` always captures modern generational progress.
* No checkpoint locking when seeds or curriculum settings change.

### Negative / Trade-offs
* Periodic validation on the held-out suite adds a small computational pause every N generations (e.g. every 10–25 generations).
