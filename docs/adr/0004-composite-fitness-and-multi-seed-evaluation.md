# 4. Composite Fitness and Multi-Seed Evaluation

Date: 2026-09-13

## Status

Accepted

## Context

In evolutionary Tetris training, using pure in-game score as the fitness metric introduces two major failure modes:
1. **Cold-Start Stagnation**: Untrained networks in generation 0 typically top out before completing a single line clear, resulting in identical zero fitness scores across the entire population and undirected random drift.
2. **Piece Stochasticity (Luck Bias)**: An inferior network can achieve an anomalously high score if it encounters a favorable piece distribution (e.g., frequent I-tetrominoes without droughts), displacing superior networks.

## Decision

We adopt a **Composite Multi-Signal Fitness Function with Multi-Seed Evaluation**:
1. **Composite Objective**:
   $$\text{Fitness} = \text{Score} + (w_{\text{tetris}} \cdot \text{Tetrises} \times (\text{Level} + 1)) + (w_{\text{pieces}} \cdot \text{PiecesPlaced}) - (w_{\text{holes}} \cdot \text{HolesAtDeath})$$
   * `PiecesPlaced` provides dense immediate rewards during initial generations to solve the cold-start problem.
   * `Tetrises` scales with level to strongly discourage wasting clean wells on singles/doubles.
   * `HolesAtDeath` penalizes sloppy, unrecoverable stacking.
2. **Multi-Seed Testing**: Each candidate is evaluated across $M \ge 3$ deterministic PRNG seeds per generation. Fitness is computed as the harmonic or arithmetic mean across the runs to reward consistent, drought-resistant play over lucky runs.

## Consequences

### Positive
* Strong selection pressure from generation 0 onwards.
* Resilient to piece distribution luck; selects for robust, drought-proof policies.
* Aligns directly with human competitive Tetris objectives (Tetris rate $\ge 60\%$, surviving high speeds).

### Negative / Trade-offs
* Evaluating $M$ seeds multiplies compute time per individual by $M$ (mitigated by parallel execution across 22 CPU cores on the bitboard engine).
