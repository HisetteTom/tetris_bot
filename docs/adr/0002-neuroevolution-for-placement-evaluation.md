# 2. Neuroevolution for Board Placement Evaluation

Date: 2026-09-13

## Status

Accepted

## Context

Tetris is an episodic game with a massive decision horizon (often >2,000 piece placements to reach Level 29) and high stochasticity in piece generation, but strictly deterministic board mechanics once a placement is selected.
Traditional TD-learning (DQN, Actor-Critic) in Tetris suffers from bootstrapping instability, value overestimation over thousands of steps, and memory overhead from giant replay buffers. Furthermore, computing gradients requires backpropagation synchronization across threads.

## Decision

We adopt **Neuroevolution / Evolutionary Strategies (ES)** to optimize the board evaluation policy:
1. Maintain a population of candidate neural network evaluators.
2. Evaluate each network by running full or multi-game episodes in parallel across all 22 CPU cores using Rayon (`conc-rayon-par-iter`).
3. Rank the population by a multi-objective `Fitness Function` and generate offspring using elite selection, mutation, and cross-entropy distribution updates (CEM/ES).

## Consequences

### Positive
* Perfect, lock-free parallel scaling across all 22 CPU cores (embarrassingly parallel game evaluations).
* Directly optimizes episodic survival and score without discount factor horizon bias.
* Proven in academic literature (Thiery & Scherrer, BCTS) as the most sample-efficient and highest-scoring method for Tetris.

### Negative / Trade-offs
* Does not learn intra-episode credit assignment directly from individual moves (fitness is evaluated per game/batch).
* Requires careful fitness shaping to encourage early survival and well-building before reaching killscreen speeds.
