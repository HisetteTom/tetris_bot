# 11. Tetris-Dominant Fitness and Rotating Generational Evaluation

Date: 2026-10-05

## Status

Accepted

## Context

Previous training stagnated at ~500k points because:
1. Surviving 500 pieces with single line clears maxed out the piece cap and survival floor (150k pts), giving an artificial ceiling where single-clearing bots scored as high as Tetris-clearing bots.
2. The Tetris rate bonus was capped at 1,000 points (insignificant next to a 500k score).
3. The exact same 8 seeds were evaluated across all generations, causing the population to overfit specific sequence artifacts.
4. Resuming from checkpoints preserved outdated `best_fitness` records, preventing new checkpoints from saving.

## Decision

1. **Quadratic Tetris-Rate Reward**: Scale the Tetris rate reward up to +200,000 points quadratically ($200{,}000 \times \text{TRate}^2$), providing decisive selection pressure for high Tetris frequency.
2. **Safe-Height Burn Penalty**: Introduce a penalty for 1-, 2-, and 3-line clears when the board is below the danger threshold ($< 12$ rows), heavily discouraging premature stack burn when building a 4-line well is viable.
3. **Rotating Seed Batches**: Training generates fresh pseudo-random seeds per generation while reserving a fixed set of held-out seeds for periodic benchmark logging.
4. **Dynamic Piece Cap Curriculum**: Scale the piece cap progressively (e.g. 500 $\to$ 800 $\to$ 1,200+ pieces) so top candidates must prove sustained high-rate Tetris survival over 1M+ point runs.
5. **Fresh Baseline on Resume**: Re-evaluate the loaded elite against the active generation's seed set upon resuming so record detection reflects current simulation parameters.

## Consequences

### Positive
* Aggressive evolutionary pressure toward maintaining column 9 open and executing 4-line clears.
* Eliminates sequence overfitting; models generalize across any NES piece sequence.
* Checkpoints accurately track and save true generation breakthroughs.

### Negative / Trade-offs
* Stricter line-burn penalties increase early top-out risk during I-piece droughts, requiring balanced danger-mode exemptions.
