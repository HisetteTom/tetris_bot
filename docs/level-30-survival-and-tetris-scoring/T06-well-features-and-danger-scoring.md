# T06: Well Features and Danger Scoring

Parent: [Level-30 Survival and Tetris Scoring PRD](PRD.md)

## Scope

Replace proxy well depth and post-placement dirty-well detection with features that measure actual Tetris readiness: consecutive nearly-full rows, usable right well depth, I-piece access, and readiness lost by a single/double/triple. Rebalance danger-mode survival rewards against Tetris rewards.

## Acceptance Criteria

- A board receives high Tetris-readiness only when a reachable vertical I can complete four rows.
- Spending a clean well on a non-Tetris clear is detected from pre/post state.
- Danger mode rewards survival clears without encouraging unrecoverable holes or waiting on an inaccessible well.
- Feature tests cover clean wells, broken wells, false wells, and high-stack emergency clears.
- Fitness tests demonstrate that a safe clear beats an unreachable Tetris setup.

## Dependencies

- T02 executable reachability.
- T03 executable lookahead.

## Training Impact

Likely useful with zero training for heuristic validation; only short targeted fine-tuning should be considered afterward.

## Status: complete
