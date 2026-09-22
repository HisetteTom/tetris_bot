# T03: Executable Lookahead

Parent: [Level-30 Survival and Tetris Scoring PRD](PRD.md)

## Scope

Make second-ply evaluation use the same legal and reachable move generator as first-ply evaluation. Penalize or reject next-piece top-outs explicitly.

## Acceptance Criteria

- `best_next_score` never scores a placement that cannot be legally reached under the current level timing.
- Lookahead accounts for spawn collision and no-move states.
- Training and live AI use identical lookahead semantics.
- A regression test proves that an unreachable Tetris setup loses to a reachable survival move.

## Dependencies

- T02 executable move generation.

## Training Impact

None initially; old models can be benchmarked immediately.

## Status: complete
