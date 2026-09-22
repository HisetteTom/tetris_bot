# T02: Executable Reachability

Parent: [Level-30 Survival and Tetris Scoring PRD](PRD.md)

## Scope

Replace timing-only reachability with a movement validator that checks intermediate rotations, translations, gravity, collisions, lock timing, and button edge/release behavior. Return or cache the actual Controller Walk for each accepted placement.

## Acceptance Criteria

- A placement is accepted only when its complete movement path is collision-free and reaches the target before lock.
- The simulator and desktop app use the same move/path representation.
- Level-29 and level-30 tests cover blocked rotations, wall-adjacent movement, deep wells, and late replanning.
- A valid fallback placement remains available when the preferred target becomes unreachable.

## Dependencies

- T01 diagnostics.

## Training Impact

No retraining required for correctness; expect a small action-space change.

## Status: complete
