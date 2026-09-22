# T01: Benchmark and Diagnostics

Parent: [Level-30 Survival and Tetris Scoring PRD](PRD.md)

## Scope

Add deterministic tests and telemetry for Neural AI from level 19, level 29, and level 30. Record planned placement, actual locked placement, current/next piece, frame counter, reachability decision, line clear, board height, holes, and top-out cause.

## Acceptance Criteria

- A repeatable level-30 test runs the Neural AI against at least 10 held-out seeds.
- Results include median and worst-case pieces survived, lines, Tetrises, Tetris rate, and score.
- A mismatch between planned and actual lock is reported with enough state to reproduce it.
- The benchmark distinguishes simulator cap from game over.
- Existing tests remain green.

## Dependencies

None. This is the first implementation ticket.

## Training Impact

None.

## Status: complete
