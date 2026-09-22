# PRD: Level-30 Survival and Tetris Scoring

## Goal

Make the Neural AI survive reliably at level 30 and materially increase its Tetris rate without requiring a large retraining campaign.

## Problem

The current policy is trained and evaluated on placement-level decisions, but several parts of the training surface and live Controller Walk can disagree with the NES execution surface. The latest recorded best run reaches the simulator piece cap, but live level-30 performance is not proven and Tetris frequency remains disappointing.

## Success Criteria

- The same candidate move is legal and executable in the Bitboard Simulator and the live NES controller.
- A deterministic level-30 benchmark reports survival, lines, Tetrises, Tetris rate, top-out reason, and average placement latency.
- Neural AI is evaluated against held-out seeds and drought-heavy sequences.
- No regression in existing placement, line-clear, and level-19 tests.
- Improvements should prefer code, scoring, and evaluation fixes over broad retraining.

## Non-Goals

- Replacing neuroevolution with a different learning algorithm.
- Adding frame-perfect full NES emulation to every training rollout.
- Optimizing the desktop UI.

## Workstreams

1. Establish parity diagnostics and a level-30 regression benchmark.
2. Make reachability and Controller Walk physically accurate.
3. Make lookahead evaluate only executable placements.
4. Verify and correct RNG parity.
5. Correct model inference and checkpoint compatibility.
6. Improve Tetris-well features and danger-mode scoring.
7. Run short targeted evaluation or fine-tuning only after the above.

## Ticket Plan

| Order | Ticket | Purpose | Status |
| --- | --- | --- | --- |
| 1 | [T01 Benchmark and diagnostics](T01-benchmark-and-diagnostics.md) | Establish reproducible level-30 evidence. | complete |
| 2 | [T02 Executable reachability](T02-executable-reachability.md) | Prevent plans that collide during movement. | complete |
| 3 | [T03 Executable lookahead](T03-executable-lookahead.md) | Stop rewarding unreachable next-piece setups. | complete |
| 4 | [T04 RNG parity](T04-rng-parity.md) | Align training sequences with the ROM. | complete |
| 5 | [T05 Model and checkpoint compatibility](T05-model-checkpoint-compatibility.md) | Fix inference indexing safely. | complete |
| 6 | [T06 Well features and danger scoring](T06-well-features-and-danger-scoring.md) | Improve Tetris preparation and survival decisions. | complete |
| 7 | [T07 Targeted validation and short fine-tuning](T07-targeted-validation-and-fine-tuning.md) | Measure gains before spending training time. | complete |

## Expected Training Cost

Tickets T01-T06 should be implemented and benchmarked before retraining. T07 permits a short resume/fine-tuning run only if corrected behavior is sound and a checkpoint conversion is available.

## Risks

- Existing checkpoints may encode behavior learned under current bugs.
- Correcting RNG or model inference can invalidate direct comparisons with old logs.
- A stricter movement model may reduce the action space at level 30 and require a small amount of targeted retraining.
