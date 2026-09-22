# T04: RNG Parity

Parent: [Level-30 Survival and Tetris Scoring PRD](PRD.md)

## Scope

Compare the Bitboard Simulator piece stream with the TetrisGYM ROM. Verify seed byte order, spawn count behavior, duplicate/invalid rerolls, and per-NMI RNG advancement. Add a golden trace from the ROM and simulator.

## Acceptance Criteria

- Simulator and ROM produce identical piece IDs for an identical initialized seed and identical number of frames/spawns.
- The golden trace covers normal picks, invalid index rerolls, and duplicate prevention.
- The implementation documents any intentional difference between placement training and full ROM timing.
- Held-out seed evaluation is available after parity is established.

## Intentional placement-training vs full ROM timing

Placement training and full-ROM play use different timing surfaces on purpose (ADR-0001):

- **Training (bitboard simulator):** one decision per spawn; no NMI-frame pad output; piece stream from `NesRng` with the same seed byte order, invalid-index rerolls, and duplicate prevention as the ROM. Placement latency is wall-clock placement evaluation, not NES frames.
- **Execution (desktop / ROM):** the Controller Walk emits frame-exact `Left`/`Right`/`A`/`B`/`Down` at 60 Hz; gravity, lock delay, and line-clear delay follow NTSC frame timing. Walk frames are validated against the level's frames-per-row budget so a placement accepted in training is still executable live.
- **Parity boundary:** RNG picks and placement legality match; frame-level walk cost and soft-drop timing do not need to match training's instantaneous lock. Live regressions are checked by walk-replay and level-29 ROM tests, not by training rollouts.

## Dependencies

- T01 diagnostics.

## Training Impact

Existing logs are not directly comparable if the stream changes; retraining is optional until benchmark evidence shows a meaningful effect.

## Status: complete
