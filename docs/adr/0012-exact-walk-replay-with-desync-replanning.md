# 12. Exact Walk Replay with RAM Desync Replanning

Date: 2026-10-05

## Status

Accepted

## Context

In `crates/desktop-app/src/ai_driver.rs`, the placement planner called `plan_walks` to compute an optimal, physically verified `Walk` containing frame-exact controller buttons. However, the driver immediately discarded `chosen.walk` and stored only target $(X, \text{orientation})$, attempting to steer via naive alternating tap-toggle loops and holding DOWN when aligned.

This introduced severe sim-to-real execution discrepancies:
1. Overhang tucks and tight maneuvers were physically impossible via naive taps, causing pieces to lock in unintended orientations (`rot_failures >= 4`).
2. There was zero mid-fall recovery if a frame was dropped or an input lagged.
3. Offline benchmarks reporting "0 mismatches" were testing pure simulator walks, masking live emulator execution failures.

## Decision

1. **Direct Walk Frame Replay**: `AiDriver` preserves `chosen.walk.inputs` and consumes it frame-by-frame, outputting the exact Joypad buttons planned by the BFS search.
2. **RAM Desync Guard**: Each frame, the driver verifies that the current NES RAM state (`piece_x`, `piece_y`, and `orientation`) matches the trajectory expected by the active walk step.
3. **Mid-Fall Replanning**: If a desynchronization or unexpected collision is detected mid-fall, the driver discards the remainder of the walk and immediately plans a new landing from the piece's current real-time coordinates.

## Consequences

### Positive
* The desktop application executes complex tucks and frame-perfect slides identically to the headless simulator.
* Zero divergence between offline validation benchmarks and visual emulator gameplay.
* Resilient against emulation stutter or unexpected frame drops.

### Negative / Trade-offs
* Requires tracking the expected $(X, Y, \text{orient})$ sequence alongside button presses in the `Walk` structure.
* Mid-fall replanning requires low-latency evaluation (<2ms) so it does not stutter active gameplay frames.
