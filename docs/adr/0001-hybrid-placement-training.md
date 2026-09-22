# 1. Hybrid Placement Policy Training on Bitboard Engine

Date: 2026-09-13

## Status

Accepted

## Context

We need an AI/ML model that learns to play NES Tetris competitively and can survive up to and beyond the Level 29 killscreen.
Simulating complete NES hardware (CPU, PPU, APU) via `nescore` runs at ~267 FPS (~4.5× real-time), which is a prohibitive bottleneck for reinforcement learning or neuroevolution requiring millions of episodes. Additionally, frame-by-frame 60 Hz joypad output suffers from an extreme credit-assignment problem.

## Decision

We adopt a **Hybrid Placement-Level Architecture**:
1. **Training Surface**: The model will train headless against a pure Rust Bitboard Simulator (`[u16; 20]`) that executes NES piece spawning, collision, line clears, and scoring at millions of moves per second across all CPU cores.
2. **Action Space**: The policy network chooses a target placement $(X, \text{orientation})$ once per piece spawn from candidates screened by the `Reachability Filter`.
3. **Execution Surface**: For live playback, desktop HUD, and benchmarking, the trained policy evaluates candidates inside the NES desktop application, using the deterministic `Controller Walk` to emit frame-by-frame joypad taps to the NES emulator.

## Consequences

### Positive
* Training speed is unlocked: millions of placements per minute across all 22 CPU cores using Rayon.
* Direct comparability with the existing heuristic solver bot, which uses the same placement interface.
* Immune to frame-level exploration noise and delay loops.

### Negative / Trade-offs
* The Bitboard Simulator must strictly replicate NES Tetris RNG, spawn locations, and line-clear delay dynamics to prevent sim-to-real divergence.
