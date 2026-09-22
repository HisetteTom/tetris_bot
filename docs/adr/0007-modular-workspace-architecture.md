# 7. Modular Workspace Architecture for Decoupled Simulation, Training, and GUI

Date: 2026-09-13

## Status

Accepted

## Context

The system requires both high-throughput headless multicore training (millions of placements per second across 22 CPU cores) and an interactive desktop graphical application with dual HUDs.
Coupling the training binary with desktop GUI dependencies (`macroquad`, `miniquad`, windowing/GL bindings) increases compile times, introduces unnecessary dynamic linking, and prevents clean headless deployment or benchmarking.

## Decision

We partition the workspace into decoupled, single-responsibility crates:
1. **`crates/bitboard-engine`**:
   * Pure simulation logic: bitwise board collisions (`[u16; 20]`), 16-bit LFSR PRNG, 19 NES tetromino orientations, line-clearing, drop timers, and reachability filter.
   * Zero external GUI or ML dependencies.
2. **`crates/ai-agent`**:
   * Machine learning subsystem: `Evaluation MLP`, hybrid feature extractor, multi-seed fitness scoring, population evolutionary trainer (using `rayon`), checkpoint serializer, and standalone training CLI binary.
   * Depends only on `bitboard-engine` and serialization/multicore libraries (`serde`, `bincode`, `rayon`).
3. **`crates/desktop-app`**:
   * Presentation and validation layer: Macroquad front-end, `nescore` 6502 cycle emulation, input driver dispatcher (`Human`, `Bot`, `AI`), left RAM HUD, and right Neural Telemetry HUD.
   * Consumes `bitboard-engine` and `ai-agent` for inference.

## Consequences

### Positive
* Maximum headless speed and lean dependencies for the training pipeline.
* Clear isolation of concerns: game mechanics, neural learning, and visual rendering are completely decoupled.
* Bitboard simulation logic is single-sourced and shared by both the heuristic bot and the neural agent.

### Negative / Trade-offs
* Maintaining multiple crates in the Cargo workspace requires explicit dependency declarations and clean public interfaces.
