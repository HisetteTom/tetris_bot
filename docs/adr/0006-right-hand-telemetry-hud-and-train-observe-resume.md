# 6. Right-Hand AI Telemetry HUD and Train-Observe-Resume Lifecycle

Date: 2026-09-13

## Status

Accepted

## Context

Operators need to train a model headlessly at maximum multicore speed, visually inspect the model's play live in the desktop application with rich telemetry, and seamlessly resume training without losing evolutionary momentum or seed states.

## Decision

1. **Right-Hand HUD (`crates/desktop-app/src/ai_hud.rs`)**:
   * Positioned on the right screen margin opposite the RAM state HUD.
   * Rendered in Catppuccin Macchiato palette with Peach accents.
   * Visualizes model generation, top candidate evaluations, inference latency, Tetris efficiency, and live divergence from the heuristic bot's plan.
2. **Desktop Input Driver Integration**:
   * Pressing `B` cycles the active input source: `Human` $\to$ `Heuristic Bot` $\to$ `Neural AI`.
   * Pressing `N` toggles the Neural AI HUD.
   * Automatically hot-loads `checkpoints/best.bin` or a CLI-specified model checkpoint.
3. **Train-Observe-Resume Lifecycle**:
   * The headless trainer serializes population metadata, generation count, and RNG state into `checkpoints/latest.bin` and `checkpoints/best.bin`.
   * The desktop app loads the saved weights for live interactive playback.
   * The trainer supports `--resume` to reload `checkpoints/latest.bin` and continue evolution seamlessly.

## Consequences

### Positive
* Complete loop: train headless at 22-core speed $\to$ inspect visually in real-time $\to$ resume training.
* Clear visual comparison between heuristic bot moves and neural network decisions.

### Negative / Trade-offs
* Checkpoint files must store population distribution statistics (not just a single weight vector) to enable true seamless resumption of population diversity.
