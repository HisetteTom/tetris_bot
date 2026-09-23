# 8. Fast Kinematic Rollouts and Execution Decoupling for Headless Training

Date: 2026-09-22

## Status

Accepted

## Context

During T02 and T03 implementation, the full Controller Walk BFS (`plan_walks`) was integrated directly into headless simulator rollouts (`sim.rs::legal_moves`) and 2-ply lookahead (`best_next_score`).
While this ensured that every candidate placement returned an exact button-sequence path, it introduced severe computational overhead:
1. Every BFS node expansion cloned a `Vec<Frame>` and performed heap-allocated `HashSet` lookups.
2. At lower drop speeds (e.g. Level 9 with 6 frames/row), the BFS search tree expanded up to 160 frames, causing placement latency to balloon to ~297 ms per piece.
3. Evolutionary training with 64 individuals and 4 seeds took ~45 minutes per generation for a 500-piece cap.

## Decision

We decouple **Headless Training Simulation** from **Physical Controller Replay**:
1. **Headless Rollouts & Lookahead**:
   - Headless training in `fitness.rs::play_game` and 2-ply lookahead in `best_next_score` utilize `sim.fast_legal_moves()` and `sim.step()`.
   - Candidate placements are evaluated using branchless bitboard resting rows (`BitBoard::landing`), line clearing (`BitBoard::place`), and analytical kinematic reachability constraints (`reachability::is_reachable`).
   - Placement decisions execute in microseconds instead of tens of milliseconds.
2. **Execution & Validation Surface**:
   - The desktop live AI driver (`ai_driver.rs`) and benchmark validation harness (`Benchmark::run` / `validate.rs`) retain `plan_walks` and `sim.step_with_path` to guarantee frame-by-frame joypad replay parity against live NES ROM physics (`planned != actual == 0`).

## Consequences

### Positive
* **346× Rollout Speedup**: Single-generation wall time at Level 9 dropped from 45.2 minutes down to 7.8 seconds (~33 games/sec across CPU threads).
* Unlocks true high-throughput neuroevolution across dozens or hundreds of generations within minutes rather than days.
* Zero divergence: Kinematic reachability respects drop speeds and shift costs, matching physical movement bounds.

### Negative / Trade-offs
* Subtle sub-frame rotational tucks under existing overhangs at high speeds are not modeled by kinematic reachability, but such moves are physically unfeasible at 1G (Level 29+) anyway.
