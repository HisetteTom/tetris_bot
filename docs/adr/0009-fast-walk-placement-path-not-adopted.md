# 9. Fast-Walk Placement Path Evaluated and Not Adopted

Date: 2026-09-23

## Status

Accepted

## Context

[ADR-0008](0008-fast-kinematic-rollouts-and-execution-decoupling.md) decoupled
headless training (kinematic `fast_legal_moves`) from the execution/validation
surface (frame-exact `plan_walks`). Placement latency is dominated by that BFS:
`enum` is ~80–85% of validate latency (see [`docs/perf/PERF.md`](../perf/PERF.md)).

The open candidate was to let the execution/validate path *also* score
kinematically, then plan the exact walk only for the chosen placement
(`walk::plan_walk_to`, early-exit BFS), falling back to full enumeration when the
winner has no exact walk. It was implemented behind `--fast-walk` and A/B'd.

## Decision

Do not adopt. Full `plan_walks` enumeration stays the default execution/validate
surface. `--fast-walk` remains (off by default) only as an A/B harness.

## Consequences

- **No decision parity.** Kinematic reachability and the exact BFS reach
  different candidate sets: at L30 the median benchmark score moves
  398040 → 390600, and one L19 seed diverges (deterministic, reproduced). This is
  empirical confirmation of the ADR-0008 split — the execution surface must
  enumerate with the exact physics, not the analytic approximation.
- **The speed win is marginal and level-dependent** (~17% at L19, none at L30),
  because the winning placement is usually a far/deep landing, so the early-exit
  BFS explores nearly as much as full enumeration.
- `Benchmark` now reports `fallbacks` (placements where the kinematic winner had
  no exact walk) so future experiments have the signal.

Measured tables and phase breakdown: [`docs/perf/PERF.md`](../perf/PERF.md).
