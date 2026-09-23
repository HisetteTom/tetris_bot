# Level-30 Ticket Plan — Session Status

Updated: 2026-09-22

## Session complete

T01–T07 all `## Status: complete` (PRD Ticket Plan Status column updated).

- T05/T07 benchmarks run (held-out + drought, baseline vs candidate) and documented in `T05-model-checkpoint-compatibility.md` and `T07-results.md`
- Final gate `cargo test --release` passed (all suites green)
- Fine-tuning not needed: candidate dominates baseline on survival/score; legacy checkpoint migration remains out of scope
- Checkpoint binaries, `traces/`, and `training_log.jsonl` removed after the session (gitignored artifacts); result tables in the ticket docs are the durable record

## Completed

| Item | Evidence |
| --- | --- |
| T01 latency | `avg_placement_latency_us` / `median_placement_latency_us` in `BenchmarkReport`; assertions in `benchmark.rs` |
| T02 fallback test | `preferred_unreachable_still_yields_walkable_fallback` in `crates/desktop-app/src/bot.rs` |
| T04 timing doc | `## Intentional placement-training vs full ROM timing` in `T04-rng-parity.md` |
| Drought suite | `max_i_drought`, `drought_seeds`, `DROUGHT_WINDOW=120`, `I_PIECE_ID` in `crates/ai-agent/src/benchmark.rs`; tests pass |
| `validate --drought` flag | `crates/ai-agent/src/bin/validate.rs` — uses `drought_seeds()` when `--drought` |
| Code fixes | `usable_well_depth` in `board.rs`; `readiness_spent` in `sim.rs`; inverted pre/post in `features.rs` test |

## Notes

- Current model: `INPUT_DIM=16, HIDDEN_1=16, OUTPUT_DIM=1` → `TOTAL_PARAMS=289`.
- Legacy 12,049-param checkpoint is a different architecture; `CheckpointManager` rejects it. Conversion tests in `checkpoint.rs` cover output equivalence — migration remains out of scope.
- Selected candidate for the final report: gen 70 (tables in `T07-results.md`).

## Next steps

None — session closed as above.

## Gotchas

- Do **not** re-read the same files in a loop.
- Do **not** launch multiple long `validate` runs in parallel (cargo file-lock blocks them).
- Debug builds too slow for benchmarks; always `--release`.
- Checkpoints/traces are gitignored training artifacts — recreate with `train`, don't commit.

## Performance pass (2026-09-23)

A separate placement-path optimization pass ran after the ticket plan closed; it
is **not** part of the T01–T07 completion above. Full write-up:
[`docs/perf/PERF.md`](../perf/PERF.md).

- End-to-end validate (performance profile, cap 600 × 10, `best.bin`):
  L30 ~3546 → ~2000 µs, L19 ~7471 → ~4298 µs (~1.75×), scores byte-identical.
- `perf report` found SipHash on the BFS `seen` key at ~39% self-time (L19);
  packing the key to `u32` + an inline FxHasher cut L19 `enum` ~15%.
- Tier-1 "fast-walk" path (kinematic scoring + BFS only the winner) implemented
  behind `--fast-walk` and **not adopted** — it drifts decisions and the speed
  win is marginal: [`ADR-0009`](../adr/0009-fast-walk-placement-path-not-adopted.md).
- Profiler artifacts (`perf.data`, `flamegraph.svg`) are gitignored.
