# Level-30 Ticket Plan — Session Status

Updated: 2026-09-22

## Session complete

T01–T07 all `## Status: complete` (PRD Ticket Plan Status column updated).

- T05/T07 benchmarks run (held-out + drought, baseline vs candidate) and documented in `T05-model-checkpoint-compatibility.md` and `T07-results.md`
- Final gate `cargo test --release` passed (all suites green)
- Fine-tuning not needed: candidate dominates baseline on survival/score; legacy checkpoint migration remains out of scope

## Completed

| Item | Evidence |
| --- | --- |
| T01 latency | `avg_placement_latency_us` / `median_placement_latency_us` in `BenchmarkReport`; assertions in `benchmark.rs` |
| T02 fallback test | `preferred_unreachable_still_yields_walkable_fallback` in `crates/desktop-app/src/bot.rs` |
| T04 timing doc | `## Intentional placement-training vs full ROM timing` in `T04-rng-parity.md` |
| Drought suite | `max_i_drought`, `drought_seeds`, `DROUGHT_WINDOW=120`, `I_PIECE_ID` in `crates/ai-agent/src/benchmark.rs`; tests `drought_seeds_have_larger_i_gaps_than_baseline`, `max_i_drought_counts_gaps_correctly` pass |
| `validate --drought` flag | `crates/ai-agent/src/bin/validate.rs` — uses `drought_seeds()` when `--drought` |
| Earlier code fixes | `usable_well_depth` in `board.rs`; `readiness_spent` in `sim.rs`; inverted pre/post in `features.rs` test |

## Blocker discovered

`checkpoints/legacy/best.bin` (1,590,760 B, 12049 params) is a **different architecture**, not just a bias-layout issue.
`CheckpointManager::load_checkpoint` rejects it: `expected 289 parameters, got 12049`.
Current model is `INPUT_DIM=16, HIDDEN_1=16, OUTPUT_DIM=1` → `TOTAL_PARAMS=289`.

## Checkpoint inventory

| Path | Size | Notes |
| --- | --- | --- |
| `checkpoints/best.bin` | 175792 | Current candidate, gen 70, loads OK |
| `checkpoints_backup_gen188/best.bin` | 175792 | Same-size pre-change backup — **use as T05 baseline** |
| `checkpoints_backup/best.bin` | 75688 | Older smaller model, loads OK |
| `checkpoints/legacy/best.bin` | 1590760 | Different arch — cannot load |

## Last successful candidate run (T07 held-out baseline)

```
Mode: held-out | Level: 30 | cap: 600 | seeds: 10
Median pieces: 600 | worst: 97
Median lines: 235 | worst: 27 | median Tetrises: 18 | median TRate: 33.9%
Median score: 925660 | worst score: 77500 | planned!=actual: 0
Avg placement latency: 40356 us | median: 40770 us
```

Candidate = `checkpoints/best.bin`. Report at `traces/level30_1790096113_validate.json`.

## Next steps

None — session closed as above.

## Gotchas

- Do **not** re-read the same files in a loop — the session got stuck repeating identical reads.
- Do **not** launch multiple long `validate` runs in parallel (cargo file-lock blocks them).
- Debug builds too slow for benchmarks; always `--release`.
- Legacy checkpoint cannot be benchmarked without a model-arch migration path (out of scope for T05 acceptance if conversion tests already prove output equivalence — see `checkpoint.rs` tests).
