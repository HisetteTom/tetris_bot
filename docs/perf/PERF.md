# Performance notes

Numbers are **power-profile dependent**. Never A/B two runs collected under
different profiles. The box exposes the profile at
`/sys/firmware/acpi/platform_profile` (`powerprofilesctl` is not installed here).
Validate latency also drifts ±10–20% run-to-run at L30 (turbo/thermal), so take
a best-of-3 or the median of repeated runs, not a single sample.

## How to measure

- **Overall + phases:** `cargo run --release -p ai-agent --bin validate -- --checkpoint checkpoints/best.bin --level N --cap 600 --seeds 10`
- **Flamegraph:** `scripts/profile.sh --level 19 --cap 200 --seeds 3` (needs
  `perf`, `sudo pacman -S perf`; script enables release debuginfo via
  `CARGO_PROFILE_RELEASE_DEBUG=true`). Writes `flamegraph.svg` (gitignored).
- **Micro:** `cargo bench -p ai-agent --bench hotpath`
- `perf.data` and `flamegraph.svg` are gitignored.

## End-to-end validate

Protocol: `validate --checkpoint checkpoints/best.bin --cap 600 --seeds 10`,
release (fat LTO), the same 10 held-out seeds every run. The checkpoint present
during this pass was **gen 50** (`fitness 521170.7`); checkpoints are gitignored
training artifacts, so numbers shift with the model — always note the checkpoint.

### Historical powersave baseline (commit `5133640`)

| Level | avg µs | median µs | median score | median pieces |
| --- | ---: | ---: | ---: | ---: |
| 30 | 3256 | 3097 | 398040 | 600 |
| 19 | 7527 | 7580 | 242840 | 600 |

JSON: `baseline-l30-powersave.json`, `baseline-l19-powersave.json`.
**Not comparable** to the performance-profile table below.

### Cumulative improvement (performance profile)

Before = clean `5133640`; after = working tree (see "What changed" below).

| Level | Before avg | After avg | Δ | After median (range over runs) |
| --- | ---: | ---: | ---: | ---: |
| 30 | 3546 | **~2000** | ~1.75× | ~1700–2500 |
| 19 | 7471 | **~4298** | ~1.74× | ~3700–4900 |

Scores byte-identical to `5133640` (L30 median 398040, L19 median 242840),
`planned!=actual: 0` on every seed → decisions unchanged.

### Phase breakdown (µs per placement)

`enum` = full-BFS `plan_walks`; `look` = 2-ply `best_next_score`.

| Level | enum | prior | feat | mlp | look | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | ~1500 | ~100 | ~3 | ~430 | ~330 | ~2000 |
| 19 | ~3640 | ~130 | ~6 | ~560 | ~440 | ~4298 |

Enumeration dominates: **~80–85% of latency is the BFS controller-walk search**,
not the network. Components are indicative per-seed averages and need not sum
exactly to the total (averaging order + timer overhead). Re-run to refresh:
`avg_phases` is in the validate printout and the `traces/level*_validate.json`
reports.

## Micro-benchmarks

Criterion, `cargo bench -p ai-agent --bench hotpath`, **performance profile**:

| Bench | Time |
| --- | --- |
| mlp_forward | ~3.1 µs |
| hand_prior | ~0.72 µs |
| feature_extract | ~0.69 µs |
| board_stats | ~0.59 µs |
| best_next_score | fixture short-circuits (`~0.9 ps`) |
| desktop_choose_like | ~197 µs |
| plan_walks_l30 | ~1.45 ms |

## What changed (uncommitted perf pass)

| Change | File(s) | Effect |
| --- | --- | --- |
| `BoardStats` single-pass struct | `bitboard-engine/board.rs` | replaces ~10 separate O(200) scans |
| `HandPrior::evaluate_with` / `FeatureExtractor::extract_with` reuse stats | `hand_prior.rs`, `features.rs` | drops recomputation |
| MLP forward → row-slice zip-iter | `model.rs` | auto-vectorization |
| `PhaseUs` timing (enum/prior/feat/mlp/look) | `phase.rs` (new), `benchmark.rs`, `validate.rs`, `ai_hud.rs` | attribution |
| `plan_walks` BFS arena: parent-pointer + stored depth + `Copy` | `walk.rs` | no per-node `Vec<Frame>` clone, no O(depth) rewalk |
| BFS `seen` key packed to `u32` + inline FxHasher | `walk.rs` | kills SipHash (see below) |
| criterion `hotpath` bench | `ai-agent/benches/` | regression guard |
| Fast-walk path (Tier 1) | `walk.rs`, `sim.rs`, `benchmark.rs`, `validate.rs` | **off by default** — see A/B |

### Where the time actually is (`perf report`, L19)

Self-time hotspots before the hasher fix: SipHash/hashbrown on the `seen` key
(`DefaultHasher::write` 15.5% + `HashMap::insert` 12.0% + `hash_one` 10.4% +
`reserve_rehash` 1.3% ≈ **39%**), `step_piece` 15.0%, `valid_position` 14.8%,
`plan_walks` itself 12.4%, `EvaluationMLP::forward` 10.9%, `BitBoard::stats` 4.6%.

Packing the state key and hashing with an inline FxHasher (kept zero-dependency —
no `rustc-hash`) cut L19 `enum` from 4383 → ~3640 µs (~15%) with identical scores.

## Fast-walk path (Tier 1) — `--fast-walk`, **off by default**

Scores kinematically with `fast_legal_moves()`, then plans the exact walk for the
winner only (`sim.planned_move` → `walk::plan_walk_to`, early-exit BFS), falling
back to full `legal_moves()` when the winner has no exact walk.

A/B (cap 600 × 10 seeds, `best.bin`, performance profile):

| Level | mode | median score | avg µs | enum µs |
| --- | --- | ---: | ---: | ---: |
| 19 | full-bfs (default) | 242840 | 4352 | 3702 |
| 19 | `--fast-walk` | 242840 | 3591 | 3097 |
| 30 | full-bfs (default) | **398040** | 2120 | 1475 |
| 30 | `--fast-walk` | 390600 | 2172 | 1591 |

**Verdict: do not enable.** It drifts decisions (L30 median 398040 → 390600, one
L19 seed diverges; deterministic, reproduced across runs) and the speed win is
marginal and level-dependent (~17% at L19, none at L30) — the winning placement
is usually a far/deep landing, so the early-exit BFS explores nearly as much as
full enumeration. Kept only as an A/B harness; the default path is unchanged.
`fallbacks` is reported in the validate output and JSON. Decision record:
[ADR-0009](../adr/0009-fast-walk-placement-path-not-adopted.md).

## Known remaining levers (not done)

1. **Reuse BFS scratch buffers** (`nodes`/`queue`/`seen`/`landings`) across calls
   instead of reallocating per `plan_walks`.
2. `RUSTFLAGS="-C target-cpu=native"` + PGO for the release build
   (`EvaluationMLP::forward` is ~11% self-time).
3. Shrink the `plan_walks` state space — the `seen` key includes `edge_mask`,
   which inflates node count. Needs a correctness argument, not just a tweak.

## Tried, did not help

- **BFS only the chosen placement (Tier 1):** see the fast-walk section above.
- **Deduping `pieces::cells()` inside `step_piece`** (via a `valid_cells` helper):
  no measurable change — LLVM already CSEs the pure table lookups.
