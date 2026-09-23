# Plan: Level-30 Bot — Survive, Tetris, 1M+ Score

**Goal:** Consistently survive level 30+, maintain a healthy Tetris rate, and score **>1,000,000** (worst-seed gate, not lucky runs).

**Status:** Ready for execution.

---

## Why the current stack fails the goal

| Issue | Evidence |
| --- | --- |
| Model too weak | `16→16→1` (289 params); 16 global scalars; no column geometry |
| Next piece as scalar | Ordinal encoding of I/O/S/Z is wrong; current piece absent |
| ADR-0003 never built | Promised `228→64→32→1` + structure; only lite features landed |
| Cold-start L30 | Fresh pop + survival-heavy fitness → dirty clears, **0 Tetrises**, ~400k |
| Fitness anti-Tetris | Survival jackpot dominates; `high_speed_clear_bonus` pays singles/doubles |
| Too slow to search | 2-ply × all moves × 800-piece cap → ~7 gens / 45 min |
| Train ≠ eval | Historically trained Lv9, validated Lv30 |

**1M at L30 ≈ 27 Tetrises** (1200×31 per Tetris). No Tetrises → no millions.

---

## Success gate (promotion)

Run after every train push:

```bash
cargo run --release -p ai-agent --bin validate -- \
  --checkpoint checkpoints/best.bin --level 30 --cap 3000 --seeds 10
# repeat with --drought
```

| Metric | Require |
| --- | --- |
| Worst-seed score (held-out **and** drought) | **≥ 1,000,000** |
| Median pieces | Near cap (no early SpawnCollision cluster) |
| Median TRate | **> 0**, target ≥ 30% at L30 |
| planned≠actual | 0 |
| `cargo test --release` | Green |

No promotion on median-only or single lucky seed.

---

## Part 1 — Architecture: Residual Hybrid MLP v2

**Keep:** neuroevolution, feature-based value scoring, 2-ply search, CPU forward, rayon, checkpoint UX.

### 1.1 Features (`INPUT_DIM` ≈ 70)

**Board (post-placement):**

- `col_heights[10]/20`, `col_holes[10]/10`, optional `col_covered[10]/40`
- Keep: aggregate height, bumpiness, max height, holes, row/col transitions, cumulative wells, hole depth
- Keep/improve: `usable_well_depth`, clean well, danger flag, tetris flag, readiness_spent
- Add: `ready_rows` (count of clean nearly-full rows)

**Context:**

- **One-hot current piece (7) + one-hot next piece (7)** — replace scalar `(idx+1)/7`
- `level/29`, `lines_cleared/4` as today

### 1.2 Network

```
score = α · HandPrior(board, level) + MLP(features)
MLP: 70 → 64 → 32 → 1   (LeakyReLU, ~5k params)
```

**HandPrior (frozen, not evolved)** — El-Tetris-style linear, e.g.:

```
−a·agg_height − b·holes − c·bumpiness
+ d·usable_well + e·ready_rows − f·danger_penalty
```

Tune a–f once by hand; never mutate. Cold start = mediocre real Tetris bot; ES learns **when to deviate** (emergency clear vs keep bank).

### 1.3 2-ply scoring fix

- Score first-ply moves with HandPrior + MLP (+ correct piece one-hots).
- Second-ply: do **not** pass the piece just placed as “next”; use unknown/mean one-hot or average over possible next pieces.
- **Shortlist:** rank moves by HandPrior (cheap), run full MLP+2-ply only on top-K (K ≈ 8–12) → cut ~40ms path.

### 1.4 Checkpoint

- **Version 2** + `arch: residual_mlp_v2` in payload.
- Old 16→16→1 files: reject with clear error (existing pattern).
- Tests: round-trip, residual = prior+mlp, shortlist chooses HandPrior top-K when MLP is flat.

### 1.5 ES knobs for 5k params

- Population **128–256** (from 64)
- Mutation σ ~0.05–0.08; keep Gaussian+Cauchy mix
- Same elite/crossover structure initially

**Out of scope v2:** raw 200 grid, dual-head nets, new learning algorithm (later options).

---

## Part 2 — Fitness (Tetris-first, then survival)

### 2.1 Delete / stop

- [ ] `high_speed_clear_bonus` (Lv19+ singles/doubles) — anti-Tetris
- [ ] Survival jackpot as the **dominant** term from cold start

### 2.2 Target formula

```
score_part                          # primary (raw game score)
+ tetris_part                       # 800 × tetrises × min(level+1, 15)
+ trate_bonus                       # 4000 × TRate, CAP 1000,
                                    # only if survival_ratio ≥ 0.5
+ survival_floor                    # 50k × ratio² + 150k at piece cap
+ line_part, piece_part             # keep modest
− holes, bumpiness, height danger,
  unspent well, readiness waste     # keep
```

### 2.3 Multi-seed consistency

- Default train seeds: **8**
- Fitness blend: **0.7 × mean + 0.3 × worst seed** (`blend_multi_seed`)
- Gate always on **worst** validate seed

---

## Part 3 — Curriculum (do not cold-start L30)

| Stage | Level | Fitness emphasis | Exit gate |
| --- | --- | --- | --- |
| **P1 Pretrain** | 9 | Full TRate (uncapped), score, light survival; **no** dirty-clear bonus | Median TRate ≥ 50%, scores often 1M+ at L9; gens in 100s |
| **P2 Transfer** | 19 | Resume from P1; full TRate + medium survival floor | TRate ≥ 40%, survival solid |
| **P3 L30** | 30 | Resume from P2; formula in §2.2 | Validate gate (above) |

- Train-time `max_pieces_cap`: **400–500** at L19/L30 (validate stays **3000**).
- Optional stretch: multi-level seeds per individual `{9,19,30}` so L30 can’t erase Tetris skill.

**Never:** fresh random pop at L30 with survival-only fitness for more than a smoke test.

---

## Part 4 — Speed (so evolution can run)

- [ ] HandPrior shortlist before full 2-ply (§1.3)
- [ ] Optional: 1-ply only for bottom 75% of population; 2-ply for elites
- [ ] L30 train cap 400–500 (above)
- [ ] Target: **≥20 gens/hour** at L30 (vs ~7 gens / 45 min today)

---

## Part 5 — Implementation order

1. **Features** — column arrays, dual one-hot, `ready_rows`; bump `INPUT_DIM`
2. **HandPrior** module + tests (clean well board ≫ flat garbage)
3. **Model v2** — `70→64→32→1`, residual in `forward`
4. **Checkpoint v2** — arch id, reject old, tests
5. **2-ply** — fix next-piece semantics; **top-K shortlist**
6. **Fitness** — remove dirty-clear bonus; apply §2.2
7. **Train defaults** — pop 128, seeds 8, level from curriculum stage
8. **P1 L9 pretrain** → gate → **P2 L19** → gate → **P3 L30**
9. **Validate gate** (cap 3000, held-out + drought)
10. `cargo test --release` green throughout

**Pairing:** architecture alone will still farm dirty clears if P1–P3 and fitness are skipped — run both halves together.

---

## Explicit non-goals (this effort)

- Score HUD glyph investigation (only if live anomalies return)
- Tauri/UI, full live-desktop latency audit (after sim 1M gate)
- Replacing neuroevolution (ADR-0002 stays)

---

## References

- ADR-0003 hybrid input (build it for real)
- ADR-0004 composite fitness / multi-seed
- ADR-0005/0006 checkpoints + resume
- [T07 results](T07-results.md) — baseline metrics
