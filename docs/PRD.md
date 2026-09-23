# PRD: NES Tetris Simulator, Bitboard Engine & Neuroevolution Lab

## 1. Project Overview & Vision

A cycle- and logic-accurate 1989 NES Tetris simulator in Rust, paired with a headless bitboard engine, a Neuroevolution placement policy (Evaluation MLP), and an ultra-lightweight desktop front-end. The reference ground truth for all game mechanics is the repository `TetrisGYM`.

### Core Objectives

1. **Mechanical parity:** Exact replication of NES mechanics (LFSR PRNG, 19 piece orientations, DAS autorepeat, ARE entry delays, drop-speed tables) verified against the ROM.
2. **Bitboard speed:** $10 \times 20$ grid on `[u16; 20]` rows for single-cycle collision and branchless line clears in a dependency-free headless simulator.
3. **Executable AI:** Neuroevolution-trained Evaluation MLP scores only placements reachable by a frame-timed Controller Walk at the active level.
4. **Level-30 competence:** Deterministic held-out and drought-heavy benchmarks with median/worst-case survival, lines, Tetrises, Tetris rate, score, and placement latency.

---

## 2. Technical Stack

* **Language:** Rust (edition 2021), workspace with three crates.
* **Emulator front-end:** Macroquad desktop runner (`nescore` PPU blit, RAM reader, HUD).
* **Headless engine:** `bitboard-engine` — board, PRNG, walk, reachability, simulator.
* **AI / training:** `ai-agent` — MLP, features, fitness, evolution, checkpoints, `train` / `validate` bins.
* **Concurrency:** `rayon` for population evaluation; release profile uses fat LTO.

---

## 3. Reference Mapping: `TetrisGYM` Ingestion

| Component | Assembly Routine / Label | Source Location | Exact Logic to Port |
| --- | --- | --- | --- |
| **PRNG** | `generateNextPseudorandomNumber` | `src/util/core.asm` | 16-bit LFSR with taps at bits 1 and 9; modulo 8 with reroll on 7 or duplicate piece. |
| **Pieces & Rotations** | `tetriminoTypeFromOrientation`, `orientationTableY`, `orientationTableX`, `spawnTable` | `src/data/mult_orient.asm` | 19 static orientations; asymmetrical rotation centers for I, S, Z; zero wall kicks. |
| **DAS (Autorepeat)** | `handleAutorepeat`, `autorepeatX` | `src/playstate/active.asm`, `src/ram.asm` | 16-frame initial delay, 6-frame repeat cadence, directional lock, wall-charging. |
| **Entry Delay (ARE)** | `updatePlayfield`, `playState_spawnNextTetrimino` | `src/playstate/util.asm`, `src/playstate/spawnnext.asm` | $\text{ARE} = 10 + \lfloor (19 - \text{row}) / 4 \rfloor \times 2$ frames. |
| **Fall Speed** | `lookupDropSpeed`, `framesPerDropTableNTSC` | `src/playstate/active.asm` | Frames-per-drop indexed by level (0–29). |

ROM ↔ simulator parity is covered by golden-trace tests (`crates/desktop-app/tests/rng_parity.rs`).

---

## 4. System Architecture & Crates

```
Tetris_bot/
├── Cargo.toml                     # workspace members below
├── CONTEXT.md                     # domain glossary
├── docs/
│   ├── PRD.md                     # this file
│   ├── adr/                       # ADR 0001–0007
│   ├── agents/                    # issue tracker, triage labels, domain-doc conventions
│   └── level-30-survival-and-tetris-scoring/
├── TetrisGYM/                     # reference ROM hack source & built tetris.nes
└── crates/
    ├── bitboard-engine/           # pure headless engine (no emulator deps)
    ├── ai-agent/                  # MLP, evolution, benchmark, train/validate bins
    └── desktop-app/               # Macroquad runner + bot planner + HUD
```

### Module Specifications

#### 4.1. `crates/bitboard-engine`

* **Role:** Deterministic NES bitboard simulation and movement validation.
* **Board:** `struct BitBoard([u16; 20])`, playable columns in bits `0..=9`.
* **Modules:**
  * `board.rs` — collision physics, line clears, metrics (`usable_well_depth`, holes).
  * `pieces.rs` — orientations, spawn table, type index.
  * `prng.rs` — `NesRng` LFSR with ROM reroll/duplicate rules.
  * `walk.rs` — Controller Walk: frame-timed `Left`/`Right`/`A`/`B`/`Down` to a target $(X, \text{orientation})$.
  * `reachability.rs` — gravity, frames-per-row, danger height, legal-move filtering.
  * `sim.rs` — headless `GameSimulator` with lock, line clear, top-out causes.

#### 4.2. `crates/ai-agent`

* **Role:** Neuroevolution placement policy and evaluation harness.
* **Model:** `EvaluationMLP` — `INPUT_DIM=16`, `HIDDEN_1=16`, `OUTPUT_DIM=1` → 289 params (`model.rs`), hand-verified forward pass.
* **Features / fitness:** hybrid well, danger, Tetris-readiness, lookahead-verified fitness (`features.rs`, `fitness.rs`).
* **Evolution:** multi-seed population loop with tiered checkpointing (`evolution.rs`, `checkpoint.rs` — versioned payloads, legacy bias-layout conversion with output-equivalence tests).
* **Bins:**
  * `train` — headless train / observe / resume; writes `checkpoints/`, `training_log.jsonl`, `traces/` (gitignored).
  * `validate` — level-30 held-out or `--drought` benchmark; reports median/worst pieces, lines, Tetrises, TRate, score, latency, per-phase breakdown, planned≠actual mismatches, and `--fast-walk` fallbacks.

#### 4.3. `crates/desktop-app`

* **Role:** Interactive emulator front-end, live bot, telemetry HUD.
* **Features:**
  * 60 FPS pixel-scaled PPU blit via Macroquad; `nescore` emulation.
  * RAM state reader (`state.rs`): mode, DAS, board, score/lines.
  * Bot planner (`bot.rs`): executable placements, fallback when preferred target is unreachable, PAD press synthesis.
  * AI driver (`ai_driver.rs`): loads `checkpoints/best.bin` (or `latest.bin`) for live Neural AI play.
  * Catppuccin Macchiato HUD (`hud.rs` / `ai_hud.rs`), toggle via `H`.

### Planned (not built)

* Tauri v2 / Svelte shell (`src-tauri/`, `ui/`).
* Standalone `nes-core` frame-accurate 6502 port (today the desktop app embeds `nescore`).
* Separate `solver-bot` beam-search crate (superseded by the Evaluation MLP path; heuristic baselines live in fitness tests).

---

## 5. Phased Implementation Plan

### Phase 0: Ground truth & emulation testbed (`desktop-app`)

* [x] Boot `TetrisGYM` ROM in Macroquad harness with 1:1 60 FPS PPU blitting.
* [x] Real-time RAM state reader (`state.rs`).
* [x] In-game diagnostic HUD (`hud.rs`), toggle via `H`.
* [x] Integration tests for RAM extraction and menu/live play.

### Phase 1: Core mechanics (`bitboard-engine`)

* [x] `NesRng` LFSR + piece tables with ROM golden-trace parity.
* [x] Piece orientations and spawn table.
* [x] Headless simulator: gravity, lock, line clear, top-out classification.
* [x] Unit + parity tests (rng_parity, sim, prng).

### Phase 2: Bitboard engine & move generation (`bitboard-engine`)

* [x] `[u16; 20]` collision and branchless clears.
* [x] Reachability / Controller Walk validator (intermediate rotations, translations, gravity, lock timing).
* [x] Level-29/30 walk tests (blocked rotation, wall-adjacent, deep well, late replan).

### Phase 3: Policy & search (`ai-agent`)

* [x] Feature extractors (height, holes, bumpiness, well, Tetris readiness, danger).
* [x] Evaluation MLP with hand-computed inference tests.
* [x] 2-ply lookahead restricted to executable placements (`fitness.rs`).
* [x] Controller Walk translator (desktop PAD + bitboard `walk.rs` share semantics).
* [x] Neuroevolution trainer with multi-seed fitness and checkpoint resume.

### Phase 4: Benchmarking & level-30 hardening

* [x] Deterministic level-19/30 benchmarks with median/worst-case reporting.
* [x] Held-out and drought-heavy seed suites (`validate --drought`).
* [x] Planned vs actual placement mismatch telemetry (0 mismatches on final runs).
* [x] Level-30 ticket plan T01–T07 complete — see [`docs/level-30-survival-and-tetris-scoring/`](level-30-survival-and-tetris-scoring/).

### Phase 5: GUI shell & IPC (`src-tauri` + `ui`) — planned

* [ ] Scaffold Tauri v2 workspace with Canvas/Svelte frontend.
* [ ] 60 FPS event loop passing board bitmasks and solver telemetry.
* [ ] Playback controls: step frame, human play, bot play, uncapped benchmark.

---

## 6. Acceptance Criteria

1. **Determinism:** Same RNG seed + input stream ⇒ matching board/score across simulator and ROM golden traces.
2. **Speed:** Headless placement evaluation uses the kinematic fast path (evolution sweeps run at ~33 games/sec, per [ADR-0008](adr/0008-fast-kinematic-rollouts-and-execution-decoupling.md)); the frame-exact execution path (validate/desktop) is ~2–4.3 ms per placement at L19/L30 under the performance profile — see [`docs/perf/PERF.md`](perf/PERF.md). Latency is dominated by the controller-walk BFS, not the network.
3. **Bot competence:** Level-30 held-out candidate (gen 70) reaches median 600-piece cap, median score ~925k, worst-case reported — see [`T07-results.md`](level-30-survival-and-tetris-scoring/T07-results.md).
4. **No regressions:** `cargo test --release` fully green.

---

## 7. Related Docs

* [Level-30 Survival PRD (T01–T07, complete)](level-30-survival-and-tetris-scoring/PRD.md)
* [T07 benchmark results](level-30-survival-and-tetris-scoring/T07-results.md)
* [Performance notes](perf/PERF.md)
* [ADRs](adr/)
* [Domain glossary](../CONTEXT.md)
