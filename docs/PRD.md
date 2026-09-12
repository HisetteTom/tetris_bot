# PRD: NES Tetris 1:1 Simulator, Bitboard Solver & Benchmarking Lab

## 1. Project Overview & Vision

This project builds a cycle- and logic-accurate 1989 Nintendo Entertainment System (NES) Tetris simulator in Rust, paired with a sub-microsecond bitboard evaluation bot, an algorithmic benchmark testbed, and an ultra-lightweight desktop GUI using Tauri v2.

The reference ground truth for all game mechanics is the repository `TetrisGYM` (`src/`).

### Core Objectives

1. **Mechanical Parity:** Exact replication of NES 6502 assembly mechanics (LFSR PRNG, 19 piece orientations, DAS autorepeat timers, ARE entry delays, and drop-speed tables).
2. **Extreme Optimization:** Translation of the $10 \times 20$ grid into compact 16-bit integer bitboards (`[u16; 20]`) for single-cycle collision detection and branchless line-clearing.
3. **High-Performance Bot:** An autonomous solver capable of evaluating over 1,000,000 board configurations per second per core using beam search and spatial heuristics.
4. **Hardware Discipline:** Zero GPU requirement, minimal RAM footprint (<80 MB), and negligible idle CPU (<1%), using compute bursts strictly during solver passes or benchmark sweeps.

---

## 2. Technical Stack & Hardware Constraints

* **Language & Toolchain:** Rust (latest stable, 2021/2024 edition).
* **Application Shell:** Tauri v2 (utilizing native OS Webview, avoiding Chromium/Electron overhead).
* **Frontend:** TypeScript + Svelte (or lightweight HTML5 Canvas) for 60 FPS pixel-accurate rendering.
* **Emulator Testbed:** Macroquad desktop front-end (`crates/desktop-app`) for immediate ROM testing and interactive playback.
* **Benchmarking & Profiling:** `criterion.rs` for statistical benchmarks, `flamegraph` / `pprof` for cache and call profiling.
* **Concurrency:** `rayon` for multi-threaded benchmark sweeps and headless batch simulations.

---

## 3. Reference Mapping: `TetrisGYM` Ingestion

The agent must read and verify logic against the assembly modules in `TetrisGYM/src/`:

| Component | Assembly Routine / Label | Source Location | Exact Logic to Port |
| --- | --- | --- | --- |
| **PRNG** | `generateNextPseudorandomNumber` | `src/util/core.asm` | 16-bit LFSR with taps at bits 1 and 9; modulo 8 with reroll on 7 or duplicate piece. |
| **Pieces & Rotations** | `tetriminoTypeFromOrientation`, `orientationTableY`, `orientationTableX`, `spawnTable` | `src/data/mult_orient.asm` | 19 static orientations; asymmetrical rotation centers for I, S, Z; zero wall kicks. |
| **DAS (Autorepeat)** | `handleAutorepeat`, `autorepeatX` | `src/playstate/active.asm`, `src/ram.asm` | 16-frame initial delay, 6-frame repeat cadence, directional lock, and wall-charging behavior. |
| **Entry Delay (ARE)** | `updatePlayfield`, `playState_spawnNextTetrimino` | `src/playstate/util.asm`, `src/playstate/spawnnext.asm` | Variable freeze between piece lock and spawn: $\text{ARE} = 10 + \lfloor (19 - \text{row}) / 4 \rfloor \times 2$ frames. |
| **Fall Speed** | `lookupDropSpeed`, `framesPerDropTableNTSC`, `framesPerDropTablePAL` | `src/playstate/active.asm` | Fixed array of frames-per-drop indexed by level (0 to 29). |

---

## 4. System Architecture & Crates

```
Tetris_bot/
├── Cargo.toml
├── docs/
│   └── PRD.md
├── TetrisGYM/                   <-- Reference repository, ROM hack source & built tetris.nes
├── crates/
│   ├── desktop-app/             <-- Macroquad + nescore interactive runner and test harness
│   ├── nes-core/                <-- 1:1 frame-accurate 6502 emulator port
│   ├── bitboard-engine/         <-- Compact [u16; 20] representations & moves
│   ├── solver-bot/              <-- Beam search, heuristics & path planner
│   └── bench-suite/             <-- Perft suites, Criterion benchmarks
└── src-tauri/                   <-- Tauri v2 IPC bridge and desktop entry (planned)
└── ui/                          <-- Svelte / Canvas frontend (planned)
````

### Module Specifications

#### 4.1. `crates/desktop-app`

* **Role:** Interactive emulator front-end, live telemetry visualizer, and ground-truth validation harness.
* **Features:**
  * 60 FPS pixel-scaled PPU blit via Macroquad.
  * Direct CPU RAM state reader (`src/state.rs`): Extracts game mode, play state, piece positions, DAS charge ($0..=16$), fall timer, drop speed, score, level, lines, and playfield metrics.
  * In-game Catppuccin Macchiato diagnostic HUD overlay (`src/hud.rs`), toggleable via `H`.

#### 4.2. `crates/nes-core`

* **Role:** Ground-truth deterministic simulator operating at 60 Hz frame ticks.
* **State Machine:**
* `Spawn`: Sets active tetromino, calculates ARE.
* `Fall`: Decrements frame drop counter based on `fallSpeedTable`.
* `Input`: Updates DAS counters and processes rotations.
* `Lock`: Writes active piece blocks into the playfield array.
* `LineClear`: Checks for complete rows; triggers 20-frame line clear animation delay if $\ge 1$ line cleared.


* **Verification API:** Must support stepping frame-by-frame and loading input logs (e.g., recorded button sequences) to assert deterministic state replication against emulator traces.

#### 4.3. `crates/bitboard-engine`

* **Role:** High-speed calculation engine used by the solver.
* **Board Representation:** `struct BitBoard([u16; 20])` where the 10 playable columns occupy bits `0..=9`.
* **Piece Representation:** `struct BitPiece { rows: [u16; 4], width: u8, height: u8 }`.
* **Key Operations:**
* `collides(&self, piece: &BitPiece, x: i8, y: i8) -> bool`: Bitwise AND operation across overlapping rows (`(self.0[y + i] & (piece.rows[i] << x)) != 0`).
* `place_and_clear(&mut self, piece: &BitPiece, x: i8, y: i8) -> u8`: Merges bits via bitwise OR, checks `row == 0x03FF`, clears rows branchlessly, and shifts down upper rows.



#### 4.4. `crates/solver-bot`

* **Role:** Real-time AI player and search tree evaluator.
* **Pathfinder:** Determines if a target $(X, \text{orientation})$ is legally reachable from the spawn point given the current DAS state and gravity speed.
* **Search Strategy:**
* 2-ply lookahead: Current piece $\times$ Next piece preview ($\approx 35 \times 35 = 1,225$ total terminal states).
* Pruning: Top-$K$ beam search ($K = 10$).


* **Heuristic Scoring Vector:**

$$\text{Score} = w_1 \cdot \text{AggregateHeight} + w_2 \cdot \text{Lines} + w_3 \cdot \text{Holes} + w_4 \cdot \text{Bumpiness} + w_5 \cdot \text{WellDepth}$$


* *Holes:* Bitwise count of empty bits positioned beneath a set bit in each column.
* *Bumpiness:* Sum of absolute differences between adjacent column surface heights.



#### 4.5. `crates/bench-suite`

* **Role:** Academic evaluation, regression testing, and hardware efficiency validation.
* **Benchmarks:**
* `perft(depth)`: Exhaustive generation of all legal piece placements to a set depth.
* `collision_benchmark`: Naive 2D array collision vs. bitboard collision throughput.
* `sim_speedrun`: Headless simulation speed (target: $>5,000$ games/minute without graphics).



#### 4.6. `ui/` & `src-tauri/`

* **Role:** Desktop presentation layer.
* **Features:**
* Authentic NES palette rendering and pixel font display.
* Live overlay: Shows bot candidate evaluation scores and predicted placement ghosts.
* Telemetry dashboard: Lines cleared, Tetris rate (efficiency), current NPS (nodes/sec evaluated), and CPU execution time per move (target: $<1.0\text{ ms}$).



---

## 5. Phased Implementation Plan

Agents working on this repository should implement the system in sequential, verifiable steps:

### Phase 0: Ground Truth & Emulation Testbed (`desktop-app`)

* [x] Boot `TetrisGYM` ROM in Macroquad desktop harness with 1:1 60 FPS PPU blitting.
* [x] Real-time CPU RAM state reader (`src/state.rs`): DAS, active/next piece, playfield metrics, score, lines.
* [x] In-game Catppuccin Macchiato diagnostic HUD (`src/hud.rs`), toggleable via `H`.
* [x] Integration test suite verifying RAM extraction against running emulator states.

### Phase 1: Core Mechanics Port (`nes-core`)

* [ ] Inspect `TetrisGYM/src/` and extract PRNG tables and logic into `crates/nes-core/src/prng.rs`.
* [ ] Implement orientation and piece tables (all 19 orientations from `tetriminoTypeFromOrientation`, `orientationTableX`, `orientationTableY`) in `crates/nes-core/src/pieces.rs`.
* [ ] Implement the frame-based state machine (DAS counters, gravity drop table, ARE timer) in `crates/nes-core/src/game.rs`.
* [ ] Write unit tests verifying that RNG sequences match known seed traces from real NES executions.

### Phase 2: Bitboard Engine & Move Generation (`bitboard-engine`)

* [ ] Define `BitBoard([u16; 20])` and bitwise collision operators.
* [ ] Implement branchless row clearing and score updating.
* [ ] Build the reachability validator: compute all reachable $(X, \text{rotation})$ positions taking DAS constraints into account.
* [ ] Implement Criterion micro-benchmarks comparing bitboard operations against naive 2D arrays.

### Phase 3: Solver & Search Architecture (`solver-bot`)

* [ ] Implement the heuristic feature extractors (holes, bumpiness, aggregate height) using bit manipulation instructions (`trailing_zeros`, popcounts).
* [ ] Build the 2-ply beam search evaluating Current Piece + Next Piece.
* [ ] Implement the NES controller translator: converts target placement into exact frame-by-frame button inputs (`LEFT`, `RIGHT`, `A`, `B`, `NONE`).

### Phase 4: Headless Stress-Testing & Perft (`bench-suite`)

* [ ] Write `perft` verification suite to guarantee zero state desynchronization.
* [ ] Run a 100-game headless batch simulation from Level 19. Record lines cleared, survival distribution, and execution duration.

### Phase 5: GUI, Desktop Shell & IPC (`src-tauri` + `ui`)

* [ ] Scaffold Tauri v2 workspace with a Canvas/Svelte frontend.
* [ ] Set up a 60 FPS event loop over Tauri IPC channels passing board bitmasks and solver telemetry.
* [ ] Add playback controls: Step Frame, Run Human Play, Run Bot Play, and Run Uncapped Benchmark.

---

## 6. Acceptance Criteria

1. **Determinism:** Given a fixed initial RNG seed and identical input stream, the Rust engine's board and score must match `TetrisGYM` step-for-step across 10,000 frames.
2. **Speed & Efficiency:** The solver must evaluate 2-ply positions in $<2\text{ ms}$ on a single laptop CPU core without triggering continuous thermal throttling.
3. **Bot Competence:** In headless simulation starting at Level 18/19, the bot must achieve an average score exceeding 500,000 points and maintain a Tetris rate $>60\%$.
4. **Desktop Footprint:** The complete Tauri application must idle at $<1.5\%$ CPU and $<80\text{ MB}$ RAM on macOS/Linux/Windows.
