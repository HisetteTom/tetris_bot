# Tetris Bot

A cycle- and logic-accurate NES Tetris (1989) environment, bitboard simulator, and level-30 Neuroevolution AI, powered by the [TetrisGYM](TetrisGYM) ROM hack.

Beat the world record in a competitive setting on the same seed, see [https://www.instagram.com/reel/De_nJxSMyi6/?utm_source=ig_web_copy_link&cnvx=MzRlODBiNWFlZA==&avpt=MzRlODBiNWFlZA==](instagram video)

## Quickstart

Desktop front-end (1:1 NES PPU output at 60 FPS, optional Neural AI):
```bash
cargo run --release
```

Headless level-30 validation (requires a trained checkpoint):
```bash
cargo run --release -p ai-agent --bin validate -- --checkpoint checkpoints/best.bin --level 30 --cap 600 --seeds 10
cargo run --release -p ai-agent --bin validate -- --checkpoint checkpoints/best.bin --level 30 --cap 600 --seeds 10 --drought
```

Train / resume evolution (writes `checkpoints/`, `training_log.jsonl`, `traces/` — all gitignored):
```bash
cargo run --release -p ai-agent --bin train -- -r
```

Test suite (release required for L19/L30 benchmarks):
```bash
cargo test --release
```

Performance (latency budgets, flamegraph, micro-benchmarks, and the evaluated
fast-walk path): see [`docs/perf/PERF.md`](docs/perf/PERF.md). Profile with
`scripts/profile.sh` (needs `perf`); micro-bench with
`cargo bench -p ai-agent --bench hotpath`. The `validate` binary also accepts an
experimental `--fast-walk` flag (off by default) — see PERF.md for why it is not
enabled.

## Controls

Key mappings support both QWERTY and AZERTY layouts:

| NES Button | Primary Keys | Alternate Keys |
| ---------- | ------------ | -------------- |
| **D-Pad Up** | `Up` | `W` |
| **D-Pad Down** | `Down` | `Space` |
| **D-Pad Left** | `Left` | `Q`, `A` |
| **D-Pad Right** | `Right` | `D` |
| **A (Rotate CW)** | `Z` | `C` |
| **B (Rotate CCW)** | `S` | `X` |
| **Start** | `Enter` | |
| **Select** | `Backspace` | `Right Shift` |
| **Reset Emulator** | `R` | |
| **Toggle HUD** | `H` | |

## Project Structure

```
Tetris_bot/
├── Cargo.toml                     # workspace: desktop-app, bitboard-engine, ai-agent
├── CONTEXT.md                     # domain glossary
├── docs/
│   ├── PRD.md                     # product & technical spec
│   ├── adr/                       # ADR 0001–0007
│   ├── agents/                    # agent conventions (issues, labels, domain docs)
│   └── level-30-survival-and-tetris-scoring/   # T01–T07 ticket plan (complete)
├── TetrisGYM/                     # reference ROM hack source & prebuilt tetris.nes
└── crates/
    ├── bitboard-engine/           # [u16; 20] board, LFSR PRNG, walk, reachability, headless sim
    ├── ai-agent/                  # EvaluationMLP, features, fitness, evolution, checkpointing
    │   ├── src/bin/train.rs       # headless train / observe / resume
    │   └── src/bin/validate.rs    # level-30 held-out & drought benchmark harness
    └── desktop-app/               # Macroquad + nescore runner, bot planner, AI driver, HUD
        ├── src/bot.rs             # Controller Walk planner + PAD press synthesis
        ├── src/ai_driver.rs       # live NN placement driver
        └── tests/rng_parity.rs    # ROM picker vs NesRng golden trace
```

## Documentation map

| Doc | Purpose |
| --- | --- |
| [`docs/PRD.md`](docs/PRD.md) | Vision, architecture, phased plan, acceptance criteria |
| [`docs/perf/PERF.md`](docs/perf/PERF.md) | Placement-path performance: budgets, phases, flamegraph findings, fast-walk A/B |
| [`docs/level-30-survival-and-tetris-scoring/`](docs/level-30-survival-and-tetris-scoring/) | Level-30 survival / scoring PRD, T01–T07 (all complete), benchmark results |
| [`docs/adr/`](docs/adr/) | Architecture decision records |
| [`CONTEXT.md`](CONTEXT.md) | Domain glossary |

## Building the ROM

The prebuilt ROM is included at `TetrisGYM/tetris.nes`. To rebuild from assembly source:
```bash
cd TetrisGYM
node build.js -m1
```
*(Uses the bundled WASM assembler `ca65`/`ld65`; no system compiler needed).*
