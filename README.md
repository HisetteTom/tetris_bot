# Tetris Bot

A cycle- and logic-accurate NES Tetris (1989) environment, bitboard solver, and desktop front-end powered by the [TetrisGYM](TetrisGYM) ROM hack.

## Quickstart

Run the desktop front-end (renders 1:1 NES PPU output at 60 FPS):
```bash
cargo run --release
```

Run test suite:
```bash
cargo test --release
```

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
├── Cargo.toml
├── README.md
├── AGENTS.md
├── docs/
│   ├── PRD.md                   # Product requirement document & technical spec
│   └── agents/                  # Agent conventions and triage docs
├── TetrisGYM/                   # Reference ROM hack source & prebuilt tetris.nes
└── crates/
    └── desktop-app/             # Macroquad + nescore desktop runner, RAM extractor & HUD overlay
        ├── src/main.rs          # Emulation loop & 1:1 PPU texture rendering
        ├── src/state.rs         # Real-time RAM reader (DAS, board, piece, score/lines)
        └── src/hud.rs           # Catppuccin Macchiato in-game diagnostic HUD (toggleable via H)
```

## Building the ROM

The prebuilt ROM is included at `TetrisGYM/tetris.nes`. To rebuild from assembly source:
```bash
cd TetrisGYM
node build.js -m1
```
*(Uses the bundled WASM assembler `ca65`/`ld65`; no system compiler needed).*
