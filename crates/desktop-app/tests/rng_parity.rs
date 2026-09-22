//! T04 RNG parity golden trace against the TetrisGYM ROM (`TetrisGYM/src/playstate/spawnnext.asm`).
//!
//! The ROM's `pickRandomTetrimino` is executed in real play and its piece picks
//! are compared frame-by-frame against `bitboard_engine::NesRng`. The picker
//! reads `rng_seed` as of the last NMI before the spawn, plus `spawnCount` and
//! `spawnID`, so the simulation is fed exactly those values.

use bitboard_engine::pieces::SPAWN_TABLE;
use bitboard_engine::NesRng;
use nescore::{Button, Cartridge, Nes};

const RNG_SEED: u16 = 0x0017;
const SPAWN_ID: u16 = 0x0019;
const SPAWN_COUNT: u16 = 0x001A;
const GAME_MODE: u16 = 0x00C0;
const PLAY_STATE: u16 = 0x0048;
const TETRIMINO_X: u16 = 0x0040;
const NEXT_PIECE: u16 = 0x00BF;
const PLAYFIELD: u16 = 0x0400;
const EMPTY_TILE: u8 = 0xEF;

const PICKS_TO_VERIFY: usize = 20;

fn rom_path() -> Option<String> {
    let rom = std::env::var("TETRIS_ROM").unwrap_or_else(|_| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../TetrisGYM/tetris.nes").to_string()
    });
    std::path::Path::new(&rom).exists().then_some(rom)
}

fn boot(rom: &str) -> Nes {
    let cart = Cartridge::from_path(rom).unwrap_or_else(|e| panic!("cannot load {rom}: {e:?}"));
    Nes::new().with_cart(cart)
}

fn press(nes: &mut Nes, button: fn() -> Button) {
    nes.input(button(), true);
    for _ in 0..3 {
        nes.emulate_frame();
    }
    nes.input(button(), false);
    for _ in 0..3 {
        nes.emulate_frame();
    }
}

/// Boot -> GYM menu -> level select -> play (classic Tetris, level 8).
fn enter_play(rom: &str) -> Nes {
    let mut nes = boot(rom);
    for _ in 0..180 {
        nes.emulate_frame();
    }
    assert_eq!(nes.read_cpu_ram(GAME_MODE), 2, "expected GYM menu");
    press(&mut nes, || Button::Start);
    assert_eq!(nes.read_cpu_ram(GAME_MODE), 3, "expected level select");
    press(&mut nes, || Button::Start);
    nes
}

fn seed_word(nes: &Nes) -> u16 {
    ((nes.read_cpu_ram(RNG_SEED) as u16) << 8) | nes.read_cpu_ram(RNG_SEED + 1) as u16
}

fn column_height(nes: &Nes, col: u8) -> u8 {
    for row in 0..20u8 {
        if nes.read_cpu_ram(PLAYFIELD + (row as u16) * 10 + col as u16) != EMPTY_TILE {
            return 20 - row;
        }
    }
    0
}

/// Column with the lowest stack, to keep the playfield flat and the game alive.
fn lowest_column(nes: &Nes) -> i8 {
    (0..10u8)
        .min_by_key(|&col| column_height(nes, col))
        .unwrap_or(5) as i8
}

/// One frame of play. Steers the active piece toward `target_x` (horizontal
/// input is ignored by the ROM while Down is held, so steering and soft-drop
/// are mutually exclusive), then soft-drops for the rest of the piece.
/// Returns `(seed_as_of_last_nmi, spawn_count, spawn_id, picked_this_frame)`.
fn frame_step(nes: &mut Nes, target_x: i8, piece_frame: u32) -> (u16, u8, u8, bool) {
    let playing = (4..=6).contains(&nes.read_cpu_ram(GAME_MODE));
    let active = nes.read_cpu_ram(PLAY_STATE) == 1 && playing;
    let x = nes.read_cpu_ram(TETRIMINO_X) as i8;
    let shifting = active && piece_frame < 60 && x != target_x;
    let dropping = active && !shifting;
    nes.input(
        Button::Left,
        shifting && x > target_x && piece_frame.is_multiple_of(2),
    );
    nes.input(
        Button::Right,
        shifting && x < target_x && piece_frame.is_multiple_of(2),
    );
    nes.input(Button::Down, dropping);
    let pre_seed = seed_word(nes);
    let pre_count = nes.read_cpu_ram(SPAWN_COUNT);
    let pre_id = nes.read_cpu_ram(SPAWN_ID);
    nes.emulate_frame();
    let picked = nes.read_cpu_ram(SPAWN_COUNT) != pre_count;
    (pre_seed, pre_count, pre_id, picked)
}

#[test]
fn rom_picker_matches_nes_rng_golden_trace() {
    let Some(rom) = rom_path() else {
        eprintln!("skipping: tetris.nes not built");
        return;
    };
    let mut nes = enter_play(&rom);

    for _ in 0..600 {
        if nes.read_cpu_ram(PLAY_STATE) == 1 && (4..=6).contains(&nes.read_cpu_ram(GAME_MODE)) {
            break;
        }
        nes.emulate_frame();
    }
    assert_eq!(nes.read_cpu_ram(PLAY_STATE), 1, "no piece became active");

    let mut rng = NesRng::new(0);
    let mut picks = 0usize;
    let mut dup_rerolls = 0usize;
    let mut invalid_rerolls = 0usize;
    let mut piece_frame = 0u32;
    let mut target_x = 0i8;

    for _ in 0..40_000 {
        if !(4..=6).contains(&nes.read_cpu_ram(GAME_MODE)) {
            break;
        }
        let active = nes.read_cpu_ram(PLAY_STATE) == 1;
        let (pre_seed, pre_count, pre_id, picked) = frame_step(&mut nes, target_x, piece_frame);
        if picked {
            target_x = lowest_column(&nes);
        } else {
            piece_frame = if active { piece_frame + 1 } else { 0 };
            continue;
        }
        piece_frame = 0;

        rng.seed = pre_seed;
        rng.spawn_count = pre_count;
        rng.spawn_id = pre_id;

        let raw_index = ((pre_seed as u8).wrapping_add(pre_count.wrapping_add(1))) & 0x07;
        if raw_index == 7 {
            invalid_rerolls += 1;
        } else if SPAWN_TABLE[raw_index as usize] == pre_id {
            dup_rerolls += 1;
        }

        let predicted = rng.next_tetromino();
        let rom_next = nes.read_cpu_ram(NEXT_PIECE);
        assert_eq!(
            rom_next, predicted,
            "pick {picks}: seed {pre_seed:04X} spawnCount {pre_count} spawnID {pre_id:02X}: \
             ROM picked {rom_next:02X}, sim picked {predicted:02X}"
        );
        picks += 1;
        if picks >= PICKS_TO_VERIFY {
            break;
        }
    }

    eprintln!(
        "golden trace: {picks} picks, {dup_rerolls} duplicate rerolls, {invalid_rerolls} invalid-index rerolls"
    );
    assert_eq!(picks, PICKS_TO_VERIFY, "trace ended early");
    assert!(
        dup_rerolls + invalid_rerolls > 0,
        "trace exercised no reroll path"
    );
    std::hint::black_box(nes);
}

/// Captured from real play against `TetrisGYM/tetris.nes`:
/// `(rng_seed at the last NMI before the pick, spawnCount, spawnID, picked piece ID)`.
/// Covers normal picks, invalid-index (== 7) rerolls and duplicate prevention;
/// `spawnCount` wraps 0xFF -> 0x00 across pick 255 in long play.
const GOLDEN_TRACE: [(u16, u8, u8, u8); 20] = [
    (0x3bf9, 2, 0x0e, 0x12),
    (0x5fa3, 3, 0x12, 0x0a),
    (0x1329, 4, 0x0a, 0x02),
    (0x4084, 5, 0x02, 0x12),
    (0x651b, 6, 0x12, 0x0b),
    (0xf5e0, 7, 0x0b, 0x0e),
    (0xb441, 8, 0x0e, 0x08),
    (0x7630, 9, 0x08, 0x02),
    (0xd879, 10, 0x02, 0x0a),
    (0x35a9, 11, 0x0a, 0x07),
    (0x62fe, 12, 0x07, 0x07),
    (0x5b13, 13, 0x07, 0x0e),
    (0xd134, 14, 0x0e, 0x02),
    (0x0d03, 15, 0x02, 0x0e),
    (0xc493, 16, 0x0e, 0x08),
    (0xcbe6, 17, 0x08, 0x0e),
    (0xcae5, 18, 0x0e, 0x0e),
    (0x9ba8, 19, 0x0e, 0x0e),
    (0xaed5, 20, 0x0e, 0x0a),
    (0xa768, 21, 0x0a, 0x0e),
];

#[test]
fn nes_rng_replays_captured_rom_trace() {
    for (i, &(seed, spawn_count, spawn_id, expected)) in GOLDEN_TRACE.iter().enumerate() {
        let mut sim = NesRng {
            seed,
            spawn_count,
            spawn_id,
        };
        let picked = sim.next_tetromino();
        assert_eq!(
            picked, expected,
            "trace entry {i}: sim picked {picked:#04x}, ROM picked {expected:#04x}"
        );
        assert_eq!(
            sim.spawn_id, expected,
            "trace entry {i}: sim spawnID not updated to the picked piece"
        );
        assert_eq!(
            sim.spawn_count,
            spawn_count.wrapping_add(1),
            "trace entry {i}: sim spawnCount not incremented"
        );
    }
}
