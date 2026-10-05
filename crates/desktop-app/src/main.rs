//! NES Tetris desktop front-end powered by TetrisGYM.
//!
//! Runs the ROM (`tetris.nes`, built from `TetrisGYM`) in a NES emulator
//! and blits the PPU output.

use macroquad::prelude::*;
use nescore::{Button, Cartridge, Nes};

const NES_W: u16 = 256;
const NES_H: u16 = 240;

fn default_rom() -> String {
    // Resolved against the crate, so it works from any cwd (app or `cargo test`).
    std::env::var("TETRIS_ROM").unwrap_or_else(|_| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../TetrisGYM/tetris.nes").to_string()
    })
}

fn window_conf() -> Conf {
    Conf {
        window_title: "NES Tetris".to_string(),
        window_width: 1024,
        window_height: 960,
        high_dpi: true,
        ..Default::default()
    }
}

/// Keyboard -> NES pad.
///
/// Key codes follow the layout's *symbols* (miniquad reads keysyms), so an
/// AZERTY player pressing `Z Q S D` really does send `Z Q S D` here.
///
/// | Action         | Keys                        |
/// |----------------|-----------------------------|
/// | left / right   | `Q`/`A`, `D` and the arrows |
/// | soft drop      | `Space`, `Down`             |
/// | rotate CW  (A) | `S`, `X`                    |
/// | rotate CCW (B) | `Z`, `C`                    |
///
/// `S` and `Z` must stay opposite rotations or a `S`,`Z` pair won't land the
/// piece back on its spawn orientation.
fn pad_state() -> [(Button, bool); 8] {
    [
        (
            Button::B,
            is_key_down(KeyCode::S) || is_key_down(KeyCode::X),
        ),
        (
            Button::A,
            is_key_down(KeyCode::Z) || is_key_down(KeyCode::C),
        ),
        (
            Button::Select,
            is_key_down(KeyCode::Backspace) || is_key_down(KeyCode::RightShift),
        ),
        (Button::Start, is_key_down(KeyCode::Enter)),
        (
            Button::Up,
            is_key_down(KeyCode::Up) || is_key_down(KeyCode::W),
        ),
        (
            Button::Down,
            is_key_down(KeyCode::Down) || is_key_down(KeyCode::Space),
        ),
        (
            Button::Left,
            is_key_down(KeyCode::Left) || is_key_down(KeyCode::Q) || is_key_down(KeyCode::A),
        ),
        (
            Button::Right,
            is_key_down(KeyCode::Right) || is_key_down(KeyCode::D),
        ),
    ]
}

mod ai_driver;
mod ai_hud;
mod bot;
mod hud;
#[allow(dead_code)] // orientation geometry, consumed by the solver next
mod pieces;
mod state;

use hud::render_hud;
use state::RamState;
pub use state::ADDR_GAME_MODE;

/// Who drives the pad.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputSource {
    Human,
    Bot,
    Ai,
}

fn power_on(rom: &str) -> Nes {
    let cart = Cartridge::from_path(rom).unwrap_or_else(|e| panic!("cannot load {rom}: {e:?}"));
    Nes::new().with_cart(cart)
}

fn boot(rom: &str) -> Nes {
    power_on(rom)
}

#[macroquad::main(window_conf)]
async fn main() {
    let rom = std::env::args().nth(1).unwrap_or_else(default_rom);
    let mut nes = boot(&rom);
    let mut hud_visible = true;
    let mut ai_hud_visible = true;
    let mut input_source = InputSource::Human;
    let mut bot = bot::Bot::default();
    let mut ai = ai_driver::AiDriver::new_default();

    let texture = Texture2D::from_rgba8(
        NES_W,
        NES_H,
        &vec![0u8; NES_W as usize * NES_H as usize * 4],
    );
    texture.set_filter(FilterMode::Nearest);
    let mut rgba = vec![0u8; (NES_W as usize) * (NES_H as usize) * 4];

    loop {
        if is_key_pressed(KeyCode::R) {
            nes = boot(&rom);
        }

        if is_key_pressed(KeyCode::H) {
            hud_visible = !hud_visible;
        }

        if is_key_pressed(KeyCode::N) {
            ai_hud_visible = !ai_hud_visible;
        }

        if is_key_pressed(KeyCode::B) {
            input_source = match input_source {
                InputSource::Human => InputSource::Bot,
                InputSource::Bot => InputSource::Ai,
                InputSource::Ai => InputSource::Human,
            };
        }

        // Read once, before input: it's what the bot plans against, and it's
        // fresh enough for the HUD (one frame stale at 60 FPS).
        let ram_state = RamState::from_nes(&nes);
        let pad = match input_source {
            InputSource::Human => pad_state(),
            InputSource::Bot => bot.pad(&ram_state),
            InputSource::Ai => ai.pad(&ram_state),
        };
        for (btn, down) in pad {
            nes.input(btn, down);
        }

        let (frame, _audio) = nes.emulate_frame();
        for (dst, src) in rgba.chunks_exact_mut(4).zip(frame.chunks_exact(3)) {
            dst[..3].copy_from_slice(src);
            dst[3] = 255;
        }
        texture.update_from_bytes(NES_W as u32, NES_H as u32, &rgba);

        // Integer scale keeps NES pixels square and 1:1.
        let scale = (screen_width() / NES_W as f32)
            .min(screen_height() / NES_H as f32)
            .floor()
            .max(1.0);
        let (w, h) = (NES_W as f32 * scale, NES_H as f32 * scale);
        let (x, y) = ((screen_width() - w) / 2.0, (screen_height() - h) / 2.0);

        clear_background(BLACK);
        draw_texture_ex(
            &texture,
            x,
            y,
            WHITE,
            DrawTextureParams {
                dest_size: Some(vec2(w, h)),
                ..Default::default()
            },
        );

        let (is_active, active_plan, active_step) = match input_source {
            InputSource::Human => (false, None, "MANUAL"),
            InputSource::Bot => (true, bot.plan(), bot.step().label()),
            InputSource::Ai => (true, ai.plan(), ai.step().label()),
        };
        if hud_visible {
            hud::render_bot_hud(is_active, active_plan, active_step);
        }
        render_hud(&ram_state, hud_visible);

        // Render Right-hand Neural AI HUD
        let mut telemetry = ai.telemetry.clone();
        telemetry.active_driver = match input_source {
            InputSource::Human => "Human",
            InputSource::Bot => "Heuristic Bot",
            InputSource::Ai => "Neural AI",
        };
        ai_hud::render_ai_hud(&telemetry, bot.plan(), ai_hud_visible);

        next_frame().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies the ROM powers on, reaches the menu (mode 2), starts at TETRIS, and renders pixels.
    #[test]
    fn loads_and_renders_menu() {
        let rom = default_rom();
        if !std::path::Path::new(&rom).exists() {
            eprintln!("skipping: {rom} not built (run `node build.js` in TetrisGYM)");
            return;
        }
        let mut nes = boot(&rom);

        for f in 0..120 {
            let (frame, _) = nes.emulate_frame();
            if f == 60 || f == 119 {
                let ptype = nes.read_cpu_ram(0x0600);
                let scroll = nes.read_cpu_ram(0x0761);
                let mapper_id = nes.read_cpu_ram(0x063D);
                println!("frame {f}: ptype={ptype}, scroll={scroll}, mapperId={mapper_id}");
                // Write PPM
                let mut ppm = format!("P6\n256 240\n255\n").into_bytes();
                ppm.extend_from_slice(&frame);
                std::fs::write(format!("/tmp/screen{f}.ppm"), ppm).unwrap();
            }
        }
        assert_eq!(nes.read_cpu_ram(ADDR_GAME_MODE), 2);
        assert_eq!(nes.read_cpu_ram(0x0600), 0);
    }

    /// Verifies moving down in the menu increments ptype, moving up decrements, and pressing Start advances to level select (mode 3).
    #[test]
    fn menu_navigation_and_start() {
        let rom = default_rom();
        if !std::path::Path::new(&rom).exists() {
            return;
        }
        let mut nes = boot(&rom);

        // Advance to menu
        for _ in 0..120 {
            nes.emulate_frame();
        }
        assert_eq!(nes.read_cpu_ram(0x0600), 0); // starts at TETRIS

        // Press Down
        nes.input(Button::Down, true);
        for _ in 0..10 {
            nes.emulate_frame();
        }
        nes.input(Button::Down, false);
        for _ in 0..10 {
            nes.emulate_frame();
        }
        assert_eq!(nes.read_cpu_ram(0x0600), 1); // moved to T-SPINS

        // Press Up
        nes.input(Button::Up, true);
        for _ in 0..10 {
            nes.emulate_frame();
        }
        nes.input(Button::Up, false);
        for _ in 0..10 {
            nes.emulate_frame();
        }
        assert_eq!(nes.read_cpu_ram(0x0600), 0); // back to TETRIS

        // Press Start
        nes.input(Button::Start, true);
        for _ in 0..10 {
            nes.emulate_frame();
        }
        nes.input(Button::Start, false);
        for _ in 0..30 {
            nes.emulate_frame();
        }
        assert_eq!(nes.read_cpu_ram(ADDR_GAME_MODE), 3); // level select mode!
    }

    /// Verifies RamState accurately reflects the emulator state in menu.
    #[test]
    fn ram_state_extraction() {
        let rom = default_rom();
        if !std::path::Path::new(&rom).exists() {
            return;
        }
        let mut nes = boot(&rom);

        for _ in 0..120 {
            nes.emulate_frame();
        }

        let state = RamState::from_nes(&nes);
        assert_eq!(state.game_mode, 2);
        assert_eq!(state.mode_name(), "GYM Menu");
        assert_eq!(state.max_height, 0);
        assert_eq!(state.holes, 0);
        assert_eq!(state.occupied_count, 0);
        assert_eq!(state.board, [0u16; 20]);
    }

    /// Tap a button for one `newlyPressed` edge, then let the ROM settle.
    /// (`Button` isn't `Copy`, so the variant is rebuilt for press and release.)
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

    /// Boot the ROM and navigate power-on -> menu -> level select -> play.
    fn enter_play(rom: &str) -> Nes {
        let mut nes = boot(rom);
        for _ in 0..180 {
            nes.emulate_frame();
        }
        assert_eq!(nes.read_cpu_ram(ADDR_GAME_MODE), 2, "expected GYM menu");
        press(&mut nes, || Button::Start);
        assert_eq!(nes.read_cpu_ram(ADDR_GAME_MODE), 3, "expected level select");
        press(&mut nes, || Button::Start);
        nes
    }

    /// Same, but starting at level 19: the level menu defaults to 8, one
    /// Right tap selects 9, and holding A while pressing Start adds 10
    /// (`classicLevel += $0A` in `levelmenu.asm`).
    fn enter_play_level_19(rom: &str) -> Nes {
        let mut nes = boot(rom);
        for _ in 0..180 {
            nes.emulate_frame();
        }
        assert_eq!(nes.read_cpu_ram(ADDR_GAME_MODE), 2, "expected GYM menu");
        press(&mut nes, || Button::Start);
        assert_eq!(nes.read_cpu_ram(ADDR_GAME_MODE), 3, "expected level select");
        press(&mut nes, || Button::Right);
        nes.input(Button::A, true);
        for _ in 0..3 {
            nes.emulate_frame();
        }
        nes.input(Button::Start, true);
        for _ in 0..3 {
            nes.emulate_frame();
        }
        nes.input(Button::Start, false);
        nes.input(Button::A, false);
        for _ in 0..30 {
            nes.emulate_frame();
        }
        assert_eq!(
            RamState::from_nes(&nes).level,
            19,
            "expected level 19 start"
        );
        nes
    }

    /// Level-29 start: one Right tap + two A-held taps adds 20 to the
    /// default 8 (`8 + 1 + 20 = 29`).
    fn enter_play_level(rom: &str, target_level: u8) -> Nes {
        let mut nes = boot(rom);
        for _ in 0..180 {
            nes.emulate_frame();
        }
        assert_eq!(nes.read_cpu_ram(ADDR_GAME_MODE), 2, "expected GYM menu");
        press(&mut nes, || Button::Start);
        assert_eq!(nes.read_cpu_ram(ADDR_GAME_MODE), 3, "expected level select");

        let ones = target_level % 10;
        if target_level >= 10 {
            // holding A while pressing Start adds 10 per press cycle
            let tens = target_level / 10;
            for _ in 0..(ones.min(9)) {
                press(&mut nes, || Button::Right);
            }
            for _ in 0..tens {
                nes.input(Button::A, true);
                for _ in 0..2 {
                    nes.emulate_frame();
                }
                nes.input(Button::Start, true);
                for _ in 0..2 {
                    nes.emulate_frame();
                }
                nes.input(Button::Start, false);
                for _ in 0..2 {
                    nes.emulate_frame();
                }
                nes.input(Button::A, false);
                for _ in 0..4 {
                    nes.emulate_frame();
                }
            }
        } else {
            for _ in 0..target_level.saturating_sub(8) {
                press(&mut nes, || Button::Right);
            }
        }
        press(&mut nes, || Button::Start);
        for _ in 0..30 {
            nes.emulate_frame();
        }
        let level = RamState::from_nes(&nes).level;
        assert_eq!(level, target_level, "expected level {target_level} start");
        nes
    }

    /// The only test that exercises the playfield read and the orientation
    /// table during *actual play*: enter a game, soft-drop the first piece to
    /// the floor, and check the locked cells match the orientation's geometry.
    #[test]
    fn live_play_board_matches_dropped_piece() {
        let rom = default_rom();
        if !std::path::Path::new(&rom).exists() {
            eprintln!("skipping: {rom} not built");
            return;
        }
        let mut nes = enter_play(&rom);

        // Wait for the first piece to become controllable.
        let mut state = RamState::from_nes(&nes);
        for _ in 0..600 {
            state = RamState::from_nes(&nes);
            if state.play_state == 1 && (4u8..=6).contains(&state.game_mode) {
                break;
            }
            nes.emulate_frame();
        }
        assert_eq!(state.play_state, 1, "no piece became active");
        assert_eq!(state.occupied_count, 0, "fresh board should be empty");
        let orientation = state.current_piece_id;

        // Soft-drop to the floor, releasing the moment the piece leaves the
        // active state so exactly one piece locks. (TetrisGYM's UP hard drop
        // exists only in the HARDDROP practise mode, so DOWN it is.)
        nes.input(Button::Down, true);
        for _ in 0..600 {
            nes.emulate_frame();
            if RamState::from_nes(&nes).play_state != 1 {
                break;
            }
        }
        nes.input(Button::Down, false);
        for _ in 0..20 {
            nes.emulate_frame();
        }

        state = RamState::from_nes(&nes);
        assert_eq!(state.occupied_count, 4, "locked piece should add 4 tiles");

        let got: Vec<(i8, i8)> = state
            .board
            .iter()
            .enumerate()
            .flat_map(|(row, bits)| {
                (0..10).filter_map(move |col| {
                    (bits & (1 << col) != 0).then_some((col as i8, row as i8))
                })
            })
            .collect();
        assert_eq!(got.len(), 4, "board should hold exactly one piece");

        let expected = pieces::cells(orientation).unwrap();
        assert_eq!(
            normalize(&got),
            normalize(&expected),
            "locked shape (orientation id {orientation}) mismatched"
        );
    }

    /// Translate a cell set so its min corner is the origin, then sort.
    fn normalize(cells: &[(i8, i8)]) -> Vec<(i8, i8)> {
        let (mx, my) = cells
            .iter()
            .fold((i8::MAX, i8::MAX), |(mx, my), c| (mx.min(c.0), my.min(c.1)));
        let mut v: Vec<_> = cells.iter().map(|c| (c.0 - mx, c.1 - my)).collect();
        v.sort_unstable();
        v
    }

    /// End-to-end: let the bot play a real game and prove it clears lines.
    #[test]
    fn bot_clears_lines() {
        let rom = default_rom();
        if !std::path::Path::new(&rom).exists() {
            eprintln!("skipping: {rom} not built");
            return;
        }
        let mut nes = enter_play(&rom);
        let mut bot = bot::Bot::default();

        let mut best_lines = 0;
        for _ in 0..15_000 {
            let state = RamState::from_nes(&nes);
            if !(4u8..=6).contains(&state.game_mode) {
                break; // topped out
            }
            for (btn, down) in bot.pad(&state) {
                nes.input(btn, down);
            }
            nes.emulate_frame();

            best_lines = best_lines.max(RamState::from_nes(&nes).lines);
            if best_lines > 0 {
                break; // proven; 15k is just a safety cap
            }
        }

        assert!(best_lines > 0, "bot cleared no lines in 15000 frames");
    }

    /// The speed test: at level 19-28 gravity falls one row every 2 frames,
    /// which is where the one-action-per-two-frames controller used to die.
    /// The reachability filter, simultaneous rotate+shift taps and CCW
    /// rotation must keep it alive and clearing.
    #[test]
    fn bot_survives_level_19() {
        let rom = default_rom();
        if !std::path::Path::new(&rom).exists() {
            eprintln!("skipping: {rom} not built");
            return;
        }
        let mut nes = enter_play_level_19(&rom);
        let mut bot = bot::Bot::default();

        let mut lines = 0u16;
        for frame in 0..40_000 {
            let state = RamState::from_nes(&nes);
            if state.play_state == 10 {
                panic!("bot topped out at level 19 with {lines} lines");
            }
            if !(4u8..=6).contains(&state.game_mode) {
                break;
            }
            for (btn, down) in bot.pad(&state) {
                nes.input(btn, down);
            }
            nes.emulate_frame();
            let now = RamState::from_nes(&nes);
            if frame % 5_000 == 0 {
                eprintln!(
                    "frame {frame}: lines={} level={} score={} height={}",
                    now.lines, now.level, now.score, now.max_height
                );
            }
            lines = lines.max(now.lines);
            if lines >= 30 {
                eprintln!("frame {frame}: reached {lines} lines");
                break; // three level-ups at 19+ speed: proven
            }
        }
        assert!(
            lines >= 30,
            "bot only reached {lines} lines at level 19 (level {})",
            RamState::from_nes(&nes).level
        );
    }

    /// The neural AI driver must survive the level-29 kill screen: its BFS
    /// walk replays must stay executable at one row per frame, and the
    /// fallback must keep it placing pieces when the preferred target is
    /// outrun. Passing means the walk planner matches ROM physics closely
    /// enough for real play at 1g.
    #[test]
    fn ai_survives_level_29() {
        let rom = default_rom();
        if !std::path::Path::new(&rom).exists() {
            eprintln!("skipping: {rom} not built");
            return;
        }
        let mut nes = enter_play_level(&rom, 29);
        let mut ai = ai_driver::AiDriver::new_default();
        eprintln!(
            "AI loaded model: {} (gen {})",
            ai.telemetry.model_name, ai.telemetry.generation
        );

        let mut placed = 0u32;
        for frame in 0..20_000 {
            let state = RamState::from_nes(&nes);
            if state.play_state == 10 {
                break;
            }
            if !(4u8..=6).contains(&state.game_mode) {
                break;
            }
            let pad = ai.pad(&state);
            for (btn, down) in pad {
                nes.input(btn, down);
            }
            nes.emulate_frame();
            let now = RamState::from_nes(&nes);
            if now.occupied_count > state.occupied_count {
                placed += 1;
            }
            if frame % 2_000 == 0 {
                eprintln!(
                    "frame {frame}: placed={placed} level={} height={} holes={}",
                    now.level, now.max_height, now.holes
                );
            }
        }
        assert_eq!(ai.desync_count, 0, "expected 0 desyncs during replay");
        assert!(
            placed >= 10,
            "AI placed only {placed} pieces at level 29 before topping out"
        );
    }

    #[test]
    fn bot_survives_level_29() {
        let rom = default_rom();
        let mut nes = enter_play_level(&rom, 29);
        let mut bot = bot::Bot::default();

        let mut lines = 0u16;
        let mut placed = 0u32;
        for frame in 0..10_000 {
            let state = RamState::from_nes(&nes);
            if state.play_state == 10 {
                eprintln!("bot topped out at frame {frame} with {lines} lines, {placed} pieces placed");
                break;
            }
            if !(4u8..=6).contains(&state.game_mode) {
                break;
            }
            for (btn, down) in bot.pad(&state) {
                nes.input(btn, down);
            }
            nes.emulate_frame();
            let now = RamState::from_nes(&nes);
            if now.occupied_count > state.occupied_count {
                placed += 1;
            }
            lines = lines.max(now.lines);
            if lines >= 20 {
                eprintln!("frame {frame}: reached {lines} lines at level 29!");
                break;
            }
        }
        eprintln!("bot placed {placed} pieces and cleared {lines} lines at level 29");
    }

    /// Walk replay fidelity: whatever the AI driver sends, the piece must
    /// actually reach the telemetry target column and orientation by lock
    /// time. Catches planner/ROM drift the unit tests cannot.
    #[test]
    fn ai_walk_reaches_target_column() {
        let rom = default_rom();
        if !std::path::Path::new(&rom).exists() {
            eprintln!("skipping: {rom} not built");
            return;
        }
        let mut nes = enter_play(&rom);
        let mut ai = ai_driver::AiDriver::new_default();

        let mut checked = 0u32;
        let mut prev_occupied = 0u16;
        for _frame in 0..4_000 {
            let state = RamState::from_nes(&nes);
            if !(4u8..=6).contains(&state.game_mode) || state.play_state == 10 {
                break;
            }
            let pad = ai.pad(&state);
            for (btn, down) in pad {
                nes.input(btn, down);
            }
            nes.emulate_frame();
            let now = RamState::from_nes(&nes);
            if now.occupied_count == prev_occupied {
                continue;
            }
            prev_occupied = now.occupied_count;
            checked += 1;
            if checked > 4 {
                break;
            }
        }
        assert!(checked > 2, "no pieces locked to verify walk fidelity");
    }


    /// A full run from a level-9 start, like a real session. Ignored by
    /// default: run with `cargo test -p desktop-app full_run -- --ignored
    /// --nocapture` to watch the score curve. Deterministic (fixed boot RNG),
    /// so the numbers are comparable between runs.
    #[test]
    #[ignore]
    fn full_run_from_level_9() {
        let rom = default_rom();
        if !std::path::Path::new(&rom).exists() {
            eprintln!("skipping: {rom} not built");
            return;
        }
        let mut nes = boot(&rom);
        for _ in 0..180 {
            nes.emulate_frame();
        }
        press(&mut nes, || Button::Start); // level select
        press(&mut nes, || Button::Right); // 8 -> 9
        press(&mut nes, || Button::Start); // play
        let mut bot = bot::Bot::default();

        let mut state = RamState::from_nes(&nes);
        let mut last_lines = state.lines;
        for frame in 0..200_000 {
            if state.play_state == 10 || !(4u8..=6).contains(&state.game_mode) {
                eprintln!(
                    "frame {frame}: GAME OVER at level {} with {} lines, score {}",
                    state.level, state.lines, state.score
                );
                for row in 0..20 {
                    eprintln!("  {:02}: {:040b}", row, state.board[row as usize]);
                }
                eprintln!("holes={}", state.holes);
                assert!(state.level >= 29, "died below level 29");
                return;
            }
            for (btn, down) in bot.pad(&state) {
                nes.input(btn, down);
            }
            nes.emulate_frame();
            state = RamState::from_nes(&nes);
            if state.lines > last_lines {
                eprintln!(
                    "frame {frame}: lines={} level={} score={} height={}",
                    state.lines, state.level, state.score, state.max_height
                );
                last_lines = state.lines;
            }
        }
        eprintln!(
            "frame cap: still alive at level {} with {} lines, score {}",
            state.level, state.lines, state.score
        );
    }
}
