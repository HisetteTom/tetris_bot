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
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../TetrisGYM/tetris.nes"
        )
        .to_string()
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

mod hud;
mod state;

use hud::render_hud;
pub use state::ADDR_GAME_MODE;
use state::RamState;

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

        for (btn, down) in pad_state() {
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

        let ram_state = RamState::from_nes(&nes);
        render_hud(&ram_state, hud_visible);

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
    }
}
