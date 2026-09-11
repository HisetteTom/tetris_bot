//! 1:1 NES Tetris (1989) desktop front-end.
//!
//! Runs the real ROM (`tetris.nes`, built byte-exact from `TetrisNESDisasm`)
//! in a NES emulator and blits the PPU output. Everything is 1:1 by
//! construction: title screen, legal screen, game-type menu, level select,
//! HUD, scoring, RNG, DAS, game-over curtain, music tempo.

use macroquad::prelude::*;
use nescore::{Button, Cartridge, Nes};

const NES_W: u16 = 256;
const NES_H: u16 = 240;

fn default_rom() -> String {
    // Resolved against the crate, so it works from any cwd (app or `cargo test`).
    std::env::var("TETRIS_ROM").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../TetrisNESDisasm/tetris.nes"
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
        (Button::Up, is_key_down(KeyCode::Up)),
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

/// `gameMode` in the one-player build (`tetris-ram.asm`): 0 legal, 1 title,
/// 2 type menu, 3 level menu, 4 play, 5 demo, 6 start demo.
const ADDR_GAME_MODE: u16 = 0x00C0;

/// Screen to jump to on power-on, skipping the Nintendo legal screen.
/// `1` = title screen, `3` = straight to the level/music menu (loses the
/// A-TYPE/B-TYPE choice). `0` = don't skip.
const BOOT_SCREEN: u8 = 1;

fn power_on(rom: &str) -> Nes {
    let cart = Cartridge::from_path(rom).unwrap_or_else(|e| panic!("cannot load {rom}: {e:?}"));
    Nes::new().with_cart(cart)
}

/// Emulates past the legal screen without ever drawing it — the game's own code
/// still walks there, we just don't show the frames.
///
/// The legal/title/type screens all advance on a *newly pressed* Start, so tap
/// instead of hold.
fn fast_boot(nes: &mut Nes) {
    if BOOT_SCREEN == 0 {
        return;
    }
    for frame in 0..1_000 {
        if nes.read_cpu_ram(ADDR_GAME_MODE) == BOOT_SCREEN {
            return;
        }
        nes.input(Button::Start, frame % 8 < 2);
        nes.emulate_frame();
    }
    eprintln!("warning: never reached gameMode {BOOT_SCREEN} on boot");
}

fn boot(rom: &str) -> Nes {
    let mut nes = power_on(rom);
    fast_boot(&mut nes);
    nes
}

#[macroquad::main(window_conf)]
async fn main() {
    let rom = std::env::args().nth(1).unwrap_or_else(default_rom);
    let mut nes = boot(&rom);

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

        next_frame().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The legal screen must be gone on power-on and the target screen lit.
    #[test]
    fn skips_legal_screen() {
        let rom = default_rom();
        if !std::path::Path::new(&rom).exists() {
            eprintln!("skipping: {rom} not built (run `make` in TetrisNESDisasm)");
            return;
        }
        let mut nes = boot(&rom);
        assert_eq!(nes.read_cpu_ram(ADDR_GAME_MODE), BOOT_SCREEN);

        let mut frame = Vec::new();
        for _ in 0..10 {
            let (f, _) = nes.emulate_frame();
            frame = f.to_vec();
        }
        let lit = frame.chunks_exact(3).filter(|p| *p != [0, 0, 0]).count();
        assert!(lit > 1_000, "blank frame from {rom}: {lit} lit pixels");
    }
}
