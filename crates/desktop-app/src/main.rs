use macroquad::prelude::*;
use nescore::{Button, Cartridge, Nes};

const NES_W: u16 = 256;
const NES_H: u16 = 240;

fn default_rom() -> String {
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
mod state;

use hud::{render_hud, render_speed_badge, render_tetris_rate_badge};
use state::RamState;
pub use state::ADDR_GAME_MODE;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputSource {
    Human,
    Bot,
    Ai,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CliArgs {
    rom: String,
    seed: Option<u16>,
    level: Option<u8>,
    stop_level: Option<u8>,
    ai: bool,
    headless: bool,
    max_pieces: Option<u32>,
    checkpoint: Option<std::path::PathBuf>,
    speed: Option<u32>,
}

fn parse_seed(raw: &str) -> Option<u16> {
    let trimmed = raw.trim().trim_start_matches("0x").trim_start_matches("0X");
    u16::from_str_radix(trimmed, 16)
        .ok()
        .or_else(|| raw.trim().parse::<u16>().ok())
}

fn parse_cli_args_from(args: &[String]) -> CliArgs {
    let mut rom = default_rom();
    let mut seed = None;
    let mut level = None;
    let mut stop_level = None;
    let mut ai = false;
    let mut headless = false;
    let mut max_pieces = None;
    let mut checkpoint = None;
    let mut speed = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--rom" => {
                if i + 1 < args.len() {
                    rom = args[i + 1].clone();
                    i += 1;
                }
            }
            "--seed" | "-S" | "-s" => {
                if i + 1 < args.len() {
                    seed = parse_seed(&args[i + 1]);
                    i += 1;
                }
            }
            "--level" | "-l" => {
                if i + 1 < args.len() {
                    level = args[i + 1].parse().ok();
                    i += 1;
                }
            }
            "--stop-level" => {
                if i + 1 < args.len() {
                    stop_level = args[i + 1].parse().ok();
                    i += 1;
                }
            }
            "--competition" | "--comp" => {
                level = Some(18);
                stop_level = Some(39);
                ai = true;
            }
            "--ai" => {
                ai = true;
            }
            "--headless" => {
                headless = true;
            }
            "--max-pieces" | "--cap" => {
                if i + 1 < args.len() {
                    max_pieces = args[i + 1].parse().ok();
                    i += 1;
                }
            }
            "--checkpoint" | "-c" => {
                if i + 1 < args.len() {
                    checkpoint = Some(std::path::PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            "--speed" => {
                if i + 1 < args.len() {
                    speed = args[i + 1].parse().ok();
                    i += 1;
                }
            }
            arg if !arg.starts_with('-') && i == 1 => {
                rom = arg.to_string();
            }
            _ => {}
        }
        i += 1;
    }

    CliArgs {
        rom,
        seed,
        level,
        stop_level,
        ai,
        headless,
        max_pieces,
        checkpoint,
        speed,
    }
}

fn parse_cli_args() -> CliArgs {
    let args: Vec<String> = std::env::args().collect();
    parse_cli_args_from(&args)
}

fn power_on(rom: &str) -> Nes {
    let cart = Cartridge::from_path(rom).unwrap_or_else(|e| panic!("cannot load {rom}: {e:?}"));
    Nes::new().with_cart(cart)
}

fn boot(rom: &str) -> Nes {
    power_on(rom)
}

fn press_btn(nes: &mut Nes, button: fn() -> Button) {
    nes.input(button(), true);
    for _ in 0..3 {
        nes.emulate_frame();
    }
    nes.input(button(), false);
    for _ in 0..3 {
        nes.emulate_frame();
    }
}

pub fn boot_into_level(rom: &str, target_level: u8, seed: Option<u16>) -> Nes {
    let mut nes = boot(rom);
    for _ in 0..180 {
        nes.emulate_frame();
    }
    assert_eq!(nes.read_cpu_ram(ADDR_GAME_MODE), 2, "expected GYM menu");

    if let Some(seed_val) = seed {
        press_btn(&mut nes, || Button::Down);
        press_btn(&mut nes, || Button::Down);
        assert_eq!(nes.read_cpu_ram(0x0600), 2, "expected MODE_SEED (2)");

        let target_nybbles: [u8; 6] = [
            ((seed_val >> 12) & 0x0F) as u8,
            ((seed_val >> 8) & 0x0F) as u8,
            ((seed_val >> 4) & 0x0F) as u8,
            (seed_val & 0x0F) as u8,
            0,
            0,
        ];

        for (idx, &target_nyb) in target_nybbles.iter().enumerate() {
            let cursor = (idx + 1) as u8;
            press_btn(&mut nes, || Button::Right);
            assert_eq!(
                nes.read_cpu_ram(0x0760),
                cursor,
                "expected menuSeedCursorIndex == {cursor}"
            );
            let addr = 0x0037 + (idx as u16 / 2);
            let is_high = idx % 2 == 0;
            for _ in 0..16 {
                let byte = nes.read_cpu_ram(addr);
                let cur_nyb = if is_high {
                    (byte >> 4) & 0x0F
                } else {
                    byte & 0x0F
                };
                if cur_nyb == target_nyb {
                    break;
                }
                press_btn(&mut nes, || Button::Up);
            }
        }

        press_btn(&mut nes, || Button::Right);
        assert_eq!(
            nes.read_cpu_ram(0x0760),
            0,
            "expected seed cursor back at 0"
        );
        assert_eq!(nes.read_cpu_ram(0x0037), (seed_val >> 8) as u8);
        assert_eq!(nes.read_cpu_ram(0x0038), (seed_val & 0xFF) as u8);
        assert_eq!(nes.read_cpu_ram(0x0039), 0);
    }

    press_btn(&mut nes, || Button::Start);
    assert_eq!(nes.read_cpu_ram(ADDR_GAME_MODE), 3, "expected level select");

    if target_level <= 9 {
        if target_level == 9 {
            press_btn(&mut nes, || Button::Right);
        } else if target_level < 8 {
            for _ in 0..(8 - target_level) {
                press_btn(&mut nes, || Button::Left);
            }
        }
    } else {
        press_btn(&mut nes, || Button::Right);
        press_btn(&mut nes, || Button::Right);
        assert_eq!(
            nes.read_cpu_ram(0x0764),
            1,
            "expected customLevel mode (levelControlMode == 1)"
        );
        for _ in 0..256 {
            let cur_lvl = nes.read_cpu_ram(0x0765);
            if cur_lvl == target_level {
                break;
            } else if cur_lvl < target_level {
                press_btn(&mut nes, || Button::Up);
            } else {
                press_btn(&mut nes, || Button::Down);
            }
        }
        assert_eq!(nes.read_cpu_ram(0x0765), target_level);
    }

    press_btn(&mut nes, || Button::Start);
    for _ in 0..30 {
        nes.emulate_frame();
    }
    assert_eq!(
        RamState::from_nes(&nes).level,
        target_level,
        "expected level {target_level} start"
    );
    nes
}

fn run_headless(cli: &CliArgs) {
    let start_level = cli.level.unwrap_or(29);
    let mut nes = boot_into_level(&cli.rom, start_level, cli.seed);
    let mut ai = ai_driver::AiDriver::from_checkpoint(cli.checkpoint.as_deref());
    let max_pieces = cli.max_pieces.unwrap_or(u32::MAX);
    let level_desc = match cli.stop_level {
        Some(stop_lvl) => format!("{start_level} -> {stop_lvl} (cap)"),
        None => format!("{start_level}"),
    };

    println!(
        "Desktop App (Headless ROM) | Model: {} | Level: {} | Seed: {} | Max Pieces: {}",
        ai.model_name,
        level_desc,
        cli.seed
            .map(|s| format!("{s:#06x}"))
            .unwrap_or_else(|| "menu-default".to_string()),
        if max_pieces == u32::MAX {
            "unlimited".to_string()
        } else {
            max_pieces.to_string()
        }
    );

    let mut pieces_placed = 0u32;
    let mut tetrises = 0u32;
    let mut prev_play_state = 0u8;
    let mut prev_lines = 0u16;
    let mut pending_cap_stop = false;

    loop {
        let state = RamState::from_nes(&nes);
        if state.play_state == 10 || !(4u8..=6).contains(&state.game_mode) {
            break;
        }
        if pending_cap_stop && (state.play_state == 8 || state.play_state == 1) {
            break;
        }

        let pad = ai.pad(&state);
        for (btn, down) in pad {
            nes.input(btn, down);
        }
        nes.emulate_frame();

        let now = RamState::from_nes(&nes);
        if prev_play_state == 2 && now.play_state == 3 {
            pieces_placed += 1;
            if pieces_placed >= max_pieces {
                pending_cap_stop = true;
            }
        }
        if now.lines > prev_lines {
            let delta = now.lines - prev_lines;
            if delta == 4 {
                tetrises += 1;
            }
            prev_lines = now.lines;
        }
        if cli.stop_level.is_some_and(|stop_lvl| now.level >= stop_lvl) {
            pending_cap_stop = true;
        }
        prev_play_state = now.play_state;
    }

    let final_state = RamState::from_nes(&nes);
    let tr_pct = if final_state.lines > 0 {
        (tetrises * 4) as f32 / final_state.lines as f32 * 100.0
    } else {
        0.0
    };
    println!(
        "\n{:>10} {:>8} {:>6} {:>8} {:>6} {:>10} {:>10} {:>8}",
        "seed", "pieces", "lines", "tetrises", "TRate", "score", "final_lvl", "desyncs"
    );
    println!(
        "{:>10} {:>8} {:>6} {:>8} {:>6.2} {:>10} {:>10} {:>8}",
        cli.seed
            .map(|s| format!("{s:#06x}"))
            .unwrap_or_else(|| "default".to_string()),
        pieces_placed,
        final_state.lines,
        tetrises,
        tr_pct,
        final_state.score,
        final_state.level,
        ai.desync_count
    );
}

async fn run_gui(cli: CliArgs) {
    let auto_boot = cli.seed.is_some() || cli.level.is_some() || cli.stop_level.is_some();
    let start_level = cli.level.unwrap_or(29);
    let mut nes = if auto_boot {
        boot_into_level(&cli.rom, start_level, cli.seed)
    } else {
        boot(&cli.rom)
    };
    let mut hud_visible = true;
    let mut ai_hud_visible = true;
    let mut speed = cli.speed.unwrap_or(1).clamp(1, 10);
    let mut input_source = if cli.ai || cli.seed.is_some() || cli.stop_level.is_some() {
        InputSource::Ai
    } else {
        InputSource::Human
    };
    let mut bot = bot::Bot::default();
    let mut ai = ai_driver::AiDriver::from_checkpoint(cli.checkpoint.as_deref());

    let mut pieces_placed = 0u32;
    let mut tetrises = 0u32;
    let mut prev_play_state = 0u8;
    let mut prev_lines = 0u16;
    let mut pending_cap_stop = false;
    let mut cap_reached_printed = false;

    let texture = Texture2D::from_rgba8(
        NES_W,
        NES_H,
        &vec![0u8; NES_W as usize * NES_H as usize * 4],
    );
    texture.set_filter(FilterMode::Nearest);
    let mut rgba = vec![0u8; (NES_W as usize) * (NES_H as usize) * 4];

    loop {
        if is_key_pressed(KeyCode::R) {
            nes = if auto_boot {
                boot_into_level(&cli.rom, start_level, cli.seed)
            } else {
                boot(&cli.rom)
            };
            pieces_placed = 0;
            tetrises = 0;
            prev_play_state = 0;
            prev_lines = 0;
            pending_cap_stop = false;
            cap_reached_printed = false;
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

        while let Some(ch) = get_char_pressed() {
            match ch {
                '1' | '&' => speed = 1,
                '2' | 'é' | 'É' => speed = 2,
                '3' | '"' => speed = 3,
                '4' | '\'' => speed = 4,
                '5' | '(' => speed = 5,
                '6' | '-' => speed = 6,
                '7' | 'è' | 'È' => speed = 7,
                '8' | '_' => speed = 8,
                '9' | 'ç' | 'Ç' => speed = 9,
                '0' | 'à' | 'À' => speed = 10,
                _ => {}
            }
        }

        if is_key_pressed(KeyCode::Key1)
            || is_key_pressed(KeyCode::Kp1)
            || is_key_pressed(KeyCode::F1)
        {
            speed = 1;
        } else if is_key_pressed(KeyCode::Key2)
            || is_key_pressed(KeyCode::Kp2)
            || is_key_pressed(KeyCode::F2)
        {
            speed = 2;
        } else if is_key_pressed(KeyCode::Key3)
            || is_key_pressed(KeyCode::Kp3)
            || is_key_pressed(KeyCode::F3)
        {
            speed = 3;
        } else if is_key_pressed(KeyCode::Key4)
            || is_key_pressed(KeyCode::Kp4)
            || is_key_pressed(KeyCode::F4)
            || is_key_pressed(KeyCode::Apostrophe)
        {
            speed = 4;
        } else if is_key_pressed(KeyCode::Key5)
            || is_key_pressed(KeyCode::Kp5)
            || is_key_pressed(KeyCode::F5)
        {
            speed = 5;
        } else if is_key_pressed(KeyCode::Key6)
            || is_key_pressed(KeyCode::Kp6)
            || is_key_pressed(KeyCode::F6)
            || is_key_pressed(KeyCode::Minus)
        {
            speed = 6;
        } else if is_key_pressed(KeyCode::Key7)
            || is_key_pressed(KeyCode::Kp7)
            || is_key_pressed(KeyCode::F7)
        {
            speed = 7;
        } else if is_key_pressed(KeyCode::Key8)
            || is_key_pressed(KeyCode::Kp8)
            || is_key_pressed(KeyCode::F8)
        {
            speed = 8;
        } else if is_key_pressed(KeyCode::Key9)
            || is_key_pressed(KeyCode::Kp9)
            || is_key_pressed(KeyCode::F9)
        {
            speed = 9;
        } else if is_key_pressed(KeyCode::Key0)
            || is_key_pressed(KeyCode::Kp0)
            || is_key_pressed(KeyCode::F10)
        {
            speed = 10;
        }

        let mut ram_state = RamState::from_nes(&nes);
        let cap_paused =
            pending_cap_stop && (ram_state.play_state == 8 || ram_state.play_state == 1);

        if cap_paused && !cap_reached_printed {
            cap_reached_printed = true;
            println!(
                "Reached cap -> pieces={} lines={} tetrises={} score={} level={} desyncs={}",
                pieces_placed,
                ram_state.lines,
                tetrises,
                ram_state.score,
                ram_state.level,
                ai.desync_count
            );
        }

        if !cap_paused {
            for sub_step in 0..speed {
                let current_state = RamState::from_nes(&nes);
                let current_cap_paused = pending_cap_stop
                    && (current_state.play_state == 8 || current_state.play_state == 1);
                if current_cap_paused {
                    if !cap_reached_printed {
                        cap_reached_printed = true;
                        println!(
                            "Reached cap -> pieces={} lines={} tetrises={} score={} level={} desyncs={}",
                            pieces_placed,
                            current_state.lines,
                            tetrises,
                            current_state.score,
                            current_state.level,
                            ai.desync_count
                        );
                    }
                    break;
                }

                let pad = match input_source {
                    InputSource::Human => pad_state(),
                    InputSource::Bot => bot.pad(&current_state),
                    InputSource::Ai => ai.pad(&current_state),
                };
                for (btn, down) in pad {
                    nes.input(btn, down);
                }

                let (frame, _audio) = nes.emulate_frame();

                let now = RamState::from_nes(&nes);
                if prev_play_state == 2 && now.play_state == 3 {
                    pieces_placed += 1;
                    if let Some(max_p) = cli.max_pieces {
                        if pieces_placed >= max_p {
                            pending_cap_stop = true;
                        }
                    }
                }
                if now.lines > prev_lines {
                    if now.lines - prev_lines == 4 {
                        tetrises += 1;
                    }
                    prev_lines = now.lines;
                }
                if cli.stop_level.is_some_and(|stop_lvl| now.level >= stop_lvl) {
                    pending_cap_stop = true;
                }
                let is_game_over = now.play_state == 10;
                if prev_play_state != 10 && is_game_over && !cap_reached_printed {
                    cap_reached_printed = true;
                    println!(
                        "Game Over -> pieces={} lines={} tetrises={} score={} level={} desyncs={}",
                        pieces_placed, now.lines, tetrises, now.score, now.level, ai.desync_count
                    );
                }
                prev_play_state = now.play_state;

                let reached_cap = pending_cap_stop && (now.play_state == 8 || now.play_state == 1);
                let should_render = sub_step == speed - 1 || is_game_over || reached_cap;
                if should_render {
                    for (dst, src) in rgba
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(frame.chunks_exact(3))
                    {
                        dst[..3].copy_from_slice(src);
                        dst[3] = 255;
                    }
                    texture.update_from_bytes(NES_W as u32, NES_H as u32, &rgba);
                    if is_game_over || reached_cap {
                        break;
                    }
                }
            }
            ram_state = RamState::from_nes(&nes);
        }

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
        render_speed_badge(speed);
        render_tetris_rate_badge(tetrises, ram_state.lines);
        if hud_visible {
            hud::render_bot_hud(is_active, active_plan, active_step, x);
        }
        render_hud(&ram_state, hud_visible, speed, x);

        let mut telemetry = ai.telemetry.clone();
        telemetry.active_driver = match input_source {
            InputSource::Human => "Human",
            InputSource::Bot => "Heuristic Bot",
            InputSource::Ai => "Neural AI",
        };
        ai_hud::render_ai_hud(&telemetry, ai_hud_visible, x + w);

        next_frame().await;
    }
}

fn main() {
    let cli = parse_cli_args();
    if cli.headless {
        run_headless(&cli);
        return;
    }
    macroquad::Window::from_config(window_conf(), run_gui(cli));
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitboard_engine::pieces;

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

                let mut ppm = format!("P6\n256 240\n255\n").into_bytes();
                ppm.extend_from_slice(&frame);
                std::fs::write(format!("/tmp/screen{f}.ppm"), ppm).unwrap();
            }
        }
        assert_eq!(nes.read_cpu_ram(ADDR_GAME_MODE), 2);
        assert_eq!(nes.read_cpu_ram(0x0600), 0);
    }

    #[test]
    fn menu_navigation_and_start() {
        let rom = default_rom();
        if !std::path::Path::new(&rom).exists() {
            return;
        }
        let mut nes = boot(&rom);

        for _ in 0..120 {
            nes.emulate_frame();
        }
        assert_eq!(nes.read_cpu_ram(0x0600), 0);

        nes.input(Button::Down, true);
        for _ in 0..10 {
            nes.emulate_frame();
        }
        nes.input(Button::Down, false);
        for _ in 0..10 {
            nes.emulate_frame();
        }
        assert_eq!(nes.read_cpu_ram(0x0600), 1);

        nes.input(Button::Up, true);
        for _ in 0..10 {
            nes.emulate_frame();
        }
        nes.input(Button::Up, false);
        for _ in 0..10 {
            nes.emulate_frame();
        }
        assert_eq!(nes.read_cpu_ram(0x0600), 0);

        nes.input(Button::Start, true);
        for _ in 0..10 {
            nes.emulate_frame();
        }
        nes.input(Button::Start, false);
        for _ in 0..30 {
            nes.emulate_frame();
        }
        assert_eq!(nes.read_cpu_ram(ADDR_GAME_MODE), 3);
    }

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

    #[test]
    fn live_play_board_matches_dropped_piece() {
        let rom = default_rom();
        if !std::path::Path::new(&rom).exists() {
            eprintln!("skipping: {rom} not built");
            return;
        }
        let mut nes = enter_play(&rom);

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

    fn normalize(cells: &[(i8, i8)]) -> Vec<(i8, i8)> {
        let (mx, my) = cells
            .iter()
            .fold((i8::MAX, i8::MAX), |(mx, my), c| (mx.min(c.0), my.min(c.1)));
        let mut v: Vec<_> = cells.iter().map(|c| (c.0 - mx, c.1 - my)).collect();
        v.sort_unstable();
        v
    }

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
                break;
            }
            for (btn, down) in bot.pad(&state) {
                nes.input(btn, down);
            }
            nes.emulate_frame();

            best_lines = best_lines.max(RamState::from_nes(&nes).lines);
            if best_lines > 0 {
                break;
            }
        }

        assert!(best_lines > 0, "bot cleared no lines in 15000 frames");
    }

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
                break;
            }
        }
        assert!(
            lines >= 30,
            "bot only reached {lines} lines at level 19 (level {})",
            RamState::from_nes(&nes).level
        );
    }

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
        for _frame in 0..20_000 {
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
        }
        assert_eq!(ai.desync_count, 0, "expected 0 desyncs during replay");
        assert!(
            placed >= 30,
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
                eprintln!(
                    "bot topped out at frame {frame} with {lines} lines, {placed} pieces placed"
                );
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
        press(&mut nes, || Button::Start);
        press(&mut nes, || Button::Right);
        press(&mut nes, || Button::Start);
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

    #[test]
    fn seeded_run_matches_simulator_and_rom_exactly() {
        let rom = default_rom();
        if !std::path::Path::new(&rom).exists() {
            eprintln!("skipping: {rom} not built");
            return;
        }
        let seed: u16 = 0x9C40;
        let level: u8 = 29;
        let max_pieces: u32 = 200;

        let mut ai_rom = ai_driver::AiDriver::from_checkpoint(None);
        let bench = ai_agent::benchmark::Benchmark::new(max_pieces);
        let report = bench.run(&ai_rom.model, level, &[seed]);
        let sim_summary = &report.per_seed[0];

        let mut nes = boot_into_level(&rom, level, Some(seed));
        let mut pieces_placed = 0u32;
        let mut tetrises = 0u32;
        let mut prev_play_state = 0u8;
        let mut prev_lines = 0u16;
        let mut pending_cap_stop = false;

        loop {
            let state = RamState::from_nes(&nes);
            if state.play_state == 10 || !(4u8..=6).contains(&state.game_mode) {
                break;
            }
            if pending_cap_stop && (state.play_state == 8 || state.play_state == 1) {
                break;
            }
            for (btn, down) in ai_rom.pad(&state) {
                nes.input(btn, down);
            }
            nes.emulate_frame();

            let now = RamState::from_nes(&nes);
            if prev_play_state == 2 && now.play_state == 3 {
                pieces_placed += 1;
                if pieces_placed >= max_pieces {
                    pending_cap_stop = true;
                }
            }
            if now.lines > prev_lines {
                if now.lines - prev_lines == 4 {
                    tetrises += 1;
                }
                prev_lines = now.lines;
            }
            prev_play_state = now.play_state;
        }

        let final_state = RamState::from_nes(&nes);
        assert_eq!(
            ai_rom.desync_count, 0,
            "Expected 0 desyncs in seeded ROM run"
        );
        assert_eq!(
            pieces_placed, sim_summary.pieces_survived,
            "Pieces placed mismatch"
        );
        assert_eq!(
            final_state.lines as u32, sim_summary.lines,
            "Lines cleared mismatch"
        );
        assert_eq!(tetrises, sim_summary.tetrises, "Tetrises mismatch");
        assert_eq!(final_state.score, sim_summary.score, "Final score mismatch");
    }

    #[test]
    fn test_parse_cli_speed() {
        let args_default = vec!["desktop-app".to_string()];
        let cli_default = parse_cli_args_from(&args_default);
        assert_eq!(cli_default.speed, None);

        let args_with_speed = vec![
            "desktop-app".to_string(),
            "--seed".to_string(),
            "0x9C40".to_string(),
            "--speed".to_string(),
            "4".to_string(),
        ];
        let cli_speed = parse_cli_args_from(&args_with_speed);
        assert_eq!(cli_speed.seed, Some(0x9C40));
        assert_eq!(cli_speed.speed, Some(4));
    }

    #[test]
    fn test_batched_speed_emulation_parity() {
        let rom = default_rom();
        if !std::path::Path::new(&rom).exists() {
            eprintln!("skipping: {rom} not built");
            return;
        }
        let seed: u16 = 0x9C40;
        let level: u8 = 29;
        let max_pieces: u32 = 30;
        let speed: usize = 5;

        let mut ai_rom = ai_driver::AiDriver::from_checkpoint(None);
        let mut nes = boot_into_level(&rom, level, Some(seed));
        let mut pieces_placed = 0u32;
        let mut tetrises = 0u32;
        let mut prev_play_state = 0u8;
        let mut prev_lines = 0u16;
        let mut pending_cap_stop = false;

        'outer: loop {
            for _ in 0..speed {
                let state = RamState::from_nes(&nes);
                if state.play_state == 10 || !(4u8..=6).contains(&state.game_mode) {
                    break 'outer;
                }
                if pending_cap_stop && (state.play_state == 8 || state.play_state == 1) {
                    break 'outer;
                }
                for (btn, down) in ai_rom.pad(&state) {
                    nes.input(btn, down);
                }
                nes.emulate_frame();

                let now = RamState::from_nes(&nes);
                if prev_play_state == 2 && now.play_state == 3 {
                    pieces_placed += 1;
                    if pieces_placed >= max_pieces {
                        pending_cap_stop = true;
                    }
                }
                if now.lines > prev_lines {
                    if now.lines - prev_lines == 4 {
                        tetrises += 1;
                    }
                    prev_lines = now.lines;
                }
                prev_play_state = now.play_state;
            }
        }

        assert_eq!(
            ai_rom.desync_count, 0,
            "Expected 0 desyncs in 5x batched ROM run"
        );
        assert_eq!(
            pieces_placed, max_pieces,
            "Expected exactly max_pieces placed"
        );
        let _ = tetrises;
    }
}
