//! In-game HUD overlay using the Catppuccin Macchiato color scheme with Peach accent.
//! Scaled for high visibility with crisp typography, high contrast, and visual meters.

use macroquad::prelude::*;
use crate::state::RamState;

pub mod palette {
    use macroquad::color::Color;

    pub const BASE: Color = Color::new(0.118, 0.125, 0.188, 0.97);     // #1e2030 Mantle
    pub const SURFACE0: Color = Color::new(0.212, 0.227, 0.310, 1.0); // #363a4f
    pub const SURFACE1: Color = Color::new(0.286, 0.302, 0.392, 1.0); // #494d64
    pub const TEXT: Color = Color::new(0.850, 0.880, 0.980, 1.0);     // #cad3f5 Text
    pub const SUBTEXT0: Color = Color::new(0.680, 0.710, 0.820, 1.0); // #a5adcb
    pub const PEACH: Color = Color::new(0.961, 0.663, 0.498, 1.0);    // #f5a97f (Accent)
    pub const TEAL: Color = Color::new(0.545, 0.835, 0.792, 1.0);     // #8bd5ca
    pub const GREEN: Color = Color::new(0.651, 0.855, 0.584, 1.0);    // #a6da95
    pub const RED: Color = Color::new(0.929, 0.529, 0.588, 1.0);      // #ed8796
    pub const YELLOW: Color = Color::new(0.933, 0.831, 0.624, 1.0);   // #eed49f
    pub const BLUE: Color = Color::new(0.541, 0.678, 0.957, 1.0);     // #8aadf4
}

pub fn render_hud(state: &RamState, visible: bool) {
    if !visible {
        render_collapsed_pill();
        return;
    }

    let w = 460.0;
    let h = 370.0;
    let margin = 18.0;
    let x = margin;
    let y = screen_height() - h - margin;

    // Card background with solid backdrop & clean Peach border
    draw_rectangle(x, y, w, h, palette::BASE);
    draw_rectangle_lines(x, y, w, h, 2.0, palette::PEACH);

    // Header bar (pure ASCII text without non-standard glyphs)
    let header_h = 40.0;
    draw_rectangle(x, y, w, header_h, palette::SURFACE0);
    draw_rectangle_lines(x, y, w, header_h, 1.0, palette::SURFACE1);
    draw_text("RAM STATE", x + 16.0, y + 27.0, 22.0, palette::PEACH);
    draw_text("[H] Hide", x + w - 85.0, y + 26.0, 17.0, palette::SUBTEXT0);

    let content_x = x + 18.0;
    let body_font = 20.0;
    let label_font = 19.0;

    // Row 1: Mode & PlayState
    let r1_y = y + header_h + 28.0;
    draw_text("Mode:", content_x, r1_y, label_font, palette::SUBTEXT0);
    draw_text(
        &format!("{} ({})", state.mode_name(), state.game_mode),
        content_x + 65.0,
        r1_y,
        body_font,
        palette::TEXT,
    );
    draw_text("|", content_x + 215.0, r1_y, label_font, palette::SURFACE1);
    draw_text("State:", content_x + 235.0, r1_y, label_font, palette::SUBTEXT0);
    draw_text(
        &format!("{} ({})", state.play_state_name(), state.play_state),
        content_x + 300.0,
        r1_y,
        body_font,
        palette::TEAL,
    );

    // Row 2: Score / Level / Lines
    let r2_y = r1_y + 30.0;
    draw_text(
        &format!("Score: {:<7}", state.score),
        content_x,
        r2_y,
        body_font,
        palette::YELLOW,
    );
    draw_text(
        &format!("Lv: {:<2}", state.level),
        content_x + 205.0,
        r2_y,
        body_font,
        palette::PEACH,
    );
    draw_text(
        &format!("Lines: {}", state.lines),
        content_x + 305.0,
        r2_y,
        body_font,
        palette::YELLOW,
    );

    // Row 3: Current Piece & Next Piece
    let r3_y = r2_y + 30.0;
    draw_text("Piece:", content_x, r3_y, label_font, palette::SUBTEXT0);
    draw_text(
        &format!("{} (#{})", state.current_piece_name(), state.current_piece_id),
        content_x + 65.0,
        r3_y,
        body_font,
        palette::BLUE,
    );
    draw_text(
        &format!("@ ({}, {})", state.piece_x, state.piece_y),
        content_x + 160.0,
        r3_y,
        body_font,
        palette::TEXT,
    );
    draw_text("|", content_x + 280.0, r3_y, label_font, palette::SURFACE1);
    draw_text("Next:", content_x + 300.0, r3_y, label_font, palette::SUBTEXT0);
    draw_text(
        state.next_piece_name(),
        content_x + 365.0,
        r3_y,
        22.0,
        palette::PEACH,
    );

    // Row 4: DAS & Drop
    let r4_y = r3_y + 30.0;
    draw_text(
        &format!("DAS: {:>2}/16", state.das_x),
        content_x,
        r4_y,
        body_font,
        palette::TEXT,
    );

    // Graphical DAS progress bar
    let das_bar_x = content_x + 120.0;
    let das_bar_y = r4_y - 15.0;
    let das_bar_w = 120.0;
    let das_bar_h = 16.0;
    draw_rectangle(das_bar_x, das_bar_y, das_bar_w, das_bar_h, palette::SURFACE0);
    draw_rectangle_lines(das_bar_x, das_bar_y, das_bar_w, das_bar_h, 1.0, palette::SURFACE1);
    let das_fill_w = (state.das_x.min(16) as f32 / 16.0) * das_bar_w;
    if das_fill_w > 0.0 {
        let fill_color = if state.das_x >= 16 {
            palette::GREEN
        } else {
            palette::PEACH
        };
        draw_rectangle(das_bar_x + 1.0, das_bar_y + 1.0, (das_fill_w - 2.0).max(1.0), das_bar_h - 2.0, fill_color);
    }

    draw_text("|", content_x + 255.0, r4_y, label_font, palette::SURFACE1);
    draw_text(
        &format!("Drop: {}/{}", state.fall_timer, state.drop_speed),
        content_x + 275.0,
        r4_y,
        body_font,
        palette::SUBTEXT0,
    );

    // Row 5: Board Heuristics
    let r5_y = r4_y + 30.0;
    draw_text("Height:", content_x, r5_y, label_font, palette::SUBTEXT0);
    draw_text(&format!("{}", state.max_height), content_x + 75.0, r5_y, body_font, palette::GREEN);

    draw_text("Holes:", content_x + 130.0, r5_y, label_font, palette::SUBTEXT0);
    let hole_color = if state.holes > 0 { palette::RED } else { palette::GREEN };
    draw_text(&format!("{}", state.holes), content_x + 195.0, r5_y, body_font, hole_color);

    draw_text("Blocks:", content_x + 255.0, r5_y, label_font, palette::SUBTEXT0);
    draw_text(&format!("{}", state.occupied_count), content_x + 335.0, r5_y, body_font, palette::TEXT);

    // Row 6: Column Heights Bar Chart
    let chart_label_y = r5_y + 26.0;
    draw_text("Playfield Columns (0-9):", content_x, chart_label_y, 16.0, palette::SUBTEXT0);

    let chart_x = content_x;
    let chart_y = chart_label_y + 8.0;
    let chart_w = w - 36.0;
    let max_bar_h = 56.0;
    let gap = 5.0;
    let col_w = (chart_w - 9.0 * gap) / 10.0;

    // Chart frame
    draw_rectangle(chart_x - 3.0, chart_y - 2.0, chart_w + 6.0, max_bar_h + 4.0, palette::SURFACE0);
    draw_rectangle_lines(chart_x - 3.0, chart_y - 2.0, chart_w + 6.0, max_bar_h + 4.0, 1.0, palette::SURFACE1);

    for (col, &height) in state.col_heights.iter().enumerate() {
        let bx = chart_x + (col as f32) * (col_w + gap);

        // Column slot background
        draw_rectangle(bx, chart_y, col_w, max_bar_h, palette::SURFACE1);

        // Bar fill
        let bar_h = (height as f32 / 20.0 * max_bar_h).max(if height > 0 { 4.0 } else { 0.0 });
        let by = chart_y + max_bar_h - bar_h;

        if bar_h > 0.0 {
            let col_color = if height >= 16 {
                palette::RED
            } else if height >= 10 {
                palette::PEACH
            } else {
                palette::TEAL
            };
            draw_rectangle(bx, by, col_w, bar_h, col_color);
        }

        // Height digit indicator on/above slot
        if height > 0 {
            let digit_str = format!("{height}");
            let text_offset_x = if height >= 10 { 6.0 } else { 12.0 };
            draw_text(&digit_str, bx + text_offset_x, chart_y + max_bar_h - 5.0, 14.0, palette::BASE);
        }
    }
}

fn render_collapsed_pill() {
    let margin = 18.0;
    let pill_w = 110.0;
    let pill_h = 34.0;
    let x = margin;
    let y = screen_height() - pill_h - margin;

    draw_rectangle(x, y, pill_w, pill_h, palette::BASE);
    draw_rectangle_lines(x, y, pill_w, pill_h, 1.5, palette::PEACH);
    draw_text("[H] HUD", x + 16.0, y + 23.0, 18.0, palette::PEACH);
}
