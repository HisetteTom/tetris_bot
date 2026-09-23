//! Right-hand Neural AI Telemetry HUD styled in Catppuccin Macchiato with Peach accent.

use crate::bot::Plan;
use crate::hud::palette;
use ai_agent::PhaseUs;
use macroquad::prelude::*;

#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
pub struct AiTelemetry {
    pub model_name: String,
    pub generation: usize,
    pub candidates_count: usize,
    pub top_candidates: Vec<(i8, u8, f32)>, // (x, orientation, score)
    pub chosen_x: i8,
    pub chosen_orientation: u8,
    pub chosen_score: f32,
    pub latency_us: u128,
    pub active_driver: &'static str,
    pub phases: PhaseUs,
}

pub fn render_ai_hud(telemetry: &AiTelemetry, bot_plan: Option<Plan>, visible: bool) {
    if !visible {
        render_collapsed_pill();
        return;
    }

    let w = 460.0;
    let h = 370.0;
    let margin = 18.0;
    let x = screen_width() - w - margin;
    let y = screen_height() - h - margin;

    // Outer card background
    draw_rectangle(x, y, w, h, palette::BASE);
    draw_rectangle_lines(x, y, w, h, 2.0, palette::PEACH);

    // Header bar
    let header_h = 40.0;
    draw_rectangle(x, y, w, header_h, palette::SURFACE0);
    draw_rectangle_lines(x, y, w, header_h, 1.0, palette::SURFACE1);
    draw_text("NEURAL AI AGENT", x + 16.0, y + 27.0, 22.0, palette::PEACH);
    draw_text("[N] Hide", x + w - 85.0, y + 26.0, 17.0, palette::SUBTEXT0);

    let content_x = x + 18.0;
    let label_font = 19.0;
    let body_font = 20.0;

    // Row 1: Active Model & Driver
    let r1_y = y + header_h + 28.0;
    draw_text("Model:", content_x, r1_y, label_font, palette::SUBTEXT0);
    draw_text(
        &telemetry.model_name,
        content_x + 65.0,
        r1_y,
        body_font,
        palette::TEAL,
    );

    draw_text("|", content_x + 230.0, r1_y, label_font, palette::SURFACE1);
    draw_text(
        "Driver:",
        content_x + 245.0,
        r1_y,
        label_font,
        palette::SUBTEXT0,
    );
    let driver_color = if telemetry.active_driver == "Neural AI" {
        palette::PEACH
    } else {
        palette::TEXT
    };
    draw_text(
        telemetry.active_driver,
        content_x + 310.0,
        r1_y,
        body_font,
        driver_color,
    );

    // Row 2: Active Move Decision
    let r2_y = r1_y + 32.0;
    draw_text("AI Choice:", content_x, r2_y, label_font, palette::SUBTEXT0);
    let choice_str = if telemetry.candidates_count > 0 {
        format!(
            "Col {} (Ori {})",
            telemetry.chosen_x, telemetry.chosen_orientation
        )
    } else {
        "Waiting for piece...".to_string()
    };
    draw_text(
        &choice_str,
        content_x + 95.0,
        r2_y,
        body_font,
        palette::YELLOW,
    );

    let score_str = format!("Val: {:+.2}", telemetry.chosen_score);
    draw_text(
        &score_str,
        content_x + 280.0,
        r2_y,
        body_font,
        palette::GREEN,
    );

    // Row 3: Inference Telemetry
    let r3_y = r2_y + 30.0;
    draw_text(
        &format!("Scored: {} landings", telemetry.candidates_count),
        content_x,
        r3_y,
        label_font,
        palette::SUBTEXT0,
    );
    draw_text(
        &format!("Latency: {} µs", telemetry.latency_us),
        content_x + 230.0,
        r3_y,
        label_font,
        palette::BLUE,
    );

    // Row 3b: Phase breakdown (desktop latency budgeting)
    let r3b_y = r3_y + 24.0;
    let p = &telemetry.phases;
    draw_text(
        &format!(
            "enum {} · prior {} · feat {}",
            p.enumerate_us, p.prior_us, p.extract_us
        ),
        content_x,
        r3b_y,
        16.0,
        palette::SUBTEXT0,
    );
    draw_text(
        &format!("mlp {} · look {} µs", p.forward_us, p.lookahead_us),
        content_x + 250.0,
        r3b_y,
        16.0,
        palette::SUBTEXT0,
    );

    // Divider
    let div_y = r3b_y + 14.0;
    draw_line(
        content_x,
        div_y,
        content_x + w - 36.0,
        div_y,
        1.0,
        palette::SURFACE1,
    );

    // Section: Top Evaluated Landings
    let r4_y = div_y + 22.0;
    draw_text(
        "TOP CANDIDATE RANKINGS:",
        content_x,
        r4_y,
        17.0,
        palette::PEACH,
    );

    let mut row_y = r4_y + 24.0;
    for (rank, (cand_x, cand_ori, cand_score)) in
        telemetry.top_candidates.iter().take(3).enumerate()
    {
        let rank_color = match rank {
            0 => palette::YELLOW,
            1 => palette::TEXT,
            _ => palette::SUBTEXT0,
        };
        let line = format!(
            "#{}: Col {:<2} Ori {:<2}  -->  Score: {:>+8.2}",
            rank + 1,
            cand_x,
            cand_ori,
            cand_score
        );
        draw_text(&line, content_x + 8.0, row_y, 18.0, rank_color);
        row_y += 24.0;
    }

    // Section: Bot Comparison
    let div2_y = row_y + 6.0;
    draw_line(
        content_x,
        div2_y,
        content_x + w - 36.0,
        div2_y,
        1.0,
        palette::SURFACE1,
    );

    let comp_y = div2_y + 22.0;
    draw_text(
        "VS HEURISTIC BOT:",
        content_x,
        comp_y,
        17.0,
        palette::SUBTEXT0,
    );

    if let Some(bp) = bot_plan {
        let matches = telemetry.candidates_count > 0
            && telemetry.chosen_x == bp.x
            && telemetry.chosen_orientation == bp.orientation;

        let (status_text, status_color) = if matches {
            ("AGREED (Both chose same landing)", palette::GREEN)
        } else {
            ("DIVERGED (AI exploring different line)", palette::PEACH)
        };
        draw_text(status_text, content_x + 160.0, comp_y, 17.0, status_color);

        let bot_detail = format!("Bot Choice: Col {} Ori {}", bp.x, bp.orientation);
        draw_text(
            &bot_detail,
            content_x + 8.0,
            comp_y + 24.0,
            18.0,
            palette::SUBTEXT0,
        );
    } else {
        draw_text(
            "Awaiting bot plan...",
            content_x + 160.0,
            comp_y,
            17.0,
            palette::SUBTEXT0,
        );
    }
}

fn render_collapsed_pill() {
    let w = 150.0;
    let h = 32.0;
    let margin = 18.0;
    let x = screen_width() - w - margin;
    let y = screen_height() - h - margin;

    draw_rectangle(x, y, w, h, palette::BASE);
    draw_rectangle_lines(x, y, w, h, 1.5, palette::PEACH);
    draw_text("[N] Neural AI", x + 16.0, y + 21.0, 18.0, palette::PEACH);
}
