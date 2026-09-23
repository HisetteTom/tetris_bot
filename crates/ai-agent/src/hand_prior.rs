//! HandPrior: frozen linear heuristic evaluation providing baseline Tetris competence.

use bitboard_engine::board::{BitBoard, BoardStats};
use bitboard_engine::reachability::danger_height;

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HandPrior;

impl HandPrior {
    /// Evaluate a board state using a frozen linear heuristic.
    #[inline]
    pub fn evaluate(board: &BitBoard, lines_cleared: u8, level: u8) -> f32 {
        let stats = board.stats();
        Self::evaluate_with(&stats, lines_cleared, level)
    }

    /// Same scoring as [`evaluate`] but reuses precomputed [`BoardStats`].
    #[inline]
    pub fn evaluate_with(stats: &BoardStats, lines_cleared: u8, level: u8) -> f32 {
        let max_h = stats.max_height;
        let danger_h = danger_height(level);
        let danger_penalty = if max_h >= danger_h {
            (max_h - danger_h + 1) as f32 * 8.0
        } else {
            0.0
        };

        let clear_score = match lines_cleared {
            4 => 16.0,
            3 => 1.5,
            2 => 0.8,
            1 => 0.2,
            _ => 0.0,
        };

        let center_h = stats.heights[3].max(stats.heights[4]).max(stats.heights[5]);
        let left_h = stats.heights[0].max(stats.heights[1]);
        let right_h = stats.heights[7].max(stats.heights[8]);
        let outer_h = left_h.max(right_h);
        let center_spire_penalty = if center_h > outer_h + 1 {
            (center_h - outer_h - 1) as f32 * 2.5
        } else {
            0.0
        };

        -0.51 * stats.aggregate_height as f32
            - 3.50 * stats.holes as f32
            - 0.18 * stats.bumpiness as f32
            + 1.50 * stats.usable_well_depth as f32
            + 1.00 * stats.ready_rows as f32
            + clear_score
            - danger_penalty
            - center_spire_penalty
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tetris_ready_board_scores_higher_than_messy_board() {
        // Clean 4-deep well on right
        let mut clean = BitBoard::empty();
        for r in 16..20 {
            clean.0[r] = 0x01FF;
        }
        let clean_score = HandPrior::evaluate(&clean, 0, 9);

        // Messy board with same aggregate height but full of holes
        let mut messy = BitBoard::empty();
        for r in 16..20 {
            messy.0[r] = 0x0155; // holes and bumpiness
        }
        messy.0[15] = 0x00AA;
        let messy_score = HandPrior::evaluate(&messy, 0, 9);

        assert!(
            clean_score > messy_score,
            "clean_score={clean_score} should exceed messy_score={messy_score}"
        );
    }

    #[test]
    fn tetris_clear_scores_higher_than_single_clear() {
        let b = BitBoard::empty();
        let tetris_score = HandPrior::evaluate(&b, 4, 9);
        let single_score = HandPrior::evaluate(&b, 1, 9);
        assert!(tetris_score > single_score + 10.0);
    }

    #[test]
    fn evaluate_with_matches_evaluate() {
        let mut b = BitBoard::empty();
        for r in 16..20 {
            b.0[r] = 0x01FF;
        }
        b.0[15] |= 1 << 0;
        let direct = HandPrior::evaluate(&b, 2, 19);
        let stats = b.stats();
        let via_stats = HandPrior::evaluate_with(&stats, 2, 19);
        assert_eq!(direct, via_stats);
    }
}
