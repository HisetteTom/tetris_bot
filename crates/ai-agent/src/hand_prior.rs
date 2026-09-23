//! HandPrior: frozen linear heuristic evaluation providing baseline Tetris competence.

use bitboard_engine::board::BitBoard;
use bitboard_engine::reachability::danger_height;

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HandPrior;

impl HandPrior {
    /// Evaluate a board state using a frozen linear heuristic.
    ///
    /// Weights prioritize clean right-well building, immediate Tetris clears,
    /// and penalize holes, bumpiness, excessive height, and danger conditions.
    #[inline]
    pub fn evaluate(board: &BitBoard, lines_cleared: u8, level: u8) -> f32 {
        let max_h = board.max_height();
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

        - 0.51 * board.aggregate_height() as f32
        - 3.50 * board.holes() as f32
        - 0.18 * board.bumpiness() as f32
        + 1.50 * board.usable_well_depth() as f32
        + 1.00 * board.ready_rows() as f32
        + clear_score
        - danger_penalty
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
}
