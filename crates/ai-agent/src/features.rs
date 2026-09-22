//! Feature extraction translating post-placement board states into normalized tensors.

use bitboard_engine::board::BitBoard;
use bitboard_engine::pieces::type_index;
use bitboard_engine::reachability::danger_height;
use crate::model::INPUT_DIM;

pub struct FeatureExtractor;

impl FeatureExtractor {
    /// Extracts the normalized 16-element compact geometric feature vector.
    ///
    /// `pre` is the board before the placement: it lets feature 14 detect a
    /// 1-3 clear that spent nearly-full rows (Tetris readiness). Pass an
    /// empty board when the pre-state is unknown.
    pub fn extract(
        board: &BitBoard,
        pre: &BitBoard,
        lines_cleared: u8,
        next_piece_id: u8,
        level: u8,
    ) -> [f32; INPUT_DIM] {
        let _ = pre;
        let mut f = [0.0f32; INPUT_DIM];

        let max_h = board.max_height();
        let well_clean = board.well_clean();

        // 1. Aggregate height
        f[0] = board.aggregate_height() as f32 / 200.0;

        // 2. Lines cleared by this move
        f[1] = lines_cleared as f32 / 4.0;

        // 3. Covered holes
        f[2] = board.holes() as f32 / 20.0;

        // 4. Surface bumpiness
        f[3] = board.bumpiness() as f32 / 20.0;

        // 5. Maximum column height
        f[4] = max_h as f32 / 20.0;

        // 6. Horizontal row transitions (empty <-> filled)
        f[5] = board.row_transitions() as f32 / 100.0;

        // 7. Vertical column transitions
        f[6] = board.col_transitions() as f32 / 100.0;

        // 8. Cumulative well depth across all columns
        f[7] = board.cumulative_wells() as f32 / 40.0;

        // 9. Hole depth (blocks sitting over holes)
        f[8] = board.hole_depth() as f32 / 40.0;

        // 10. Usable right well depth: rows a vertical I can still fall
        // through cleanly (broken wells only count their clean prefix).
        f[9] = board.usable_well_depth() as f32 / 4.0;

        // 11. Clean well flag
        f[10] = if well_clean { 1.0 } else { 0.0 };

        // 12. Danger mode flag: dynamic threshold based on drop speed (9 at Lv29+, 12 at Lv19-28, 13 otherwise)
        let danger_h = danger_height(level);
        f[11] = if max_h >= danger_h { 1.0 } else { 0.0 };

        // 13. Tetris clear flag (4 lines cleared at once)
        f[12] = if lines_cleared == 4 { 1.0 } else { 0.0 };

        // 14. Wasted well flag: a 1-3 line clear that consumed nearly-full
        // rows (Tetris readiness) the well was holding
        f[13] = if board.readiness_spent(pre, lines_cleared) > 0 {
            1.0
        } else {
            0.0
        };

        // 15. Next piece type index (1..7) normalized
        let next_idx = type_index(next_piece_id);
        f[14] = (next_idx as f32 + 1.0) / 7.0;

        // 16. Current level normalized against killscreen level 29
        f[15] = (level as f32 / 29.0).min(1.5);

        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_empty_board() {
        let b = BitBoard::empty();
        let feat = FeatureExtractor::extract(&b, &b, 0, 0x02, 9);
        assert_eq!(feat.len(), INPUT_DIM);
        assert_eq!(INPUT_DIM, 16);
        // Clean well should be 1.0
        assert_eq!(feat[10], 1.0);
        // Level 9 should be 9.0 / 29.0
        assert!((feat[15] - (9.0 / 29.0)).abs() < 1e-4);
    }

    #[test]
    fn test_danger_flag_at_level_29() {
        let mut b = BitBoard::empty();
        // Height 10 at level 9: danger_height(9) == 13 -> danger flag should be 0.0
        for r in 10..20 {
            b.0[r] |= 1 << 0;
        }
        let feat_lv9 = FeatureExtractor::extract(&b, &b, 0, 0x02, 9);
        assert_eq!(feat_lv9[11], 0.0);

        // Height 10 at level 29: danger_height(29) == 9 -> danger flag should be 1.0
        let feat_lv29 = FeatureExtractor::extract(&b, &b, 0, 0x02, 29);
        assert_eq!(feat_lv29[11], 1.0);
    }

    #[test]
    fn tetris_readiness_features_track_well_state() {
        // A 4-deep clean well on the right: usable depth 4, Tetris-ready.
        // Columns 0..8 hold a 4-high stack; column 9 is open to the floor.
        let mut well = BitBoard::empty();
        for r in 16..20 {
            well.0[r] = 0x01FF;
        }
        assert!(well.tetris_ready());
        let feat = FeatureExtractor::extract(&well, &well, 0, 0x12, 19);
        assert_eq!(feat[9], 1.0, "usable depth 4 / 4");
        // Breaking the well at row 18 (full row in the well column) leaves
        // only the clean nearly-full rows above the obstruction.
        let mut broken = well;
        broken.0[18] |= 1 << 9;
        assert!(!broken.tetris_ready());
        assert_eq!(broken.usable_well_depth(), 2);
        let feat = FeatureExtractor::extract(&broken, &broken, 0, 0x12, 19);
        assert_eq!(feat[9], 0.5, "broken well scores its clean prefix");

        // A 1-line clear of a fresh (non nearly-full) row does not spend readiness.
        let mut pre_fresh = well;
        pre_fresh.0[10] = 0x03FF;
        let mut post_fresh = pre_fresh;
        post_fresh.0[10] = 0;
        assert_eq!(post_fresh.readiness_spent(&pre_fresh, 1), 0);

        // A 1-line clear that removes a nearly-full row spends readiness.
        let mut pre = well;
        for r in 12..16 {
            pre.0[r] = 0x02FF; // nearly full: gap in col 8
        }
        let mut post_spend = pre;
        post_spend.0[12] = 0;
        assert_eq!(post_spend.readiness_spent(&pre, 1), 1);
    }
}
