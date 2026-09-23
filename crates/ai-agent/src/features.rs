//! Feature extraction translating post-placement board states into normalized tensors.

use crate::model::INPUT_DIM;
use bitboard_engine::board::{BitBoard, BoardStats};
use bitboard_engine::pieces::type_index;
use bitboard_engine::reachability::danger_height;

pub struct FeatureExtractor;

impl FeatureExtractor {
    /// Extracts the normalized 70-element feature vector.
    ///
    /// Layout:
    /// - 0..10: Column heights / 20.0
    /// - 10..20: Column holes / 10.0
    /// - 20..30: Column covered blocks / 40.0
    /// - 30..40: Column well depths / 20.0
    /// - 40..54: Global board metrics (14 scalars)
    /// - 54..61: One-hot current piece (7 scalars)
    /// - 61..68: One-hot next piece (7 scalars; uniform 1/7 if None)
    /// - 68: Normalized level (level / 29.0)
    /// - 69: Normalized lines cleared (lines_cleared / 4.0)
    #[inline]
    pub fn extract(
        board: &BitBoard,
        pre: &BitBoard,
        lines_cleared: u8,
        current_piece_id: u8,
        next_piece_id: Option<u8>,
        level: u8,
    ) -> [f32; INPUT_DIM] {
        let stats = board.stats();
        Self::extract_with(
            &stats,
            board,
            pre,
            lines_cleared,
            current_piece_id,
            next_piece_id,
            level,
        )
    }

    /// Same features as [`extract`] but reuses precomputed [`BoardStats`] for `board`.
    #[inline]
    pub fn extract_with(
        stats: &BoardStats,
        board: &BitBoard,
        pre: &BitBoard,
        lines_cleared: u8,
        current_piece_id: u8,
        next_piece_id: Option<u8>,
        level: u8,
    ) -> [f32; INPUT_DIM] {
        let mut f = [0.0f32; INPUT_DIM];

        // 1. Column heights (10)
        for i in 0..10 {
            f[i] = stats.heights[i] as f32 / 20.0;
        }

        // 2. Column holes (10)
        for i in 0..10 {
            f[10 + i] = stats.col_holes[i] as f32 / 10.0;
        }

        // 3. Column covered blocks (10)
        for i in 0..10 {
            f[20 + i] = stats.col_covered[i] as f32 / 40.0;
        }

        // 4. Column well depths (10) — derived from heights (neighbors)
        for c in 0..10 {
            let h = stats.heights[c];
            let left_h = if c == 0 { 20 } else { stats.heights[c - 1] };
            let right_h = if c == 9 { 20 } else { stats.heights[c + 1] };
            let min_n = left_h.min(right_h);
            let well = if min_n > h { (min_n - h).min(20) } else { 0 };
            f[30 + c] = well as f32 / 20.0;
        }

        // 5. Global board metrics (14)
        let max_h = stats.max_height;
        let well_clean = stats.well_clean;
        let danger_h = danger_height(level);

        f[40] = stats.aggregate_height as f32 / 200.0;
        f[41] = stats.bumpiness as f32 / 20.0;
        f[42] = max_h as f32 / 20.0;
        f[43] = stats.holes as f32 / 20.0;
        f[44] = stats.row_transitions as f32 / 100.0;
        f[45] = stats.col_transitions as f32 / 100.0;
        f[46] = stats.cumulative_wells as f32 / 40.0;
        f[47] = stats.hole_depth as f32 / 40.0;
        f[48] = stats.usable_well_depth as f32 / 4.0;
        f[49] = if well_clean { 1.0 } else { 0.0 };
        f[50] = if max_h >= danger_h { 1.0 } else { 0.0 };
        f[51] = if lines_cleared == 4 { 1.0 } else { 0.0 };
        f[52] = if board.readiness_spent(pre, lines_cleared) > 0 {
            1.0
        } else {
            0.0
        };
        f[53] = stats.ready_rows as f32 / 4.0;

        // 6. Context: Current piece one-hot (7)
        let curr_idx = type_index(current_piece_id);
        if curr_idx < 7 {
            f[54 + curr_idx] = 1.0;
        }

        // 7. Context: Next piece one-hot (7)
        match next_piece_id {
            Some(next_id) => {
                let next_idx = type_index(next_id);
                if next_idx < 7 {
                    f[61 + next_idx] = 1.0;
                }
            }
            None => {
                for i in 0..7 {
                    f[61 + i] = 1.0 / 7.0;
                }
            }
        }

        // 8. Context: Normalized level (1)
        f[68] = (level as f32 / 29.0).min(1.5);

        // 9. Context: Lines cleared (1)
        f[69] = lines_cleared as f32 / 4.0;

        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_empty_board() {
        let b = BitBoard::empty();
        let feat = FeatureExtractor::extract(&b, &b, 0, 0x02, Some(0x07), 9);
        assert_eq!(feat.len(), INPUT_DIM);
        assert_eq!(INPUT_DIM, 70);
        // Clean well should be 1.0
        assert_eq!(feat[49], 1.0);
        // Level 9 should be 9.0 / 29.0
        assert!((feat[68] - (9.0 / 29.0)).abs() < 1e-4);
        // Current piece 0x02 is T -> type_index 0
        assert_eq!(feat[54], 1.0);
        // Next piece 0x07 is J -> type_index 1
        assert_eq!(feat[61 + 1], 1.0);
    }

    #[test]
    fn extract_unknown_next_piece_uses_uniform_distribution() {
        let b = BitBoard::empty();
        let feat = FeatureExtractor::extract(&b, &b, 0, 0x12, None, 19);
        for i in 0..7 {
            assert!((feat[61 + i] - 1.0 / 7.0).abs() < 1e-5);
        }
    }

    #[test]
    fn test_danger_flag_at_level_29() {
        let mut b = BitBoard::empty();
        // Height 10 at level 9: danger_height(9) == 13 -> danger flag should be 0.0
        for r in 10..20 {
            b.0[r] |= 1 << 0;
        }
        let feat_lv9 = FeatureExtractor::extract(&b, &b, 0, 0x02, Some(0x02), 9);
        assert_eq!(feat_lv9[50], 0.0);

        // Height 10 at level 29: danger_height(29) == 9 -> danger flag should be 1.0
        let feat_lv29 = FeatureExtractor::extract(&b, &b, 0, 0x02, Some(0x02), 29);
        assert_eq!(feat_lv29[50], 1.0);
    }

    #[test]
    fn tetris_readiness_features_track_well_state() {
        let mut well = BitBoard::empty();
        for r in 16..20 {
            well.0[r] = 0x01FF;
        }
        assert!(well.tetris_ready());
        let feat = FeatureExtractor::extract(&well, &well, 0, 0x12, Some(0x12), 19);
        assert_eq!(feat[48], 1.0, "usable depth 4 / 4");
        assert_eq!(feat[53], 1.0, "ready rows 4 / 4");

        let mut broken = well;
        broken.0[18] |= 1 << 9;
        assert_eq!(broken.usable_well_depth(), 2);
        let feat = FeatureExtractor::extract(&broken, &broken, 0, 0x12, Some(0x12), 19);
        assert_eq!(feat[48], 0.5, "broken well scores its clean prefix");

        let mut pre = well;
        for r in 12..16 {
            pre.0[r] = 0x02FF;
        }
        let mut post_spend = pre;
        post_spend.0[12] = 0;
        let feat_spent = FeatureExtractor::extract(&post_spend, &pre, 1, 0x12, Some(0x12), 19);
        assert_eq!(feat_spent[52], 1.0);
    }

    #[test]
    fn extract_with_matches_extract() {
        let mut b = BitBoard::empty();
        for r in 14..20 {
            b.0[r] = 0x01FF;
        }
        b.0[13] |= 1 << 3;
        let pre = b;
        let direct = FeatureExtractor::extract(&b, &pre, 2, 0x11, Some(0x15), 19);
        let stats = b.stats();
        let via = FeatureExtractor::extract_with(&stats, &b, &pre, 2, 0x11, Some(0x15), 19);
        for (i, (a, b)) in direct.iter().zip(via.iter()).enumerate() {
            assert_eq!(a, b, "feature {i} mismatch");
        }
    }
}
