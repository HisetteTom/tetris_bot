//! Multi-signal fitness scoring and game rollout evaluation.

use bitboard_engine::board::BitBoard;
use bitboard_engine::reachability::danger_height;
use bitboard_engine::sim::{GameSimulator, GameStats};
use bitboard_engine::walk::{fall_frames, plan_walks, spawn_anchor};
use crate::features::FeatureExtractor;
use crate::model::EvaluationMLP;

#[derive(Debug, Clone)]
pub struct FitnessConfig {
    pub tetris_bonus: f32,
    pub line_bonus: f32,
    pub hole_penalty: f32,
    pub bumpiness_penalty: f32,
    pub max_pieces_cap: u32,
}

impl Default for FitnessConfig {
    fn default() -> Self {
        Self {
            tetris_bonus: 800.0,
            line_bonus: 40.0,
            hole_penalty: 150.0,
            bumpiness_penalty: 10.0,
            max_pieces_cap: 3500,
        }
    }
}

pub struct FitnessEvaluator;

impl FitnessEvaluator {
    /// 2-ply lookahead: best *executable* placement score for the queued next
    /// piece.
    ///
    /// Uses the same walk-validated generator as first-ply evaluation, so a
    /// placement is only scored when its complete movement path is collision-
    /// free and finishes before lock under the current level timing. A piece
    /// with no executable placement scores -100.0 (worse than any reachable
    /// survival move).
    #[inline]
    pub fn best_next_score(
        board: &BitBoard,
        next_piece: u8,
        level: u8,
        model: &EvaluationMLP,
    ) -> f32 {
        let anchor = spawn_anchor(next_piece);
        let max_frames = fall_frames(level, anchor.y, 20) + 40;
        let placements = plan_walks(level, board, next_piece, anchor, max_frames);
        if placements.is_empty() {
            return -100.0;
        }
        placements
            .iter()
            .map(|p| {
                let f = FeatureExtractor::extract(
                    &p.resulting_board,
                    board,
                    p.lines_cleared,
                    next_piece,
                    level,
                );
                model.forward(&f)
            })
            .fold(f32::NEG_INFINITY, f32::max)
    }

    /// Play a single deterministic game using the model with 2-ply lookahead.
    pub fn play_game(
        model: &EvaluationMLP,
        start_level: u8,
        seed: u16,
        config: &FitnessConfig,
    ) -> GameStats {
        let mut sim = GameSimulator::new(start_level, seed);

        while !sim.game_over && sim.pieces_placed < config.max_pieces_cap {
            let pre_board = sim.board;
            let moves = sim.legal_moves();
            if moves.is_empty() {
                sim.game_over = true;
                break;
            }

            // Find best candidate move via 2-ply executable lookahead
            let mut best_idx = 0;
            let mut best_val = f32::NEG_INFINITY;

            for (i, m) in moves.iter().enumerate() {
                let features = FeatureExtractor::extract(
                    &m.resulting_board,
                    &pre_board,
                    m.lines_cleared,
                    sim.next_piece,
                    sim.level,
                );
                let score1 = model.forward(&features);
                let score2 =
                    Self::best_next_score(&m.resulting_board, sim.next_piece, sim.level, model);
                let total_score = score1 + 0.5 * score2;

                if total_score > best_val {
                    best_val = total_score;
                    best_idx = i;
                }
            }

            let chosen = moves[best_idx].clone();
            sim.step_with_path(&chosen);
        }

        sim.stats()
    }

    /// Compute composite scalar fitness from game statistics, with level-adaptive survival shaping
    /// that balances dominant Tetris scoring with life-saving dirty clears in danger.
    pub fn compute_fitness(stats: &GameStats, config: &FitnessConfig) -> f32 {
        let score_part = stats.score as f32;
        // Keep Tetrises as the primary reward, scaled with level capped at 15 to prevent runaway explosion
        let level_mult = (stats.level as f32 + 1.0).min(15.0);
        let tetris_part = config.tetris_bonus * stats.tetrises as f32 * level_mult;
        let line_part = config.line_bonus * stats.lines as f32;
        let hole_part = config.hole_penalty * (stats.holes_at_death as f32 + stats.final_board.hole_depth() as f32 * 0.5);
        let bump_part = config.bumpiness_penalty * stats.final_board.bumpiness() as f32;
        let piece_part = 10.0 * stats.pieces_placed as f32;

        // Tetris rate bonus: strongly rewards playing mostly Tetrises
        let tetris_rate = (stats.tetrises * 4) as f32 / stats.lines.max(1) as f32;
        let tetris_rate_bonus = if stats.lines >= 12 {
            tetris_rate * 4000.0
        } else {
            0.0
        };

        // High-level survival & stack height penalty
        let danger_h = danger_height(stats.level);
        let max_h = stats.final_board.max_height();
        let height_danger_penalty = if max_h >= danger_h {
            (max_h - danger_h + 1) as f32 * 300.0
        } else {
            0.0
        };

        // Penalize dying with an unspent *usable* well in danger mode, but
        // only when the I-piece can actually reach it: a broken well cannot
        // be spent, so holding it out there is survival, not suicide.
        let unspent_well_penalty = if max_h >= danger_h
            && stats.final_board.usable_well_depth() >= 3
        {
            4000.0
        } else {
            0.0
        };

        // Survival line clear bonus at high speeds (Lv19+):
        // Rewards dirty line clears that keep the run alive to score further Tetrises,
        // but not clears that dribble away nearly-full Tetris rows while safe.
        let high_speed_clear_bonus = if stats.level >= 19 {
            (stats.singles * 150 + stats.doubles * 400 + stats.triples * 900) as f32
        } else {
            0.0
        };
        let readiness_waste_penalty = stats.readiness_spent as f32 * 250.0;

        (score_part + tetris_part + line_part + piece_part + tetris_rate_bonus + high_speed_clear_bonus
            - hole_part - bump_part - height_danger_penalty - unspent_well_penalty
            - readiness_waste_penalty)
            .max(1.0)
    }

    /// Evaluate across multiple seeds, returning the average fitness and the best run stats.
    pub fn evaluate_multi_seed(
        model: &EvaluationMLP,
        start_level: u8,
        seeds: &[u16],
        config: &FitnessConfig,
    ) -> (f32, GameStats) {
        let mut total_fitness = 0.0f32;
        let mut best_stats: Option<GameStats> = None;
        let mut best_fit = f32::NEG_INFINITY;

        for &seed in seeds {
            let stats = Self::play_game(model, start_level, seed, config);
            let fit = Self::compute_fitness(&stats, config);
            total_fitness += fit;

            if fit > best_fit || best_stats.is_none() {
                best_fit = fit;
                best_stats = Some(stats);
            }
        }

        let avg_fitness = total_fitness / seeds.len() as f32;
        (avg_fitness, best_stats.unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn play_game_produces_valid_stats() {
        let mut rng = StdRng::seed_from_u64(123);
        let model = EvaluationMLP::new_random(&mut rng);
        let config = FitnessConfig {
            max_pieces_cap: 20,
            ..Default::default()
        };
        let stats = FitnessEvaluator::play_game(&model, 9, 0x8988, &config);
        assert!(stats.pieces_placed > 0);
        let fit = FitnessEvaluator::compute_fitness(&stats, &config);
        assert!(fit >= 0.0);
    }

    #[test]
    fn lookahead_scores_only_executable_placements() {
        use bitboard_engine::board::BitBoard;
        use bitboard_engine::walk::plan_walks;
        use bitboard_engine::walk::spawn_anchor;

        // Level 29, deep right well, vertical I next. The executable
        // generator is the source of truth: `best_next_score` must equal the
        // best score over exactly those placements, never reward anything
        // the walk planner could not reach.
        let mut board = BitBoard::empty();
        for row in 16..20 {
            board.0[row] = 0x01FF;
        }
        board.0[15] = 0x01FF;

        let model = EvaluationMLP::new_seeded(42);
        let placements = plan_walks(29, &board, 0x12, spawn_anchor(0x12), 40);
        assert!(!placements.is_empty(), "some placement must be reachable");

        let score = FitnessEvaluator::best_next_score(&board, 0x12, 29, &model);
        assert!(score.is_finite());
        let executable_best = placements
            .iter()
            .map(|p| {
                let f = FeatureExtractor::extract(
                    &p.resulting_board,
                    &board,
                    p.lines_cleared,
                    0x12,
                    29,
                );
                model.forward(&f)
            })
            .fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(score, executable_best);

        // A well Tetris IS reachable here, so the lookahead may pick it —
        // but only through the executable set. An unreachable variant (same
        // board shifted one row higher, no time to traverse) must score via
        // a different landing than the geometric Tetris.
        let mut tight = BitBoard::empty();
        for row in 18..20 {
            tight.0[row] = 0x01FF;
        }
        tight.0[17] = 0x01FF;
        let tight_placements = plan_walks(29, &tight, 0x12, spawn_anchor(0x12), 40);
        let tight_score = FitnessEvaluator::best_next_score(&tight, 0x12, 29, &model);
        let tight_best = tight_placements
            .iter()
            .map(|p| {
                let f = FeatureExtractor::extract(
                    &p.resulting_board,
                    &tight,
                    p.lines_cleared,
                    0x12,
                    29,
                );
                model.forward(&f)
            })
            .fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(tight_score, tight_best);
        for p in &tight_placements {
            assert!(
                p.walk.frame_count() <= 40,
                "generator returned a walk longer than the level-29 budget"
            );
        }
    }

    #[test]
    fn safe_clear_fitness_beats_unreachable_tetris_holding() {
        let config = FitnessConfig::default();

        // Run A: died in danger holding an unspent usable well, having
        // placed fewer pieces than run B because the stack kept rising.
        let mut held_out = bitboard_engine::board::BitBoard::empty();
        for row in 8..20 {
            held_out.0[row] = 0x01FF;
        }
        let held = bitboard_engine::sim::GameStats {
            score: 30_000,
            lines: 20,
            level: 29,
            pieces_placed: 250,
            tetrises: 5,
            singles: 0,
            doubles: 0,
            triples: 0,
            holes_at_death: 2,
            final_board: held_out,
            readiness_spent: 0,
        };

        // Run B: spent the well on safe clears, kept the stack low and the
        // run alive to place more pieces, same seed/cap protocol.
        let mut spent = bitboard_engine::board::BitBoard::empty();
        for row in 18..20 {
            spent.0[row] = 0x01FF;
        }
        let spent_stats = bitboard_engine::sim::GameStats {
            score: 30_000,
            lines: 20,
            level: 29,
            pieces_placed: 400,
            tetrises: 5,
            singles: 0,
            doubles: 0,
            triples: 0,
            holes_at_death: 0,
            final_board: spent,
            readiness_spent: 0,
        };

        let held_fit = FitnessEvaluator::compute_fitness(&held, &config);
        let spent_fit = FitnessEvaluator::compute_fitness(&spent_stats, &config);
        assert!(
            spent_fit > held_fit,
            "spending the well in danger ({spent_fit:.0}) must beat dying rich ({held_fit:.0})"
        );
    }

    #[test]
    fn readiness_waste_penalized_in_fitness() {
        let config = FitnessConfig::default();
        let mut board = bitboard_engine::board::BitBoard::empty();
        for row in 16..20 {
            board.0[row] = 0x01FF;
        }
        let clean = bitboard_engine::sim::GameStats {
            score: 10_000,
            lines: 10,
            level: 19,
            pieces_placed: 120,
            tetrises: 2,
            singles: 1,
            doubles: 1,
            triples: 0,
            holes_at_death: 0,
            final_board: board,
            readiness_spent: 0,
        };
        let wasteful = bitboard_engine::sim::GameStats {
            readiness_spent: 3,
            ..clean.clone()
        };
        assert!(
            FitnessEvaluator::compute_fitness(&clean, &config)
                > FitnessEvaluator::compute_fitness(&wasteful, &config),
            "dribbling nearly-full rows must score below preserving them"
        );
    }
}
