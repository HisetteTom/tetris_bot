//! Multi-signal fitness scoring and game rollout evaluation.

use crate::features::FeatureExtractor;
use crate::hand_prior::HandPrior;
use crate::model::EvaluationMLP;
use bitboard_engine::board::BitBoard;
use bitboard_engine::reachability::danger_height;
use bitboard_engine::sim::{GameSimulator, GameStats};
use bitboard_engine::walk::spawn_anchor;

pub const SHORTLIST_K1: usize = 10;
pub const SHORTLIST_K2: usize = 8;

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
    /// 2-ply lookahead: best *executable* placement score for the queued next piece,
    /// shortlisted by HandPrior and evaluated with residual MLP.
    #[inline]
    pub fn best_next_score(
        board: &BitBoard,
        next_piece: u8,
        level: u8,
        model: &EvaluationMLP,
    ) -> f32 {
        Self::best_next_score_timed(board, next_piece, level, model, None)
    }

    /// Same as [`best_next_score`]; optionally accumulates phase timings.
    #[inline]
    pub fn best_next_score_timed(
        board: &BitBoard,
        next_piece: u8,
        level: u8,
        model: &EvaluationMLP,
        mut phases: Option<&mut crate::phase::PhaseUs>,
    ) -> f32 {
        use bitboard_engine::BoardStats;

        let orientations = match bitboard_engine::pieces::orientations_for(next_piece) {
            Some(o) => o,
            None => return -100.0,
        };
        let anchor = spawn_anchor(next_piece);
        let reach = bitboard_engine::reachability::Reach {
            orientation: anchor.orientation,
            x: anchor.x,
            y: anchor.y,
        };

        let mut scored: Vec<(f32, BitBoard, u8, BoardStats)> = Vec::with_capacity(36);

        let t_enum = std::time::Instant::now();
        let mut t_prior = 0u64;
        for &orient in orientations {
            let c = match bitboard_engine::pieces::cells(orient) {
                Some(c) => c,
                None => continue,
            };
            for x in -2..=9 {
                if let Some(y) = board.landing(&c, x) {
                    if bitboard_engine::reachability::is_reachable(level, &reach, orient, x, y) {
                        let (resulting_board, lines_cleared) = board.place(&c, x, y);
                        let t0 = std::time::Instant::now();
                        let stats = resulting_board.stats();
                        let prior = HandPrior::evaluate_with(&stats, lines_cleared, level);
                        t_prior += t0.elapsed().as_micros() as u64;
                        scored.push((prior, resulting_board, lines_cleared, stats));
                    }
                }
            }
        }
        let enum_us = t_enum.elapsed().as_micros() as u64;

        if scored.is_empty() {
            if let Some(p) = phases.as_deref_mut() {
                p.lookahead_us += enum_us + t_prior;
            }
            return -100.0;
        }

        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut t_extract = 0u64;
        let mut t_forward = 0u64;
        let mut best = f32::NEG_INFINITY;
        for (prior, resulting_board, lines_cleared, stats) in scored.into_iter().take(SHORTLIST_K2)
        {
            let t0 = std::time::Instant::now();
            let f = FeatureExtractor::extract_with(
                &stats,
                &resulting_board,
                board,
                lines_cleared,
                next_piece,
                None, // Second ply has unknown next piece
                level,
            );
            t_extract += t0.elapsed().as_micros() as u64;
            let t1 = std::time::Instant::now();
            let score = prior + model.forward(&f);
            t_forward += t1.elapsed().as_micros() as u64;
            if score > best {
                best = score;
            }
        }

        if let Some(p) = phases {
            // Disjoint: enum+prior land in their buckets; extract/forward too;
            // lookahead = only the non-feature/mlp overhead (enum+prior+sort).
            p.enumerate_us += enum_us;
            p.prior_us += t_prior;
            p.extract_us += t_extract;
            p.forward_us += t_forward;
            p.lookahead_us += enum_us + t_prior;
        }
        best
    }

    /// Play a single deterministic game using residual scoring with top-K 2-ply lookahead.
    pub fn play_game(
        model: &EvaluationMLP,
        start_level: u8,
        seed: u16,
        config: &FitnessConfig,
    ) -> GameStats {
        let mut sim = GameSimulator::new(start_level, seed);

        while !sim.game_over && sim.pieces_placed < config.max_pieces_cap {
            let pre_board = sim.board;
            let moves = sim.fast_legal_moves();
            if moves.is_empty() {
                sim.game_over = true;
                break;
            }

            // Shortlist top candidates by HandPrior
            let mut move_candidates: Vec<(usize, f32)> = moves
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    let prior = HandPrior::evaluate(&m.resulting_board, m.lines_cleared, sim.level);
                    (i, prior)
                })
                .collect();
            move_candidates
                .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            let mut best_idx = 0;
            let mut best_val = f32::NEG_INFINITY;

            for (i, prior1) in move_candidates.into_iter().take(SHORTLIST_K1) {
                let m = &moves[i];
                let f1 = FeatureExtractor::extract(
                    &m.resulting_board,
                    &pre_board,
                    m.lines_cleared,
                    sim.current_piece,
                    Some(sim.next_piece),
                    sim.level,
                );
                let score1 = prior1 + model.forward(&f1);
                let score2 =
                    Self::best_next_score(&m.resulting_board, sim.next_piece, sim.level, model);
                let total_score = score1 + 0.5 * score2;
                if total_score > best_val {
                    best_val = total_score;
                    best_idx = i;
                }
            }

            let chosen = &moves[best_idx];
            if sim.step(chosen.orientation, chosen.x).is_none() {
                sim.game_over = true;
                break;
            }
        }

        sim.stats()
    }

    /// Compute composite scalar fitness from game statistics.
    ///
    /// Tetris-first scoring: raw score + tetris rewards + TRate bonus + quadratic survival floor.
    /// Dirty line clear bonus is explicitly removed.
    pub fn compute_fitness(stats: &GameStats, config: &FitnessConfig) -> f32 {
        let score_part = stats.score as f32;
        let level_mult = (stats.level as f32 + 1.0).min(15.0);
        let tetris_part = config.tetris_bonus * stats.tetrises as f32 * level_mult;
        let line_part = config.line_bonus * stats.lines as f32;
        let hole_part = config.hole_penalty
            * (stats.holes_at_death as f32 + stats.final_board.hole_depth() as f32 * 0.5);
        let bump_part = config.bumpiness_penalty * stats.final_board.bumpiness() as f32;
        let piece_part = 10.0 * stats.pieces_placed as f32;

        let cap = config.max_pieces_cap.max(1) as f32;
        let survival_ratio = (stats.pieces_placed as f32 / cap).min(1.0);
        let survival_floor = if stats.pieces_placed >= config.max_pieces_cap {
            150_000.0
        } else {
            survival_ratio * survival_ratio * 50_000.0
        };

        let tetris_rate = (stats.tetrises * 4) as f32 / stats.lines.max(1) as f32;
        let tetris_rate_bonus = if stats.lines >= 12 && survival_ratio >= 0.5 {
            (tetris_rate * 4000.0).min(1000.0)
        } else {
            0.0
        };

        let danger_h = danger_height(stats.level);
        let max_h = stats.final_board.max_height();
        let height_danger_penalty = if max_h >= danger_h {
            (max_h - danger_h + 1) as f32 * 300.0
        } else {
            0.0
        };

        let unspent_well_penalty =
            if max_h >= danger_h && stats.final_board.usable_well_depth() >= 3 {
                4000.0
            } else {
                0.0
            };

        let readiness_waste_penalty = stats.readiness_spent as f32 * 250.0;

        let final_h = stats.final_board.heights();
        let center_h = final_h[3].max(final_h[4]).max(final_h[5]);
        let outer_h = final_h[0].max(final_h[1]).max(final_h[7]).max(final_h[8]);
        let center_spire_penalty = if center_h > outer_h + 1 {
            (center_h - outer_h - 1) as f32 * 400.0
        } else {
            0.0
        };

        (score_part + tetris_part + line_part + piece_part + survival_floor + tetris_rate_bonus
            - hole_part
            - bump_part
            - height_danger_penalty
            - unspent_well_penalty
            - readiness_waste_penalty
            - center_spire_penalty)
            .max(1.0)
    }

    /// Blend per-seed fitness: 70% mean keeps overall competence, 30% worst seed punishes inconsistency.
    pub fn blend_multi_seed(fits: &[f32]) -> f32 {
        if fits.is_empty() {
            return 0.0;
        }
        let sum: f32 = fits.iter().sum();
        let avg = sum / fits.len() as f32;
        let worst = fits.iter().copied().fold(f32::INFINITY, f32::min);
        avg * 0.7 + worst * 0.3
    }

    /// Evaluate across multiple seeds, returning blended (mean + worst-seed)
    /// fitness and the best run's stats for logging.
    pub fn evaluate_multi_seed(
        model: &EvaluationMLP,
        start_level: u8,
        seeds: &[u16],
        config: &FitnessConfig,
    ) -> (f32, GameStats) {
        let mut fits = Vec::with_capacity(seeds.len());
        let mut best_stats: Option<GameStats> = None;
        let mut best_fit = f32::NEG_INFINITY;

        for &seed in seeds {
            let stats = Self::play_game(model, start_level, seed, config);
            let fit = Self::compute_fitness(&stats, config);
            fits.push(fit);

            if fit > best_fit || best_stats.is_none() {
                best_fit = fit;
                best_stats = Some(stats);
            }
        }

        (Self::blend_multi_seed(&fits), best_stats.unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitboard_engine::walk::plan_walks;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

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
    }

    #[test]
    fn safe_clear_fitness_beats_unreachable_tetris_holding() {
        let config = FitnessConfig::default();

        let mut held_out = BitBoard::empty();
        for row in 8..20 {
            held_out.0[row] = 0x01FF;
        }
        let held = GameStats {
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

        let mut spent = BitBoard::empty();
        for row in 18..20 {
            spent.0[row] = 0x01FF;
        }
        let spent_stats = GameStats {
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
        let mut board = BitBoard::empty();
        for row in 16..20 {
            board.0[row] = 0x01FF;
        }
        let clean = GameStats {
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
        let wasteful = GameStats {
            readiness_spent: 3,
            ..clean.clone()
        };
        assert!(
            FitnessEvaluator::compute_fitness(&clean, &config)
                > FitnessEvaluator::compute_fitness(&wasteful, &config),
            "dribbling nearly-full rows must score below preserving them"
        );
    }

    fn make_stats(pieces: u32, score: u32, tetrises: u32, lines: u32) -> GameStats {
        let mut board = BitBoard::empty();
        for row in 18..20 {
            board.0[row] = 0x01FF;
        }
        GameStats {
            score,
            lines,
            level: 30,
            pieces_placed: pieces,
            tetrises,
            singles: 0,
            doubles: 0,
            triples: 0,
            holes_at_death: 0,
            final_board: board,
            readiness_spent: 0,
        }
    }

    #[test]
    fn full_cap_survival_beats_early_high_trate_death() {
        let config = FitnessConfig {
            max_pieces_cap: 600,
            ..Default::default()
        };
        let early = make_stats(97, 400_000, 10, 40);
        let survived = make_stats(600, 900_000, 12, 60);
        assert!(
            FitnessEvaluator::compute_fitness(&survived, &config)
                > FitnessEvaluator::compute_fitness(&early, &config),
            "hitting the piece cap must beat a short high-TRate run"
        );
    }

    #[test]
    fn trate_bonus_gated_below_half_cap() {
        let config = FitnessConfig {
            max_pieces_cap: 600,
            ..Default::default()
        };
        let short = make_stats(200, 500_000, 15, 60);
        let mid = make_stats(400, 500_000, 15, 60);
        assert!(
            FitnessEvaluator::compute_fitness(&mid, &config)
                > FitnessEvaluator::compute_fitness(&short, &config),
            "TRate bonus must only apply at/above half the piece cap"
        );
    }

    #[test]
    fn blend_multi_seed_penalizes_worst_seed() {
        let consistent = [100.0, 100.0, 100.0];
        let lucky = [300.0, 0.0, 0.0];
        assert!(
            FitnessEvaluator::blend_multi_seed(&consistent)
                > FitnessEvaluator::blend_multi_seed(&lucky),
            "consistent seeds must outscore the same mean with a dead seed"
        );
        assert!((FitnessEvaluator::blend_multi_seed(&consistent) - 100.0).abs() < 1e-4);
        assert!((FitnessEvaluator::blend_multi_seed(&lucky) - 70.0).abs() < 1e-4);
    }
}
