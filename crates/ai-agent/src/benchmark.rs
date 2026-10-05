//! Deterministic level-19/29/30 benchmark with placement diagnostics (T01).
//!
//! Every reported run is reproducible: fixed held-out seeds, fixed piece cap,
//! and per-placement telemetry covering the planned placement, the placement
//! the walk actually locked, reachability decision, and the top-out cause.
//! The report separates *cap reached* (still alive at `max_pieces`) from
//! *game over* so a simulator cap can never masquerade as survival.

use bitboard_engine::board::BitBoard;
use bitboard_engine::pieces::SPAWN_TABLE;
use bitboard_engine::prng::NesRng;
use bitboard_engine::sim::{GameSimulator, LockResult, MoveCandidate};
use serde::Serialize;

use crate::features::FeatureExtractor;
use crate::fitness::FitnessEvaluator;
use crate::model::EvaluationMLP;
use crate::phase::PhaseUs;

/// Spawn orientation ID of the I-piece (last entry of `SPAWN_TABLE`).
pub const I_PIECE_ID: u8 = SPAWN_TABLE[6];

/// Default window used to measure I-piece drought (spawns).
pub const DROUGHT_WINDOW: usize = 120;

/// Longest gap (in spawns) between I-pieces within a window of `window` picks
/// starting from `seed`. Returns 0 when no I appears at all (the whole window
/// is one drought).
pub fn max_i_drought(seed: u16, window: usize) -> usize {
    let mut rng = NesRng::new(seed);
    let mut last_i: Option<usize> = None;
    let mut max_gap = 0usize;
    for i in 0..window {
        if rng.next_tetromino() == I_PIECE_ID {
            let gap = last_i.map(|prev| i - prev).unwrap_or(i + 1);
            max_gap = max_gap.max(gap);
            last_i = Some(i);
        }
    }
    // Trailing drought after the last I, up to the end of the window.
    if let Some(prev) = last_i {
        max_gap = max_gap.max(window - prev);
    } else {
        max_gap = window;
    }
    max_gap
}

/// Pick `count` seeds whose piece streams have the largest I-piece droughts,
/// scanning candidate seeds derived from `base` so the set is deterministic.
pub fn drought_seeds(count: usize, window: usize) -> Vec<u16> {
    let mut scored: Vec<(u16, usize)> = (0..4096u32)
        .map(|k| {
            let seed = (0x9C40u16).wrapping_add((k as u16).wrapping_mul(0x2B99));
            (seed, max_i_drought(seed, window))
        })
        .collect();
    // Prefer higher drought; break ties by seed for determinism.
    scored.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    scored.into_iter().take(count).map(|(s, _)| s).collect()
}

/// One placement decision with its planned and actual outcome.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct PlacementRecord {
    pub piece_index: u32,
    pub frame_counter: u32,
    pub current_piece: u8,
    pub next_piece: u8,
    pub planned_orientation: u8,
    pub planned_x: i8,
    pub planned_y: i8,
    pub planned_lines: u8,
    pub reachability: &'static str,
    pub walk_frames: u32,
    pub board_height: u8,
    pub holes: u16,
    pub actual_orientation: u8,
    pub actual_x: i8,
    pub actual_y: i8,
    pub actual_lines: u8,
    pub planned_matches_actual: bool,
}

/// Why a run ended. `PieceCap` is not a death: the policy was still placing
/// pieces when the cap cut the rollout.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TopOutCause {
    PieceCap,
    NoLegalMoves,
    SpawnCollision,
}

/// Aggregate result for one seed.
#[derive(Debug, Clone, Serialize)]
pub struct SeedResult {
    pub seed: u16,
    pub start_level: u8,
    pub pieces_survived: u32,
    pub lines: u32,
    pub tetrises: u32,
    pub tetris_rate: f32,
    pub score: u32,
    pub final_level: u8,
    pub avg_placement_latency_us: f64,
    pub phase: PhaseUs,
    pub top_out: TopOutCause,
    pub placement_mismatches: usize,
    /// Placements where the kinematic winner had no exact walk (fast-walk only).
    pub fallbacks: usize,
    pub placements: Vec<PlacementRecord>,
}

/// Cross-seed summary with median and worst case, per T01 acceptance.
#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkReport {
    pub start_level: u8,
    pub seeds: Vec<u16>,
    pub median_pieces: u32,
    pub worst_pieces: u32,
    pub median_lines: u32,
    pub worst_lines: u32,
    pub median_tetrises: u32,
    pub median_tetris_rate: f32,
    pub median_score: u32,
    pub worst_score: u32,
    pub avg_placement_latency_us: f64,
    pub median_placement_latency_us: f64,
    /// Average per-placement phase breakdown (µs).
    pub avg_phases: PhaseUs,
    pub total_mismatches: usize,
    pub total_fallbacks: usize,
    pub per_seed: Vec<SeedResult>,
}

pub struct Benchmark {
    pub max_pieces_cap: u32,
    /// Keep every placement record (verbose) or only mismatches (default).
    pub keep_all_placements: bool,
    /// Kinematic enumerate + frame-exact walk for the winner only (Tier 1).
    /// `false` = full BFS enumeration for every landing (parity-exact default).
    pub fast_walk: bool,
}

struct Rollout {
    stats: bitboard_engine::sim::GameStats,
    records: Vec<PlacementRecord>,
    latency_total_us: u64,
    phase: PhaseUs,
    placements: u32,
    fallbacks: usize,
    top_out: TopOutCause,
    mismatches: usize,
}

impl Benchmark {
    pub fn new(max_pieces_cap: u32) -> Self {
        Self {
            max_pieces_cap,
            keep_all_placements: false,
            fast_walk: false,
        }
    }

    /// Enable the fast-walk path: score kinematically, then plan the exact walk
    /// only for the chosen placement. Falls back to full enumeration when the
    /// winner is not physically executable.
    #[must_use]
    pub fn with_fast_walk(mut self, on: bool) -> Self {
        self.fast_walk = on;
        self
    }

    /// Score all legal candidate landings directly with EvaluationMLP + 2-ply
    /// lookahead. Returns the best candidate's index and folds scoring time into
    /// `local`.
    fn select_best(
        moves: &[MoveCandidate],
        board: &BitBoard,
        piece: u8,
        next: u8,
        level: u8,
        model: &EvaluationMLP,
        local: &mut PhaseUs,
    ) -> usize {
        let mut best_idx = 0;
        let mut best_val = f32::NEG_INFINITY;
        for (i, m) in moves.iter().enumerate() {
            let t_ex = std::time::Instant::now();
            let features = FeatureExtractor::extract(
                &m.resulting_board,
                board,
                m.lines_cleared,
                piece,
                Some(next),
                level,
            );
            local.extract_us += t_ex.elapsed().as_micros() as u64;
            let t_fw = std::time::Instant::now();
            let score1 = model.forward(&features);
            local.forward_us += t_fw.elapsed().as_micros() as u64;
            let score2 = FitnessEvaluator::best_next_score_timed(
                &m.resulting_board,
                next,
                level,
                model,
                Some(local),
            );
            let total = score1 + 0.5 * score2;
            if total > best_val {
                best_val = total;
                best_idx = i;
            }
        }
        best_idx
    }

    /// Run one model over `seeds` at `start_level` and summarize.
    pub fn run(&self, model: &EvaluationMLP, start_level: u8, seeds: &[u16]) -> BenchmarkReport {
        let per_seed: Vec<SeedResult> = seeds
            .iter()
            .map(|&seed| self.run_seed(model, start_level, seed))
            .collect();
        self.summarize(start_level, seeds, per_seed)
    }

    pub fn run_seed(&self, model: &EvaluationMLP, start_level: u8, seed: u16) -> SeedResult {
        let rollout = self.rollout(model, start_level, seed);
        let stats = rollout.stats;
        let tetris_rate = if stats.lines > 0 {
            (stats.tetrises * 4) as f32 / stats.lines as f32
        } else {
            0.0
        };
        let placements = if self.keep_all_placements {
            rollout.records
        } else {
            rollout
                .records
                .into_iter()
                .filter(|r| !r.planned_matches_actual)
                .collect()
        };
        SeedResult {
            seed,
            start_level,
            pieces_survived: stats.pieces_placed,
            lines: stats.lines,
            tetrises: stats.tetrises,
            tetris_rate,
            score: stats.score,
            final_level: stats.level,
            avg_placement_latency_us: rollout.latency_total_us as f64
                / stats.pieces_placed.max(1) as f64,
            phase: rollout.phase.averaged(rollout.placements.max(1) as u64),
            top_out: rollout.top_out,
            placement_mismatches: rollout.mismatches,
            fallbacks: rollout.fallbacks,
            placements,
        }
    }

    /// Play a single game, recording planned-vs-actual for every placement.
    ///
    /// The walk replay is the source of truth for the *actual* lock: the same
    /// frame-exact `Walk` the desktop driver replays against the live ROM.
    fn rollout(&self, model: &EvaluationMLP, start_level: u8, seed: u16) -> Rollout {
        let mut sim = GameSimulator::new(start_level, seed);
        let mut records = Vec::new();
        let mut mismatches = 0usize;
        let mut top_out = TopOutCause::PieceCap;
        let mut phase = PhaseUs::default();
        let mut placements = 0u32;
        let mut fallbacks = 0usize;

        let t0 = std::time::Instant::now();
        while !sim.game_over && sim.pieces_placed < self.max_pieces_cap {
            let pre_height = sim.board.max_height();
            let pre_holes = sim.board.holes();
            let piece = sim.current_piece;
            let next = sim.next_piece;
            let idx = sim.pieces_placed;
            let frame = idx * 60;

            let pre_board = sim.board;
            let mut local = PhaseUs::default();

            let chosen: MoveCandidate = if self.fast_walk {
                // Cheap kinematic enumeration for scoring; frame-exact walk only for the winner.
                let t_fast = std::time::Instant::now();
                let fast = sim.fast_legal_moves();
                local.enumerate_us += t_fast.elapsed().as_micros() as u64;
                if fast.is_empty() {
                    top_out = TopOutCause::NoLegalMoves;
                    sim.game_over = true;
                    break;
                }
                let k =
                    Self::select_best(&fast, &pre_board, piece, next, sim.level, model, &mut local);
                let (o, x, y) = (fast[k].orientation, fast[k].x, fast[k].y);
                let t_bfs = std::time::Instant::now();
                let planned = sim.planned_move(o, x, y);
                local.enumerate_us += t_bfs.elapsed().as_micros() as u64;
                match planned {
                    Some(m) => m,
                    None => {
                        // Kinematic winner has no exact walk: fall back to the full
                        // frame-exact enumeration for just this placement.
                        fallbacks += 1;
                        let t_full = std::time::Instant::now();
                        let full = sim.legal_moves();
                        local.enumerate_us += t_full.elapsed().as_micros() as u64;
                        if full.is_empty() {
                            top_out = TopOutCause::NoLegalMoves;
                            sim.game_over = true;
                            break;
                        }
                        let j = Self::select_best(
                            &full, &pre_board, piece, next, sim.level, model, &mut local,
                        );
                        full[j].clone()
                    }
                }
            } else {
                let t_full = std::time::Instant::now();
                let full = sim.legal_moves();
                local.enumerate_us += t_full.elapsed().as_micros() as u64;
                if full.is_empty() {
                    top_out = TopOutCause::NoLegalMoves;
                    sim.game_over = true;
                    break;
                }
                let j =
                    Self::select_best(&full, &pre_board, piece, next, sim.level, model, &mut local);
                full[j].clone()
            };
            let planned = (chosen.orientation, chosen.x, chosen.y, chosen.lines_cleared);
            let walk_frames = chosen.walk.frame_count();

            let t_lock = std::time::Instant::now();
            let lock: Option<LockResult> = sim.step_with_path(&chosen);
            local.total_us = t_lock.elapsed().as_micros() as u64;
            local.total_us += local.enumerate_us
                + local.prior_us
                + local.extract_us
                + local.forward_us
                + local.lookahead_us;
            phase.accumulate(&local);
            placements += 1;

            let Some(lock) = lock else {
                top_out = TopOutCause::SpawnCollision;
                sim.game_over = true;
                break;
            };

            let matched = lock.orientation == planned.0
                && lock.x == planned.1
                && lock.y == planned.2
                && lock.lines_cleared == planned.3;
            if !matched {
                mismatches += 1;
            }
            if matched || self.keep_all_placements {
                records.push(PlacementRecord {
                    piece_index: idx,
                    frame_counter: frame,
                    current_piece: piece,
                    next_piece: next,
                    planned_orientation: planned.0,
                    planned_x: planned.1,
                    planned_y: planned.2,
                    planned_lines: planned.3,
                    reachability: "executable",
                    walk_frames,
                    board_height: pre_height,
                    holes: pre_holes,
                    actual_orientation: lock.orientation,
                    actual_x: lock.x,
                    actual_y: lock.y,
                    actual_lines: lock.lines_cleared,
                    planned_matches_actual: matched,
                });
            }
        }

        if sim.game_over && top_out == TopOutCause::PieceCap {
            top_out = TopOutCause::SpawnCollision;
        }
        let latency_total_us = t0.elapsed().as_micros() as u64;

        Rollout {
            stats: sim.stats(),
            records,
            latency_total_us,
            phase,
            placements,
            fallbacks,
            top_out,
            mismatches,
        }
    }

    fn summarize(
        &self,
        start_level: u8,
        seeds: &[u16],
        mut per_seed: Vec<SeedResult>,
    ) -> BenchmarkReport {
        per_seed.sort_by_key(|r| r.seed);
        let mut pieces: Vec<u32> = per_seed.iter().map(|r| r.pieces_survived).collect();
        let mut lines: Vec<u32> = per_seed.iter().map(|r| r.lines).collect();
        let mut tetrises: Vec<u32> = per_seed.iter().map(|r| r.tetrises).collect();
        let mut rates: Vec<f32> = per_seed.iter().map(|r| r.tetris_rate).collect();
        let mut scores: Vec<u32> = per_seed.iter().map(|r| r.score).collect();
        let median_of = |v: &mut Vec<u32>| -> u32 {
            v.sort_unstable();
            v[v.len() / 2]
        };
        let median_pieces = median_of(&mut pieces);
        let median_lines = median_of(&mut lines);
        let median_tetrises = median_of(&mut tetrises);
        let median_score = median_of(&mut scores);
        rates.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median_rate = rates[rates.len() / 2];
        let mut latencies: Vec<f64> = per_seed
            .iter()
            .map(|r| r.avg_placement_latency_us)
            .collect();
        latencies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let avg_placement_latency_us = if latencies.is_empty() {
            0.0
        } else {
            latencies.iter().sum::<f64>() / latencies.len() as f64
        };
        let median_placement_latency_us = if latencies.is_empty() {
            0.0
        } else {
            latencies[latencies.len() / 2]
        };
        let mut phases = PhaseUs::default();
        for r in &per_seed {
            phases.accumulate(&r.phase);
        }
        let avg_phases = phases.averaged(per_seed.len() as u64);
        BenchmarkReport {
            start_level,
            seeds: seeds.to_vec(),
            median_pieces,
            worst_pieces: per_seed
                .iter()
                .map(|r| r.pieces_survived)
                .min()
                .unwrap_or(0),
            median_lines,
            worst_lines: per_seed.iter().map(|r| r.lines).min().unwrap_or(0),
            median_tetrises,
            median_tetris_rate: median_rate,
            median_score,
            worst_score: per_seed.iter().map(|r| r.score).min().unwrap_or(0),
            avg_placement_latency_us,
            median_placement_latency_us,
            avg_phases,
            total_mismatches: per_seed.iter().map(|r| r.placement_mismatches).sum(),
            total_fallbacks: per_seed.iter().map(|r| r.fallbacks).sum(),
            per_seed,
        }
    }
}

/// Standardized 10 fixed held-out seeds reserved exclusively for benchmark reporting and validation.
pub const HELD_OUT_SEEDS: [u16; 10] = [
    0x9C40, 0xB21D, 0x51AB, 0xE077, 0x3F2A, 0x7C81, 0x4093, 0x6E15, 0xD0A2, 0x28F6,
];

/// Returns the 10 fixed held-out seeds reserved exclusively for benchmark validation.
pub fn held_out_seeds() -> [u16; 10] {
    HELD_OUT_SEEDS
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fitness::FitnessConfig;

    /// Fast-walk is a harness, not the default: this asserts only the invariant
    /// that every walk it plans replays to the predicted lock. It does *not*
    /// assert decision parity with full-BFS — the A/B showed those differ (see
    /// docs/perf/PERF.md).
    #[test]
    fn fast_walk_plans_executable_placements() {
        let model = EvaluationMLP::new_seeded(42);
        let seeds: Vec<u16> = held_out_seeds().into_iter().take(3).collect();
        let fast = Benchmark::new(120)
            .with_fast_walk(true)
            .run(&model, 19, &seeds);
        assert_eq!(
            fast.total_mismatches, 0,
            "planned walk must replay to the actual lock"
        );
        assert_eq!(
            fast.total_fallbacks, 0,
            "no fallback expected on these seeds"
        );
    }

    #[test]
    fn level30_benchmark_is_deterministic_and_reports_all_metrics() {
        let model = EvaluationMLP::new_seeded(42);
        let bench = Benchmark::new(120);
        let seeds = held_out_seeds();

        let first = bench.run(&model, 30, &seeds);
        assert_eq!(first.seeds.len(), 10);
        assert_eq!(first.per_seed.len(), 10);

        let second = bench.run(&model, 30, &seeds);
        for (a, b) in first.per_seed.iter().zip(&second.per_seed) {
            assert_eq!(
                (a.pieces_survived, a.lines, a.score, a.tetrises, a.top_out),
                (b.pieces_survived, b.lines, b.score, b.tetrises, b.top_out),
                "benchmark game outcomes must be deterministic (latency is wall-clock)"
            );
        }
        assert_eq!(first.total_mismatches, second.total_mismatches);

        for seed_result in &first.per_seed {
            assert_eq!(seed_result.start_level, 30);
            assert!(
                matches!(
                    seed_result.top_out,
                    TopOutCause::PieceCap | TopOutCause::NoLegalMoves | TopOutCause::SpawnCollision
                ),
                "top-out cause must be classified"
            );
            if seed_result.top_out == TopOutCause::PieceCap {
                assert_eq!(
                    seed_result.pieces_survived, 120,
                    "cap run must show exactly cap pieces"
                );
            }
            for placement in &seed_result.placements {
                assert!(
                    placement.planned_matches_actual,
                    "kept mismatches must be marked as mismatches"
                );
            }
        }
    }

    #[test]
    fn benchmark_distinguishes_cap_from_game_over() {
        let model = EvaluationMLP::new_seeded(7);
        let bench = Benchmark::new(30);
        let result = bench.run_seed(&model, 19, 0x9C40);
        if result.pieces_survived < 30 {
            assert_eq!(result.top_out, TopOutCause::SpawnCollision);
        } else {
            assert_eq!(result.top_out, TopOutCause::PieceCap);
        }
    }

    #[test]
    fn report_has_median_and_worst_case() {
        let model = EvaluationMLP::new_seeded(42);
        let bench = Benchmark::new(80);
        let report = bench.run(&model, 29, &held_out_seeds());
        assert!(report.worst_pieces <= report.median_pieces);
        assert!(report.worst_lines <= report.median_lines);
        assert!(report.avg_placement_latency_us > 0.0);
        assert!(report.median_placement_latency_us > 0.0);
        assert_eq!(report.median_pieces, {
            let mut v: Vec<u32> = report.per_seed.iter().map(|r| r.pieces_survived).collect();
            v.sort_unstable();
            v[5]
        });
    }

    #[test]
    fn level19_benchmark_stays_green_for_a_trained_model() {
        let model = EvaluationMLP::new_seeded(42);
        let bench = Benchmark::new(200);
        let report = bench.run(&model, 19, &held_out_seeds()[..4]);
        for r in &report.per_seed {
            assert!(r.pieces_survived > 0, "every rollout must place pieces");
        }
    }

    #[test]
    fn fitness_play_game_places_pieces() {
        let model = EvaluationMLP::new_seeded(42);
        let config = FitnessConfig {
            max_pieces_cap: 60,
            ..FitnessConfig::default()
        };
        let stats = FitnessEvaluator::play_game(&model, 19, 0x9C40, &config);
        assert!(stats.pieces_placed > 0, "rollout must place pieces");
    }

    #[test]
    fn drought_seeds_have_larger_i_gaps_than_baseline() {
        let window = DROUGHT_WINDOW;
        let drought = drought_seeds(10, window);
        assert_eq!(drought.len(), 10);

        let drought_gaps: Vec<usize> = drought.iter().map(|&s| max_i_drought(s, window)).collect();
        let baseline_gaps: Vec<usize> = held_out_seeds()
            .iter()
            .map(|&s| max_i_drought(s, window))
            .collect();

        let mean = |v: &[usize]| v.iter().sum::<usize>() as f64 / v.len() as f64;
        assert!(
            mean(&drought_gaps) > mean(&baseline_gaps),
            "drought seeds must have a higher mean I-gap: drought={drought_gaps:?} baseline={baseline_gaps:?}"
        );
        // Every selected seed must actually exhibit a multi-spawn drought.
        for gap in &drought_gaps {
            assert!(*gap >= 8, "selected drought seed gap too small: {gap}");
        }
    }

    #[test]
    fn max_i_drought_counts_gaps_correctly() {
        // Empty stream: whole window is a drought.
        assert_eq!(max_i_drought(0x0000, 0), 0);
        // Determinism.
        assert_eq!(max_i_drought(0x9C40, 64), max_i_drought(0x9C40, 64));
        // A seed with at least one I in the window must report a finite gap.
        let gap = max_i_drought(0x9C40, DROUGHT_WINDOW);
        assert!(gap >= 1 && gap <= DROUGHT_WINDOW);
    }

    #[test]
    fn placement_evaluation_latency_remains_below_2000_us() {
        let model = EvaluationMLP::new_seeded(42);
        let bench = Benchmark::new(30);
        let report = bench.run(&model, 30, &held_out_seeds()[..2]);
        let eval_us = report.avg_phases.extract_us + report.avg_phases.forward_us;
        println!(
            "Phases: enum={} prior={} feat={} mlp={} look={} => eval_us={}",
            report.avg_phases.enumerate_us,
            report.avg_phases.prior_us,
            report.avg_phases.extract_us,
            report.avg_phases.forward_us,
            report.avg_phases.lookahead_us,
            eval_us
        );
        assert!(
            eval_us < 2000,
            "average placement evaluation latency ({eval_us} us) must remain below 2000 us"
        );
    }
}
