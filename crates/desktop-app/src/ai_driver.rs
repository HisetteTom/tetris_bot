//! Neural AI driver evaluating board states via EvaluationMLP and replaying
//! frame-exact controller walks to the chosen landing.

use ai_agent::{
    CheckpointManager, EvaluationMLP, FeatureExtractor, FitnessEvaluator, HandPrior, PhaseUs,
};
use bitboard_engine::board::BitBoard;
use bitboard_engine::pieces;
use bitboard_engine::reachability::rot_taps;
use bitboard_engine::walk::{fall_frames, plan_walks, spawn_anchor, Placement};
use std::path::Path;
use std::time::Instant;

use crate::ai_hud::AiTelemetry;
use crate::bot::{hold, no_input, Pad, Plan, SpawnLatch, Step};
use crate::state::{piece_id_to_name, RamState};

const PLAY_STATE_ACTIVE: u8 = 1;

#[allow(dead_code)]
pub struct AiDriver {
    pub model: EvaluationMLP,
    pub model_name: String,
    pub generation: usize,
    latch: SpawnLatch,
    target: Option<(u8, i8)>,
    cur_piece: u8,
    chosen_lines: u8,
    next: u8,
    level: u8,
    step: Step,
    toggle: bool,
    rot_failures: u8,
    last_press_orient: u8,
    pub telemetry: AiTelemetry,
}

impl AiDriver {
    pub fn new_default() -> Self {
        let best_path = Path::new("checkpoints/best.bin");
        let latest_path = Path::new("checkpoints/latest.bin");

        let (model, model_name, gen) = if best_path.exists() {
            if let Ok(payload) = CheckpointManager::load_checkpoint(best_path) {
                (
                    payload.best_model,
                    format!("Gen {:04} (Best)", payload.generation),
                    payload.generation,
                )
            } else {
                Self::fallback_model()
            }
        } else if latest_path.exists() {
            if let Ok(payload) = CheckpointManager::load_checkpoint(latest_path) {
                (
                    payload.best_model,
                    format!("Gen {:04} (Latest)", payload.generation),
                    payload.generation,
                )
            } else {
                Self::fallback_model()
            }
        } else {
            Self::fallback_model()
        };

        let telemetry = AiTelemetry {
            model_name: model_name.clone(),
            generation: gen,
            candidates_count: 0,
            top_candidates: Vec::new(),
            chosen_x: 0,
            chosen_orientation: 0,
            chosen_score: 0.0,
            latency_us: 0,
            active_driver: "Neural AI",
            phases: PhaseUs::default(),
        };

        Self {
            model,
            model_name,
            generation: gen,
            latch: SpawnLatch::default(),
            target: None,
            cur_piece: 0,
            chosen_lines: 0,
            next: 0,
            level: 0,
            step: Step::Idle,
            toggle: true,
            rot_failures: 0,
            last_press_orient: u8::MAX,
            telemetry,
        }
    }

    fn fallback_model() -> (EvaluationMLP, String, usize) {
        (
            EvaluationMLP::new_seeded(42),
            "Random Initialized".to_string(),
            0,
        )
    }

    /// The current walk target as a heuristic-bot `Plan` for the shared HUD.
    pub fn plan(&self) -> Option<Plan> {
        let (orientation, x) = self.target?;
        Some(Plan {
            orientation,
            x,
            score: self.telemetry.chosen_score,
            lines: self.chosen_lines,
            piece: piece_id_to_name(self.cur_piece),
        })
    }

    pub fn step(&self) -> Step {
        self.step
    }

    /// Score every executable placement with HandPrior + EvaluationMLP (2-ply lookahead)
    /// and return the winning physical Placement.
    pub fn choose_placement(&mut self, state: &RamState) -> Option<Placement> {
        let t0 = Instant::now();
        let mut phases = PhaseUs::default();
        let board = BitBoard(state.board);
        let anchor = spawn_anchor(state.current_piece_id);
        let max_frames = fall_frames(state.level, 0, 20) + 40;

        let t_enum = Instant::now();
        let placements = plan_walks(
            state.level,
            &board,
            state.current_piece_id,
            anchor,
            max_frames,
        );
        phases.enumerate_us = t_enum.elapsed().as_micros() as u64;

        struct Cand {
            placement: Placement,
            prior: f32,
            stats: bitboard_engine::BoardStats,
        }

        let mut candidates: Vec<Cand> = Vec::with_capacity(36);

        if placements.is_empty() {
            // Near-ceiling fallback: unconstrained legal landings
            for &ori in pieces::orientations_for(state.current_piece_id).unwrap_or(&[]) {
                if let Some(cells) = pieces::cells(ori) {
                    let min_dx = cells.iter().map(|c| c.0).min().unwrap_or(0);
                    let max_dx = cells.iter().map(|c| c.0).max().unwrap_or(0);
                    for x in (-min_dx)..=(9 - max_dx) {
                        if let Some(y) = board.landing(&cells, x) {
                            let (resulting_board, lines_cleared) = board.place(&cells, x, y);
                            let stats = resulting_board.stats();
                            let prior = HandPrior::evaluate_with(&stats, lines_cleared, state.level);
                            candidates.push(Cand {
                                placement: Placement {
                                    orientation: ori,
                                    x,
                                    y,
                                    lines_cleared,
                                    resulting_board,
                                    walk: bitboard_engine::reachability::Walk::default(),
                                },
                                prior,
                                stats,
                            });
                        }
                    }
                }
            }
        } else {
            let t_prior = Instant::now();
            candidates = placements
                .into_iter()
                .map(|p| {
                    let stats = p.resulting_board.stats();
                    let prior = HandPrior::evaluate_with(&stats, p.lines_cleared, state.level);
                    Cand {
                        placement: p,
                        prior,
                        stats,
                    }
                })
                .collect();
            phases.prior_us = t_prior.elapsed().as_micros() as u64;
        }

        if candidates.is_empty() {
            return None;
        }

        self.telemetry.candidates_count = candidates.len();

        candidates.sort_by(|a, b| {
            b.prior
                .partial_cmp(&a.prior)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut evaluated: Vec<(usize, f32)> = Vec::with_capacity(10);
        for (idx, cand) in candidates.iter().enumerate().take(10) {
            let t_ex = Instant::now();
            let features = FeatureExtractor::extract_with(
                &cand.stats,
                &cand.placement.resulting_board,
                &board,
                cand.placement.lines_cleared,
                state.current_piece_id,
                Some(state.next_piece_id),
                state.level,
            );
            phases.extract_us += t_ex.elapsed().as_micros() as u64;

            let t_fw = Instant::now();
            let score1 = cand.prior + self.model.forward(&features);
            phases.forward_us += t_fw.elapsed().as_micros() as u64;

            let score2 = FitnessEvaluator::best_next_score_timed(
                &cand.placement.resulting_board,
                state.next_piece_id,
                state.level,
                &self.model,
                Some(&mut phases),
            );
            let total_score = score1 + 0.5 * score2;
            evaluated.push((idx, total_score));
        }

        evaluated.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let (best_cand_idx, best_score) = evaluated.first().copied()?;

        phases.total_us = t0.elapsed().as_micros() as u64;
        self.telemetry.latency_us = phases.total_us as u128;
        self.telemetry.phases = phases;

        self.telemetry.top_candidates = evaluated
            .iter()
            .take(3)
            .map(|&(idx, score)| {
                let c = &candidates[idx];
                (c.placement.x, c.placement.orientation, score)
            })
            .collect();

        let best_cand = candidates.swap_remove(best_cand_idx);
        self.telemetry.chosen_x = best_cand.placement.x;
        self.telemetry.chosen_orientation = best_cand.placement.orientation;
        self.telemetry.chosen_score = best_score;

        Some(best_cand.placement)
    }

    /// Pad control loop for the Neural AI.
    ///
    /// Evaluates placement once on spawn, then steers with simultaneous
    /// rotation and lateral shift taps. The moment the piece is aligned
    /// over the target column, it holds DOWN to fast-drop into place.
    pub fn pad(&mut self, state: &RamState) -> Pad {
        let spawned = self.latch.tick(state.play_state);

        // Only drive active gameplay (game_mode 4..=6).
        if !(4u8..=6).contains(&state.game_mode) {
            self.target = None;
            self.step = Step::Idle;
            return no_input();
        }

        if spawned {
            self.cur_piece = state.current_piece_id;
            self.next = state.next_piece_id;
            self.level = state.level;
            self.toggle = true;
            self.rot_failures = 0;
            self.last_press_orient = u8::MAX;

            if let Some(chosen) = self.choose_placement(state) {
                self.chosen_lines = chosen.lines_cleared;
                self.telemetry.chosen_x = chosen.x;
                self.telemetry.chosen_orientation = chosen.orientation;
                self.target = Some((chosen.orientation, chosen.x));
            } else {
                self.target = None;
            }
        }

        if state.play_state != PLAY_STATE_ACTIVE {
            self.step = Step::Idle;
            return no_input();
        }

        let Some((target_ori, target_x)) = self.target else {
            self.step = Step::Idle;
            return no_input();
        };

        let (rot, btn_is_b) = rot_taps(state.current_piece_id, target_ori);
        let dir = match target_x.cmp(&state.piece_x) {
            std::cmp::Ordering::Less => -1,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        };

        // 1. Aligned: SOFT DROP! Locks fast, snappy, zero waiting.
        if rot == 0 && dir == 0 {
            self.step = Step::Drop;
            return hold(false, false, true, false, false);
        }

        // 2. Alternate press and release frames for clean edge detection
        if !self.toggle {
            self.toggle = true;
            self.step = Step::Idle;
            return no_input();
        }
        self.toggle = false;

        let rotating = rot > 0;
        if rotating {
            if state.current_piece_id == self.last_press_orient {
                self.rot_failures = self.rot_failures.saturating_add(1);
            } else {
                self.rot_failures = 0;
            }
            self.last_press_orient = state.current_piece_id;
        } else {
            self.rot_failures = 0;
        }

        if self.rot_failures >= 4 {
            // Blocked from rotating (e.g. against stack wall): drop in current orientation
            self.target = Some((state.current_piece_id, target_x));
            self.rot_failures = 0;
        }

        self.step = if rotating {
            if btn_is_b {
                Step::RotateCcw
            } else {
                Step::Rotate
            }
        } else if dir < 0 {
            Step::Left
        } else {
            Step::Right
        };

        hold(
            rotating && !btn_is_b,
            rotating && btn_is_b,
            false,
            dir < 0,
            dir > 0,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bot::{BTN_A, BTN_B, BTN_DOWN, BTN_LEFT, BTN_RIGHT};

    fn ram(piece: u8, x: i8, y: i8, level: u8, board: &[u16; 20]) -> RamState {
        RamState {
            game_mode: 4,
            play_state: PLAY_STATE_ACTIVE,
            level,
            current_piece_id: piece,
            next_piece_id: 0,
            piece_x: x,
            piece_y: y,
            board: *board,
            ..RamState::default()
        }
    }

    #[test]
    fn ai_driver_positions_and_fast_drops() {
        let board = [0u16; 20];
        let state = ram(0, 5, 0, 9, &board); // T piece at (5, 0)
        let mut ai = AiDriver::new_default();

        // Prime the spawn latch
        let pre_state = RamState {
            play_state: 0,
            ..state
        };
        ai.pad(&pre_state);

        // Frame 1: Spawn frame, plans move and initiates tap
        let _pad1 = ai.pad(&state);
        assert!(ai.plan().is_some());

        // Force a target plan to test controller behavior
        let target_ori = 0;
        let target_x = 7;
        ai.target = Some((target_ori, target_x));
        ai.toggle = true;

        // Press frame: should shift right
        let pad_press = ai.pad(&state);
        assert_eq!(ai.step(), Step::Right);
        assert!(pad_press[BTN_RIGHT].1);
        assert!(!pad_press[BTN_LEFT].1 && !pad_press[BTN_DOWN].1);

        // Release frame: no buttons
        let pad_release = ai.pad(&state);
        assert!(pad_release.iter().all(|(_, d)| !*d));

        // State positioned: should fast-drop (hold DOWN)
        let positioned_state = ram(target_ori, target_x, 3, 9, &board);
        let pad_drop = ai.pad(&positioned_state);
        assert_eq!(ai.step(), Step::Drop);
        assert!(pad_drop[BTN_DOWN].1);
        assert!(
            !pad_drop[BTN_A].1
                && !pad_drop[BTN_B].1
                && !pad_drop[BTN_LEFT].1
                && !pad_drop[BTN_RIGHT].1
        );
    }

    #[test]
    fn test_choose_placement_debug() {
        let mut ai = AiDriver::new_default();
        let board = [0u16; 20];
        let state = ram(0x02, 5, 0, 29, &board); // T piece at level 29
        let p = ai.choose_placement(&state);
        println!("CHOSEN: {:?}", p.as_ref().map(|x| (x.orientation, x.x, x.y, x.walk.len())));
        assert!(p.is_some());
    }
}
