//! Neural AI driver evaluating board states via EvaluationMLP and driving
//! the NES pad with frame-exact taps and soft-drop lock speed.

use ai_agent::{CheckpointManager, EvaluationMLP, FeatureExtractor, FitnessEvaluator, HandPrior};
use bitboard_engine::board::BitBoard;
use bitboard_engine::pieces;
use bitboard_engine::reachability::{frames_left, rot_taps, walk_cost, Reach};
use std::path::Path;
use std::time::Instant;

use crate::ai_hud::AiTelemetry;
use crate::bot::{hold, no_input, Pad, Plan, SpawnLatch, Step};
use crate::state::{piece_id_to_name, RamState};

const PLAY_STATE_ACTIVE: u8 = 1;
const ROT_FAILURE_LIMIT: u8 = 2;

#[allow(dead_code)]
pub struct AiDriver {
    pub model: EvaluationMLP,
    pub model_name: String,
    pub generation: usize,
    latch: SpawnLatch,
    plan: Option<Plan>,
    next: u8,
    level: u8,
    toggle: bool,
    step: Step,
    last_press_orient: u8,
    rot_failures: u8,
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
        };

        Self {
            model,
            model_name,
            generation: gen,
            latch: SpawnLatch::default(),
            plan: None,
            next: 0,
            level: 0,
            toggle: true,
            step: Step::Idle,
            last_press_orient: u8::MAX,
            rot_failures: 0,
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

    #[allow(dead_code)]
    pub fn plan(&self) -> Option<Plan> {
        self.plan
    }

    #[allow(dead_code)]
    pub fn step(&self) -> Step {
        self.step
    }

    /// Score every reachable placement with HandPrior + EvaluationMLP (2-ply lookahead).
    pub fn choose_placement(
        &mut self,
        state: &RamState,
        reach: Option<Reach>,
        allowed_orientations: Option<&[u8]>,
    ) -> Option<Plan> {
        let t0 = Instant::now();
        let board = BitBoard(state.board);
        let orientations = allowed_orientations
            .or_else(|| pieces::orientations_for(state.current_piece_id))?;

        struct Cand {
            orientation: u8,
            x: i8,
            lines: u8,
            resulting_board: BitBoard,
            prior: f32,
        }

        let mut candidates: Vec<Cand> = Vec::with_capacity(36);

        for &orientation in orientations {
            let Some(cells) = pieces::cells(orientation) else {
                continue;
            };
            let min_dx = cells.iter().map(|c| c.0).min().unwrap_or(0);
            let max_dx = cells.iter().map(|c| c.0).max().unwrap_or(0);
            for x in (-min_dx)..=(9 - max_dx) {
                let Some(y) = board.landing(&cells, x) else {
                    continue;
                };
                if let Some(r) = reach {
                    let cost = walk_cost(&r, orientation, x);
                    let avail = frames_left(state.level, r.y, y);
                    if cost > 0 && (cost as i32 + 2) > avail {
                        continue;
                    }
                }
                let (resulting_board, lines_cleared) = board.place(&cells, x, y);
                let prior = HandPrior::evaluate(&resulting_board, lines_cleared, state.level);
                candidates.push(Cand {
                    orientation,
                    x,
                    lines: lines_cleared,
                    resulting_board,
                    prior,
                });
            }
        }

        if candidates.is_empty() && reach.is_some() {
            // Outrun or blocked: fallback to unconstrained landing
            return self.choose_placement(state, None, allowed_orientations);
        }

        if candidates.is_empty() {
            return None;
        }

        self.telemetry.candidates_count = candidates.len();

        // Sort candidates by HandPrior descending to shortlist top 10
        candidates
            .sort_by(|a, b| b.prior.partial_cmp(&a.prior).unwrap_or(std::cmp::Ordering::Equal));

        let mut evaluated: Vec<(i8, u8, f32, u8)> = Vec::new(); // (x, ori, total_score, lines)
        for cand in candidates.iter().take(10) {
            let features = FeatureExtractor::extract(
                &cand.resulting_board,
                &board,
                cand.lines,
                state.current_piece_id,
                Some(state.next_piece_id),
                state.level,
            );
            let score1 = cand.prior + self.model.forward(&features);
            let score2 = FitnessEvaluator::best_next_score(
                &cand.resulting_board,
                state.next_piece_id,
                state.level,
                &self.model,
            );
            let total_score = score1 + 0.5 * score2;
            evaluated.push((cand.x, cand.orientation, total_score, cand.lines));
        }

        evaluated.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        let best = evaluated.first()?;

        self.telemetry.latency_us = t0.elapsed().as_micros();
        self.telemetry.chosen_x = best.0;
        self.telemetry.chosen_orientation = best.1;
        self.telemetry.chosen_score = best.2;
        self.telemetry.top_candidates = evaluated
            .iter()
            .take(3)
            .map(|&(x, ori, score, _)| (x, ori, score))
            .collect();

        Some(Plan {
            orientation: best.1,
            x: best.0,
            score: best.2,
            lines: best.3,
            piece: piece_id_to_name(state.current_piece_id),
        })
    }

    /// Pad control loop for the Neural AI.
    ///
    /// Evaluates placement on piece spawn. Drives orientation and lateral positioning
    /// using alternating simultaneous taps, and holds DOWN once aligned to lock fast.
    pub fn pad(&mut self, state: &RamState) -> Pad {
        let spawned = self.latch.tick(state.play_state);

        // Only drive active gameplay (game_mode 4..=6).
        if !(4u8..=6).contains(&state.game_mode) {
            self.plan = None;
            self.step = Step::Idle;
            return no_input();
        }

        if spawned {
            let reach = Reach {
                orientation: state.current_piece_id,
                x: state.piece_x,
                y: state.piece_y,
            };
            self.plan = self.choose_placement(state, Some(reach), None);
            self.next = state.next_piece_id;
            self.level = state.level;
            self.toggle = true;
            self.last_press_orient = u8::MAX;
            self.rot_failures = 0;
        }

        if state.play_state != PLAY_STATE_ACTIVE {
            self.step = Step::Idle;
            return no_input();
        }

        // Replan when the piece is outrun by gravity or rotation is physically blocked.
        if let Some(plan) = self.plan {
            let reach = Reach {
                orientation: state.current_piece_id,
                x: state.piece_x,
                y: state.piece_y,
            };
            let outrun = pieces::cells(plan.orientation)
                .and_then(|cells| {
                    let board = BitBoard(state.board);
                    board.landing(&cells, plan.x)
                })
                .map(|y| {
                    let cost = walk_cost(&reach, plan.orientation, plan.x);
                    cost > 0 && (cost as i32 + 2) > frames_left(self.level, reach.y, y)
                })
                .unwrap_or(true);

            if outrun {
                self.plan = self.choose_placement(state, Some(reach), None);
            } else if self.rot_failures >= ROT_FAILURE_LIMIT {
                let allowed = [state.current_piece_id];
                self.plan = self.choose_placement(state, Some(reach), Some(&allowed));
                self.rot_failures = 0;
            }
        }

        if self.plan.is_none() {
            // Nothing reachable under constraints: fallback to best board landing.
            self.plan = self.choose_placement(state, None, None);
        }

        let Some(plan) = self.plan else {
            self.step = Step::Idle;
            return no_input();
        };

        let (rot, btn_is_b) = rot_taps(state.current_piece_id, plan.orientation);
        let dir = match plan.x.cmp(&state.piece_x) {
            std::cmp::Ordering::Less => -1,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        };

        if rot == 0 && dir == 0 {
            // Positioned! Holding down soft-drops fast into place.
            self.step = Step::Drop;
            return hold(false, false, true, false, false);
        }

        // Alternate press and release frames so the NES registers each edge.
        if !self.toggle {
            self.toggle = true;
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
        ai.plan = Some(Plan {
            orientation: target_ori,
            x: target_x,
            score: 100.0,
            lines: 0,
            piece: "T",
        });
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
        assert!(!pad_drop[BTN_A].1 && !pad_drop[BTN_B].1 && !pad_drop[BTN_LEFT].1 && !pad_drop[BTN_RIGHT].1);
    }
}
