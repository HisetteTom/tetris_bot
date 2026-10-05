//! Neural AI driver evaluating board states via EvaluationMLP and replaying
//! frame-exact controller walks to the chosen landing.

use ai_agent::{
    CheckpointManager, EvaluationMLP, FeatureExtractor, FitnessEvaluator, PhaseUs,
};
use bitboard_engine::board::BitBoard;
use bitboard_engine::pieces;
use bitboard_engine::walk::{fall_frames, plan_walks, spawn_anchor, Anchor, Placement, Walk};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::ai_hud::AiTelemetry;
use crate::bot::{frame_to_pad, no_input, Pad, Plan, SpawnLatch, Step};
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
    pub current_walk: Option<Walk>,
    pub walk_step_idx: usize,
    pub desync_count: u32,
    pub telemetry: AiTelemetry,
}

impl AiDriver {
    pub fn new_default() -> Self {
        let best_path = if Path::new("checkpoints/best.bin").exists() {
            PathBuf::from("checkpoints/best.bin")
        } else if Path::new("../../checkpoints/best.bin").exists() {
            PathBuf::from("../../checkpoints/best.bin")
        } else if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
            let p = Path::new(&manifest).join("../../checkpoints/best.bin");
            if p.exists() { p } else { PathBuf::from("checkpoints/best.bin") }
        } else {
            PathBuf::from("checkpoints/best.bin")
        };

        let latest_path = if Path::new("checkpoints/latest.bin").exists() {
            PathBuf::from("checkpoints/latest.bin")
        } else {
            PathBuf::from("../../checkpoints/latest.bin")
        };

        let (model, model_name, gen) = if best_path.exists() {
            match CheckpointManager::load_checkpoint(&best_path) {
                Ok(payload) => (
                    payload.best_model,
                    format!("Gen {:04} (Best)", payload.generation),
                    payload.generation,
                ),
                Err(e) => {
                    eprintln!("Failed to load {}: {e}", best_path.display());
                    Self::fallback_model()
                }
            }
        } else if latest_path.exists() {
            match CheckpointManager::load_checkpoint(&latest_path) {
                Ok(payload) => (
                    payload.best_model,
                    format!("Gen {:04} (Latest)", payload.generation),
                    payload.generation,
                ),
                Err(e) => {
                    eprintln!("Failed to load {}: {e}", latest_path.display());
                    Self::fallback_model()
                }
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
            current_walk: None,
            walk_step_idx: 0,
            desync_count: 0,
            telemetry,
        }
    }

    fn fallback_model() -> (EvaluationMLP, String, usize) {
        (
            EvaluationMLP::new_baseline(),
            "Baseline Elite".to_string(),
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

    /// Score every executable placement directly with EvaluationMLP (2-ply lookahead)
    /// and return the winning physical Placement.
    pub fn choose_placement(&mut self, state: &RamState, anchor: Anchor) -> Option<Placement> {
        let t0 = Instant::now();
        let mut phases = PhaseUs::default();
        let board = BitBoard(state.board);
        let max_frames = fall_frames(state.level, anchor.y, 20) + 40;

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
                            candidates.push(Cand {
                                placement: Placement {
                                    orientation: ori,
                                    x,
                                    y,
                                    lines_cleared,
                                    resulting_board,
                                    walk: bitboard_engine::reachability::Walk::default(),
                                },
                                stats,
                            });
                        }
                    }
                }
            }
        } else {
            candidates = placements
                .into_iter()
                .map(|p| {
                    let stats = p.resulting_board.stats();
                    Cand {
                        placement: p,
                        stats,
                    }
                })
                .collect();
        }

        if candidates.is_empty() {
            return None;
        }

        self.telemetry.candidates_count = candidates.len();

        let mut evaluated: Vec<(usize, f32)> = Vec::with_capacity(candidates.len());
        for (idx, cand) in candidates.iter().enumerate() {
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
            let score1 = self.model.forward(&features);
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
    /// Evaluates placement on spawn and replays exact frame-by-frame Joypad button sequences
    /// from the Controller Walk BFS (`plan_walks`). Monitors real-time RAM desyncs and
    /// replans immediately from live coordinates if a deviation occurs mid-fall.
    pub fn pad(&mut self, state: &RamState) -> Pad {
        // Only drive active gameplay (game_mode 4..=6) when drop speed is initialized.
        if !(4u8..=6).contains(&state.game_mode) || state.drop_speed == 0 {
            self.current_walk = None;
            self.target = None;
            self.step = Step::Idle;
            self.latch.reset();
            return no_input();
        }

        let spawned = self.latch.tick(state.play_state);

        if state.play_state != PLAY_STATE_ACTIVE {
            self.current_walk = None;
            self.target = None;
            self.step = Step::Idle;
            return no_input();
        }

        if spawned {
            self.cur_piece = state.current_piece_id;
            self.next = state.next_piece_id;
            self.level = state.level;

            let anchor = Anchor {
                orientation: state.current_piece_id,
                x: state.piece_x,
                y: state.piece_y,
                fall_timer: state.fall_timer,
            };

            if let Some(chosen) = self.choose_placement(state, anchor) {
                self.chosen_lines = chosen.lines_cleared;
                self.telemetry.chosen_x = chosen.x;
                self.telemetry.chosen_orientation = chosen.orientation;
                self.target = Some((chosen.orientation, chosen.x));
                self.current_walk = Some(chosen.walk);
                self.walk_step_idx = 0;
            } else {
                self.current_walk = None;
                self.target = None;
            }
        }

        let Some(ref walk) = self.current_walk else {
            self.step = Step::Idle;
            return no_input();
        };

        if self.walk_step_idx >= walk.frames.len() {
            self.step = Step::Drop;
            return crate::bot::hold(false, false, true, false, false);
        }

        // Real-time RAM desync monitoring: verify active piece coordinates against expected walk step
        let desync = if self.walk_step_idx < walk.expected.len() {
            let (exp_ori, exp_x, exp_y) = walk.expected[self.walk_step_idx];
            state.current_piece_id != exp_ori || state.piece_x != exp_x || state.piece_y != exp_y
        } else {
            false
        };

        if desync {
            self.desync_count += 1;
            let (exp_ori, exp_x, exp_y) = walk.expected[self.walk_step_idx];
            eprintln!(
                "DESYNC #{}: piece={} ram=({},{}.{}) vs exp=({},{}.{}) step={}/{}",
                self.desync_count,
                state.current_piece_id,
                state.current_piece_id,
                state.piece_x,
                state.piece_y,
                exp_ori,
                exp_x,
                exp_y,
                self.walk_step_idx,
                walk.frames.len(),
            );
            let live_anchor = Anchor {
                orientation: state.current_piece_id,
                x: state.piece_x,
                y: state.piece_y,
                fall_timer: state.fall_timer,
            };
            if let Some(new_chosen) = self.choose_placement(state, live_anchor) {
                self.chosen_lines = new_chosen.lines_cleared;
                self.telemetry.chosen_x = new_chosen.x;
                self.telemetry.chosen_orientation = new_chosen.orientation;
                self.target = Some((new_chosen.orientation, new_chosen.x));
                self.current_walk = Some(new_chosen.walk);
                self.walk_step_idx = 0;
            } else {
                self.current_walk = None;
                self.target = None;
                self.step = Step::Idle;
                return no_input();
            }
        }

        let walk = self.current_walk.as_ref().unwrap();
        if self.walk_step_idx >= walk.frames.len() {
            self.step = Step::Drop;
            return crate::bot::hold(false, false, true, false, false);
        }

        let frame = walk.frames[self.walk_step_idx];
        self.walk_step_idx += 1;
        self.step = Step::from(frame);
        frame_to_pad(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ram(piece: u8, x: i8, y: i8, level: u8, board: &[u16; 20]) -> RamState {
        RamState {
            game_mode: 4,
            play_state: PLAY_STATE_ACTIVE,
            level,
            current_piece_id: piece,
            next_piece_id: 0,
            piece_x: x,
            piece_y: y,
            drop_speed: 1,
            board: *board,
            ..RamState::default()
        }
    }

    #[test]
    fn ai_driver_positions_and_streams_walk() {
        let board = [0u16; 20];
        let state = ram(0, 5, 0, 9, &board); // T piece at (5, 0)
        let mut ai = AiDriver::new_default();

        // Prime the spawn latch
        let pre_state = RamState {
            play_state: 0,
            ..state
        };
        ai.pad(&pre_state);

        // Frame 1: Spawn frame, plans move and initiates walk
        let _pad1 = ai.pad(&state);
        assert!(ai.plan().is_some());
        assert!(ai.current_walk.is_some());
        assert_eq!(ai.desync_count, 0);
    }

    #[test]
    fn ai_driver_detects_and_recovers_from_desync() {
        let board = [0u16; 20];
        let state = ram(0, 5, 0, 9, &board);
        let mut ai = AiDriver::new_default();

        let pre_state = RamState {
            play_state: 0,
            ..state
        };
        ai.pad(&pre_state);
        ai.pad(&state); // plans walk
        assert_eq!(ai.desync_count, 0);

        // Artificially change coordinates to simulate mid-fall collision or dropped frame
        let desynced_state = ram(0, 7, 2, 9, &board);
        ai.pad(&desynced_state);
        assert_eq!(ai.desync_count, 1, "desync should be detected and recorded");
        assert!(ai.current_walk.is_some(), "replan should yield a new walk");
    }

    #[test]
    fn test_choose_placement_debug() {
        let mut ai = AiDriver::new_default();
        let board = [0u16; 20];
        let state = ram(0x02, 5, 0, 29, &board); // T piece at level 29
        let anchor = spawn_anchor(0x02);
        let p = ai.choose_placement(&state, anchor);
        println!("CHOSEN: {:?}", p.as_ref().map(|x| (x.orientation, x.x, x.y, x.walk.len())));
        assert!(p.is_some());
    }
}
