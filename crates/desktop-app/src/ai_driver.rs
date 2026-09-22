//! Neural AI driver evaluating board states via EvaluationMLP and replaying
//! frame-exact controller walks to the chosen landing.

use ai_agent::{CheckpointManager, EvaluationMLP, FeatureExtractor, FitnessEvaluator};
use bitboard_engine::board::BitBoard;
use bitboard_engine::walk::{plan_walks, Anchor, Placement};
use std::path::Path;
use std::time::Instant;

use crate::ai_hud::AiTelemetry;
use crate::bot::{hold, no_input, Pad, Plan, SpawnLatch, Step};
use crate::state::RamState;

const PLAY_STATE_ACTIVE: u8 = 1;

#[allow(dead_code)]
pub struct AiDriver {
    pub model: EvaluationMLP,
    pub model_name: String,
    pub generation: usize,
    latch: SpawnLatch,
    walk_queue: Vec<bitboard_engine::reachability::Frame>,
    target: Option<(u8, i8)>,
    last_frame: Option<bitboard_engine::reachability::Frame>,
    next: u8,
    level: u8,
    step: Step,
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
            walk_queue: Vec::new(),
            target: None,
            last_frame: None,
            next: 0,
            level: 0,
            step: Step::Idle,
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
    #[allow(dead_code)]
    pub fn plan(&self) -> Option<Plan> {
        let (orientation, x) = self.target?;
        Some(Plan {
            orientation,
            x,
            score: self.telemetry.chosen_score,
            lines: 0,
            piece: "--",
        })
    }

    #[allow(dead_code)]
    pub fn step(&self) -> Step {
        self.step
    }

    /// Score every executable placement with 2-ply lookahead and keep the best.
    fn choose_placement(&mut self, state: &RamState) -> Option<Placement> {
        let t0 = Instant::now();
        let board = BitBoard(state.board);
        let anchor = Anchor {
            orientation: state.current_piece_id,
            x: state.piece_x,
            y: state.piece_y,
            fall_timer: state.fall_timer,
        };
        let max_frames = (20 - state.piece_y.max(0)) as u32
            * bitboard_engine::reachability::frames_per_row(state.level) as u32
            + 40;

        let placements = plan_walks(
            state.level,
            &board,
            state.current_piece_id,
            anchor,
            max_frames,
        );
        let mut best: Option<(f32, Placement)> = None;
        for p in placements {
            let features = FeatureExtractor::extract(
                &p.resulting_board,
                &board,
                p.lines_cleared,
                state.next_piece_id,
                state.level,
            );
            let score1 = self.model.forward(&features);
            let score2 = FitnessEvaluator::best_next_score(
                &p.resulting_board,
                state.next_piece_id,
                state.level,
                &self.model,
            );
            let score = score1 + 0.5 * score2;
            if best.as_ref().is_none_or(|(b, _)| score > *b) {
                best = Some((score, p));
            }
        }

        self.telemetry.latency_us = t0.elapsed().as_micros();
        let (score, chosen) = best?;
        self.telemetry.candidates_count += 1;
        self.telemetry.chosen_x = chosen.x;
        self.telemetry.chosen_orientation = chosen.orientation;
        self.telemetry.chosen_score = score;
        Some(chosen)
    }

    /// Pad control loop for the Neural AI.
    ///
    /// Replays the planned walk frame-by-frame. On spawn the BFS planner
    /// scores every executable placement; the walk of the best is queued.
    /// If the ROM state diverges from the walk's expectations (a press failed
    /// to take effect, the piece fell further than modeled), the queue is
    /// dropped and replanned from the actual state as a fallback.
    pub fn pad(&mut self, state: &RamState) -> Pad {
        let spawned = self.latch.tick(state.play_state);

        if !(4u8..=6).contains(&state.game_mode) {
            self.walk_queue.clear();
            self.target = None;
            self.step = Step::Idle;
            return no_input();
        }

        if spawned {
            self.last_frame = None;
            match self.choose_placement(state) {
                Some(chosen) => {
                    self.telemetry.chosen_x = chosen.x;
                    self.telemetry.chosen_orientation = chosen.orientation;
                    self.walk_queue = chosen.walk.frames.clone();
                    self.target = Some((chosen.orientation, chosen.x));
                }
                None => {
                    self.walk_queue.clear();
                    self.target = None;
                }
            }
            self.next = state.next_piece_id;
            self.level = state.level;
        }

        if state.play_state != PLAY_STATE_ACTIVE {
            self.step = Step::Idle;
            return no_input();
        }

        // Fallback from actual state: the walk assumed a position the live
        // ROM no longer matches (outrun by gravity or an edge failed).
        if self.walk_desynced(state) {
            self.replan(state);
        }

        let Some(frame) = self.walk_queue.first().copied() else {
            if self.target.is_some() {
                self.step = Step::Drop;
                return hold(false, false, true, false, false);
            }
            self.step = Step::Idle;
            return no_input();
        };

        self.walk_queue.remove(0);
        self.last_frame = Some(frame);
        self.step = if frame.a {
            Step::Rotate
        } else if frame.b {
            Step::RotateCcw
        } else if frame.left {
            Step::Left
        } else if frame.right {
            Step::Right
        } else if frame.down {
            Step::Drop
        } else {
            Step::Idle
        };

        hold(frame.a, frame.b, frame.down, frame.left, frame.right)
    }

    /// True when the queued walk can no longer be trusted against the live
    /// ROM: the piece changed identity mid-walk (spawn swallowed the queue),
    /// the walk is spent while the piece never reached its target column, or
    /// the next queued frame presses a button the ROM still holds.
    fn walk_desynced(&self, state: &RamState) -> bool {
        let Some((ori, x)) = self.target else {
            return true;
        };
        if self.walk_queue.is_empty() {
            return state.current_piece_id != ori || state.piece_x != x;
        }
        if state.current_piece_id != ori {
            return true;
        }
        let next = self.walk_queue[0];
        let prev = self
            .last_frame
            .unwrap_or(bitboard_engine::reachability::Frame::IDLE);
        (next.left && prev.left)
            || (next.right && prev.right)
            || (next.a && prev.a)
            || (next.b && prev.b)
            || (next.down && prev.down)
    }

    fn replan(&mut self, state: &RamState) {
        if let Some(chosen) = self.choose_placement(state) {
            self.telemetry.chosen_x = chosen.x;
            self.telemetry.chosen_orientation = chosen.orientation;
            self.walk_queue = chosen.walk.frames;
            self.target = Some((chosen.orientation, chosen.x));
        } else {
            self.walk_queue.clear();
            self.target = None;
        }
    }
}
