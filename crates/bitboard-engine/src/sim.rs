use crate::board::BitBoard;
use crate::pieces::cells;
use crate::prng::NesRng;
use crate::reachability::{step_piece, Frame, StepOutcome, Walk};
use crate::walk::{fall_frames, plan_walk_to, plan_walks, spawn_anchor, Anchor};

const CLEAR_POINTS: [u32; 5] = [0, 40, 100, 300, 1200];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LockResult {
    pub orientation: u8,
    pub x: i8,
    pub y: i8,
    pub frames: u32,
    pub lines_cleared: u8,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MoveCandidate {
    pub piece: u8,
    pub orientation: u8,
    pub x: i8,
    pub y: i8,
    pub resulting_board: BitBoard,
    pub lines_cleared: u8,
    pub walk: Walk,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GameStats {
    pub score: u32,
    pub lines: u32,
    pub level: u8,
    pub pieces_placed: u32,
    pub tetrises: u32,
    pub singles: u32,
    pub doubles: u32,
    pub triples: u32,
    pub holes_at_death: u16,
    pub final_board: BitBoard,

    pub readiness_spent: u8,

    pub safe_burns: u32,
    pub seed: u16,
}

#[derive(Debug, Clone)]
pub struct GameSimulator {
    pub board: BitBoard,
    pub rng: NesRng,
    pub current_piece: u8,
    pub next_piece: u8,
    pub lines: u32,
    pub score: u32,
    pub level: u8,
    pub start_level: u8,
    pub pieces_placed: u32,
    pub tetrises: u32,
    pub singles: u32,
    pub doubles: u32,
    pub triples: u32,
    pub readiness_spent: u8,
    pub safe_burns: u32,
    pub seed: u16,
    pub stop_level: Option<u8>,
    pub game_over: bool,
}

impl GameSimulator {
    pub fn new(start_level: u8, seed: u16) -> Self {
        let mut rng = NesRng::new(seed);
        let current_piece = rng.next_tetromino_seeded();
        let next_piece = rng.next_tetromino_seeded();

        Self {
            board: BitBoard::empty(),
            rng,
            current_piece,
            next_piece,
            lines: 0,
            score: 0,
            level: start_level,
            start_level,
            seed,
            pieces_placed: 0,
            tetrises: 0,
            singles: 0,
            doubles: 0,
            triples: 0,
            readiness_spent: 0,
            safe_burns: 0,
            stop_level: None,
            game_over: false,
        }
    }

    #[must_use]
    pub fn with_stop_level(mut self, stop_level: Option<u8>) -> Self {
        self.stop_level = stop_level;
        self
    }

    pub fn first_level_up_lines(start_level: u8) -> u32 {
        let mut lines = 10u32;
        loop {
            let hundreds = (lines / 100) as u8;
            let tens = ((lines / 10) % 10) as u8;
            let general_counter = (hundreds << 4) | tens;
            if (start_level as i8).wrapping_sub(general_counter as i8) < 0 {
                return lines;
            }
            lines += 10;
        }
    }

    pub fn legal_moves(&self) -> Vec<MoveCandidate> {
        let mut candidates = Vec::with_capacity(36);
        let anchor = spawn_anchor(self.current_piece);
        let max_frames = fall_frames(self.level, anchor.y, 20) + 40;
        for p in plan_walks(
            self.level,
            &self.board,
            self.current_piece,
            anchor,
            max_frames,
        ) {
            candidates.push(MoveCandidate {
                piece: self.current_piece,
                orientation: p.orientation,
                x: p.x,
                y: p.y,
                resulting_board: p.resulting_board,
                lines_cleared: p.lines_cleared,
                walk: p.walk,
            });
        }
        candidates
    }

    pub fn planned_move(&self, orientation: u8, x: i8, y: i8) -> Option<MoveCandidate> {
        let anchor = spawn_anchor(self.current_piece);
        let max_frames = fall_frames(self.level, anchor.y, 20) + 40;
        let walk = plan_walk_to(
            self.level,
            &self.board,
            self.current_piece,
            anchor,
            max_frames,
            (orientation, x, y),
        )?;
        let c = cells(orientation)?;
        let (resulting_board, lines_cleared) = self.board.place(&c, x, y);
        Some(MoveCandidate {
            piece: self.current_piece,
            orientation,
            x,
            y,
            resulting_board,
            lines_cleared,
            walk,
        })
    }

    pub fn fast_legal_moves(&self) -> Vec<MoveCandidate> {
        self.fast_moves_for_piece(self.current_piece, &self.board)
    }

    pub fn fast_moves_for_piece(&self, piece: u8, board: &BitBoard) -> Vec<MoveCandidate> {
        let mut candidates = Vec::with_capacity(36);
        let orientations = match crate::pieces::orientations_for(piece) {
            Some(o) => o,
            None => return candidates,
        };
        let anchor = spawn_anchor(piece);
        let reach = crate::reachability::Reach {
            orientation: anchor.orientation,
            x: anchor.x,
            y: anchor.y,
        };

        for &orient in orientations {
            let c = match cells(orient) {
                Some(c) => c,
                None => continue,
            };
            for x in -2..=9 {
                if let Some(y) = board.landing(&c, x) {
                    if crate::reachability::is_reachable(self.level, &reach, orient, x, y)
                        && crate::reachability::is_trajectory_clear(
                            self.level, &board, &reach, orient, x,
                        )
                    {
                        let (resulting_board, lines_cleared) = board.place(&c, x, y);
                        candidates.push(MoveCandidate {
                            piece,
                            orientation: orient,
                            x,
                            y,
                            resulting_board,
                            lines_cleared,
                            walk: Walk::default(),
                        });
                    }
                }
            }
        }
        candidates
    }

    pub fn step_with_path(&mut self, path: &MoveCandidate) -> Option<LockResult> {
        if self.game_over || self.current_piece != path.piece {
            return None;
        }

        let mut anchor = spawn_anchor(self.current_piece);
        let mut prev = Frame::IDLE;
        let mut executing_input = Frame::IDLE;
        let mut grounded = false;
        let mut completed = 0u32;
        for frame in &path.walk.frames {
            if !frame.follows(prev) {
                return None;
            }
            let outcome = step_piece(
                self.level,
                &self.board,
                anchor.orientation,
                anchor.x,
                anchor.y,
                0,
                anchor.fall_timer,
                executing_input.into(),
            );
            executing_input = *frame;
            match outcome {
                StepOutcome::Invalid => return None,
                StepOutcome::Locked(o, x, y) => {
                    anchor = Anchor {
                        orientation: o,
                        x,
                        y,
                        fall_timer: 0,
                    };
                    grounded = true;
                    completed += 1;
                    break;
                }
                StepOutcome::Falling(o, x, y, _, ft) => {
                    anchor = Anchor {
                        orientation: o,
                        x,
                        y,
                        fall_timer: ft,
                    };
                }
            }
            prev = *frame;
            completed += 1;
        }

        if !grounded {
            return None;
        }

        let c = cells(anchor.orientation)?;
        if self.board.collides(&c, anchor.x, anchor.y) {
            return None;
        }
        let pre_height = self.board.max_height();
        let (new_board, lines_cleared) = self.board.place(&c, anchor.x, anchor.y);
        let lock = LockResult {
            orientation: anchor.orientation,
            x: anchor.x,
            y: anchor.y,
            frames: completed,
            lines_cleared,
        };
        self.readiness_spent = self
            .readiness_spent
            .saturating_add(new_board.readiness_spent(&self.board, lines_cleared));
        self.board = new_board;
        self.pieces_placed += 1;
        self.apply_clears(lines_cleared, pre_height);
        Some(lock)
    }

    fn apply_clears(&mut self, lines_cleared: u8, pre_height: u8) {
        if lines_cleared > 0 {
            for _ in 0..lines_cleared {
                self.lines += 1;
                if self.lines.is_multiple_of(10) {
                    let hundreds = (self.lines / 100) as u8;
                    let tens = ((self.lines / 10) % 10) as u8;
                    let general_counter = (hundreds << 4) | tens;
                    if (self.level as i8).wrapping_sub(general_counter as i8) < 0 {
                        self.level = self.level.saturating_add(1);
                    }
                }
            }

            let clear_idx = (lines_cleared as usize).min(4);
            self.score = self
                .score
                .saturating_add(CLEAR_POINTS[clear_idx] * (self.level as u32 + 1));

            match lines_cleared {
                1 => self.singles += 1,
                2 => self.doubles += 1,
                3 => self.triples += 1,
                4 => self.tetrises += 1,
                _ => {}
            }

            if lines_cleared < 4 && pre_height < 12 {
                self.safe_burns += 1;
            }

            if let Some(stop_lvl) = self.stop_level {
                if self.level >= stop_lvl {
                    self.game_over = true;
                    return;
                }
            }
        }

        self.current_piece = self.next_piece;
        self.next_piece = self.rng.next_tetromino_seeded();

        if let Some(spawn_cells) = cells(self.current_piece) {
            if self.board.collides(&spawn_cells, 5, 0) {
                self.game_over = true;
            }
        } else {
            self.game_over = true;
        }
    }

    pub fn stats(&self) -> GameStats {
        GameStats {
            score: self.score,
            lines: self.lines,
            level: self.level,
            pieces_placed: self.pieces_placed,
            tetrises: self.tetrises,
            singles: self.singles,
            doubles: self.doubles,
            triples: self.triples,
            holes_at_death: self.board.holes(),
            final_board: self.board,
            readiness_spent: self.readiness_spent,
            safe_burns: self.safe_burns,
            seed: self.seed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_game_initializes_properly() {
        let sim = GameSimulator::new(9, 0x8988);
        assert_eq!(sim.level, 9);
        assert_eq!(sim.lines, 0);
        assert_eq!(sim.score, 0);
        assert!(!sim.game_over);
        assert!(!sim.legal_moves().is_empty());
    }

    #[test]
    fn legal_moves_filter_by_reachability() {
        let sim = GameSimulator::new(19, 0x8988);
        let moves = sim.legal_moves();
        assert!(!moves.is_empty());
        for m in moves {
            assert!(m.x >= -2 && m.x <= 9);
        }
    }

    #[test]
    fn legal_moves_carry_executable_walks() {
        let sim = GameSimulator::new(9, 0x8988);
        for m in sim.legal_moves() {
            assert!(!m.walk.is_empty(), "every legal move must include a walk");
        }
    }

    #[test]
    fn step_with_path_reproduces_candidate_landing() {
        let mut sim = GameSimulator::new(18, 0x8988);
        let candidates = sim.legal_moves();
        let target = candidates
            .iter()
            .find(|m| m.x == 5)
            .or_else(|| candidates.first())
            .expect("at least one legal move");
        let expected = (target.orientation, target.x, target.y, target.lines_cleared);
        let expected_board = target.resulting_board;

        let lock = sim.step_with_path(target).expect("walk must replay");
        assert_eq!(
            (lock.orientation, lock.x, lock.y, lock.lines_cleared),
            expected
        );
        assert_eq!(sim.board, expected_board);
    }

    #[test]
    fn level29_legal_moves_are_short_walks() {
        let sim = GameSimulator::new(29, 0x8988);
        for m in sim.legal_moves() {
            assert!(
                m.walk.frame_count() <= 40,
                "level-29 walk of {} frames cannot beat gravity",
                m.walk.frame_count()
            );
        }
    }

    #[test]
    fn walk_frames_never_repeat_held_edges() {
        let sim = GameSimulator::new(29, 0x8988);
        for m in sim.legal_moves() {
            let mut prev = Frame::IDLE;
            for f in &m.walk.frames {
                assert!(
                    !(f.left && prev.left)
                        && !(f.right && prev.right)
                        && !(f.a && prev.a)
                        && !(f.b && prev.b)
                        && !(f.down && prev.down),
                    "walk presses a button on consecutive frames; ROM would ignore it"
                );
                prev = *f;
            }
        }
    }

    #[test]
    fn test_nes_level_transition_thresholds() {
        assert_eq!(GameSimulator::first_level_up_lines(0), 10);
        assert_eq!(GameSimulator::first_level_up_lines(9), 100);
        assert_eq!(GameSimulator::first_level_up_lines(18), 130);
        assert_eq!(GameSimulator::first_level_up_lines(19), 140);
        assert_eq!(GameSimulator::first_level_up_lines(29), 200);
    }

    #[test]
    fn test_nes_level_up_advancement() {
        for &(start_lvl, expected_threshold) in
            &[(0, 10), (9, 100), (18, 130), (19, 140), (29, 200)]
        {
            let mut sim = GameSimulator::new(start_lvl, 0x8988);
            for _ in 0..expected_threshold - 1 {
                sim.apply_clears(1, 0);
                assert_eq!(
                    sim.level, start_lvl,
                    "level before threshold for start {}",
                    start_lvl
                );
            }
            sim.apply_clears(1, 0);
            assert_eq!(
                sim.level,
                start_lvl + 1,
                "level at threshold for start {}",
                start_lvl
            );
            for _ in 0..9 {
                sim.apply_clears(1, 0);
                assert_eq!(
                    sim.level,
                    start_lvl + 1,
                    "level before next 10 for start {}",
                    start_lvl
                );
            }
            sim.apply_clears(1, 0);
            assert_eq!(
                sim.level,
                start_lvl + 2,
                "level after 10 more lines for start {}",
                start_lvl
            );
        }
    }

    #[test]
    fn safe_height_burns_tracked_and_danger_height_exempt() {
        let mut sim = GameSimulator::new(19, 0x8988);
        assert_eq!(sim.safe_burns, 0);

        sim.apply_clears(1, 0);
        assert_eq!(sim.safe_burns, 1);

        sim.apply_clears(4, 0);
        assert_eq!(sim.safe_burns, 1, "Tetris is never counted as a safe burn");

        sim.apply_clears(1, 12);
        assert_eq!(
            sim.safe_burns, 1,
            "Emergency downstacking at height >= 12 must be exempt"
        );

        sim.apply_clears(2, 15);
        assert_eq!(
            sim.safe_burns, 1,
            "Emergency downstacking at height 15 must be exempt"
        );

        sim.apply_clears(2, 11);
        assert_eq!(
            sim.safe_burns, 2,
            "Safe height clear (< 12) must be counted as a safe burn"
        );
    }
}
