//! Reachability constraints and drop cadence tables matching NES Tetris.
//!
//! The timing model mirrors `drop_tetrimino_actual` in TetrisGYM's
//! `playstate/active.asm`: gravity drops one row when `fallTimer >= dropSpeed`,
//! reseting the timer to zero on the drop frame. Input processing runs
//! shift -> rotate -> drop within a frame, each firing on its own
//! newly-pressed edge, so a press frame can shift and rotate at once.

use crate::board::BitBoard;
use crate::pieces;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reach {
    pub orientation: u8,
    pub x: i8,
    pub y: i8,
}

impl Default for Reach {
    fn default() -> Self {
        Self {
            orientation: 0,
            x: 5,
            y: 0,
        }
    }
}

/// NES NTSC frames per gravity drop, from `framesPerDropTableNTSC`.
#[inline]
pub fn frames_per_row(level: u8) -> u8 {
    match level {
        0..=8 => [48, 43, 38, 33, 28, 23, 18, 13, 8][level as usize],
        9 => 6,
        10..=12 => 5,
        13..=15 => 4,
        16..=18 => 3,
        19..=28 => 2,
        _ => 1,
    }
}

/// Danger height threshold where survival clearing overrides Tetris building.
#[inline]
pub fn danger_height(level: u8) -> u8 {
    match frames_per_row(level) {
        1 => 9,
        2 => 12,
        _ => 13,
    }
}

/// Count of button taps to rotate from `cur` to `target` orientation.
/// Returns `(tap_count, button_is_b)`.
pub fn rot_taps(cur: u8, target: u8) -> (u8, bool) {
    if cur == target {
        return (0, false);
    }
    let group = pieces::orientations_for(cur).unwrap_or(&[]);
    let n = group.len() as u8;
    let i = group.iter().position(|&o| o == cur).unwrap_or(0) as u8;
    let j = group.iter().position(|&o| o == target).unwrap_or(0) as u8;
    let d = (j + n - i) % n;
    if d == n - 1 {
        (1, true) // single CCW tap (B button)
    } else {
        (d, false) // CW taps (A button)
    }
}

/// Orientation reached after `step` button pulses from `cur` towards `target`.
pub fn intermediate_orientation(cur: u8, target: u8, step: u8) -> u8 {
    if cur == target || step == 0 {
        return cur;
    }
    let group = pieces::orientations_for(cur).unwrap_or(&[]);
    let n = group.len() as u8;
    if n == 0 {
        return cur;
    }
    let i = group.iter().position(|&o| o == cur).unwrap_or(0) as u8;
    let j = group.iter().position(|&o| o == target).unwrap_or(0) as u8;
    let d = (j + n - i) % n;
    if d == n - 1 {
        // Single CCW tap (B button)
        target
    } else {
        // CW taps (A button)
        let advance = step.min(d);
        group[((i + advance) % n) as usize]
    }
}

/// Frames of input to walk from `reach` to `(orientation, x)`.
/// Each 2-frame press/release cycle fires one rotation and one shift simultaneously.
#[inline]
pub fn walk_cost(reach: &Reach, orientation: u8, x: i8) -> u8 {
    let (rot, _) = rot_taps(reach.orientation, orientation);
    let cols = (x - reach.x).unsigned_abs();
    rot.max(cols) * 2
}

/// Frames before anchor reaches `landing_y` at current level's drop speed.
#[inline]
pub fn frames_left(level: u8, piece_y: i8, landing_y: i8) -> i32 {
    ((landing_y - piece_y) as i32 * frames_per_row(level) as i32).max(0)
}

/// True if a piece can reach `(orientation, x, landing_y)` before locking.
#[inline]
pub fn is_reachable(level: u8, reach: &Reach, orientation: u8, x: i8, landing_y: i8) -> bool {
    let cost = walk_cost(reach, orientation, x);
    let avail = frames_left(level, reach.y, landing_y);
    cost == 0 || (cost as i32 + 2) <= avail
}

/// Check if the piece's lateral path from `reach` to `(target_ori, target_x)`
/// is physically clear of collision with intermediate stack columns on `board`.
#[inline]
pub fn is_trajectory_clear(
    level: u8,
    board: &BitBoard,
    reach: &Reach,
    target_ori: u8,
    target_x: i8,
) -> bool {
    let (rot, _) = rot_taps(reach.orientation, target_ori);
    let cols = (target_x - reach.x).abs();
    let steps = rot.max(cols as u8);
    if steps == 0 {
        return true;
    }

    let dx_sign = (target_x - reach.x).signum();
    let fpr = frames_per_row(level) as i32;

    for s in 1..=steps {
        let cur_x = reach.x + (s as i8).min(cols) * dx_sign;
        let cur_ori = intermediate_orientation(reach.orientation, target_ori, s);
        let frames = (s as i32) * 2;
        let cur_y = reach.y + (frames / fpr) as i8;

        if let Some(cells) = pieces::cells(cur_ori) {
            if board.collides(&cells, cur_x, cur_y) {
                return false;
            }
        }
    }
    true
}

/// Controller inputs held for one emulated frame.
///
/// The ROM acts on the *newly-pressed* edge of each button: a press frame must
/// be followed by a release frame for that button to fire again.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Frame {
    pub left: bool,
    pub right: bool,
    pub a: bool,
    pub b: bool,
    pub down: bool,
}

impl Frame {
    pub const IDLE: Self = Self {
        left: false,
        right: false,
        a: false,
        b: false,
        down: false,
    };

    pub const fn is_idle(&self) -> bool {
        !self.left && !self.right && !self.a && !self.b && !self.down
    }

    pub fn follows(self, prev: Self) -> bool {
        !self.down
            && !(self.left && self.right)
            && !(self.a && self.b)
            && !(self.left && prev.left)
            && !(self.right && prev.right)
            && !(self.a && prev.a)
            && !(self.b && prev.b)
    }
}

/// The controller walk for one placement: one [`Frame`] per emulated frame,
/// starting the frame after spawn, through the frame before lock.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Walk {
    pub frames: Vec<Frame>,
    pub expected: Vec<(u8, i8, i8)>,
}

impl Walk {
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn frame_count(&self) -> u32 {
        self.frames.len() as u32
    }

    /// Total button-frames held, for diagnostics.
    pub fn press_frames(&self) -> u32 {
        self.frames.iter().filter(|f| !f.is_idle()).count() as u32
    }
}

/// Inputs to [`step_piece`] for one emulated frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Inputs {
    pub left: bool,
    pub right: bool,
    pub a: bool,
    pub b: bool,
    pub down: bool,
}

/// Result of stepping one frame of piece physics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    /// The piece is still falling: `(orientation, x, y, das, fall_timer)`.
    Falling(u8, i8, i8, u8, u8),
    /// The piece could not move down and locks this frame.
    Locked(u8, i8, i8),
    Invalid,
}

impl From<Frame> for Inputs {
    fn from(frame: Frame) -> Self {
        Self {
            left: frame.left,
            right: frame.right,
            a: frame.a,
            b: frame.b,
            down: frame.down,
        }
    }
}

pub fn valid_position(board: &BitBoard, orientation: u8, x: i8, y: i8) -> bool {
    (0..20).contains(&y)
        && (-2..12).contains(&x)
        && pieces::cells(orientation)
            .is_some_and(|c| c.iter().all(|&(_, dy)| y + dy >= -2) && !board.collides(&c, x, y))
}
pub fn step_piece(
    level: u8,
    board: &BitBoard,
    orientation: u8,
    x: i8,
    y: i8,
    das: u8,
    fall_timer: u8,
    inputs: Inputs,
) -> StepOutcome {
    if inputs.down
        || (inputs.left && inputs.right)
        || (inputs.a && inputs.b)
        || !valid_position(board, orientation, x, y)
    {
        return StepOutcome::Invalid;
    }
    let c = pieces::cells(orientation).expect("validated orientation");
    let mut orientation = orientation;
    let mut x = x;
    let mut das = das;

    if inputs.left || inputs.right {
        let nx = x + if inputs.right { 1 } else { -1 };
        das = 0;
        if !board.collides(&c, nx, y) {
            x = nx;
        } else {
            das = 16;
        }
    }

    if inputs.a || inputs.b {
        let group = pieces::orientations_for(orientation).unwrap_or(&[]);
        if group.len() >= 2 {
            let idx = group.iter().position(|&o| o == orientation).unwrap_or(0) as i8;
            let n = group.len() as i8;
            let dir: i8 = if inputs.a { 1 } else { -1 };
            let next_ori = group[((idx + dir).rem_euclid(n)) as usize];
            if valid_position(board, next_ori, x, y) {
                orientation = next_ori;
            }
        }
    }

    let next = fall_timer.wrapping_add(1);
    if next.wrapping_sub(frames_per_row(level)) < 128 {
        if !valid_position(board, orientation, x, y + 1) {
            StepOutcome::Locked(orientation, x, y)
        } else {
            StepOutcome::Falling(orientation, x, y + 1, das, 0)
        }
    } else {
        StepOutcome::Falling(orientation, x, y, das, next)
    }
}

#[cfg(test)]
mod step_tests {
    use super::*;

    const EMPTY: BitBoard = BitBoard::empty();

    fn falling(out: StepOutcome) -> (u8, i8, i8, u8, u8) {
        match out {
            StepOutcome::Falling(o, x, y, das, ft) => (o, x, y, das, ft),
            other => panic!("expected Falling, got {other:?}"),
        }
    }

    #[test]
    fn gravity_uses_frames_per_row() {
        let (o, x, y, _, ft) = falling(step_piece(0, &EMPTY, 0x12, 5, 3, 0, 0, Inputs::default()));
        assert_eq!((o, x, y, ft), (0x12, 5, 3, 1));
        let (_, _, y2, _, _) = falling(step_piece(0, &EMPTY, 0x12, 5, 3, 0, 47, Inputs::default()));
        assert_eq!(y2, 4);
        assert_eq!(
            matches!(
                step_piece(29, &EMPTY, 0x12, 5, 3, 0, 0, Inputs::default()),
                StepOutcome::Falling(_, _, 4, _, _)
            ),
            true
        );
    }

    #[test]
    fn shift_moves_one_column() {
        let (_, x, _, _, _) = falling(step_piece(
            9,
            &EMPTY,
            0x12,
            5,
            3,
            0,
            0,
            Inputs {
                right: true,
                ..Inputs::default()
            },
        ));
        assert_eq!(x, 6);
        let (_, x2, _, _, _) = falling(step_piece(
            9,
            &EMPTY,
            0x12,
            5,
            3,
            0,
            0,
            Inputs {
                left: true,
                ..Inputs::default()
            },
        ));
        assert_eq!(x2, 4);
    }

    #[test]
    fn shift_blocked_at_wall_is_noop() {
        let (_, x, _, _, _) = falling(step_piece(
            9,
            &EMPTY,
            0x12,
            8,
            3,
            0,
            0,
            Inputs {
                right: true,
                ..Inputs::default()
            },
        ));
        assert_eq!(x, 8);
    }

    #[test]
    fn down_returns_invalid() {
        assert_eq!(
            step_piece(
                9,
                &EMPTY,
                0x12,
                5,
                3,
                0,
                0,
                Inputs {
                    down: true,
                    ..Inputs::default()
                }
            ),
            StepOutcome::Invalid
        );
    }

    #[test]
    fn rotation_cw_and_ccw() {
        let (o, _, _, _, _) = falling(step_piece(
            9,
            &EMPTY,
            0x00,
            5,
            3,
            0,
            0,
            Inputs {
                a: true,
                ..Inputs::default()
            },
        ));
        assert_eq!(o, 0x01);
        let (o2, _, _, _, _) = falling(step_piece(
            9,
            &EMPTY,
            0x00,
            5,
            3,
            0,
            0,
            Inputs {
                b: true,
                ..Inputs::default()
            },
        ));
        assert_eq!(o2, 0x03);
    }

    #[test]
    fn rotation_into_wall_is_noop() {
        let (o, x, _, _, _) = falling(step_piece(
            9,
            &EMPTY,
            0x06,
            0,
            3,
            0,
            0,
            Inputs {
                b: true,
                ..Inputs::default()
            },
        ));
        assert_eq!((o, x), (0x06, 0));
    }

    #[test]
    fn lock_waits_for_gravity_timer_even_when_grounded() {
        let out = step_piece(9, &EMPTY, 0x12, 5, 19, 0, 0, Inputs::default());
        assert_eq!(out, StepOutcome::Falling(0x12, 5, 19, 0, 1));

        let out1 = step_piece(9, &EMPTY, 0x12, 5, 19, 0, 5, Inputs::default());
        assert_eq!(out1, StepOutcome::Locked(0x12, 5, 19));
    }

    #[test]
    fn tall_center_spire_blocks_trajectory_at_level_29() {
        let mut board = BitBoard::empty();
        // Place a tall spire at column 4 from row 2 down to row 19 (height 18)
        for row in 2..20 {
            board.0[row] = 1 << 4;
        }

        let reach = Reach {
            orientation: 0x02, // T piece at spawn (5, 0)
            x: 5,
            y: 0,
        };

        // Trying to reach column 1:
        // Col 1 landing is at row 19 (depth available = 19 frames).
        assert!(is_reachable(29, &reach, 0x02, 1, 19));
        // But trajectory is blocked by the spire at column 4!
        assert!(!is_trajectory_clear(29, &board, &reach, 0x02, 1));

        // Column 7 (moving right) is unobstructed
        assert!(is_trajectory_clear(29, &board, &reach, 0x02, 7));
    }

    #[test]
    fn shift_and_rotate_fire_on_same_frame() {
        let (o, x, _, _, _) = falling(step_piece(
            9,
            &EMPTY,
            0x00,
            5,
            3,
            0,
            0,
            Inputs {
                a: true,
                right: true,
                ..Inputs::default()
            },
        ));
        assert_eq!((o, x), (0x01, 6));
    }

    #[test]
    fn gravity_drops_one_row_per_timer_wrap() {
        let (_, _, y, _, ft) = falling(step_piece(9, &EMPTY, 0x12, 5, 3, 0, 0, Inputs::default()));
        assert_eq!((y, ft), (3, 1));
        let (_, _, y2, _, _) = falling(step_piece(9, &EMPTY, 0x12, 5, 3, 0, 5, Inputs::default()));
        assert_eq!(y2, 4);
        assert_eq!(
            matches!(
                step_piece(29, &EMPTY, 0x12, 5, 3, 0, 0, Inputs::default()),
                StepOutcome::Falling(_, _, 4, _, _)
            ),
            true
        );
    }
}
