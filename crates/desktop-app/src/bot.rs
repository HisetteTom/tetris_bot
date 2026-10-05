//! A Tetris bot tuned for NES scoring: keep a clean well, clear Tetrises.
//!
//! For every legal landing of the current piece (each orientation × column) it
//! simulates the drop on a copy of the board, scores the result with El-Tetris
//! board weights plus NES point values for clears, and keeps the best, plus
//! the best drop of the next queued piece. A Tetris is worth 30 singles per
//! line, so while the stack is low the bot refuses 1-3 line clears that spend
//! the well it is saving. Once the stack reaches a level-dependent danger
//! height it clears whatever it can to survive.
//!
//! The controller walks the piece there with simultaneous button taps: on this
//! ROM a rotation and a shift both fire on their own newly-pressed edges in
//! the same frame, and a target one CCW step away is a single B press instead
//! of three A presses (DAS autorepeats every 6 frames, so tapping at one
//! column per 2 frames is strictly faster than holding). Plans are
//! reachable-only — the walk must finish before gravity grounds the piece at
//! the level's fall speed — and are replanned mid-fall when that stops
//! holding, or when rotation is blocked (NES has no wall kicks).
//!
//! Scope: one queued piece of lookahead. Deeper piece prediction would need
//! frame-exact lock/clear simulation, because the ROM's RNG advances every
//! NMI frame.

use nescore::Button;

use crate::pieces;
use crate::state::{piece_id_to_name, RamState};

/// One frame of NES pad state, same shape as `main::pad_state()`.
pub type Pad = [(Button, bool); 8];

const BUTTONS: [Button; 8] = [
    Button::A,
    Button::B,
    Button::Select,
    Button::Start,
    Button::Up,
    Button::Down,
    Button::Left,
    Button::Right,
];

// Indices into `BUTTONS`.
pub(crate) const BTN_A: usize = 0;
pub(crate) const BTN_B: usize = 1;
pub(crate) const BTN_DOWN: usize = 5;
pub(crate) const BTN_LEFT: usize = 6;
pub(crate) const BTN_RIGHT: usize = 7;

/// Every button released.
pub(crate) fn no_input() -> Pad {
    BUTTONS.map(|b| (b, false))
}

/// A pad with exactly these face/direction buttons held.
pub(crate) fn hold(a: bool, b: bool, down: bool, left: bool, right: bool) -> Pad {
    let mut pad = no_input();
    pad[BTN_A].1 = a;
    pad[BTN_B].1 = b;
    pad[BTN_DOWN].1 = down;
    pad[BTN_LEFT].1 = left;
    pad[BTN_RIGHT].1 = right;
    pad
}

const PLAY_STATE_ACTIVE: u8 = 1;

/// All ten playfield columns filled.
const FULL_ROW: u16 = 0x03FF;

// El-Tetris board weights — higher is a better board.
const W_HEIGHT: f32 = -0.510_066;
const W_HOLES: f32 = -0.356_63;
const W_BUMPINESS: f32 = -0.184_483;

// NES clear scores 40/100/300/1200 scaled down to board-weight magnitude.
// The real game multiplies by (level + 1), which is constant within a single
// placement decision, so it cancels out of every comparison.
const POINTS: [f32; 5] = [0.0, 0.40, 1.00, 3.00, 12.00];

/// A 1-3 line clear that spends a clean well forfeits the Tetris it was
/// holding, prorated by how much well depth is lost. Tuned so banking beats
/// the height gains of dribbling.
const W_WASTE_WELL: f32 = -12.0;

/// Rightmost column, kept open for a vertical I.
const WELL_COL: usize = 9;
/// Reward per row of clean well depth, up to a full Tetris' worth.
const W_WELL: f32 = 0.9;

/// Score applied when the queued piece cannot be placed at all.
const DEATH_PENALTY: f32 = -100.0;

/// Stack height that abandons Tetris shaping, by fall speed. High speeds need
/// a lower stack so the walk finishes before the piece grounds: worst-case
/// walk is ~10 frames, and available frames are roughly (19 - h) × frames
/// per row. At the 29 kill screen (9) the bot lives in danger mode and
/// dribbles singles — a Tetris there is worth 30 of them, but only if the
/// stack stays low enough to keep placing pieces where it wants.
fn danger_height(level: u8) -> u8 {
    match frames_per_row(level) {
        1 => 9,
        2 => 12,
        _ => 13,
    }
}

/// NES NTSC frames per gravity row, from the ROM's `framesPerDropTableNTSC`.
fn frames_per_row(level: u8) -> u8 {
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

/// A chosen landing: rotate to `orientation`, shift the anchor to `x`, drop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plan {
    pub orientation: u8,
    pub x: i8,
    pub score: f32,
    pub lines: u8,
    pub piece: &'static str,
}

/// True if `cells` at anchor `(x, y)` overlaps the board, a wall, or the floor.
fn collides(board: &[u16; 20], cells: &[(i8, i8); 4], x: i8, y: i8) -> bool {
    cells.iter().any(|&(dx, dy)| {
        let col = x + dx;
        let row = y + dy;
        if !(0..=9).contains(&col) || row > 19 {
            return true;
        }
        row >= 0 && board[row as usize] & (1u16 << col) != 0
    })
}

/// Row the piece rests on when dropped from above at anchor column `x`.
/// `None` if it does not fit at all (stack already at the top).
fn landing(board: &[u16; 20], cells: &[(i8, i8); 4], x: i8) -> Option<i8> {
    let min_dy = cells.iter().map(|c| c.1).min().unwrap();
    let mut y = -min_dy; // topmost cell sits at row 0
    if collides(board, cells, x, y) {
        return None;
    }
    while !collides(board, cells, x, y + 1) {
        y += 1;
    }
    Some(y)
}

/// Write the piece into a copy of the board and clear any full rows.
/// Returns the new board and the number of rows cleared.
fn place(board: &[u16; 20], cells: &[(i8, i8); 4], x: i8, y: i8) -> ([u16; 20], u8) {
    let mut filled = *board;
    for &(dx, dy) in cells {
        filled[(y + dy) as usize] |= 1u16 << (x + dx);
    }

    let mut out = [0u16; 20];
    let mut write = 19i32;
    let mut lines = 0u8;
    for row in (0..20).rev() {
        if filled[row] & FULL_ROW == FULL_ROW {
            lines += 1;
            continue;
        }
        out[write as usize] = filled[row];
        write -= 1;
    }
    (out, lines)
}

/// Column heights measured from the floor (row 19 = height 1).
fn heights(board: &[u16; 20]) -> [u8; 10] {
    let mut h = [0u8; 10];
    for (col, slot) in h.iter_mut().enumerate() {
        for (row, bits) in board.iter().enumerate() {
            if *bits & (1u16 << col) != 0 {
                *slot = (20 - row) as u8;
                break;
            }
        }
    }
    h
}

/// Rows the stack towers over the well column, capped at a Tetris' worth.
fn well_depth(board: &[u16; 20]) -> u8 {
    let h = heights(board);
    let stack = h[..WELL_COL].iter().copied().max().unwrap_or(0);
    stack.saturating_sub(h[WELL_COL]).min(4)
}

/// True if the well column has no covered empty cells. A dirty well cannot
/// take a vertical I until it is dug out.
fn well_clean(board: &[u16; 20]) -> bool {
    let mut covered = false;
    for row in board {
        if *row & (1u16 << WELL_COL) != 0 {
            covered = true;
        } else if covered {
            return false;
        }
    }
    true
}

/// Score of a settled board, higher is better. `pre` is the board before the
/// placement: it distinguishes a harmless single (a gap outside the well,
/// free points) from one that dribbles away the Tetris the well was holding.
fn evaluate(pre: &[u16; 20], post: &[u16; 20], lines: u8, level: u8) -> f32 {
    let h = heights(post);
    let aggregate: f32 = h.iter().map(|&v| v as f32).sum();

    let shaping = h.iter().copied().max().unwrap_or(0) < danger_height(level);
    // While shaping with a clean well, the deliberate step down into the well
    // is not roughness. Everywhere else (dig-out, danger) that step is a pit
    // that must be flattened to survive — scoring it as bumpiness is the
    // pressure that fills the well back in.
    let bumpiness: f32 = if shaping && well_clean(post) {
        h[..WELL_COL]
            .windows(2)
            .map(|w| (w[0] as f32 - w[1] as f32).abs())
            .sum()
    } else {
        h.windows(2)
            .map(|w| (w[0] as f32 - w[1] as f32).abs())
            .sum()
    };

    let mut holes = 0f32;
    for col in 0..10 {
        let mut covered = false;
        for bits in post {
            if *bits & (1u16 << col) != 0 {
                covered = true;
            } else if covered {
                holes += 1.0;
            }
        }
    }

    let mut score = W_HEIGHT * aggregate + W_HOLES * holes + W_BUMPINESS * bumpiness;

    // Only chase Tetrises while the board is safely low; in danger the plain
    // point values clear whatever clears.
    if shaping {
        if lines == 4 {
            score += POINTS[4];
        } else if lines > 0 {
            // A clear through a clean well is harmless only if the well
            // survives it intact; otherwise it forfeits the Tetris the well
            // was holding, prorated by the depth spent.
            let forfeited = if well_clean(pre) {
                let post = if well_clean(post) {
                    well_depth(post)
                } else {
                    0
                };
                well_depth(pre).saturating_sub(post)
            } else {
                0
            };
            score += if forfeited > 0 {
                W_WASTE_WELL * forfeited as f32 / 4.0
            } else {
                POINTS[lines as usize]
            };
        }
        if well_clean(post) {
            score += W_WELL * well_depth(post) as f32;
        }
    } else {
        score += POINTS[lines as usize];
    }

    score
}

/// Where the piece is when a plan is made.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reach {
    pub orientation: u8,
    pub x: i8,
    pub y: i8,
}

/// Button presses needed to get from `cur` to `target` orientation: `(count,
/// first button)`. A target one CCW step away is a single B press; everything
/// else is A presses. Both buttons toggle the two-orientation pieces.
fn rot_taps(cur: u8, target: u8) -> (u8, usize) {
    if cur == target {
        return (0, BTN_A);
    }
    let group = pieces::orientations_for(cur).unwrap_or(&[]);
    let n = group.len() as u8;
    let i = group.iter().position(|&o| o == cur).unwrap_or(0) as u8;
    let j = group.iter().position(|&o| o == target).unwrap_or(0) as u8;
    let d = (j + n - i) % n;
    if d == n - 1 {
        (1, BTN_B)
    } else {
        (d, BTN_A)
    }
}

/// Frames of input to walk from `reach` to `(orientation, x)`. Each 2-frame
/// press/release cycle fires one rotation AND one shift (independent
/// newly-pressed edges), so the costs overlap rather than add.
fn walk_cost(reach: &Reach, orientation: u8, x: i8) -> u8 {
    let (rot, _) = rot_taps(reach.orientation, orientation);
    let cols = (x - reach.x).unsigned_abs();
    rot.max(cols) * 2
}

/// Frames before the anchor reaches `landing_y` at this level's fall speed.
fn frames_left(level: u8, piece_y: i8, landing_y: i8) -> i32 {
    ((landing_y - piece_y) as i32 * frames_per_row(level) as i32).max(0)
}

/// Best landing for `piece_id` on `board`, or `None` if nothing fits.
///
/// `next_piece_id` is the queued piece: every candidate is scored together
/// with the best drop of that piece, so the bot can set up a Tetris it sees
/// one piece ahead. `None` scores the current piece alone.
///
/// `reach` filters out landings the controller cannot walk to before gravity
/// grounds the piece (level 29 falls one row per frame); `None` plans
/// unrestrained.
pub fn plan_for(
    board: &[u16; 20],
    piece_id: u8,
    next_piece_id: Option<u8>,
    level: u8,
    reach: Option<Reach>,
) -> Option<Plan> {
    let orientations = pieces::orientations_for(piece_id)?;
    best_plan(board, piece_id, orientations, next_piece_id, level, reach)
}

/// Best landing restricted to the piece's current orientation, for when
/// rotation is blocked by the stack (NES Tetris has no wall kicks).
fn plan_holding(
    board: &[u16; 20],
    piece_id: u8,
    next_piece_id: Option<u8>,
    level: u8,
    reach: &Reach,
) -> Option<Plan> {
    best_plan(
        board,
        piece_id,
        &[piece_id],
        next_piece_id,
        level,
        Some(*reach),
    )
}

fn best_plan(
    board: &[u16; 20],
    piece_id: u8,
    orientations: &[u8],
    next_piece_id: Option<u8>,
    level: u8,
    reach: Option<Reach>,
) -> Option<Plan> {
    let piece = piece_id_to_name(piece_id);
    let mut best: Option<Plan> = None;

    for &orientation in orientations {
        let Some(cells) = pieces::cells(orientation) else {
            continue;
        };
        let min_dx = cells.iter().map(|c| c.0).min().unwrap();
        let max_dx = cells.iter().map(|c| c.0).max().unwrap();
        for x in (-min_dx)..=(9 - max_dx) {
            let Some(y) = landing(board, &cells, x) else {
                continue;
            };
            if let Some(r) = reach {
                // +2 frames of margin: the spawn frame's pad is one frame late,
                // and the lock races the final tap at level 29.
                let cost = walk_cost(&r, orientation, x);
                let avail = frames_left(level, r.y, y);
                if cost > 0 && cost as i32 + 2 > avail {
                    continue;
                }
            }
            let (settled, lines) = place(board, &cells, x, y);
            let mut score = evaluate(board, &settled, lines, level);
            if let Some(next) = next_piece_id {
                score += best_placement(&settled, next, level).unwrap_or(DEATH_PENALTY);
            }
            if best.is_none_or(|p| score > p.score) {
                best = Some(Plan {
                    orientation,
                    x,
                    score,
                    lines,
                    piece,
                });
            }
        }
    }
    best
}

/// Highest `evaluate` reachable by dropping `piece_id` on `board`. `None` if it
/// cannot be placed at all — the board is already topped out for it.
fn best_placement(board: &[u16; 20], piece_id: u8, level: u8) -> Option<f32> {
    let orientations = pieces::orientations_for(piece_id)?;
    let mut best = None;

    for &orientation in orientations {
        let Some(cells) = pieces::cells(orientation) else {
            continue;
        };
        let min_dx = cells.iter().map(|c| c.0).min().unwrap();
        let max_dx = cells.iter().map(|c| c.0).max().unwrap();
        for x in (-min_dx)..=(9 - max_dx) {
            let Some(y) = landing(board, &cells, x) else {
                continue;
            };
            let (settled, lines) = place(board, &cells, x, y);
            let score = evaluate(board, &settled, lines, level);
            if best.is_none_or(|b| score > b) {
                best = Some(score);
            }
        }
    }
    best
}

/// What the bot is doing this frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Step {
    #[default]
    Idle,
    Rotate,
    RotateCcw,
    Left,
    Right,
    Drop,
    ShiftRotate,
}

impl Step {
    pub fn label(self) -> &'static str {
        match self {
            Step::Idle => "IDLE",
            Step::Rotate => "ROTATE",
            Step::RotateCcw => "ROTATE_CCW",
            Step::Left => "LEFT",
            Step::Right => "RIGHT",
            Step::Drop => "DROP",
            Step::ShiftRotate => "SHIFT_ROTATE",
        }
    }
}

impl From<bitboard_engine::reachability::Frame> for Step {
    fn from(f: bitboard_engine::reachability::Frame) -> Self {
        if f.down {
            Step::Drop
        } else if (f.left || f.right) && (f.a || f.b) {
            Step::ShiftRotate
        } else if f.a {
            Step::Rotate
        } else if f.b {
            Step::RotateCcw
        } else if f.left {
            Step::Left
        } else if f.right {
            Step::Right
        } else {
            Step::Idle
        }
    }
}

pub fn frame_to_pad(f: bitboard_engine::reachability::Frame) -> Pad {
    hold(f.a, f.b, f.down, f.left, f.right)
}

/// Fires exactly once, on the frame a piece becomes controllable.
///
/// `playState == 1` holds for the whole fall, so its *rising edge* is one
/// spawn. Lock and line-clear states pass through in between, which re-arms
/// the latch for the next piece for free.
#[derive(Default)]
pub struct SpawnLatch {
    last_play_state: u8,
}

impl SpawnLatch {
    pub fn reset(&mut self) {
        self.last_play_state = 0;
    }

    /// Returns `true` on the frame a new piece becomes active.
    pub fn tick(&mut self, play_state: u8) -> bool {
        let spawned = play_state == PLAY_STATE_ACTIVE && self.last_play_state != PLAY_STATE_ACTIVE;
        self.last_play_state = play_state;
        spawned
    }
}

/// Two consecutive rotation presses that changed nothing: rotation is blocked.
const ROT_FAILURE_LIMIT: u8 = 2;
/// The bot: one plan per spawned piece, walked there a tap at a time.
#[derive(Default)]
pub struct Bot {
    latch: SpawnLatch,
    plan: Option<Plan>,
    /// Queued piece and level at plan time, for mid-fall replans.
    next: u8,
    level: u8,
    /// True when this frame presses a button (rotations and shifts need a
    /// release in between; the ROM fires on the newly-pressed edge).
    toggle: bool,
    step: Step,
    /// Orientation at the last rotation press, to detect blocked rotations.
    last_press_orient: u8,
    rot_failures: u8,
}

impl Bot {
    pub fn plan(&self) -> Option<Plan> {
        self.plan
    }

    pub fn step(&self) -> Step {
        self.step
    }

    /// Consumes this frame's RAM state and returns the pad to apply.
    pub fn pad(&mut self, state: &RamState) -> Pad {
        let spawned = self.latch.tick(state.play_state);

        // Only drive the game itself, never the menus.
        if !(4u8..=6).contains(&state.game_mode) {
            self.plan = None;
            self.step = Step::Idle;
            return no_input();
        }

        if spawned {
            self.plan = plan_for(
                &state.board,
                state.current_piece_id,
                Some(state.next_piece_id),
                state.level,
                Some(Reach {
                    orientation: state.current_piece_id,
                    x: state.piece_x,
                    y: state.piece_y,
                }),
            );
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

        // Replan when the walk can no longer finish before the piece grounds
        // (gravity at 29+ outruns most plans), or when rotation is blocked:
        // fall back to the best landing in the orientation we are stuck with.
        if let Some(plan) = self.plan {
            let reach = Reach {
                orientation: state.current_piece_id,
                x: state.piece_x,
                y: state.piece_y,
            };
            let outrun = pieces::cells(plan.orientation)
                .and_then(|cells| landing(&state.board, &cells, plan.x))
                .map(|y| {
                    let cost = walk_cost(&reach, plan.orientation, plan.x);
                    cost > 0 && cost as i32 + 2 > frames_left(self.level, reach.y, y)
                })
                .unwrap_or(true);
            if outrun {
                self.plan = plan_for(
                    &state.board,
                    state.current_piece_id,
                    Some(self.next),
                    self.level,
                    Some(reach),
                );
            } else if self.rot_failures >= ROT_FAILURE_LIMIT {
                self.plan = plan_holding(
                    &state.board,
                    state.current_piece_id,
                    Some(self.next),
                    self.level,
                    &reach,
                );
                self.rot_failures = 0;
            }
        }

        if self.plan.is_none() {
            // Nothing reachable (about to top out): steer at the best board
            // anyway and let the piece lock where it locks.
            self.plan = plan_for(
                &state.board,
                state.current_piece_id,
                Some(self.next),
                self.level,
                None,
            );
        }

        let Some(plan) = self.plan else {
            self.step = Step::Idle;
            return no_input();
        };

        let (rot, btn) = rot_taps(state.current_piece_id, plan.orientation);
        let dir = match plan.x.cmp(&state.piece_x) {
            std::cmp::Ordering::Less => -1,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        };

        if rot == 0 && dir == 0 {
            // Positioned. Holding down locks fast, and the ROM scores no
            // soft-drop points, so it costs nothing. (Shifting is disabled
            // while down is held, but nothing is left to shift.)
            self.step = Step::Drop;
            return hold(false, false, true, false, false);
        }

        // Alternate press and release frames. A press frame rotates AND
        // shifts at once when both remain.
        if !self.toggle {
            self.toggle = true;
            return no_input();
        }
        self.toggle = false;

        let rotating = rot > 0;
        if rotating {
            if state.current_piece_id == self.last_press_orient {
                self.rot_failures += 1;
            } else {
                self.rot_failures = 0;
            }
            self.last_press_orient = state.current_piece_id;
        }

        self.step = if rotating {
            if btn == BTN_B {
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
            rotating && btn == BTN_A,
            rotating && btn == BTN_B,
            false,
            dir < 0,
            dir > 0,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic active-play state; `prime` first with a non-active frame
    /// so the spawn latch fires exactly once.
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
    fn latch_fires_once_per_spawn() {
        let mut latch = SpawnLatch::default();
        let seq = [0, 8, 1, 1, 1, 2, 3, 4, 6, 8, 1, 1];
        let fires: Vec<bool> = seq.iter().map(|&s| latch.tick(s)).collect();
        assert_eq!(
            fires,
            vec![false, false, true, false, false, false, false, false, false, false, true, false]
        );
    }

    #[test]
    fn o_piece_lands_flat_on_empty_board() {
        let board = [0u16; 20];
        let cells = pieces::cells(10).unwrap(); // O
        assert_eq!(landing(&board, &cells, 1), Some(18));

        let (settled, lines) = place(&board, &cells, 1, 18);
        assert_eq!(lines, 0);
        assert_eq!(settled[18], 0b11);
        assert_eq!(settled[19], 0b11);
        assert_eq!(heights(&settled), [2, 2, 0, 0, 0, 0, 0, 0, 0, 0]);
    }

    // --- scoring policy -------------------------------------------------

    /// Four-high stack, clean well, I in hand: take the Tetris.
    #[test]
    fn planner_prefers_tetris_in_the_right_well() {
        let mut board = [0u16; 20];
        for row in 16..20 {
            board[row] = 0x01FF;
        }
        let plan = plan_for(&board, 17, None, 0, None).unwrap();
        assert_eq!(plan.lines, 4, "expected a Tetris in the right well");
        assert_eq!(plan.x, 9);
    }

    /// The I is next: don't cash a double through the well now.
    #[test]
    fn planner_uses_the_next_piece() {
        let mut board = [0u16; 20];
        for row in 16..20 {
            board[row] = 0x01FF;
        }
        let plan = plan_for(&board, 10, Some(17), 0, None).unwrap();
        assert_eq!(
            plan.lines, 0,
            "next piece should make the bot wait for a Tetris"
        );
    }

    /// The I is *not* next (it's a T): still don't cash a double through the
    /// well — bank the piece and keep the Tetris for later.
    #[test]
    fn planner_banks_when_tetris_not_visible() {
        let mut board = [0u16; 20];
        for row in 16..20 {
            board[row] = 0x01FF;
        }
        let plan = plan_for(&board, 13, Some(0), 0, None).unwrap();
        assert_eq!(
            plan.lines, 0,
            "a clear that spends the well must lose to banking (chose x={} orient={})",
            plan.x, plan.orientation
        );
    }

    /// A single through a gap outside the well costs nothing: take the points.
    #[test]
    fn planner_takes_harmless_single() {
        let mut board = [0u16; 20];
        board[19] = 0x03FF & !0x30; // full bottom row, gap at columns 4-5
        let plan = plan_for(&board, 10, None, 0, None).unwrap();
        assert_eq!(plan.lines, 1, "a harmless single is free points");
    }

    /// At the danger height, survival beats Tetris shaping: clear anything.
    #[test]
    fn planner_takes_any_clear_in_danger() {
        let mut board = [0u16; 20];
        for row in 7..20 {
            board[row] = 0x00FF; // 13-high stack, columns 8-9 open
        }
        let plan = plan_for(&board, 10, None, 0, None).unwrap();
        assert_eq!(
            plan.lines, 2,
            "danger mode should take the double (O finishes rows 18-19)"
        );
    }

    // --- reachability ----------------------------------------------------

    #[test]
    fn rot_taps_prefers_ccw_when_one_step_back() {
        assert_eq!(rot_taps(0, 3), (1, BTN_B)); // T up -> T left: one CCW
        assert_eq!(rot_taps(0, 2), (2, BTN_A)); // T up -> T down: two CW
        assert_eq!(rot_taps(3, 0), (1, BTN_A)); // T left -> T up: one CW (wraps)
        assert_eq!(rot_taps(5, 4), (1, BTN_B)); // J
        assert_eq!(rot_taps(17, 18).0, 1); // I toggles either way
        assert_eq!(rot_taps(10, 10).0, 0); // O never rotates
    }

    /// Rotation and shift presses fire on the same frames, so the walk cost
    /// is the max, not the sum.
    #[test]
    fn walk_cost_overlaps_rotation_and_shift() {
        let reach = Reach {
            orientation: 0,
            x: 5,
            y: 0,
        };
        assert_eq!(walk_cost(&reach, 2, 8), 6); // 2 rotations, 3 columns
        assert_eq!(walk_cost(&reach, 0, 5), 0); // already there
        assert_eq!(walk_cost(&reach, 0, 9), 8); // 4 columns, no rotation
    }

    /// At level 29 a mid-fall piece cannot reach far landings; the planner
    /// must only offer landings the walk can finish in time.
    #[test]
    fn planner_skips_unreachable_landings() {
        let mut board = [0u16; 20];
        for row in 16..20 {
            board[row] = 0x00FF; // low stack on columns 0..7
        }
        let reach = Reach {
            orientation: 0,
            x: 5,
            y: 12, // already deep: ~3 frames of fall left at level 29
        };
        let plan = plan_for(&board, 0, None, 29, Some(reach)).unwrap();
        let cells = pieces::cells(plan.orientation).unwrap();
        let y = landing(&board, &cells, plan.x).unwrap();
        assert!(
            walk_cost(&reach, plan.orientation, plan.x) as i32 <= frames_left(29, reach.y, y),
            "plan (orient={}, x={}) is not walkable in time",
            plan.orientation,
            plan.x
        );
    }

    /// When the preferred landing is out of walk range, plan_for still
    /// returns a placement the controller can finish before gravity (T02).
    #[test]
    fn preferred_unreachable_still_yields_walkable_fallback() {
        let mut board = [0u16; 20];
        for row in 12..20 {
            board[row] = 0x01FF; // tall stack, col 9 open for the well
        }
        // Preferred without timing: vertical I into the well (Tetris).
        let preferred = plan_for(&board, 17, None, 29, None).expect("unrestricted plan");

        // Mid-fall anchor far from the well: the preferred walk cannot finish.
        let reach = Reach {
            orientation: 17, // I vertical
            x: 0,
            y: 8,
        };
        let pref_cells = pieces::cells(preferred.orientation).unwrap();
        let pref_y = landing(&board, &pref_cells, preferred.x).unwrap();
        let pref_cost = walk_cost(&reach, preferred.orientation, preferred.x) as i32;
        let pref_avail = frames_left(29, reach.y, pref_y);
        assert!(
            pref_cost > 0 && pref_cost + 2 > pref_avail,
            "test setup: preferred (orient={}, x={}) should be unreachable, cost={avail}",
            preferred.orientation,
            preferred.x,
            avail = pref_avail
        );

        let fallback =
            plan_for(&board, 17, None, 29, Some(reach)).expect("fallback placement must exist");
        let fcells = pieces::cells(fallback.orientation).unwrap();
        let fy = landing(&board, &fcells, fallback.x).unwrap();
        let fcost = walk_cost(&reach, fallback.orientation, fallback.x) as i32;
        let favail = frames_left(29, reach.y, fy);
        assert!(
            fcost == 0 || fcost + 2 <= favail,
            "fallback (orient={}, x={}) not walkable: cost={} avail={}",
            fallback.orientation,
            fallback.x,
            fcost,
            favail
        );
    }

    // --- controller -------------------------------------------------------

    fn primed_bot(state: &RamState) -> Bot {
        let mut bot = Bot::default();
        let mut idle = RamState {
            play_state: 8,
            ..state.clone()
        };
        idle.game_mode = 4;
        bot.pad(&idle); // arm the latch
        bot
    }

    #[test]
    fn pad_presses_rotate_and_shift_together() {
        let board = [0u16; 20];
        let state = ram(0, 5, 0, 0, &board);
        let mut bot = primed_bot(&state);
        bot.pad(&state); // spawn frame: plans
        bot.plan = Some(Plan {
            orientation: 1,
            x: 8,
            score: 0.0,
            lines: 0,
            piece: "T",
        });
        bot.toggle = true; // the spawn frame already spent a walk step

        let press = bot.pad(&state);
        let is_down = |i: usize| press[i].1;
        assert!(
            is_down(BTN_A) && is_down(BTN_RIGHT),
            "rotate + shift on one frame"
        );
        let release = bot.pad(&state);
        assert!(release.iter().all(|(_, d)| !d), "release frame in between");
        let press2 = bot.pad(&state);
        assert!(press2[BTN_A].1 && press2[BTN_RIGHT].1);
    }

    #[test]
    fn pad_uses_b_for_ccw() {
        let board = [0u16; 20];
        let state = ram(0, 5, 0, 0, &board);
        let mut bot = primed_bot(&state);
        bot.pad(&state);
        bot.plan = Some(Plan {
            orientation: 3, // one CCW from T up
            x: 5,
            score: 0.0,
            lines: 0,
            piece: "T",
        });
        bot.toggle = true;
        let press = bot.pad(&state);
        assert!(press[BTN_B].1 && !press[BTN_A].1);
    }

    #[test]
    fn pad_holds_down_once_positioned() {
        let board = [0u16; 20];
        let state = ram(0, 5, 0, 0, &board);
        let mut bot = primed_bot(&state);
        bot.pad(&state);
        bot.plan = Some(Plan {
            orientation: 0,
            x: 5,
            score: 0.0,
            lines: 0,
            piece: "T",
        });
        let pad = bot.pad(&state);
        assert!(pad[BTN_DOWN].1);
        assert!(!pad[BTN_A].1 && !pad[BTN_B].1 && !pad[BTN_LEFT].1 && !pad[BTN_RIGHT].1);
    }

    #[test]
    fn pad_replans_when_walk_runs_out_of_time() {
        // Level 29, piece at row 12 over a solid 4-high floor: every landing
        // is 3 rows down, so ~3 frames of fall remain.
        let mut board = [0u16; 20];
        for row in 16..20 {
            board[row] = 0x03FF;
        }
        let state = ram(0, 5, 12, 29, &board);
        let mut bot = primed_bot(&state);
        bot.pad(&state);
        bot.plan = Some(Plan {
            orientation: 2,
            x: 8, // 2 rotations + 3 columns: 8 frames, not walkable
            score: 0.0,
            lines: 0,
            piece: "T",
        });
        bot.pad(&state);
        let plan = bot.plan.unwrap();
        assert!(
            rot_taps(0, plan.orientation).0 <= 1 && (plan.x - 5).abs() <= 1,
            "replan should stay within one tap/column, got orient={} x={}",
            plan.orientation,
            plan.x
        );
    }

    #[test]
    fn pad_replans_when_rotation_is_blocked() {
        // The synthetic state never changes orientation, simulating a
        // rotation blocked by the stack. After two failed presses the bot
        // must stop trying and plan with the orientation it has.
        let board = [0u16; 20];
        let state = ram(0, 5, 0, 0, &board);
        let mut bot = primed_bot(&state);
        bot.pad(&state);
        bot.plan = Some(Plan {
            orientation: 2,
            x: 5,
            score: 0.0,
            lines: 0,
            piece: "T",
        });
        for _ in 0..8 {
            bot.pad(&state);
        }
        let plan = bot.plan.unwrap();
        assert_eq!(
            plan.orientation, 0,
            "should give up on the blocked rotation"
        );
    }
}
