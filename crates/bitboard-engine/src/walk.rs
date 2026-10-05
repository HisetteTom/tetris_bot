//! BFS walk planner over ROM piece physics.
//!
//! Searches button-frame sequences from an anchor state to every reachable
//! landing, validating intermediate rotations, translations, gravity and
//! collisions. Each accepted placement carries its complete `Walk` for exact
//! replay by the live controller.

use std::collections::HashSet;
use std::collections::VecDeque;
use std::hash::{BuildHasherDefault, Hasher};

use crate::board::BitBoard;
use crate::pieces;
use crate::reachability::{frames_per_row, step_piece, valid_position, Frame, StepOutcome};

/// The exact controller path for one placement: one pad state per frame.
pub use crate::reachability::Walk;

/// An executable placement: target landing plus the validated walk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placement {
    pub orientation: u8,
    pub x: i8,
    pub y: i8,
    pub lines_cleared: u8,
    pub resulting_board: BitBoard,
    pub walk: Walk,
}

/// A live piece state, mirroring ROM `currentPiece`, `tetriminoX/Y` and `fallTimer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Anchor {
    pub orientation: u8,
    pub x: i8,
    pub y: i8,
    pub fall_timer: u8,
}

const ROOT: usize = usize::MAX;

/// Cheap FxHash-style hasher for the packed BFS state key.
/// `bitboard-engine` is zero-dependency on purpose, so this is inlined
/// rather than pulling in `rustc-hash`.
#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

type StateSet = HashSet<u32, BuildHasherDefault<FxHasher>>;

/// Pack the BFS state into one `u32`:
/// orientation(5) | x+2(4) | y(5) | fall_timer(7) | edge_mask(5).
#[inline]
fn pack_state(orientation: u8, x: i8, y: i8, fall_timer: u8, edge: u8) -> u32 {
    (orientation as u32 & 0x1F)
        | (((x + 2) as u32 & 0x0F) << 5)
        | ((y as u32 & 0x1F) << 9)
        | ((fall_timer as u32 & 0x7F) << 14)
        | ((edge as u32 & 0x1F) << 21)
}

#[derive(Clone, Copy)]
struct BfsNode {
    anchor: Anchor,
    parent: usize,
    /// BFS depth (frames consumed to reach this node); root is 0.
    depth: u32,
    /// Frame that produced this node from `parent` (`None` only for the root).
    frame_in: Option<Frame>,
}

#[inline]
fn reconstruct(nodes: &[BfsNode], mut idx: usize, tail: Frame) -> Walk {
    let mut rev_frames = Vec::with_capacity(16);
    let mut path = Vec::with_capacity(16);
    rev_frames.push(tail);
    path.push(idx);
    while nodes[idx].parent != ROOT {
        rev_frames.push(nodes[idx].frame_in.expect("non-root has frame_in"));
        idx = nodes[idx].parent;
        path.push(idx);
    }
    rev_frames.reverse();
    path.reverse();

    let mut expected = Vec::with_capacity(path.len());
    for s in 0..path.len() {
        let exp_y = nodes[path[s]].anchor.y;
        let (exp_ori, exp_x) = if s == 0 {
            (nodes[path[0]].anchor.orientation, nodes[path[0]].anchor.x)
        } else {
            (nodes[path[s - 1]].anchor.orientation, nodes[path[s - 1]].anchor.x)
        };
        expected.push((exp_ori, exp_x, exp_y));
    }

    Walk {
        frames: rev_frames,
        expected,
    }
}

/// Enumerate every reachable landing with its frame-exact walk.
pub fn plan_walks(
    level: u8,
    board: &BitBoard,
    piece: u8,
    anchor: Anchor,
    max_frames: u32,
) -> Vec<Placement> {
    bfs(level, board, piece, anchor, max_frames, None)
}

/// Find the frame-exact walk to a single target landing `(orientation, x, y)`.
///
/// Early-exits the moment the target locks, instead of enumerating every
/// landing. `None` when the exact physics cannot reach the target.
pub fn plan_walk_to(
    level: u8,
    board: &BitBoard,
    piece: u8,
    anchor: Anchor,
    max_frames: u32,
    target: (u8, i8, i8),
) -> Option<Walk> {
    bfs(level, board, piece, anchor, max_frames, Some(target))
        .into_iter()
        .next()
        .map(|p| p.walk)
}

fn bfs(
    level: u8,
    board: &BitBoard,
    piece: u8,
    anchor: Anchor,
    max_frames: u32,
    target: Option<(u8, i8, i8)>,
) -> Vec<Placement> {
    if !pieces::orientations_for(piece).is_some_and(|group| group.contains(&anchor.orientation))
        || !valid_position(board, anchor.orientation, anchor.x, anchor.y)
    {
        return Vec::new();
    }

    let mut results: Vec<Placement> = Vec::new();
    let mut landings = HashSet::with_capacity(64);
    let mut seen = StateSet::with_capacity_and_hasher(1024, BuildHasherDefault::default());
    let mut nodes: Vec<BfsNode> = Vec::with_capacity(1024);
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(256);

    let start = Anchor {
        orientation: anchor.orientation,
        x: anchor.x,
        y: anchor.y,
        fall_timer: anchor.fall_timer,
    };
    nodes.push(BfsNode {
        anchor: start,
        parent: ROOT,
        depth: 0,
        frame_in: None,
    });
    queue.push_back(0);
    seen.insert(pack_state(
        start.orientation,
        start.x,
        start.y,
        start.fall_timer,
        0,
    ));

    while let Some(node_idx) = queue.pop_front() {
        let node = nodes[node_idx];
        if node.depth >= max_frames {
            continue;
        }

        let prev = node.frame_in.unwrap_or(Frame::IDLE);

        // Candidate frames: idle, single-button presses, and the combined
        // rotate+shift press the ROM resolves in one frame.
        let candidates = [
            (false, false, false, false, false),
            (true, false, false, false, false),
            (false, true, false, false, false),
            (false, false, true, false, false),
            (false, false, false, true, false),
            (true, false, true, false, false),
            (true, false, false, true, false),
            (false, true, true, false, false),
            (false, true, false, true, false),
        ];

        for &(left, right, a, b, down) in &candidates {
            let frame = Frame {
                left,
                right,
                a,
                b,
                down,
            };
            if !frame.follows(prev) {
                continue;
            }
            let outcome = step_piece(
                level,
                board,
                node.anchor.orientation,
                node.anchor.x,
                node.anchor.y,
                0,
                node.anchor.fall_timer,
                frame.into(),
            );

            match outcome {
                StepOutcome::Invalid => continue,
                StepOutcome::Locked(o, x, y) => {
                    if let Some(t) = target {
                        if (o, x, y) != t {
                            continue;
                        }
                        let c = pieces::cells(o).expect("validated orientation");
                        let (resulting_board, lines_cleared) = board.place(&c, x, y);
                        return vec![Placement {
                            orientation: o,
                            x,
                            y,
                            resulting_board,
                            lines_cleared,
                            walk: reconstruct(&nodes, node_idx, frame),
                        }];
                    }
                    let c = pieces::cells(o).expect("validated orientation");
                    let mut locked_cells = c.map(|(dx, dy)| (x + dx, y + dy));
                    locked_cells.sort_unstable();
                    if landings.insert(locked_cells) {
                        let (resulting_board, lines_cleared) = board.place(&c, x, y);
                        results.push(Placement {
                            orientation: o,
                            x,
                            y,
                            resulting_board,
                            lines_cleared,
                            walk: reconstruct(&nodes, node_idx, frame),
                        });
                    }
                    continue;
                }
                StepOutcome::Falling(o, x, y, _, ft) => {
                    let next = Anchor {
                        orientation: o,
                        x,
                        y,
                        fall_timer: ft,
                    };
                    let state_key = pack_state(
                        next.orientation,
                        next.x,
                        next.y,
                        next.fall_timer,
                        edge_mask(frame),
                    );
                    if !seen.insert(state_key) {
                        continue;
                    }
                    let child = nodes.len();
                    nodes.push(BfsNode {
                        anchor: next,
                        parent: node_idx,
                        depth: node.depth + 1,
                        frame_in: Some(frame),
                    });
                    queue.push_back(child);
                }
            }
        }
    }

    results
}

fn edge_mask(f: Frame) -> u8 {
    (f.left as u8)
        | ((f.right as u8) << 1)
        | ((f.a as u8) << 2)
        | ((f.b as u8) << 3)
        | ((f.down as u8) << 4)
}

/// The reach anchor for a piece that just spawned: orientation, x=5, y=0.
pub fn spawn_anchor(piece: u8) -> Anchor {
    Anchor {
        orientation: piece,
        x: 5,
        y: 0,
        fall_timer: 0,
    }
}

/// Convenience: the best-known landing row when the piece falls from spawn
/// with no input. Used to bound the BFS depth.
pub fn fall_frames(level: u8, from_y: i8, to_y: i8) -> u32 {
    let rows = (to_y - from_y).max(0) as u32;
    rows * frames_per_row(level) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty() -> BitBoard {
        BitBoard::empty()
    }

    #[test]
    fn i_piece_can_reach_far_column_at_low_level() {
        let placements = plan_walks(9, &empty(), 0x12, spawn_anchor(0x12), 200);
        let far = placements
            .iter()
            .find(|p| p.orientation == 0x12 && p.x == 2);
        assert!(
            far.is_some(),
            "horizontal I should reach its leftmost column on an empty board"
        );
        let far = far.unwrap();
        assert_eq!(far.y, 19);
        assert_eq!(far.orientation, 0x12);
        assert!(
            far.walk.press_frames() <= 24,
            "3 left shifts should stay under 24 press frames, got {}",
            far.walk.press_frames()
        );
        assert!(
            far.walk.frame_count() <= 120,
            "gravity-only walk must finish within the level-9 budget (19 rows + lock cycle, 6 frames each), got {}",
            far.walk.frame_count()
        );
    }

    #[test]
    fn walks_respect_walls_at_level_29() {
        let mut board = empty();
        for row in 0..20 {
            board.0[row] = 0x03FF;
        }
        let placements = plan_walks(29, &board, 0x12, spawn_anchor(0x12), 20);
        assert!(
            placements.is_empty(),
            "fully occupied board should yield no placements"
        );
    }

    #[test]
    fn level30_blocked_rotation_still_finds_drop() {
        let mut board = empty();
        for row in 16..20 {
            board.0[row] = 0x03FF;
        }
        let placements = plan_walks(30, &board, 0x08, spawn_anchor(0x08), 40);
        assert!(!placements.is_empty(), "Z must be placeable at level 30");
        for p in &placements {
            assert!(
                p.walk.frame_count() <= 25,
                "level-30 walk of {} frames cannot beat 1g gravity",
                p.walk.frame_count()
            );
        }
    }

    #[test]
    fn level30_wall_adjacent_single_column_walk() {
        let mut board = empty();
        for row in 16..20 {
            board.0[row] = 0x00FF;
        }
        let placements = plan_walks(30, &board, 0x0E, spawn_anchor(0x0E), 30);
        let wall = placements.iter().find(|p| p.x == 8);
        assert!(
            wall.is_some(),
            "L should reach the wall-adjacent column at level 30"
        );
        let wall = wall.unwrap();
        assert!(
            (13..=16).contains(&wall.orientation),
            "expected an L orientation, got {:#04x}",
            wall.orientation
        );
        assert!(
            wall.walk.frame_count() <= 25,
            "walk {} frames exceeds the level-30 budget",
            wall.walk.frame_count()
        );
    }

    #[test]
    fn level30_deep_well_walk_exists() {
        let mut board = empty();
        for row in 12..20 {
            board.0[row] = 0x01FF;
        }
        let placements = plan_walks(30, &board, 0x12, spawn_anchor(0x12), 40);
        let well = placements
            .iter()
            .find(|p| p.x == 9 && p.orientation == 0x11)
            .expect("vertical I should reach the deep well at level 30");
        assert_eq!(well.y, 18);
        assert_eq!(well.lines_cleared, 4);
    }

    #[test]
    fn late_replan_from_deep_anchor_remains_valid() {
        let mut board = empty();
        for row in 16..20 {
            board.0[row] = 0x00FF;
        }
        let anchor = Anchor {
            orientation: 0x02,
            x: 4,
            y: 13,
            fall_timer: 0,
        };
        let placements = plan_walks(29, &board, 0x02, anchor, 12);
        for p in &placements {
            assert!(
                p.walk.frame_count() <= 12,
                "late-replan walk {} frames exceeds the remaining fall budget",
                p.walk.frame_count()
            );
        }
    }

    #[test]
    fn level29_limits_far_shifts() {
        let mut board = empty();
        for row in 16..20 {
            board.0[row] = 0x00FF;
        }
        let placements = plan_walks(29, &board, 0x12, spawn_anchor(0x12), 20);
        assert!(!placements.is_empty());
        for p in &placements {
            let max_shift = p.x.abs();
            assert!(
                p.walk.frame_count() <= 20,
                "walk {} frames exceeds level-29 budget",
                p.walk.frame_count()
            );
            assert!(max_shift <= 9);
        }
    }

    #[test]
    fn placed_board_matches_landing() {
        let placements = plan_walks(0, &empty(), 0x02, spawn_anchor(0x02), 1000);
        let t_down = placements
            .iter()
            .find(|p| p.orientation == 0x02 && p.x == 5)
            .expect("T-down center should be reachable");
        assert_eq!(t_down.y, 18);
        assert_eq!(t_down.lines_cleared, 0);
        assert_eq!(t_down.resulting_board.0[18], 0b0111_0000);
        assert_eq!(t_down.resulting_board.0[19], 0b0010_0000);
    }

    #[test]
    fn deep_well_only_reachable_by_rotation_free_drop() {
        let mut board = empty();
        for row in 16..20 {
            board.0[row] = 0x01FF;
        }
        let placements = plan_walks(19, &board, 0x12, spawn_anchor(0x12), 200);
        let well = placements
            .iter()
            .find(|p| p.x == 9 && p.orientation == 0x11)
            .expect("vertical I should reach the right well");
        assert_eq!(well.y, 18);
        assert_eq!(well.lines_cleared, 4);
    }

    #[test]
    fn no_placements_when_piece_spawn_blocked() {
        let mut board = empty();
        for row in 0..2 {
            board.0[row] = 0x03FF;
        }
        let placements = plan_walks(0, &board, 0x02, spawn_anchor(0x02), 20);
        assert!(placements.is_empty());
    }
}
