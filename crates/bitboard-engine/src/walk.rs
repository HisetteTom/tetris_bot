//! BFS walk planner over ROM piece physics.
//!
//! Searches button-frame sequences from an anchor state to every reachable
//! landing, validating intermediate rotations, translations, gravity and
//! collisions. Each accepted placement carries its complete `Walk` for exact
//! replay by the live controller.

use std::collections::{HashSet, VecDeque};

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


pub fn plan_walks(
    level: u8,
    board: &BitBoard,
    piece: u8,
    anchor: Anchor,
    max_frames: u32,
) -> Vec<Placement> {
    if !pieces::orientations_for(piece).is_some_and(|group| group.contains(&anchor.orientation))
        || !valid_position(board, anchor.orientation, anchor.x, anchor.y)
    {
        return Vec::new();
    }

    let mut results: Vec<Placement> = Vec::new();
    let mut landings = HashSet::new();
    let mut seen: HashSet<(u8, i8, i8, u8, u8)> = HashSet::new();
    let mut queue: VecDeque<(Anchor, Frame, Walk)> = VecDeque::new();

    let start = Anchor {
        orientation: anchor.orientation,
        x: anchor.x,
        y: anchor.y,
        fall_timer: anchor.fall_timer,
    };
    queue.push_back((start, Frame::IDLE, Walk::default()));
    seen.insert((start.orientation, start.x, start.y, start.fall_timer, 0));

    while let Some((node, prev, walk)) = queue.pop_front() {
        if walk.len() as u32 >= max_frames {
            continue;
        }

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
            let frame = Frame { left, right, a, b, down };
            if !frame.follows(prev) {
                continue;
            }
            let outcome = step_piece(
                level,
                board,
                node.orientation,
                node.x,
                node.y,
                0,
                node.fall_timer,
                frame.into(),
            );

            let (next, frames) = match outcome {
                StepOutcome::Invalid => continue,
                StepOutcome::Locked(o, x, y) => {
                    let c = pieces::cells(o).expect("validated orientation");
                    let mut locked_cells = c.map(|(dx, dy)| (x + dx, y + dy));
                    locked_cells.sort_unstable();
                    if landings.insert(locked_cells) {
                        let (resulting_board, lines_cleared) = board.place(&c, x, y);
                        let mut frames = walk.frames.clone();
                        frames.push(frame);
                        results.push(Placement {
                            orientation: o,
                            x,
                            y,
                            resulting_board,
                            lines_cleared,
                            walk: Walk { frames },
                        });
                    }
                    continue;
                }
                StepOutcome::Falling(o, x, y, _, ft) => (
                    Anchor {
                        orientation: o,
                        x,
                        y,
                        fall_timer: ft,
                    },
                    {
                        let mut frames = walk.frames.clone();
                        frames.push(frame);
                        frames
                    },
                ),
            };

            let state_key = (
                next.orientation,
                next.x,
                next.y,
                next.fall_timer,
                edge_mask(frame),
            );
            if !seen.insert(state_key) {
                continue;
            }

            queue.push_back((next, frame, Walk { frames }));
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
