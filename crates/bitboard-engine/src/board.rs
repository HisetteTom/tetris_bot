use std::cell::RefCell;
use std::collections::HashMap;

use crate::walk::plan_walks;
use crate::walk::spawn_anchor;

type ReadinessCache = HashMap<([u16; 20], u8), bool>;

thread_local! {
    static READINESS_CACHE: RefCell<ReadinessCache> = RefCell::new(HashMap::new());
}

pub const FULL_ROW: u16 = 0x03FF;
pub const WELL_COL: usize = 9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoardStats {
    pub heights: [u8; 10],
    pub col_holes: [u8; 10],
    pub col_covered: [u8; 10],
    pub holes: u16,
    pub hole_depth: u16,
    pub aggregate_height: u16,
    pub max_height: u8,
    pub bumpiness: u16,
    pub row_transitions: u16,
    pub col_transitions: u16,
    pub cumulative_wells: u16,
    pub well_clean: bool,
    pub ready_rows: u8,
    pub usable_well_depth: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BitBoard(pub [u16; 20]);

impl BitBoard {
    pub const fn empty() -> Self {
        Self([0; 20])
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|&r| r == 0)
    }

    #[inline]
    pub fn collides(&self, cells: &[(i8, i8); 4], x: i8, y: i8) -> bool {
        cells.iter().any(|&(dx, dy)| {
            let col = x + dx;
            let row = y + dy;
            if !(0..=9).contains(&col) || row > 19 {
                return true;
            }
            row >= 0 && (self.0[row as usize] & (1 << col)) != 0
        })
    }

    #[inline]
    pub fn landing(&self, cells: &[(i8, i8); 4], x: i8) -> Option<i8> {
        let min_dy = cells.iter().map(|c| c.1).min().unwrap_or(0);
        let mut y = -min_dy;
        if self.collides(cells, x, y) {
            return None;
        }
        while !self.collides(cells, x, y + 1) {
            y += 1;
        }
        Some(y)
    }

    #[inline]
    pub fn place(&self, cells: &[(i8, i8); 4], x: i8, y: i8) -> (Self, u8) {
        let mut filled = self.0;
        for &(dx, dy) in cells {
            let r = (y + dy) as usize;
            let c = (x + dx) as usize;
            if r < 20 && c < 10 {
                filled[r] |= 1 << c;
            }
        }

        let mut out = [0u16; 20];
        let mut write = 19i32;
        let mut lines = 0u8;

        for row in (0..20).rev() {
            if filled[row] & FULL_ROW == FULL_ROW {
                lines += 1;
            } else {
                if write >= 0 {
                    out[write as usize] = filled[row];
                }
                write -= 1;
            }
        }

        (Self(out), lines)
    }

    #[inline]
    pub fn heights(&self) -> [u8; 10] {
        let mut h = [0u8; 10];
        for (col, slot) in h.iter_mut().enumerate() {
            for (row, bits) in self.0.iter().enumerate() {
                if *bits & (1 << col) != 0 {
                    *slot = (20 - row) as u8;
                    break;
                }
            }
        }
        h
    }

    #[inline]
    pub fn max_height(&self) -> u8 {
        self.heights().into_iter().max().unwrap_or(0)
    }

    #[inline]
    pub fn aggregate_height(&self) -> u16 {
        self.heights().into_iter().map(|v| v as u16).sum()
    }

    #[inline]
    pub fn holes(&self) -> u16 {
        let mut holes = 0u16;
        for col in 0..10 {
            let mut covered = false;
            for row in 0..20 {
                if self.0[row] & (1 << col) != 0 {
                    covered = true;
                } else if covered {
                    holes += 1;
                }
            }
        }
        holes
    }

    #[inline]
    pub fn bumpiness(&self) -> u16 {
        let h = self.heights();
        h.windows(2)
            .map(|w| (w[0] as i16 - w[1] as i16).unsigned_abs())
            .sum()
    }

    #[inline]
    pub fn well_depth(&self) -> u8 {
        let h = self.heights();
        let stack = h[..WELL_COL].iter().copied().max().unwrap_or(0);
        stack.saturating_sub(h[WELL_COL]).min(4)
    }

    #[inline]
    pub fn well_clean(&self) -> bool {
        let mut covered = false;
        for row in self.0 {
            if row & (1 << WELL_COL) != 0 {
                covered = true;
            } else if covered {
                return false;
            }
        }
        true
    }

    #[inline]
    pub fn usable_well_depth(&self) -> u8 {
        let mut depth = 0u8;
        let mut started = false;
        for &row in &self.0 {
            let filled = row & FULL_ROW;
            if filled == 0 {
                if started {
                    break;
                }
                continue;
            }
            let well_gap =
                filled != FULL_ROW && filled.count_ones() == 9 && (row & (1 << WELL_COL)) == 0;
            if well_gap {
                started = true;
                depth += 1;
            } else if started {
                break;
            } else {
                break;
            }
        }
        if depth == 0 {
            return 0;
        }
        if self.reachable_vertical_i(depth) {
            depth
        } else {
            0
        }
    }

    #[inline]
    pub fn tetris_ready(&self) -> bool {
        self.usable_well_depth() >= 4
    }

    fn reachable_vertical_i(&self, depth: u8) -> bool {
        let key = (self.0, depth);
        READINESS_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            if let Some(&hit) = cache.get(&key) {
                return hit;
            }
            let verdict = self.walk_confirms(depth);
            cache.insert(key, verdict);
            verdict
        })
    }

    fn walk_confirms(&self, depth: u8) -> bool {
        let clear_from = 20 - depth as usize;
        let mut lower = *self;
        for row in clear_from..20 {
            lower.0[row] = 0;
        }
        let plan = plan_walks(19, &lower, 0x11, spawn_anchor(0x11), 60);
        plan.into_iter()
            .any(|p| p.orientation == 0x11 && p.x == WELL_COL as i8)
    }

    #[inline]
    pub fn readiness_spent(&self, pre: &Self, lines_cleared: u8) -> u8 {
        if lines_cleared == 0 || lines_cleared == 4 {
            return 0;
        }
        let one_gap = |row: u16| -> bool {
            let filled = row & FULL_ROW;
            filled != FULL_ROW && filled.count_ones() == 9
        };
        let pre_nearly = pre.0.iter().filter(|&&row| one_gap(row)).count() as u8;
        let post_nearly = self.0.iter().filter(|&&row| one_gap(row)).count() as u8;
        pre_nearly.saturating_sub(post_nearly).min(lines_cleared)
    }

    #[inline]
    pub fn ready_rows(&self) -> u8 {
        self.0
            .iter()
            .filter(|&&row| {
                let filled = row & FULL_ROW;
                filled.count_ones() == 9 && (row & (1 << WELL_COL)) == 0
            })
            .count() as u8
    }

    #[inline]
    pub fn col_holes(&self) -> [u8; 10] {
        let mut holes = [0u8; 10];
        for col in 0..10 {
            let mut covered = false;
            for row in 0..20 {
                if self.0[row] & (1 << col) != 0 {
                    covered = true;
                } else if covered {
                    holes[col] += 1;
                }
            }
        }
        holes
    }

    #[inline]
    pub fn col_covered(&self) -> [u8; 10] {
        let mut covered_counts = [0u8; 10];
        for col in 0..10 {
            let mut blocks_above = 0u8;
            for row in 0..20 {
                if (self.0[row] & (1 << col)) != 0 {
                    blocks_above += 1;
                } else if blocks_above > 0 {
                    covered_counts[col] = covered_counts[col].saturating_add(blocks_above);
                }
            }
        }
        covered_counts
    }

    #[inline]
    pub fn col_wells(&self) -> [u8; 10] {
        let h = self.heights();
        let mut wells = [0u8; 10];
        for c in 0..10 {
            let left_h = if c == 0 { 20 } else { h[c - 1] };
            let right_h = if c == 9 { 20 } else { h[c + 1] };
            let min_n = left_h.min(right_h);
            if min_n > h[c] {
                wells[c] = (min_n - h[c]).min(20);
            }
        }
        wells
    }

    #[inline]
    pub fn row_transitions(&self) -> u16 {
        let mut transitions = 0u16;
        for &row in &self.0 {
            let padded = 1u16 | ((row & FULL_ROW) << 1) | (1u16 << 11);
            let diff = (padded ^ (padded >> 1)) & 0x07FF;
            transitions += diff.count_ones() as u16;
        }
        transitions
    }

    #[inline]
    pub fn col_transitions(&self) -> u16 {
        let mut transitions = 0u16;
        let heights = self.heights();
        for (col, &h) in heights.iter().enumerate() {
            let h = h as usize;
            if h == 0 {
                continue;
            }
            let start_row = 20 - h;
            for r in start_row..19 {
                let curr = (self.0[r] >> col) & 1;
                let next = (self.0[r + 1] >> col) & 1;
                if curr != next {
                    transitions += 1;
                }
            }

            if (self.0[19] >> col) & 1 == 0 {
                transitions += 1;
            }
        }
        transitions
    }

    #[inline]
    pub fn cumulative_wells(&self) -> u16 {
        let h = self.heights();
        let mut sum = 0u16;
        for c in 0..10 {
            let left_h = if c == 0 { 20 } else { h[c - 1] };
            let right_h = if c == 9 { 20 } else { h[c + 1] };
            let min_n = left_h.min(right_h);
            if min_n > h[c] {
                let d = (min_n - h[c]) as u16;
                sum += d * (d + 1) / 2;
            }
        }
        sum
    }

    #[inline]
    pub fn hole_depth(&self) -> u16 {
        let mut depth = 0u16;
        for col in 0..10 {
            let mut blocks_above = 0u16;
            for row in 0..20 {
                if (self.0[row] & (1 << col)) != 0 {
                    blocks_above += 1;
                } else if blocks_above > 0 {
                    depth += blocks_above;
                }
            }
        }
        depth
    }

    #[inline]
    pub fn stats(&self) -> BoardStats {
        let mut heights = [0u8; 10];
        let mut col_holes = [0u8; 10];
        let mut col_covered = [0u8; 10];
        let mut holes: u16 = 0;
        let mut hole_depth: u16 = 0;
        let mut row_transitions: u16 = 0;
        let mut well_covered = false;
        let mut well_clean = true;
        let mut ready_rows: u8 = 0;

        for &row in &self.0 {
            let padded = 1u16 | ((row & FULL_ROW) << 1) | (1u16 << 11);
            let diff = (padded ^ (padded >> 1)) & 0x07FF;
            row_transitions += diff.count_ones() as u16;

            if row & (1 << WELL_COL) != 0 {
                well_covered = true;
            } else if well_covered {
                well_clean = false;
            }

            let filled = row & FULL_ROW;
            if filled.count_ones() == 9 && (row & (1 << WELL_COL)) == 0 {
                ready_rows = ready_rows.saturating_add(1);
            }
        }

        for col in 0..10 {
            let bit = 1u16 << col;
            let mut covered = false;
            let mut blocks_above = 0u8;
            for &row in &self.0 {
                if row & bit != 0 {
                    covered = true;
                    blocks_above = blocks_above.saturating_add(1);
                } else if covered {
                    col_holes[col] = col_holes[col].saturating_add(1);
                    holes += 1;
                    col_covered[col] = col_covered[col].saturating_add(blocks_above);
                    hole_depth = hole_depth.saturating_add(blocks_above as u16);
                }
            }
        }

        for col in 0..10 {
            let bit = 1u16 << col;
            for (row, &bits) in self.0.iter().enumerate() {
                if bits & bit != 0 {
                    heights[col] = (20 - row) as u8;
                    break;
                }
            }
        }

        let aggregate_height: u16 = heights.iter().map(|&h| h as u16).sum();
        let max_height = heights.into_iter().max().unwrap_or(0);
        let mut bumpiness: u16 = 0;
        for w in heights.windows(2) {
            bumpiness += (w[0] as i16 - w[1] as i16).unsigned_abs();
        }

        let mut col_transitions: u16 = 0;
        let mut cumulative_wells: u16 = 0;
        for (col, &h) in heights.iter().enumerate() {
            let left_h = if col == 0 { 20 } else { heights[col - 1] };
            let right_h = if col == 9 { 20 } else { heights[col + 1] };
            let min_n = left_h.min(right_h);
            if min_n > h {
                let d = (min_n - h) as u16;
                cumulative_wells += d * (d + 1) / 2;
            }

            let hsz = h as usize;
            if hsz == 0 {
                continue;
            }
            let start_row = 20 - hsz;
            for r in start_row..19 {
                let curr = (self.0[r] >> col) & 1;
                let next = (self.0[r + 1] >> col) & 1;
                if curr != next {
                    col_transitions += 1;
                }
            }
            if (self.0[19] >> col) & 1 == 0 {
                col_transitions += 1;
            }
        }

        BoardStats {
            heights,
            col_holes,
            col_covered,
            holes,
            hole_depth,
            aggregate_height,
            max_height,
            bumpiness,
            row_transitions,
            col_transitions,
            cumulative_wells,
            well_clean,
            ready_rows,
            usable_well_depth: self.usable_well_depth(),
        }
    }

    pub fn to_ascii(&self) -> String {
        let mut s = String::with_capacity(22 * 14);
        for (row, bits) in self.0.iter().enumerate() {
            s.push_str(&format!("{:02}: |", row));
            for col in 0..10 {
                if bits & (1 << col) != 0 {
                    s.push('#');
                } else {
                    s.push('.');
                }
            }
            s.push_str("|\n");
        }
        s.push_str("    +----------+\n");
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_board_has_zero_metrics() {
        let b = BitBoard::empty();
        assert_eq!(b.max_height(), 0);
        assert_eq!(b.holes(), 0);
        assert_eq!(b.bumpiness(), 0);
    }

    #[test]
    fn placement_and_line_clear() {
        let b = BitBoard::empty();
        let cells = [(0, 0), (1, 0), (2, 0), (3, 0)];
        let y = b.landing(&cells, 0).expect("landing fits");
        assert_eq!(y, 19);

        let (b2, lines) = b.place(&cells, 0, y);
        assert_eq!(lines, 0);
        assert_eq!(b2.heights()[0], 1);
        assert_eq!(b2.heights()[3], 1);
        assert_eq!(b2.heights()[4], 0);
        assert_eq!(b2.row_transitions(), 40);
        assert_eq!(b2.col_transitions(), 0);
    }

    #[test]
    fn metrics_with_hole() {
        let mut b = BitBoard::empty();

        b.0[17] |= 1 << 0;
        b.0[19] |= 1 << 0;
        assert_eq!(b.holes(), 1);
        assert_eq!(b.hole_depth(), 1);
        assert_eq!(b.col_transitions(), 2);
    }

    #[test]
    fn column_features_and_ready_rows() {
        let mut b = BitBoard::empty();

        b.0[17] |= 1 << 0;
        b.0[19] |= 1 << 0;
        let holes = b.col_holes();
        assert_eq!(holes[0], 1);
        assert_eq!(holes[1], 0);

        let covered = b.col_covered();
        assert_eq!(covered[0], 1);
        assert_eq!(covered[1], 0);

        let mut well_board = BitBoard::empty();
        for r in 16..20 {
            well_board.0[r] = 0x01FF;
        }
        assert_eq!(well_board.ready_rows(), 4);
        let col_wells = well_board.col_wells();
        assert_eq!(col_wells[9], 4);
    }
}
