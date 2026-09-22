//! Tetromino orientation geometry, ported verbatim from
//! `TetrisGYM/src/data/mult_orient.asm`.
//!
//! `currentPiece` in RAM is an *orientation id* (`0..=18`), not a tetromino
//! type. Each id names 4 cells as `(dx, dy)` offsets from the piece anchor
//! (`tetriminoX`, `tetriminoY`), with `+y` pointing down. The anchor itself
//! indexes the playfield buffer directly, so `anchor + offset` lands on the
//! board with no extra translation.

/// `orientationTableX` — column offsets, indexed by orientation id.
pub const ORIENT_X: [[i8; 4]; 19] = [
    [-1, 0, 1, 0],  // 00 t up
    [0, 0, 1, 0],   // 01 t right
    [-1, 0, 1, 0],  // 02 t down
    [0, -1, 0, 0],  // 03 t left
    [0, 0, -1, 0],  // 04 j left
    [-1, -1, 0, 1], // 05 j up
    [0, 1, 0, 0],   // 06 j right
    [-1, 0, 1, 1],  // 07 j down
    [-1, 0, 0, 1],  // 08 z horizontal
    [1, 0, 1, 0],   // 09 z vertical
    [-1, 0, -1, 0], // 0a o
    [0, 1, -1, 0],  // 0b s horizontal
    [0, 0, 1, 1],   // 0c s vertical
    [0, 0, 0, 1],   // 0d l right
    [-1, 0, 1, -1], // 0e l down
    [-1, 0, 0, 0],  // 0f l left
    [1, -1, 0, 1],  // 10 l up
    [0, 0, 0, 0],   // 11 i vertical
    [-2, -1, 0, 1], // 12 i horizontal
];

/// `orientationTableY` — row offsets, indexed by orientation id.
pub const ORIENT_Y: [[i8; 4]; 19] = [
    [0, 0, 0, -1],  // 00 t up
    [-1, 0, 0, 1],  // 01 t right
    [0, 0, 0, 1],   // 02 t down
    [-1, 0, 0, 1],  // 03 t left
    [-1, 0, 1, 1],  // 04 j left
    [-1, 0, 0, 0],  // 05 j up
    [-1, -1, 0, 1], // 06 j right
    [0, 0, 0, 1],   // 07 j down
    [0, 0, 1, 1],   // 08 z horizontal
    [-1, 0, 0, 1],  // 09 z vertical
    [0, 0, 1, 1],   // 0a o
    [0, 0, 1, 1],   // 0b s horizontal
    [-1, 0, 0, 1],  // 0c s vertical
    [-1, 0, 1, 1],  // 0d l right
    [0, 0, 0, 1],   // 0e l down
    [-1, -1, 0, 1], // 0f l left
    [-1, 0, 0, 0],  // 10 l up
    [-2, -1, 0, 1], // 11 i vertical
    [0, 0, 0, 0],   // 12 i horizontal
];

/// The 4 `(dx, dy)` cells of orientation `id`, or `None` for the hidden id (`19`).
pub fn cells(id: u8) -> Option<[(i8, i8); 4]> {
    let i = id as usize;
    if i >= ORIENT_X.len() {
        return None;
    }
    let mut out = [(0i8, 0i8); 4];
    for k in 0..4 {
        out[k] = (ORIENT_X[i][k], ORIENT_Y[i][k]);
    }
    Some(out)
}

/// Orientation ids belonging to the same tetromino as `id`, from
/// `tetriminoTypeFromOrientation` (expressed as id ranges).
pub fn orientations_for(id: u8) -> Option<&'static [u8]> {
    Some(match id {
        0..=3 => &[0, 1, 2, 3],
        4..=7 => &[4, 5, 6, 7],
        8..=9 => &[8, 9],
        10 => &[10],
        11..=12 => &[11, 12],
        13..=16 => &[13, 14, 15, 16],
        17..=18 => &[17, 18],
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn normalized(cells: &[(i8, i8)]) -> Vec<(i8, i8)> {
        let (mx, my) = cells
            .iter()
            .fold((i8::MAX, i8::MAX), |(mx, my), c| (mx.min(c.0), my.min(c.1)));
        let mut v: Vec<_> = cells.iter().map(|c| (c.0 - mx, c.1 - my)).collect();
        v.sort_unstable();
        v
    }

    #[test]
    fn every_orientation_is_four_distinct_cells_in_a_4x4_box() {
        for id in 0..19u8 {
            let c = cells(id).expect("0..19 are valid");
            for a in 0..4 {
                for b in (a + 1)..4 {
                    assert_ne!(c[a], c[b], "orientation {id} repeats a cell");
                }
            }
            let (min_x, max_x) = c
                .iter()
                .map(|c| c.0)
                .fold((i8::MAX, i8::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
            let (min_y, max_y) = c
                .iter()
                .map(|c| c.1)
                .fold((i8::MAX, i8::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
            assert!(max_x - min_x <= 3, "orientation {id} wider than 4");
            assert!(max_y - min_y <= 3, "orientation {id} taller than 4");
        }
        assert!(cells(19).is_none());
    }

    #[test]
    fn orientation_groups() {
        assert_eq!(orientations_for(0), Some(&[0, 1, 2, 3][..]));
        assert_eq!(orientations_for(6), Some(&[4, 5, 6, 7][..]));
        assert_eq!(orientations_for(10), Some(&[10][..]));
        assert_eq!(orientations_for(15), Some(&[13, 14, 15, 16][..]));
        assert_eq!(orientations_for(18), Some(&[17, 18][..]));
        assert!(orientations_for(19).is_none());
    }

    #[test]
    fn known_shapes() {
        // 0a = O: a 2x2 square.
        assert_eq!(
            normalized(&cells(10).unwrap()),
            vec![(0, 0), (0, 1), (1, 0), (1, 1)]
        );
        // 11 = I vertical.
        assert_eq!(
            normalized(&cells(17).unwrap()),
            vec![(0, 0), (0, 1), (0, 2), (0, 3)]
        );
        // 12 = I horizontal.
        assert_eq!(
            normalized(&cells(18).unwrap()),
            vec![(0, 0), (1, 0), (2, 0), (3, 0)]
        );
    }
}
