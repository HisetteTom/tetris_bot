//! NES Tetris 19 tetromino orientations and geometry, ported from TetrisGYM.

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

/// Initial spawn orientation for each of the 7 tetrominoes: [T, J, Z, O, S, L, I].
pub const SPAWN_TABLE: [u8; 7] = [0x02, 0x07, 0x08, 0x0A, 0x0B, 0x0E, 0x12];

/// The 4 `(dx, dy)` cell offsets from the anchor for orientation `id`.
#[inline]
pub fn cells(id: u8) -> Option<[(i8, i8); 4]> {
    let i = id as usize;
    if i >= ORIENT_X.len() {
        return None;
    }
    Some([
        (ORIENT_X[i][0], ORIENT_Y[i][0]),
        (ORIENT_X[i][1], ORIENT_Y[i][1]),
        (ORIENT_X[i][2], ORIENT_Y[i][2]),
        (ORIENT_X[i][3], ORIENT_Y[i][3]),
    ])
}

/// All orientation IDs belonging to the same tetromino as `id`.
#[inline]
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

/// Piece type index (0..7) from orientation ID.
#[inline]
pub fn type_index(id: u8) -> usize {
    match id {
        0..=3 => 0,   // T
        4..=7 => 1,   // J
        8..=9 => 2,   // Z
        10 => 3,      // O
        11..=12 => 4, // S
        13..=16 => 5, // L
        17..=18 => 6, // I
        _ => 0,
    }
}

pub fn piece_name(id: u8) -> &'static str {
    match id {
        0..=3 => "T",
        4..=7 => "J",
        8..=9 => "Z",
        10 => "O",
        11..=12 => "S",
        13..=16 => "L",
        17..=18 => "I",
        _ => "--",
    }
}
