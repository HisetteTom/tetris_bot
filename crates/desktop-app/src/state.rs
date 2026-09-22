//! State extraction from NES CPU RAM.

use nescore::Nes;

pub const ADDR_BIN_SCORE: u16 = 0x0008; // 4 bytes binary LE
pub const ADDR_SCORE_BCD: u16 = 0x000C; // 4 bytes BCD
pub const ADDR_TETRIMINO_X: u16 = 0x0040;
pub const ADDR_TETRIMINO_Y: u16 = 0x0041;
pub const ADDR_CURRENT_PIECE: u16 = 0x0042;
pub const ADDR_LEVEL: u16 = 0x0044;
pub const ADDR_FALL_TIMER: u16 = 0x0045;
pub const ADDR_AUTOREPEAT_X: u16 = 0x0046; // DAS counter (0..16)
pub const ADDR_PLAY_STATE: u16 = 0x0048;
pub const ADDR_LINES: u16 = 0x0050; // low byte BCD, high byte binary at 0x0051
pub const ADDR_DROP_SPEED: u16 = 0x00AF;
pub const ADDR_FRAME_COUNTER: u16 = 0x00B1; // 2 bytes LE
pub const ADDR_NEXT_PIECE: u16 = 0x00BF;
pub const ADDR_GAME_MODE: u16 = 0x00C0;
pub const ADDR_PLAYFIELD: u16 = 0x0400; // 200 bytes (10 cols x 20 rows)

pub const EMPTY_TILE: u8 = 0xEF;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RamState {
    pub game_mode: u8,
    pub play_state: u8,
    pub level: u8,
    pub lines: u16,
    pub score: u32,
    pub current_piece_id: u8,
    pub next_piece_id: u8,
    pub piece_x: i8,
    pub piece_y: i8,
    pub das_x: u8,
    pub fall_timer: u8,
    pub drop_speed: u8,
    pub frame_counter: u16,
    pub max_height: u8,
    pub holes: u16,
    pub occupied_count: u16,
    pub col_heights: [u8; 10],
    /// Locked playfield, row-major: bit `col` of `board[row]` is filled.
    /// Rows are the raw buffer rows, matching `tetriminoY`.
    pub board: [u16; 20],
}

impl RamState {
    pub fn from_nes(nes: &Nes) -> Self {
        let game_mode = nes.read_cpu_ram(ADDR_GAME_MODE);
        let play_state = nes.read_cpu_ram(ADDR_PLAY_STATE);
        let level = nes.read_cpu_ram(ADDR_LEVEL);

        // Lines: low byte at 0x50 is 2 BCD digits, 0x51 is hundreds (binary).
        let lines_lo_bcd = nes.read_cpu_ram(ADDR_LINES);
        let lines_hi_bin = nes.read_cpu_ram(ADDR_LINES + 1);
        let lines = (lines_hi_bin as u16) * 100
            + ((lines_lo_bcd >> 4) as u16) * 10
            + ((lines_lo_bcd & 0x0F) as u16);

        // Score: binary 32-bit little-endian at 0x0008..0x000B.
        // Fallback to BCD score at 0x000C if bin_score is 0 but BCD has values.
        let bin_score = (nes.read_cpu_ram(ADDR_BIN_SCORE) as u32)
            | ((nes.read_cpu_ram(ADDR_BIN_SCORE + 1) as u32) << 8)
            | ((nes.read_cpu_ram(ADDR_BIN_SCORE + 2) as u32) << 16)
            | ((nes.read_cpu_ram(ADDR_BIN_SCORE + 3) as u32) << 24);

        let score = if bin_score > 0 {
            bin_score
        } else {
            let b0 = nes.read_cpu_ram(ADDR_SCORE_BCD);
            let b1 = nes.read_cpu_ram(ADDR_SCORE_BCD + 1);
            let b2 = nes.read_cpu_ram(ADDR_SCORE_BCD + 2);
            let b3 = nes.read_cpu_ram(ADDR_SCORE_BCD + 3);
            bcd_byte_to_u32(b3) * 1_000_000
                + bcd_byte_to_u32(b2) * 10_000
                + bcd_byte_to_u32(b1) * 100
                + bcd_byte_to_u32(b0)
        };

        let current_piece_id = nes.read_cpu_ram(ADDR_CURRENT_PIECE);
        let next_piece_id = nes.read_cpu_ram(ADDR_NEXT_PIECE);
        let piece_x = nes.read_cpu_ram(ADDR_TETRIMINO_X) as i8;
        let piece_y = nes.read_cpu_ram(ADDR_TETRIMINO_Y) as i8;
        let das_x = nes.read_cpu_ram(ADDR_AUTOREPEAT_X);
        let fall_timer = nes.read_cpu_ram(ADDR_FALL_TIMER);
        let drop_speed = nes.read_cpu_ram(ADDR_DROP_SPEED);

        let frame_counter = (nes.read_cpu_ram(ADDR_FRAME_COUNTER) as u16)
            | ((nes.read_cpu_ram(ADDR_FRAME_COUNTER + 1) as u16) << 8);

        // Playfield analysis (20 rows x 10 cols)
        let mut col_heights = [0u8; 10];
        let mut occupied_count = 0u16;
        let mut holes = 0u16;
        let mut board = [0u16; 20];

        for col in 0..10 {
            let mut top_found = false;
            for row in 0..20 {
                let addr = ADDR_PLAYFIELD + (row as u16) * 10 + (col as u16);
                let tile = nes.read_cpu_ram(addr);
                let is_filled = tile != EMPTY_TILE;

                if is_filled {
                    occupied_count += 1;
                    board[row] |= 1u16 << col;
                    if !top_found {
                        top_found = true;
                        col_heights[col] = (20 - row) as u8;
                    }
                } else if top_found {
                    holes += 1;
                }
            }
        }

        let max_height = col_heights.iter().copied().max().unwrap_or(0);

        Self {
            game_mode,
            play_state,
            level,
            lines,
            score,
            current_piece_id,
            next_piece_id,
            piece_x,
            piece_y,
            das_x,
            fall_timer,
            drop_speed,
            frame_counter,
            max_height,
            holes,
            occupied_count,
            col_heights,
            board,
        }
    }

    pub fn mode_name(&self) -> &'static str {
        match self.game_mode {
            0 => "Boot",
            1 => "Title",
            2 => "GYM Menu",
            3 => "Level Select",
            4..=6 => "Play",
            7 => "Speed Test",
            _ => "Unknown",
        }
    }

    pub fn play_state_name(&self) -> &'static str {
        match self.play_state {
            0 => "Idle",
            1 => "Active",
            2 => "Lock",
            3 => "Check Lines",
            4 => "Line Clear",
            5 => "Stats",
            6 => "Prep Next",
            7 => "Garbage",
            8 => "Spawn Next",
            10 => "Game Over",
            _ => "Other",
        }
    }

    pub fn current_piece_name(&self) -> &'static str {
        piece_id_to_name(self.current_piece_id)
    }

    pub fn next_piece_name(&self) -> &'static str {
        piece_id_to_name(self.next_piece_id)
    }
}

fn bcd_byte_to_u32(val: u8) -> u32 {
    let tens = (val >> 4) as u32;
    let units = (val & 0x0F) as u32;
    tens * 10 + units
}

pub fn piece_id_to_name(id: u8) -> &'static str {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn piece_names() {
        assert_eq!(piece_id_to_name(0), "T");
        assert_eq!(piece_id_to_name(2), "T");
        assert_eq!(piece_id_to_name(5), "J");
        assert_eq!(piece_id_to_name(8), "Z");
        assert_eq!(piece_id_to_name(10), "O");
        assert_eq!(piece_id_to_name(11), "S");
        assert_eq!(piece_id_to_name(14), "L");
        assert_eq!(piece_id_to_name(17), "I");
        assert_eq!(piece_id_to_name(19), "--");
    }

    #[test]
    fn bcd_decoding() {
        assert_eq!(bcd_byte_to_u32(0x00), 0);
        assert_eq!(bcd_byte_to_u32(0x09), 9);
        assert_eq!(bcd_byte_to_u32(0x10), 10);
        assert_eq!(bcd_byte_to_u32(0x99), 99);
    }
}
